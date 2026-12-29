"""The policy gradient taken through the model itself, for an environment whose steps can be differentiated.

``cemrl`` learns from returns: it tries actors and keeps the better half, and its critic has to find out from a few
thousand steps which way the return rises. On ERA5 that critic was no help: the actors that had taken its gradient made
up a quarter of the better half, where chance would have given a half. But nothing here is unknown to the learner except
the weather to come. The model, the noise it was handed, the corrections and the reward are one differentiable function
of the policy's parameters, so the gradient of a return can be computed (Xu et al. 2022, "Accelerated Policy Learning
with Parallel Differentiable Simulation"), and one backward pass says of every parameter what two trials say of one.

What stands against it is chaos. The derivative of a state with respect to one of some days before grows as the error
of a forecast does, and after the predictable time the gradient of a single episode says nothing about the mean over
episodes (Metz et al. 2021, "Gradients are not all you need"). So

    window    the gradient is cut every so many steps: an action is judged by the rewards up to the end of its window.
              The window is a lead of the roadmap: it has to end before the scales it teaches have lost their past;
    clipping  the gradient of an episode counts for at most twice the usual size, so that one unstable week does not
              outweigh the others;
    agree     the mean cosine between the gradients of two episodes of a step is reported. Where it falls to zero the
              window is too long, and trials (``cemrl``) are the better teacher.

The policy starts as one that does nothing (the last layer is zero): the learning begins at the strengths the
environment was given (``CorrectionEnv.base``), such as those an earlier stage has learnt.

With ``columns`` the agent also acts at every point of the grid. A few strengths for the whole globe can make a learnt
correction stronger or weaker but not better. The net that foretells a step's error from the column of air above
a point (``local.Local.mean``) is an actor too: one small policy that sits at every point, sees its own surroundings and
sets the correction there (the agents of Novati et al. 2021, "Automating turbulence modelling by multi-agent
reinforcement learning"). It has learnt from pairs of days what one day asks for; from there it goes on with
the reward of the whole episode, where what it does today is also judged by what the flow makes of it on the days after.
"""
from __future__ import annotations

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from ncore.chaos.cemrl import actor_apply, mlp_init


class APGConfig(NamedTuple):
    window: int = 5  # steps after which a gradient is cut
    episodes: int = 2  # whose gradients are averaged in a step
    side_by_side: int = 1  # episodes computed at once (as many as the memory holds)
    lr: float = 3e-3
    steps: int = 0  # > 0: the learning rate falls to a tenth over so many steps
    hidden: tuple = (64, 64)
    columns: float = 0.0  # > 0: the column's mean net is the agent's too, with this learning rate


class State(NamedTuple):
    mu: jnp.ndarray  # the policy's parameters
    opt: tuple
    size: jnp.ndarray  # the usual size of an episode's gradient
    gen: jnp.ndarray
    key: jnp.ndarray


class APG:
    """The same face as ``cemrl.CEMRL``: ``policy``, ``state.mu``, ``run``, ``save``, ``history``."""

    def __init__(self, env, att, cfg: APGConfig = APGConfig(), key=None, mu=None):
        """``mu``: parameters to start from (those of another ``APG`` or ``CEMRL`` with the same ``hidden``)."""
        key = jax.random.key(0) if key is None else key
        k0, k1 = jax.random.split(key)
        self.env, self.att, self.cfg = copy.copy(env), att, cfg
        self.env.remat, self.env.cut = True, cfg.window if cfg.window < env.cfg.horizon else 0
        if hasattr(env.model, "remat"):
            env.model.remat = True
        actor = mlp_init(k0, (env.obs_dim(att), *cfg.hidden, env.act_dim), last_scale=0.0)
        self.rate = 1.0  # of every parameter, in units of ``lr``
        if cfg.columns > 0:
            both = actor, env.model.residual.local.mean_net
            flat, unravel = ravel_pytree(both)
            self.unravel, self.env.of_model = (lambda p: unravel(p)[0]), (lambda p: dict(actor=unravel(p)[1]))
            self.rate = ravel_pytree(tuple(jax.tree.map(lambda v: jnp.full_like(v, r), t) for t, r in zip(both, (1.0, cfg.columns / cfg.lr))))[0]
        else:
            flat, self.unravel = ravel_pytree(actor)
        self.tx = optax.adam(optax.cosine_decay_schedule(cfg.lr, cfg.steps, 0.1) if cfg.steps else cfg.lr)
        flat = flat if mu is None else jnp.asarray(mu)
        self.state = State(flat, self.tx.init(flat), jnp.zeros(()), jnp.zeros((), jnp.int32), k1)
        self.policy = lambda p, obs: actor_apply(self.unravel(p), obs)
        self.steps_per_gen = cfg.episodes * env.cfg.horizon * getattr(env, "members", 1)
        self._step = jax.jit(self._one)
        self.history = []

    def gradients(self, mu, keys, att):
        """The return, its gradient and what happened, episode by episode."""
        def value(p, k):
            tr, info, ret = self.env.rollout(self.policy, p, k, att)
            w = tr["mask"][..., None]
            act = (tr["act"] * w).reshape(-1, self.env.act_dim).sum(0) / jnp.maximum(w.sum(), 1.0)
            return ret, dict(act_mu=act, alive=info["alive"].mean(), **{k: info[k].mean() for k in ("r_energy", "r_geometry", "r_time", "r_track", "gate")})

        return jax.lax.map(lambda k: jax.value_and_grad(value, has_aux=True)(mu, k), keys, batch_size=self.cfg.side_by_side)

    def _one(self, s: State, att):
        key, k = jax.random.split(s.key)
        (ret, info), g = self.gradients(s.mu, jax.random.split(k, self.cfg.episodes), att)
        fine = jnp.isfinite(g).all(1)
        g = jnp.where(fine[:, None], jnp.where(jnp.isfinite(g), g, 0.0), 0.0)
        norm = jnp.sqrt((g**2).sum(1))
        n = jnp.maximum(fine.sum(), 1)
        size = jnp.where(s.size > 0, 0.9 * s.size + 0.1 * (jnp.minimum(norm, 4.0 * s.size).sum() / n), norm.sum() / n)
        unit = g / jnp.maximum(norm, 1e-30)[:, None]
        agree = ((unit.sum(0) ** 2).sum() - n) / jnp.maximum(n * (n - 1), 1)
        step = (unit * jnp.minimum(norm, 2.0 * size)[:, None]).sum(0) / n
        upd, opt = self.tx.update(-step, s.opt)
        log = dict(fit_mu=ret.mean(), fit_mean=ret.mean(), fit_max=ret.max(), agree=agree, grad_norm=norm.mean(), fine=fine.mean(), **{k: v.mean(0) for k, v in info.items()})
        return State(s.mu + self.rate * upd, opt, size, s.gen + 1, key), log

    def run(self, generations: int, log=print, every: int = 1, tolerance=None):
        from ncore.chaos.attractor import loosen
        for _ in range(generations):
            tol = float(tolerance(int(self.state.gen))) if tolerance is not None else 1.0
            self.state, out = self._step(self.state, loosen(self.att, tol) if tol != 1.0 else self.att)
            out = {k: np.asarray(v) for k, v in out.items()}
            out["gen"], out["tolerance"] = int(self.state.gen), tol
            self.history.append(out)
            if log is not None and out["gen"] % every == 0:
                log(f"step {out['gen']:4d}  return {out['fit_mu']:7.3f}  agree {out['agree']:5.2f}  gradient {out['grad_norm']:8.3f}  "
                    f"E {out['r_energy']:.2f} G {out['r_geometry']:.2f} T {out['r_time']:.2f}  act {np.round(out['act_mu'], 2)}")
        return self.history

    def act(self, obs):
        return self.policy(self.state.mu, obs)

    def save(self, path):
        np.savez(path, mu=np.asarray(self.state.mu), terms=np.asarray(self.env.terms), hidden=np.asarray(self.cfg.hidden), columns=self.cfg.columns,
                 history=np.asarray([h["fit_mu"] for h in self.history]))
