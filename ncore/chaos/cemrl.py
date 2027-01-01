"""CEM-RL (Pourchot & Sigaud, ICLR 2019): the cross-entropy method over the parameters of a population of actors,
combined with TD3.

One generation: draw ``pop_size`` actors from a diagonal Gaussian N(mu, Sigma); half of them take gradient steps against
a critic that all share (the critic learns from the replay buffer of every actor's experience); all are evaluated in the
environment, which also fills the buffer; the better half makes the next Gaussian,

    mu <- sum_i lambda_i z_i,    Sigma <- sum_i lambda_i (z_i - mu_old)^2 + eps I,    eps <- tau_cem eps + (1 - tau_cem) sigma_end

with lambda_i ~ log(1 + n / 2) - log(i) by rank. The actors that took gradient steps and are good pull the Gaussian
towards the critic's gradient; when the critic is wrong they are simply not among the best (the paper's fig. 1b).

Here everything of a generation is one jitted function. Two things differ from the paper's code: the gradient steps of
the learning actors are taken side by side after the critic's (there: actor by actor), and the number of gradient steps
is fixed (there: the number of environment steps of the last generation, which is the same number when no episode ends
early). All actors of a generation start their episodes from the same states (common random numbers), so their
fitnesses differ by what they do and not by where they started.

The environment may be an ensemble (``env.EnsembleEnv``): a rollout's transitions then have one more axis, the
members, each with its own observation and action and the ensemble's reward; the buffer takes them all.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree


class CEMRLConfig(NamedTuple):
    pop_size: int = 10
    sigma_init: float = 1e-3  # the first variance of the Gaussian over the actor's parameters
    sigma_end: float = 1e-5
    tau_cem: float = 0.95
    hidden: tuple = (64, 64)
    critic_hidden: tuple = (128, 128)
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    batch: int = 100
    buffer: int = 200_000
    episodes: int = 2  # episodes per actor and generation; the fitness is their mean return
    actor_steps: int = 0  # minibatches per learning actor and generation; 0: the environment steps of a generation
    start: int = 1  # generations of the plain cross-entropy method first (they fill the buffer)
    use_grad: bool = True  # False: the cross-entropy method alone


def mlp_init(key, sizes, last_scale: float = 1.0):
    params = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        lim = np.sqrt(6.0 / (m + n)) * (last_scale if i == len(sizes) - 2 else 1.0)
        params.append((jax.random.uniform(k, (m, n), minval=-lim, maxval=lim), jnp.zeros(n)))
    return params


def mlp(params, x, act=jnp.tanh):
    for w, b in params[:-1]:
        x = act(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def actor_apply(params, obs):
    return jnp.tanh(mlp(params, obs))


def critic_apply(params, obs, act):
    x = jnp.concatenate([obs, act], -1)
    return jnp.stack([mlp(p, x, jax.nn.relu)[..., 0] for p in params])  # the twin critics of TD3


class State(NamedTuple):
    mu: jnp.ndarray
    var: jnp.ndarray
    eps: jnp.ndarray
    critic: Any
    target: Any
    critic_opt: Any
    buf: dict
    ptr: jnp.ndarray
    size: jnp.ndarray
    gen: jnp.ndarray
    key: jnp.ndarray


class CEMRL:
    def __init__(self, env, att, cfg: CEMRLConfig = CEMRLConfig(), key=None):
        self.env, self.att, self.cfg = env, att, cfg
        key = jax.random.key(0) if key is None else key
        k0, k1, k2, k3 = jax.random.split(key, 4)
        self.obs_dim, self.act_dim = env.obs_dim(att), env.act_dim
        actor = mlp_init(k0, (self.obs_dim, *cfg.hidden, self.act_dim), last_scale=0.1)  # starts near "no correction"
        mu, self.unravel = ravel_pytree(actor)
        critic = [mlp_init(k, (self.obs_dim + self.act_dim, *cfg.critic_hidden, 1)) for k in (k1, k2)]
        self.critic_tx, self.actor_tx = optax.adam(cfg.critic_lr), optax.adam(cfg.actor_lr)
        n = cfg.buffer
        buf = dict(obs=jnp.zeros((n, self.obs_dim)), act=jnp.zeros((n, self.act_dim)), rew=jnp.zeros(n), next_obs=jnp.zeros((n, self.obs_dim)),
                   done=jnp.zeros(n), mask=jnp.zeros(n))
        self.state = State(mu, jnp.full_like(mu, cfg.sigma_init), jnp.asarray(cfg.sigma_init), critic, critic, self.critic_tx.init(critic), buf,
                           jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32), k3)
        self.n_grad = cfg.pop_size // 2
        self.steps_per_gen = cfg.pop_size * cfg.episodes * env.cfg.horizon * getattr(env, "members", 1)  # steps of the model
        self.actor_steps = cfg.actor_steps or self.steps_per_gen
        self.policy = lambda flat, obs: actor_apply(self.unravel(flat), obs)
        self._generation = jax.jit(self._gen)
        self.history = []

    # ---- TD3
    def _sample(self, key, s: State):
        i = jax.random.randint(key, (self.cfg.batch,), 0, jnp.maximum(s.size, 1))
        return {k: v[i] for k, v in s.buf.items()}

    def _critic_phase(self, s: State, flat, key):
        """``actor_steps / n_grad`` minibatches of the critic with one learning actor's actions at the next states."""
        cfg, actor = self.cfg, self.unravel(flat)

        def one(carry, k):
            critic, target, opt = carry
            k0, k1 = jax.random.split(k)
            b = self._sample(k0, s)
            noise = jnp.clip(cfg.policy_noise * jax.random.normal(k1, b["act"].shape), -cfg.noise_clip, cfg.noise_clip)
            nxt = jnp.clip(actor_apply(actor, b["next_obs"]) + noise, -1.0, 1.0)
            y = b["rew"] + cfg.gamma * (1.0 - b["done"]) * critic_apply(target, b["next_obs"], nxt).min(0)

            def loss(c):
                return (b["mask"] * ((critic_apply(c, b["obs"], b["act"]) - y) ** 2).sum(0)).sum() / jnp.maximum(b["mask"].sum(), 1.0)

            g = jax.grad(loss)(critic)
            upd, opt = self.critic_tx.update(g, opt)
            critic = optax.apply_updates(critic, upd)
            target = jax.tree.map(lambda t, c: (1.0 - cfg.tau) * t + cfg.tau * c, target, critic)
            return (critic, target, opt), None

        (critic, target, opt), _ = jax.lax.scan(one, (s.critic, s.target, s.critic_opt), jax.random.split(key, max(1, self.actor_steps // self.n_grad)))
        return s._replace(critic=critic, target=target, critic_opt=opt)

    def _actor_phase(self, s: State, flat, key):
        """``actor_steps`` minibatches of the deterministic policy gradient for one actor (a new Adam for each)."""
        def one(carry, k):
            actor, opt = carry
            b = self._sample(k, s)
            loss = lambda a: -(b["mask"] * critic_apply(s.critic, b["obs"], actor_apply(a, b["obs"]))[0]).sum() / jnp.maximum(b["mask"].sum(), 1.0)  # noqa: E731
            upd, opt = self.actor_tx.update(jax.grad(loss)(actor), opt)
            return (optax.apply_updates(actor, upd), opt), None

        actor = self.unravel(flat)
        (actor, _), _ = jax.lax.scan(one, (actor, self.actor_tx.init(actor)), jax.random.split(key, self.actor_steps))
        return ravel_pytree(actor)[0]

    # ---- one generation
    def _gen(self, s: State, att):
        cfg, H = self.cfg, self.env.cfg.horizon
        key, k_pop, k_crit, k_act, k_ev = jax.random.split(s.key, 5)
        z = s.mu + jnp.sqrt(s.var) * jax.random.normal(k_pop, (cfg.pop_size, s.mu.shape[0]))
        learn = cfg.use_grad & (s.gen >= cfg.start)

        def grad_steps(args):
            s, z = args
            s = jax.lax.scan(lambda st, zk: (self._critic_phase(st, zk[0], zk[1]), None), s, (z[: self.n_grad], jax.random.split(k_crit, self.n_grad)))[0]
            zg = jax.vmap(lambda f, k: self._actor_phase(s, f, k))(z[: self.n_grad], jax.random.split(k_act, self.n_grad))
            return s, z.at[: self.n_grad].set(zg)

        s, z = jax.lax.cond(learn, grad_steps, lambda args: args, (s, z))
        # evaluation: every actor and the mean actor, from the same starting states
        keys = jax.random.split(k_ev, cfg.episodes)
        allz = jnp.concatenate([z, s.mu[None]])
        tr, info, ret = jax.vmap(lambda f: jax.vmap(lambda k: self.env.rollout(self.policy, f, k, att))(keys))(allz)
        fit = ret[:-1].mean(1)
        # the buffer takes the population's transitions; the end of an episode's time is a true end (the lead is observed)
        last = (jnp.arange(H) == H - 1).reshape((H,) + (1,) * (tr["done"].ndim - 3))  # [H] or, for an ensemble, [H, 1]
        new = {k: v[:-1].reshape((-1,) + s.buf[k].shape[1:]) for k, v in tr.items()}
        new["done"] = (tr["done"][:-1] | last).reshape(-1)
        n = new["rew"].shape[0]
        idx = (s.ptr + jnp.arange(n)) % cfg.buffer
        buf = {k: s.buf[k].at[idx].set(new[k].astype(s.buf[k].dtype)) for k in s.buf}
        # the cross-entropy method's update with the better half
        mu_n = cfg.pop_size // 2
        lam = jnp.log(1.0 + mu_n) - jnp.log(jnp.arange(1, mu_n + 1))
        lam = lam / lam.sum()
        best = z[jnp.argsort(-fit)[:mu_n]]
        mu = lam @ best
        var = lam @ (best - s.mu) ** 2 + s.eps
        eps = cfg.tau_cem * s.eps + (1.0 - cfg.tau_cem) * cfg.sigma_end
        rank = jnp.argsort(jnp.argsort(-fit))
        log = dict(fit_mean=fit.mean(), fit_max=fit.max(), fit_mu=ret[-1].mean(), grad_in_elite=(rank[: self.n_grad] < mu_n).mean() * learn,
                   act_mu=(tr["act"][-1] * tr["mask"][-1][..., None]).reshape(-1, self.act_dim).sum(0) / jnp.maximum(tr["mask"][-1].sum(), 1.0),
                   alive=info["alive"][-1].mean(), **{k: info[k][-1].mean() for k in ("r_energy", "r_geometry", "r_time", "r_track", "gate")})
        s = s._replace(mu=mu, var=var, eps=eps, buf=buf, ptr=(s.ptr + n) % cfg.buffer, size=jnp.minimum(s.size + n, cfg.buffer), gen=s.gen + 1, key=key)
        return s, log

    def run(self, generations: int, log=print, every: int = 1, tolerance=None):
        """``tolerance``: a function generation -> factor (>= 1) by which the attractor's regions and tube are widened in
        that generation (``attractor.loosen``), for a curriculum from a loose to the true reward."""
        from ncore.chaos.attractor import loosen
        for _ in range(generations):
            tol = float(tolerance(int(self.state.gen))) if tolerance is not None else 1.0
            self.state, out = self._generation(self.state, loosen(self.att, tol) if tol != 1.0 else self.att)
            out = {k: np.asarray(v) for k, v in out.items()}
            out["gen"], out["tolerance"] = int(self.state.gen), tol
            self.history.append(out)
            if log is not None and out["gen"] % every == 0:
                log(f"gen {out['gen']:4d}  fitness mean {out['fit_mean']:7.2f} max {out['fit_max']:7.2f} mu {out['fit_mu']:7.2f}  "
                    f"E {out['r_energy']:.2f} G {out['r_geometry']:.2f} T {out['r_time']:.2f}  act {np.round(out['act_mu'], 2)}")
        return self.history

    def act(self, obs):
        return self.policy(self.state.mu, obs)

    def save(self, path):
        np.savez(path, mu=np.asarray(self.state.mu), var=np.asarray(self.state.var), terms=np.asarray(self.env.terms),
                 hidden=np.asarray(self.cfg.hidden), history=np.asarray([h["fit_mu"] for h in self.history]))

    def transitions(self) -> dict:
        """What the buffer holds, oldest first while it is not full: the experience a world model can be learnt from."""
        n = int(self.state.size)
        return {k: np.asarray(v[:n]) for k, v in self.state.buf.items()}
