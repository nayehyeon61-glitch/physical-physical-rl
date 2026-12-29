"""The environment of the reinforcement learning: an imperfect model, a correction as the action, the attractor of the
truth as the reward.

One episode: start from a state of the truth's bank (reference state initialisation), a little off (the uncertainty of
an analysis). At every step the policy reads the model's own zonal-eddy features and sets the strengths ``a`` of the
correction terms; the model with the correction makes one step. The bank is a run of the true model, or the reanalysis
itself (``era5``, ``models.earth``): then the model starts from the analysed states, the trajectory to follow and the
region are the data's, and nothing of the truth is a model. The reward has three parts,

    r = w_E r_E + w_G r_G + w_T r_T
    r_E   the energy cycle's amounts and flows are inside the attractor's region
    r_G   the shape of the waves and the transfers it makes are inside the region
    r_T = gate * [ w(tau) r_track + (1 - w(tau)) (r_wave + r_entropy) / 2 ]
    (r_E is the mean over the cycle and, where the attractor has it, the cascade through the scales, "scale")
          r_track  = kernel(error / (tube * E(tau))): inside the short-term attractor, the tube around the true
                     trajectory whose radius E(tau) is the truth's own error growth (kernel(x) = 1 / (1 + x^2));
          r_wave, r_entropy  the phase speeds and the entropy productions are inside the region;
          w(tau)   how much of the forecast is still predictable at this lead (1 at first, 0 when the tube has grown to
                   the whole attractor): the reward passes from "follow the trajectory" to "stay on the attractor";
          gate     the second law as a constraint on the statistics: the mean entropy productions of the episode so far
                   must not be negative (a single step may be).

Where the track is sorted by scale (``Attractor.band``) the passage is made scale by scale: with s_b the share of
scale b in the attractor's size and w_b(tau) its predictable share,

    r_T = gate * [ sum_b s_b w_b(tau) r_track,b + (1 - sum_b s_b w_b(tau)) (r_wave + r_entropy) / 2 ]

so the small scales, which are forgotten in a few days, leave the trajectory for the attractor first and the planetary
waves last. A stage of the roadmap is an environment with a shorter ``horizon`` over the same attractor: the lead the
policy reads is counted in the attractor's own horizon, so it means the same in every stage.

An episode ends early with no further reward when the state leaves the attractor far behind or is not finite
(DeepMimic's early termination).
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ncore.chaos import attractor as A
from ncore.chaos.attractor import Attractor, blocks_of

ENERGY_PARTS = ("energy", "scale")  # the cycle between the zonal mean and the eddies, and the cascade through the scales


class EnvConfig(NamedTuple):
    horizon: int = 64
    w_energy: float = 0.35
    w_geometry: float = 0.30
    w_time: float = 0.35
    act_scale: float = 1.0  # an action of 1 is this many units of a term's scale
    tube: float = 3.0  # the short-term attractor's radius in units of the truth's error growth
    width: float = 1.0  # how fast the region reward falls off outside (in units of the inside-distance)
    k: int = 5
    ema_steps: int = 8  # must be the attractor's
    kill: float = 3.0  # early termination when the error is this many times the size of the attractor
    first: float = 0.0  # episodes start in this share of the bank (first, last): the rest can be kept for the test
    last: float = 1.0
    clip: float = 0.0  # > 0: a step's features enter the running mean within this many spreads of the truth's (one bad
    #                    day, as the shock of a start from an analysis, must not blot out a week); 0: as they are


class EnvState(NamedTuple):
    x: Any
    t: jnp.ndarray
    i0: jnp.ndarray
    ema: dict
    sig: jnp.ndarray  # [2] sum of the entropy productions so far
    alive: jnp.ndarray


class CorrectionEnv:
    def __init__(self, model, p_model, cfg: EnvConfig = EnvConfig(), terms: tuple | None = None):
        """``terms``: names of the correction terms the agent may use (all of the model's by default); the rest stay 0."""
        self.model, self.p, self.cfg = model, p_model, cfg
        self.terms = tuple(terms) if terms is not None else tuple(model.term_names)
        self._idx = jnp.asarray([model.term_names.index(t) for t in self.terms], jnp.int32)
        self.act_dim = len(self.terms)

    def obs_dim(self, att: Attractor) -> int:
        return sum(int(att.obs_mu[b].shape[0]) for b in blocks_of(att)) + 1 + (0 if att.context is None else int(att.context.shape[-1]))

    def strengths(self, action):
        return jnp.zeros(self.model.n_terms).at[self._idx].set(jnp.asarray(action) * self.cfg.act_scale)

    def _blocks(self, att, x, a, prev, i):
        """The model's features, and the same as the region and the policy see them: without the bank's offset of that
        state (the seasons' march, when the truth is a reanalysis)."""
        raw = self.model.blocks(x, self.p, a, prev) if getattr(self.model, "needs_prev", False) else self.model.blocks(x, self.p, a)
        return raw, (raw if att.offset is None else {b: raw[b] - att.offset[b][i] for b in blocks_of(att)})

    def _obs(self, att, blocks, t, i):
        z = [jnp.clip((blocks[b] - att.obs_mu[b]) / att.obs_sd[b], -5.0, 5.0) for b in blocks_of(att)]
        return jnp.concatenate(z + [jnp.atleast_1d(t / (att.growth.shape[0] - 1))] + ([] if att.context is None else [att.context[i]]))

    def reset(self, key, att: Attractor, start=None):
        """``start``: the state of the bank to begin from (a random one by default)."""
        k0, k1 = jax.random.split(key)
        n = att.track.shape[0]
        lo, hi = max(1, int(self.cfg.first * n)), int(self.cfg.last * n) - self.cfg.horizon - 1
        i0 = jax.random.randint(k0, (), lo, hi) if start is None else jnp.asarray(start, jnp.int32)
        x = self.model.perturb(k1, jax.tree.map(lambda s: s[i0], att.states), att.eps)
        ema = {b: att.ema[b][i0] for b in blocks_of(att)}
        t = jnp.zeros((), jnp.int32)
        state = EnvState(x, t, i0, ema, jnp.zeros(2), jnp.ones((), bool))
        return state, self._obs(att, self._blocks(att, x, None, jax.tree.map(lambda s: s[i0 - 1], att.states), i0)[1], t, i0)

    def step(self, state: EnvState, action, att: Attractor):
        cfg, a, BLOCKS = self.cfg, self.strengths(action), blocks_of(att)
        x = self.model.step(state.x, self.p, a)
        t = state.t + 1
        raw, blocks = self._blocks(att, x, a, state.x, state.i0 + t)
        d2 = (self.model.track(x, self.p).reshape(-1) - att.track[state.i0 + t]) ** 2
        err = jnp.sqrt(d2.mean())
        ok = jnp.isfinite(err) & (err < cfg.kill * att.e_inf) & jnp.all(jnp.stack([jnp.isfinite(blocks[b]).all() for b in BLOCKS]))
        alive = state.alive & ok
        raw, blocks = jax.tree.map(lambda v: jnp.where(ok, v, 0.0), (raw, blocks))
        if cfg.clip > 0:
            blocks = {b: att.obs_mu[b] + jnp.clip(blocks[b] - att.obs_mu[b], -cfg.clip * att.obs_sd[b], cfg.clip * att.obs_sd[b]) for b in BLOCKS}
        alpha = 1.0 / cfg.ema_steps
        ema = {b: state.ema[b] + alpha * (blocks[b] - state.ema[b]) for b in BLOCKS}
        r, d = {}, {}
        for b in BLOCKS:
            r[b], d[b] = A.region(att, b, ema[b], cfg.k, cfg.width)
        if att.band is None:
            w = A.weight(att)[t]
            r_track = A.kernel(jnp.where(ok, err, cfg.kill * att.e_inf) / (cfg.tube * att.growth[t]))
        else:  # scale by scale: each has its own tube and its own share that can still be followed
            w_b, share = A.weight_b(att)
            err_b = jnp.sqrt((att.band * jnp.where(ok, d2, 0.0)).sum(-1) / d2.shape[0])
            follow = share * w_b[:, t]
            w = follow.sum()
            r_track = (follow * A.kernel(jnp.where(ok, err_b, cfg.kill * att.e_inf_b) / (cfg.tube * att.growth_b[:, t]))).sum() / jnp.maximum(w, 1e-6)
        sig = state.sig + raw["entropy"][:2]
        gate = jnp.exp(-0.5 * (jax.nn.relu(-sig / t) / att.sigma) ** 2).prod()
        r_time = gate * (w * r_track + (1.0 - w) * 0.5 * (r["wave"] + r["entropy"]))
        r_energy = jnp.stack([r[b] for b in ENERGY_PARTS if b in r]).mean()
        reward = jnp.where(alive, cfg.w_energy * r_energy + cfg.w_geometry * r["geometry"] + cfg.w_time * r_time, 0.0)
        # a dead episode keeps its last good state so that nothing that is not finite is carried on
        keep = lambda new, old: jax.tree.map(lambda u, v: jnp.where(alive, u, v), new, old)  # noqa: E731
        new = EnvState(keep(x, state.x), t, state.i0, keep(ema, state.ema), jnp.where(alive, sig, state.sig), alive)
        info = dict(r_energy=r_energy, r_geometry=r["geometry"], r_wave=r["wave"], r_entropy=r["entropy"], r_track=r_track, r_time=r_time,
                    gate=gate, w=w, err=err / att.e_inf, alive=alive, d_energy=d["energy"], d_geometry=d["geometry"],
                    **({"r_cycle": r["energy"], "r_scale": r["scale"]} if "scale" in r else {}),
                    **({} if att.band is None else {"err_b": err_b / att.e_inf_b}))
        return new, self._obs(att, blocks, t, state.i0 + t), reward, ~alive, info

    def rollout(self, policy, params, key, att: Attractor, start=None):
        """One episode with ``policy(params, obs) -> action in [-1, 1]``. Returns the transitions (obs, act, rew, next_obs,
        done, mask: the step happened while alive) ``[H, ..]``, the per-step info and the return."""
        state, obs = self.reset(key, att, start)

        def f(carry, _):
            state, obs = carry
            act = policy(params, obs)
            was = state.alive
            state, nxt, rew, done, info = self.step(state, act, att)
            return (state, nxt), (dict(obs=obs, act=act, rew=rew, next_obs=nxt, done=done, mask=was), info)

        _, (tr, info) = jax.lax.scan(f, (state, obs), None, length=self.cfg.horizon)
        return tr, info, tr["rew"].sum()
