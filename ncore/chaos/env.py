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

``EnsembleEnv`` is the same episode as a density (Liouville's equation in numbers; Palmer & Hagedorn 2006 ch. 1):
several runs of the model from states an analysis apart, each corrected by the policy from its own state and, where
the model has noise terms (``models.earth``), each with its own noise. The short-term attractor is then judged as a
density is, with a proper score of the members against what came (``energy_score``): the error of a member less half
the distance between two members. A model that is right about how fast its runs part gets a better score than one
whose runs stay together, so the reward now says how wide the tube must be and not only where it is. In the words of
a world model (Hafner et al.; Chen et al. 2022) the model with its policy is the stochastic transition, and the score
compares what it predicts with what was observed.
"""
from __future__ import annotations

import copy
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import attractor as A
from ncore.chaos.attractor import Attractor, blocks_of

ENERGY_PARTS = ("energy", "scale")  # the cycle between the zonal mean and the eddies, and the cascade through the scales


class EnvConfig(NamedTuple):
    horizon: int = 64
    w_energy: float = 0.35
    w_geometry: float = 0.30
    w_time: float = 0.35
    act_scale: float = 1.0  # an action of 1 is this many units of a term's scale
    tube: float = 3.0  # the short-term attractor's radius in units of the truth's error growth (for an ensemble: DENSITY)
    width: float = 1.0  # how fast the region reward falls off outside (in units of the inside-distance)
    k: int = 5
    ema_steps: int = 8  # must be the attractor's
    kill: float = 3.0  # early termination when the error is this many times the size of the attractor
    first: float = 0.0  # episodes start in this share of the bank (first, last): the rest can be kept for the test
    last: float = 1.0
    even: bool = True  # against a density every scale counts alike. Weighed with their energy the largest scale of the box has 95 %,
    #                    and an equation that is wrong about its turbulence loses nothing
    marks: tuple = ()  # the leads at which the intervals of time begin, as (0, 3, 6, 9): the reward is then given interval by interval in
    #                    three equal parts: the balances of the given equations, the region of the attractor at that time, and how
    #                    fast structures die and are born in the interval (``EnsembleEnv._change``)
    agree: float = 0.5  # against a density (``Attractor.density``): the excess of the score, in units of the perfect one, that halves the reward
    centred: bool = False  # the members of an ensemble are scattered about an analysis, that is the truth and a draw of the start's
    #                    uncertainty, and not about the truth itself. To be judged by the truth's own path the truth must be one more draw
    #                    from what the members are drawn from. Scattered about the truth they have a spread at the start for which there is
    #                    no error, and an equation with the right noise looks as if it had too much
    clip: float = 0.0  # > 0: a step's features enter the running mean within this many spreads of the truth's (one bad
    #                    day, as the shock of a start from an analysis, must not blot out a week); 0: as they are


# The tube for an ensemble. The growth is the distance of two states that were alike, so an ensemble drawn from the right
# density has a score of half of it and one with no spread at all 0.7 of it: with the radius 3 of a single run
# the two would get 0.97 and 0.95 of the reward, with 1 they get 0.80 and 0.67.
DENSITY = dict(tube=1.0)


def on_attractor(r: dict, cfg: EnvConfig = EnvConfig()):
    """The reward of a step from which nothing of the start can be followed any more: that of the attractor's regions ``r`` alone."""
    energy = [r[b] for b in ENERGY_PARTS if b in r]
    return cfg.w_energy * sum(energy) / len(energy) + cfg.w_geometry * r["geometry"] + cfg.w_time * 0.5 * (r["wave"] + r["entropy"])


class EnvState(NamedTuple):
    x: Any
    t: jnp.ndarray
    i0: jnp.ndarray
    ema: dict
    sig: jnp.ndarray  # [2] sum of the entropy productions so far
    alive: jnp.ndarray


class CorrectionEnv:
    def __init__(self, model, p_model, cfg: EnvConfig = EnvConfig(), terms: tuple | None = None, base: dict | None = None):
        """``terms``: names of the correction terms the agent may use (all of the model's by default); the rest stay 0.
        ``base``: term -> strength (in actions) that is there before the agent acts, as what an earlier stage has learnt:
        the agent's action is added to it, and an agent that does nothing hands the earlier stage's strengths on."""
        self.model, self.p, self.cfg = model, p_model, cfg
        self.terms = tuple(terms) if terms is not None else tuple(model.term_names)
        self._idx = jnp.asarray([model.term_names.index(t) for t in self.terms], jnp.int32)
        self.act_dim = len(self.terms)
        self.remat = False  # True: a gradient through a rollout keeps the states at the steps' ends and nothing else
        self.cut = 0  # > 0: a gradient goes no further back than to the last step whose number is a multiple of this
        self.base = jnp.asarray([float((base or {}).get(t, 0.0)) for t in model.term_names], jnp.float32)
        self.of_model = None  # a function of the policy's parameters: those of them that are the model's own (a dict of fields of ``p_model``)

    def obs_dim(self, att: Attractor) -> int:
        return sum(int(att.obs_mu[b].shape[0]) for b in blocks_of(att)) + 1 + (0 if att.context is None else int(att.context.shape[-1]))

    def _with(self, params):
        """The environment with the model that these parameters of the policy make (``of_model``)."""
        if self.of_model is None:
            return self
        env = copy.copy(self)
        env.p = self.p._replace(**self.of_model(params))
        return env

    def strengths(self, action):
        return self.base.at[self._idx].add(jnp.asarray(action) * self.cfg.act_scale)

    def _params(self, att, i):
        """The model's parameters at the state ``i`` of the bank: a model that asks for it is told the time of the year."""
        return self.p if att.context is None or not hasattr(self.p, "context") else self.p._replace(context=att.context[i])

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

    def _advance(self, att, x, t, i0, ema, sig, a, key=None):
        """One run one step on, to the lead ``t``, with the strengths ``a`` (and the model's noise where there is a
        ``key``): the new state, what the reward reads of it and every part's region reward."""
        cfg, BLOCKS = self.cfg, blocks_of(att)
        p = self._params(att, i0 + t - 1)
        new = self.model.step(x, p, a) if key is None else self.model.step(x, p, a, key)
        raw, blocks = self._blocks(att, new, a, x, i0 + t)
        track = self.model.track(new, self.p).reshape(-1)
        d2 = (track - att.track[i0 + t]) ** 2
        err = A.root(d2.mean())
        ok = jnp.isfinite(err) & (err < cfg.kill * att.e_inf) & jnp.all(jnp.stack([jnp.isfinite(blocks[b]).all() for b in BLOCKS]))
        raw, blocks = jax.tree.map(lambda v: jnp.where(ok, v, 0.0), (raw, blocks))
        if cfg.clip > 0:
            blocks = {b: att.obs_mu[b] + jnp.clip(blocks[b] - att.obs_mu[b], -cfg.clip * att.obs_sd[b], cfg.clip * att.obs_sd[b]) for b in BLOCKS}
        alpha = 1.0 / cfg.ema_steps
        ema = {b: ema[b] + alpha * (blocks[b] - ema[b]) for b in BLOCKS}
        r, d = {}, {}
        for b in BLOCKS:
            r[b], d[b] = A.region(att, b, ema[b], cfg.k, cfg.width)
        sig = sig + raw["entropy"][:2]
        gate = jnp.exp(-0.5 * (jax.nn.relu(-sig / t) / att.sigma) ** 2).prod()
        return dict(x=new, track=track, d2=d2, err=err, ok=ok, blocks=blocks, ema=ema, r=r, d=d, sig=sig, gate=gate)

    def _follow(self, att, t, ok, dist, dist_b):
        """The reward of the short-term attractor and the weight it has at the lead ``t``: ``dist`` (and by scale
        ``dist_b``) is how far the forecast is from what came, a run's error or an ensemble's score."""
        cfg = self.cfg
        if att.band is None:
            return A.weight(att)[t], A.kernel(jnp.where(ok, dist, cfg.kill * att.e_inf) / (cfg.tube * att.growth[t]))
        w_b, share = A.weight_b(att)  # scale by scale: each has its own tube and its own share that can still be followed
        follow = share * w_b[:, t]
        w = follow.sum()
        return w, (follow * A.kernel(jnp.where(ok, dist_b, cfg.kill * att.e_inf_b) / (cfg.tube * att.growth_b[:, t]))).sum() / jnp.maximum(w, 1e-6)

    def step(self, state: EnvState, action, att: Attractor):
        cfg, a = self.cfg, self.strengths(action)
        t = state.t + 1
        m = self._advance(att, state.x, t, state.i0, state.ema, state.sig, a)
        x, ok, err, d2, r, d, ema, sig, gate = (m[k] for k in ("x", "ok", "err", "d2", "r", "d", "ema", "sig", "gate"))
        alive = state.alive & ok
        err_b = None if att.band is None else A.root((att.band * jnp.where(ok, d2, 0.0)).sum(-1) / d2.shape[0])
        w, r_track = self._follow(att, t, ok, err, err_b)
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
        return new, self._obs(att, m["blocks"], t, state.i0 + t), reward, ~alive, info

    def _apart(self, state, obs):
        """The state and what the policy reads of it, without a derivative where a gradient is cut (``cut``)."""
        if not self.cut:
            return state, obs
        stop = lambda v: jax.tree.map(lambda q: jnp.where(state.t % self.cut == 0, jax.lax.stop_gradient(q), q), v)  # noqa: E731
        return state._replace(x=stop(state.x), ema=stop(state.ema), sig=stop(state.sig)), stop(obs)

    def rollout(self, policy, params, key, att: Attractor, start=None):
        """One episode with ``policy(params, obs) -> action in [-1, 1]``. Returns the transitions (obs, act, rew, next_obs,
        done, mask: the step happened while alive) ``[H, ..]``, the per-step info and the return."""
        self = self._with(params)
        state, obs = self.reset(key, att, start)

        def f(carry, _):
            state, obs = self._apart(*carry)
            act = policy(params, obs)
            was = state.alive
            state, nxt, rew, done, info = self.step(state, act, att)
            return (state, nxt), (dict(obs=obs, act=act, rew=rew, next_obs=nxt, done=done, mask=was), info)

        _, (tr, info) = jax.lax.scan(jax.checkpoint(f) if self.remat else f, (state, obs), None, length=self.cfg.horizon)
        return tr, info, tr["rew"].sum()


def energy_score(track, truth, band=None):
    """Gneiting & Raftery's (2007) energy score of the members ``track [M, D]`` against what came, ``truth [D]``, in
    the distance of the short-term attractor (root mean square over the track's numbers; with ``band [B, D]`` scale by
    scale): the mean distance of a member from the truth less half the mean distance between two different members.
    It is proper: on average no ensemble does better than one drawn from the density the truth is drawn from. For
    one member it is the member's error. Returns the score, the members' mean error and the mean distance between two
    members, each ``[B]`` (``[1]`` without ``band``)."""
    n, D = track.shape
    w = jnp.ones((1, D)) if band is None else band
    dist = lambda d2: A.root((w * d2[..., None, :]).sum(-1) / D)  # noqa: E731
    err = dist((track - truth) ** 2).mean(0)
    between = dist((track[:, None] - track[None]) ** 2).sum((0, 1)) / max(n * (n - 1), 1)
    return err - 0.5 * between, err, between


def shares(track, truth, band=None):
    """``[M, B], [M, B]``: how far every member is from what came, and how far from the other members in the mean. The ``energy_score`` of the ensemble is the
    mean of the first less half that of the second."""
    n, D = track.shape
    w = jnp.ones((1, D)) if band is None else band
    dist = lambda d2: A.root((w * d2[..., None, :]).sum(-1) / D)  # noqa: E731
    return dist((track - truth) ** 2), dist((track[:, None] - track[None]) ** 2).sum(1) / max(n - 1, 1)


def credits(track, truth, band=None):
    """``[M, B]`` what every member brings to the ``energy_score`` of its ensemble: its distance from what came less its mean distance from the other
    members. If a member alone changes, the score changes by 1 / M of the change of its number (a pair counts for both of its members). So a member is worth
    much that is near to what came and not where the others are already: the reward of an actor whose population is to be right as a density, and not each of
    them alone. Only what it changes by means something: the numbers of two whole ensembles are not to be compared, for the wider one has the lower ones."""
    far, near = shares(track, truth, band)
    return far - near


class EnsState(NamedTuple):
    x: Any  # [M, ..] the members
    t: jnp.ndarray
    i0: jnp.ndarray
    ema: dict  # block -> [M, d]
    sig: jnp.ndarray  # [M, 2]
    alive: jnp.ndarray
    key: Any  # of the model's noise
    mark: Any = None  # the members' distances by scale ``[B]`` (their log-odds) and their tracks ``[M, D]`` at the beginning of the interval


class EnsembleEnv(CorrectionEnv):
    each = False  # True: ``rollout`` takes parameters of the policy for every member, ``[members, ..]``: the members are a population of actors

    def __init__(self, model, p_model, cfg: EnvConfig = EnvConfig(), terms: tuple | None = None, members: int = 4, base: dict | None = None):
        """``members`` runs side by side. The transitions of a rollout are ``[H, members, ..]``: every member's own
        observation and action with the ensemble's reward. With ``noisy`` set to False the members differ by their
        starts alone."""
        super().__init__(model, p_model, cfg, terms, base)
        self.members, self.noisy = int(members), bool(getattr(model, "stochastic", False))

    def reset(self, key, att: Attractor, start=None):
        """The same day as ``CorrectionEnv.reset`` takes for this key; every member a little off it in its own way."""
        k0, k1 = jax.random.split(key)
        n, M = att.track.shape[0], self.members
        lo, hi = max(1, int(self.cfg.first * n)), int(self.cfg.last * n) - self.cfg.horizon - 1
        i0 = jax.random.randint(k0, (), lo, hi) if start is None else jnp.asarray(start, jnp.int32)
        keys = jax.random.split(k1, M + 1)
        x0, before = (jax.tree.map(lambda s: s[i], att.states) for i in (i0, i0 - 1))
        if self.cfg.centred:
            x0 = self.model.perturb(jax.random.fold_in(k1, M + 1), x0, att.eps)
        x = jax.vmap(lambda k: self.model.perturb(k, x0, att.eps))(keys[:M])
        ema = {b: jnp.tile(att.ema[b][i0], (M, 1)) for b in blocks_of(att)}
        t = jnp.zeros((), jnp.int32)
        obs = jax.vmap(lambda u: self._obs(att, self._blocks(att, u, None, before, i0)[1], t, i0))(x)
        mark = None
        if self.cfg.marks:
            tr = jax.vmap(lambda u: self.model.track(u, self.p).reshape(-1))(x)
            mark = (self._logit(energy_score(tr, tr[0], att.band)[2] / att.e_inf_b), tr)
        return EnsState(x, t, i0, ema, jnp.zeros((M, 2)), jnp.ones((), bool), keys[M], mark), obs

    def _agree(self, att, t, ok, track, i0):
        """The reward of the short-term attractor where it is a density (``att.density``: what a generative model says
        can become of the start ``i0``), and its weight at the lead ``t``. The energy score against the members of the
        density, averaged over them, is least for an ensemble drawn from the same density, and then it is half the mean
        distance of two members (``half``). What a score has above that is the energy distance of the two densities. In
        units of ``half`` it is a number that means the same at a lead of one day, when the region is narrow, and at one
        of ten, when it has grown to the whole attractor: 1 for the same density, 0.55 for the right mean without a spread."""
        d = att.density
        j = d.row[i0]
        r = self._alike(track, d.track[j, t], d.half[j, t], att.band, ok)
        if att.band is None:
            return A.weight(att)[t], r[0]
        w_b, share = A.weight_b(att)
        follow = (jnp.full_like(share, 1.0 / share.shape[0]) if self.cfg.even else share) * w_b[:, t]
        w = follow.sum()
        return w, (follow * r).sum() / jnp.maximum(w, 1e-6)

    def _alike(self, x, y, half, band, ok):
        """[B] how alike the ensembles ``x [M, D]`` and ``y [N, D]`` are, scale by scale: 1 / (1 + e / agree) with e the excess of the
        energy score over that of the same density (``half``). The score's excess is a squared distance already, so its
        square in the reward (1 / (1 + e^2)) would be flat where good equations have to be told from better ones: from the
        same runs this form tells an equation from the density's own model with two to three times as many standard errors."""
        score = jax.vmap(lambda v: energy_score(x, v, band)[0])(y).mean(0)
        return 1.0 / (1.0 + jnp.where(ok, jnp.maximum(score / half - 1.0, -0.5 * self.cfg.agree), 1e3) / self.cfg.agree)

    @staticmethod
    def _logit(E):
        E = jnp.clip(E, 1e-4, 0.97)
        return jnp.log(E / (1.0 - E))

    def _begins(self):
        """[H + 1] the lead at which the interval of every lead begins (a lead that begins an interval ends the one before)."""
        t = np.arange(self.cfg.horizon + 1)
        return np.array([max([m for m in self.cfg.marks if m < max(v, 1)]) for v in t])

    def _change(self, att, t, ok, track, E, mark, i0):
        """The reward of the structures that die and are born: is what has changed since the beginning of the interval, member by
        member, distributed as on the attractor? The energy score of the changes x(t) - x(begin) against those of the density's
        members, scale by scale. (To score the states of every lead by themselves is not enough: two processes can have the same
        densities at every lead and still change in different ways, Pacchiardi et al. 2024.)

        For the record also the rate behind it. ``E``: the distance of two members in units of the distance of two unrelated states:
        the share of what differs from member to member (born by chance since the start), and 1 - E of what they still have in
        common (not dead yet). Lorenz's (1982) law dE/dt = a E (1 - E) turns the one into the other at the rate a, the change of
        log(E / (1 - E)) per unit of time. As a reward the rate was tried first; from a few members it is mostly sampling error."""
        d = att.density
        j, begin = d.row[i0], jnp.asarray(self._begins())[t]
        new = d.track[j, t] - d.track[j, begin]
        half = 0.5 * energy_score(new, new[0], att.band)[2]
        r = self._alike(track - mark[1], new, half, att.band, ok).mean()
        table, far = self._logit(2.0 * d.half / att.e_inf_b), jnp.maximum(t - begin, 1)  # [S, H + 1, B]
        return r, (self._logit(E) - mark[0]) / far, ((table[:, t] - table[:, begin]) / far).mean(0)

    def step(self, state: EnsState, action, att: Attractor):
        """``action [members, act_dim]``: every member's own."""
        cfg, M, BLOCKS = self.cfg, self.members, blocks_of(att)
        t = state.t + 1
        keys = jax.random.split(jax.random.fold_in(state.key, t), M)
        one = lambda x, ema, sig, act, k: self._advance(att, x, t, state.i0, ema, sig, self.strengths(act), k if self.noisy else None)  # noqa: E731
        m = jax.vmap(one)(state.x, state.ema, state.sig, action, keys)
        ok = m["ok"].all()  # the ensemble ends when one of its members does
        alive = state.alive & ok
        truth = att.track[state.i0 + t]
        score, err_b, between = energy_score(m["track"], truth, att.band)
        if att.density is None:
            whole = energy_score(m["track"], truth)[0][0] if att.band is not None else score[0]
            w, r_track = self._follow(att, t, ok, jax.nn.relu(whole), None if att.band is None else jax.nn.relu(score))
        else:
            w, r_track = self._agree(att, t, ok, m["track"], state.i0)
        r = {b: m["r"][b].mean() for b in BLOCKS}
        gate = m["gate"].mean()
        r_time = gate * (w * r_track + (1.0 - w) * 0.5 * (r["wave"] + r["entropy"]))
        r_energy = jnp.stack([r[b] for b in ENERGY_PARTS if b in r]).mean()
        reward = cfg.w_energy * r_energy + cfg.w_geometry * r["geometry"] + cfg.w_time * r_time
        size, mark, three = att.e_inf[None] if att.band is None else att.e_inf_b, state.mark, {}
        if cfg.marks:
            E = between / size
            r_change, rate, rate_ref = self._change(att, t, ok, m["track"], E, mark, state.i0)
            r_given = 0.5 * (r_energy + r["geometry"])
            reward = (r_given + r_time + r_change) / 3.0
            three = dict(r_given=r_given, r_inside=r_time, r_change=r_change, rate_b=rate, rate_ref_b=rate_ref)
            mark = jax.tree.map(lambda u, v: jnp.where(jnp.isin(t, jnp.asarray(cfg.marks)), u, v), (self._logit(E), m["track"]), mark)
        reward = jnp.where(alive, reward, 0.0)
        if cfg.marks:
            three["reward"] = reward
        keep = lambda new, old: jax.tree.map(lambda u, v: jnp.where(alive, u, v), new, old)  # noqa: E731
        new = EnsState(keep(m["x"], state.x), t, state.i0, keep(m["ema"], state.ema), jnp.where(alive, m["sig"], state.sig), alive, state.key, mark)
        mean_err = energy_score(m["track"].mean(0, keepdims=True), truth, att.band)[1]  # the error of the members' mean
        info = dict(r_energy=r_energy, r_geometry=r["geometry"], r_wave=r["wave"], r_entropy=r["entropy"], r_track=r_track, r_time=r_time,
                    gate=gate, w=w, err=m["err"].mean() / att.e_inf, alive=alive, d_energy=m["d"]["energy"].mean(), d_geometry=m["d"]["geometry"].mean(),
                    **({"r_cycle": r["energy"], "r_scale": r["scale"]} if "scale" in r else {}),
                    **({} if att.band is None else {"err_b": err_b / size}),
                    score_b=score / size, spread_b=between / jnp.sqrt(2.0) / size, mean_err_b=mean_err / size, **three)
        if self.each:
            both = lambda far, near: ((far - near) / size, (far - 0.5 * near).mean(0) / size)  # what the members bring, and the ensemble's score  # noqa: E731
            info["credit"], info["team"] = both(*shares(m["track"], truth, att.band))
            info["own_given"] = 0.5 * (jnp.stack([m["r"][b] for b in ENERGY_PARTS if b in r]).mean(0) + m["r"]["geometry"])  # [M] every member's own balance
            if att.density is not None:
                d = att.density.track[att.density.row[state.i0]]
                far, near = jax.vmap(lambda y: shares(m["track"], y, att.band))(d[t])
                info["credit_density"], info["team_density"] = both(far.mean(0), near.mean(0))
                if cfg.marks:  # the same of what has changed since the interval began, in units of half the distance of two of the attractor's changes
                    new_ = d[t] - d[jnp.asarray(self._begins())[t]]
                    far, near = jax.vmap(lambda y: shares(m["track"] - state.mark[1], y, att.band))(new_)
                    info["credit_change"] = (far - near).mean(0) / (0.5 * energy_score(new_, new_[0], att.band)[2])
        obs = jax.vmap(lambda b: self._obs(att, b, t, state.i0 + t))(m["blocks"])
        return new, obs, reward, ~alive, info

    def rollout(self, policy, params, key, att: Attractor, start=None):
        """One episode of the ensemble with ``policy(params, obs) -> action`` for every member. Returns the transitions
        ``[H, members, ..]``, the per-step info and the return."""
        self = self._with(params)
        state, obs = self.reset(key, att, start)
        full = lambda v: jnp.full((self.members,), v)  # noqa: E731

        def f(carry, _):
            state, obs = self._apart(*carry)
            act = jax.vmap(policy, (0 if self.each else None, 0))(params, obs)
            was = state.alive
            state, nxt, rew, done, info = self.step(state, act, att)
            return (state, nxt), (dict(obs=obs, act=act, rew=full(rew), next_obs=nxt, done=full(done), mask=full(was)), info)

        _, (tr, info) = jax.lax.scan(jax.checkpoint(f) if self.remat else f, (state, obs), None, length=self.cfg.horizon)
        return tr, info, tr["rew"][:, 0].sum()
