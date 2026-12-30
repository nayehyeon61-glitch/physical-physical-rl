"""The attractor that the flow matching model generates, as it changes with time.

The model of a truth is its given equations and, at the end of every step, the learnt error of that step: the part that can
be foretold, and a draw of flow matching for the rest (``ncore.chaos.residual``). Run freely it wanders over an attractor of its
own. Two things of it are the region of the reward:

    ``density``   the short-term attractor: from a start, many runs side by side. At every lead their states are a sample of
                  p(x_t | x_0), narrow at first and as wide as the whole attractor when the start is forgotten;
    ``wander``    the attractor itself: long runs, read as the features of the reward (energy, geometry, waves, entropy, scales).
    ``stays``     the other way round: whether the long runs of an equation stay in the region of such an attractor.
    ``births``    what the attractor gives birth to in a step, as shapes: the fluxes, the energies and the layers of the new eddies.

``generated`` puts both in the place of the truth's own in an ``Attractor``. The truth then judges twice, once as what the
model was learnt from and once at the end, on the part of its record that nothing was learnt from; between the two an
equation can be tried against as many states and as many members as one likes, which a record does not have.
"""
from __future__ import annotations

import copy
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import attractor as A
from ncore.chaos.attractor import Attractor, blocks_of
from ncore.chaos.equation import GOES_ON, Pair, begins, moved
from ncore.chaos.spread import parts, spread


class Density(NamedTuple):
    track: Any  # [S, H + 1, N, D] the members' tracks from S starts
    half: Any  # [S, H + 1, B] half the mean distance of two members, scale by scale: the score of the same density
    row: Any  # [n] state of the bank -> row of ``track`` (-1: there is none)
    starts: Any  # [S]


def _distance(track, band):
    """Half the mean distance of two different members ``[N, D]``, scale by scale."""
    N, D = track.shape
    d2 = (track[:, None] - track[None]) ** 2
    d2 = d2.mean(-1)[..., None] if band is None else (d2 @ band.T) / D
    return 0.5 * A.root(d2).sum((0, 1)) / (N * (N - 1))


def _params(p, att, i):
    return p if att.context is None or not hasattr(p, "context") else p._replace(context=att.context[i])


class Generator:
    """The flow matching model as it is run: on states, or on the pairs of an equation, whose slow part it carries along. If the errors that it draws
    have a memory (``Residual.memory``), the Gaussian that a draw starts from goes on from step to step with the state (``Pair.born``). It begins with a draw,
    or with what the last step before the start has brought, if that is known (``Pair.last``).

    ``keep``: for errors that were learnt from days which began with their own waves beyond the grid (``Earth.follow`` and ``Earth.hold``). Every run then has such waves and keeps them in this
    measure from step to step, as an equation with beyond.kept does (``Earth.renew``)."""
    stochastic = True

    def __init__(self, model, keep=None):
        self.m, self.needs_prev, self.day, self.keep = model, getattr(model, "needs_prev", False), getattr(model, "day", None), keep
        self.term_names, self.n_terms, self.term_scale = model.term_names, model.n_terms, model.term_scale
        self.goes_on = getattr(getattr(model, "residual", None), "memory", None) is not None

    def wake(self, key, s):
        """The state with what its draws remember of the day before."""
        s = s if isinstance(s, Pair) else Pair(s, None)
        s = s._replace(hidden=None if self.keep is None else (begins(s.hidden), self.m.nothing()))
        if not self.goes_on:
            return s._replace(born=None)
        return s._replace(born=self.m.residual._gauss(key) if s.last is None else self.m.residual.begin(s.last))

    def step(self, s, p, a=None, key=None):
        s = s if isinstance(s, Pair) else Pair(s, None)
        if self.keep is not None:
            (which, h), k = s.hidden, jax.random.fold_in(jax.random.key(1) if key is None else key, 10**7 + 3)
            h = jax.tree.map(lambda u, v: jnp.where(which > GOES_ON, u, v), self.m.first(k, p, which), self.m.renew(jax.random.fold_in(k, 1), h, self.keep, p))
        if key is None or not self.goes_on:
            day, born = self.m, s.born
        else:
            day = copy.copy(self.m)
            day.chance = born = self.m.residual.go_on(s.born, jax.random.fold_in(key, 10**7 + 1))
        if self.keep is None:
            return s._replace(x=day.step(s.x, p, a, key), born=born)
        x, h = day.step_with(s.x, h, p, a, key)
        return s._replace(x=x, born=born, hidden=(begins(GOES_ON), h))

    def blocks(self, s, p, a=None, prev=None):
        return self.m.blocks(s.x, p, None, prev.x if isinstance(prev, Pair) else prev) if self.needs_prev else self.m.blocks(s.x, p, None)

    def track(self, s, p):
        return self.m.track(s.x, p)

    def perturb(self, key, s, size):
        s = s if isinstance(s, Pair) else Pair(s, None)
        return self.wake(jax.random.fold_in(key, 10**7), moved(s, self.m.perturb(key, s.x, size), self.m))


def density(model, p, att: Attractor, starts, members: int, horizon: int, key, a=None, batch: int = 8) -> Density:
    """Run ``members`` of the model from every start (each a little off, as an analysis is)."""
    n = att.track.shape[0]

    def one(q):
        i, k = q
        k0, k1 = jax.random.split(k)
        x0 = jax.tree.map(lambda s: s[i], att.states)
        x = jax.vmap(lambda kk: model.perturb(kk, x0, att.eps))(jax.random.split(k0, members))
        see = jax.vmap(lambda u: model.track(u, p).reshape(-1))

        def f(x, t):
            x = jax.vmap(lambda u, kk: model.step(u, _params(p, att, i + t), a, kk))(x, jax.random.split(jax.random.fold_in(k1, t), members))
            return x, see(x)

        track = jnp.concatenate([see(x)[None], jax.lax.scan(f, x, jnp.arange(horizon))[1]])
        return track, jax.vmap(lambda v: _distance(v, att.band))(track)

    starts = jnp.asarray(starts, jnp.int32)
    each = max(1, batch // parts())
    track, half = spread(lambda s, k: jax.lax.map(one, (s, k), batch_size=each))(starts, jax.random.split(key, starts.shape[0]))
    return Density(track, jnp.maximum(half, 1e-6), jnp.full(n, -1, jnp.int32).at[starts].set(jnp.arange(starts.shape[0])), starts)


def wanderer(model, p, att: Attractor):
    """``go(starts, steps, key, a)``: long runs from the starts, as the features of the reward ``{block: [S, steps, d]}`` (without the
    bank's offset), and the tracks ``[S, steps, D]``. ``a``: the action of all the runs, or ``[S, K]`` one for every run."""
    env_like = getattr(model, "needs_prev", False)

    def one(x, i, k, a):
        y = model.step(x, _params(p, att, i), a, k)
        raw = model.blocks(y, p, None, x) if env_like else model.blocks(y, p, None)
        return y, {b: raw[b] - (0.0 if att.offset is None else att.offset[b][i + 1]) for b in blocks_of(att)}, model.track(y, p).reshape(-1)

    step = spread(jax.vmap(one))

    def go(starts, steps: int, key, a=None):
        starts, a = jnp.asarray(starts, jnp.int32), None if a is None else jnp.atleast_2d(jnp.asarray(a, jnp.float32))
        S = starts.shape[0]
        a = a if a is None else jnp.broadcast_to(a, (S, a.shape[1]))
        x, out = jax.tree.map(lambda s: s[starts], att.states), []
        if hasattr(model, "wake"):  # what the random parts of an equation remember
            x = jax.vmap(model.wake)(jax.random.split(jax.random.fold_in(key, 10**7), S), x)
        for t in range(steps):
            key, k = jax.random.split(key)
            x, f, tr = step(x, starts + t, jax.random.split(k, S), a)
            out.append(({b: np.asarray(v) for b, v in f.items()}, np.asarray(tr)))
        return {b: np.stack([o[0][b] for o in out], 1) for b in out[0][0]}, np.stack([o[1] for o in out], 1)

    return go


def wander(model, p, att: Attractor, starts, steps: int, key, a=None):
    """``wanderer`` for a single call."""
    return wanderer(model, p, att)(starts, steps, key, a)


def stays(att: Attractor, feats: dict, starts, skip: int = 0, ema_steps: int = 8) -> dict:
    """Do free runs stay on the attractor? For the features of ``wander`` the reward of every region ``{block: [S]}`` in the mean
    over the steps after the first ``skip``; a run that breaks gets nothing from then on. A few days of forecast do not tell: an
    equation may win them and leave the attractor in the second week."""
    run, out = running(feats, {b: np.asarray(att.ema[b])[np.asarray(starts)] for b in feats}, ema_steps), {}
    for b, v in run.items():
        x = jnp.asarray(np.clip(v[:, skip:].reshape(-1, v.shape[-1]), -1e30, 1e30), jnp.float32)
        r = jax.lax.map(lambda q: A.region(att, b, q)[0], x, batch_size=512)  # noqa: B023
        out[b] = np.nan_to_num(np.asarray(r)).reshape(v.shape[0], -1).mean(1)
    return out


class Births(NamedTuple):
    """What the model draws in a step at some states of the bank, read as shapes (``ops.shape``: numbers quadratic in the new eddies)."""
    states: Any  # [n, ..] the states beside which it is born
    rows: Any  # [n] their rows in the bank
    shape: dict  # kind -> [n, J, Q] in units of its spread over the states
    unit: dict  # kind -> [Q]
    half: dict  # kind -> half the mean distance of two draws at the same state
    each: bool = False  # the numbers are scored one by one, as the change at every place, and not as one shape
    begins: Any = None  # [n] how a run that keeps the waves beyond its grid begins there (``equation.begins``)


def births(model, p, att: Attractor, rows, draws: int, key, shape, batch: int = 4, given=None) -> Births:
    """The births of the generated attractor: ``draws`` steps of the model from every state in ``rows``, less the step without chance. Or less the step of the equations
    that are ``given``: all that these miss in a step, number by number; the model may then be a ``Generator``, and its runs begin as they do there."""
    rows = jnp.asarray(rows, jnp.int32)
    bare, wake = (lambda s: s.x if isinstance(s, Pair) else s), getattr(model, "wake", None)  # noqa: E731
    which = att.states.hidden if isinstance(att.states, Pair) else None

    def one(q):
        i, k = q
        x, now = jax.tree.map(lambda s: s[i], att.states), _params(p, att, i)
        if given is not None:
            plain = given.step(bare(x), now)
            begin = lambda kk: bare(x) if wake is None else wake(jax.random.fold_in(kk, 10**7), x)  # noqa: E731
            return bare(x), jax.vmap(lambda kk: shape(jax.tree.map(jnp.subtract, bare(model.step(begin(kk), now, None, kk)), plain)))(jax.random.split(k, draws))
        plain = model.step(x, now, None, None)
        return plain, jax.vmap(lambda kk: shape(jax.tree.map(jnp.subtract, model.step(x, now, None, kk), plain)))(jax.random.split(k, draws))

    states, made = spread(lambda r, k: jax.lax.map(one, (r, k), batch_size=max(1, batch // parts())))(rows, jax.random.split(key, rows.shape[0]))
    made = {k: np.asarray(v, np.float64) for k, v in made.items()}
    each = given is not None
    unit = {k: v.std() if each else v.std((0, 1)) + 1e-3 * v.std((0, 1)).max() + 1e-30 for k, v in made.items()}
    made = {k: v / unit[k] for k, v in made.items()}
    return Births(states, np.asarray(rows), made, unit, {k: 0.5 * float(_apart(v, v, each).mean()) * draws / max(draws - 1, 1) for k, v in made.items()}, each,
                  np.full(rows.shape[0], -1) if which is None else np.asarray(which[rows]))


def _places(a, b):
    """The mean distance of the numbers of the draws ``a [n, I, Q]`` and ``b [n, J, Q]`` one by one: ``[n]``."""
    return np.stack([np.abs(a - b[:, j:j + 1]).mean((1, 2)) for j in range(b.shape[1])]).mean(0)


def _apart(a, b, each: bool = False):
    """The mean distance between the draws ``a [n, I, Q]`` and ``b [n, J, Q]`` of the same state: ``[n]``. ``each``: of their numbers one by one."""
    if each:
        return _places(a, b)
    return np.sqrt(((a[:, :, None] - b[:, None]) ** 2).mean(-1)).mean((1, 2))


def born_alike(b: Births, made: dict, agree: float = 0.5, whole: bool = False):
    """How alike the shapes ``made`` {kind: [n, M, Q]} of what an equation gives birth to at the states of ``b`` are to the attractor's own, kind by
    kind, as the mean of two numbers that are 1 where nothing tells them apart. State by state: 1 / (1 + e / agree) with e the excess of the energy
    score over that of the attractor's own draws, as for the states in the reward. A proper score of numbers that are made of the state is a proper
    score of the state (Pic et al. 2024, proposition 1), and this one looks where the energy score of the state itself is nearly blind: at how its
    numbers go together (Scheuerer and Hamill 2015). And in the mean over the states: 1 / (1 + d / agree) with d the distance of the two mean shapes in
    units of the attractor's own. A flux that is a little wrong every day is lost in the scatter of the days, but over a season it
    adds up and moves the attractor. ``whole``: both numbers of every kind. The change at every place (``b.each``) has the first number alone."""
    out = {}
    for k, v in made.items():
        x, M = np.asarray(v, np.float64) / b.unit[k], v.shape[1]
        if not np.isfinite(x).all():
            out[k] = (0.0, 0.0)
            continue
        score = _apart(x, b.shape[k], b.each).mean() - 0.5 * _apart(x, x, b.each).mean() * M / max(M - 1, 1)
        if b.each:
            out[k] = (1.0 / (1.0 + max(score / b.half[k] - 1.0, -0.5 * agree) / agree),) * 2
            continue
        mean = b.shape[k].mean((0, 1))
        out[k] = (1.0 / (1.0 + max(score / b.half[k] - 1.0, -0.5 * agree) / agree), 1.0 / (1.0 + np.linalg.norm(x.mean((0, 1)) - mean) / np.linalg.norm(mean) / agree))
    return out if whole else {k: 0.5 * (u + v) for k, (u, v) in out.items()}


def in_place(b: Births, made: dict):
    """What ``born_alike`` says of the change at every place, state by state ``[n]``: 1 for the attractor's own draws and less by the share by which a score is larger than
    theirs, in the mean of the kinds."""
    out = []
    for k, v in made.items():
        x, M = np.asarray(v, np.float64) / b.unit[k], v.shape[1]
        e = _places(x, b.shape[k]) - 0.5 * _places(x, x) * M / max(M - 1, 1)
        out.append(np.where(np.isfinite(e), 2.0 - e / b.half[k], 0.0))
    return np.mean(out, 0)


def running(feats: dict, start: dict, ema_steps: int) -> dict:
    """The running means of the features of the runs ``[S, T, d]``, begun from ``start`` ``{block: [S, d]}``."""
    alpha, out = 1.0 / ema_steps, {}
    for b, v in feats.items():
        m, o = np.asarray(start[b], np.float64), []
        for t in range(v.shape[1]):
            m = m + alpha * (v[:, t] - m)
            o.append(m)
        out[b] = np.stack(o, 1)
    return out


def generated(att: Attractor, dens: Density | None, feats: dict | None = None, starts=None, skip: int = 0, ema_steps: int = 8, k: int = 5,
              m: int = 1024) -> Attractor:
    """The truth's attractor with the generated density in the place of its paths, and the generated features (``wander``, from
    the ``starts``, without the first ``skip`` steps) in the place of its cloud. The tube of every scale is then the density's."""
    if dens is not None:
        grow = 2.0 * np.asarray(dens.half).mean(0)  # [H + 1, B] the mean distance of two members
        if att.band is None:
            att = att._replace(growth=jnp.asarray(grow[:, 0], jnp.float32))
        else:
            att = att._replace(growth_b=jnp.asarray(grow.T, jnp.float32), growth=jnp.asarray(np.sqrt((grow**2).sum(1)), jnp.float32))
        att = att._replace(density=dens)
    if feats is not None:
        run = running(feats, {b: np.asarray(att.ema[b])[np.asarray(starts)] for b in feats}, ema_steps)
        flat = {b: v[:, skip:].reshape(-1, v.shape[-1]) for b, v in run.items()}
        flat = {b: v[np.isfinite(v).all(1)] for b, v in flat.items()}
        cloud = {b: A.whiten(att, b, jnp.asarray(v[:: max(1, len(v) // m)][:m], jnp.float32)) for b, v in flat.items()}
        att = A.with_cloud(att, cloud, k)
    return att
