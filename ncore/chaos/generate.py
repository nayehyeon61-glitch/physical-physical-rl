"""The attractor that the flow matching model generates, as it changes with time.

The model of a truth is its given equations and, at the end of every step, the learnt error of that step: the part that can
be foretold, and a draw of flow matching for the rest (``ncore.chaos.residual``). Run freely it wanders over an attractor of its
own. Two things of it are the region of the reward:

    ``density``   the short-term attractor: from a start, many runs side by side. At every lead their states are a sample of
                  p(x_t | x_0), narrow at first and as wide as the whole attractor when the start is forgotten;
    ``wander``    the attractor itself: long runs, read as the features of the reward (energy, geometry, waves, entropy, scales).
    ``stays``     the other way round: whether the long runs of an equation stay in the region of such an attractor.

``generated`` puts both in the place of the truth's own in an ``Attractor``. The truth then judges twice, once as what the
model was learnt from and once at the end, on the part of its record that nothing was learnt from; between the two an
equation can be tried against as many states and as many members as one likes, which a record does not have.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import attractor as A
from ncore.chaos.attractor import Attractor, blocks_of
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
