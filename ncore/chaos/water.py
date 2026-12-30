"""The game of stage 1 with latent heat: a coarse grid with a few terms beside its equations (``ncore.chaos.models.moist``) against what the fine grid did.

An episode starts from the fine grid's state as the coarse one sees it. Several members of an ensemble run from there, each with an actor's strengths of the terms, and are
compared with the fine grid's path after every step. The reward has the three parts that the reward on the globe has, and all of them are proper scores of a density (a member is
worth what it brings to the ensemble's energy score, ``env.shares``):

    balances    the energies, the work of the buoyancy and of the latent heat, and the condensation: the equations and what drives them
    density     the waves of the wind and of the buoyancy, large, middle and small ones: is the weather among the members?
    changes     what has changed in them since the interval of time began: what has died and what was born

``run`` is what ``ncore.chaos.population.learn`` asks for."""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos.env import energy_score, shares
from ncore.chaos.models.moist import BALANCES, TERMS, Moist, State

BANDS = ((1, 3), (4, 6), (7, 99))
SCALES = tuple(f"{q} {b}" for q in ("wind", "buoyancy") for b in ("large", "middle", "small"))


class Truth(NamedTuple):
    """The fine grid's runs as the coarse one sees them, one step apart."""
    x: Any  # [R, T, 3, n, n // 2 + 1]
    balances: Any  # [R, T, 5]


class Game:
    def __init__(self, m: Moist, truth: Truth, horizon: int = 12, marks=(4, 8), beside=None):
        """``beside [4]``: the strengths whose error is the unit of the reward (none: the equations as they are)."""
        self.m, self.truth, self.H = m, Truth(*(jnp.asarray(v) for v in truth)), int(horizon)
        self.begins = np.array([max([b for b in (0,) + tuple(marks) if b < t]) for t in range(1, self.H + 1)])  # the step at which the interval of every step began
        R, T = self.truth.balances.shape[:2]
        self.starts = np.array([r * T + t for r in range(R) for t in range(0, T - self.H, 2)])
        k = np.concatenate([m.shell.ravel()] * 2)
        inside = np.stack([(k >= a) & (k <= b) for a, b in BANDS]).astype(np.float32)
        zero = np.zeros_like(inside)
        self.band = jnp.asarray(np.concatenate([np.concatenate([inside, zero], 1), np.concatenate([zero, inside], 1)]))  # [6, D]
        self.unit = jnp.asarray(np.asarray(self.truth.balances).reshape(R * T, -1).std(0) + 1e-9)
        self.each = jnp.eye(len(BALANCES))
        self.weight = None
        some = self.starts[:: max(1, len(self.starts) // 32)]
        bare = np.zeros((1, len(some), 1, len(TERMS))) if beside is None else np.tile(np.asarray(beside), (1, len(some), 1, 1))
        self.weight = [jnp.asarray(1.0 / np.maximum(v.mean((0, 1)), 1e-9)) for v in self.parts(bare, jax.random.split(jax.random.key(0), len(some)), some)[2]]

    def path(self, i):
        """What the fine grid did after the start ``i``: its waves ``[H + 1, D]`` and its balances ``[H + 1, 5]``."""
        T = self.truth.balances.shape[1]
        cut = lambda v: jax.lax.dynamic_slice_in_dim(v[i // T], i % T, self.H + 1)  # noqa: E731
        return jax.vmap(lambda x: self.m.track(x).reshape(-1))(cut(self.truth.x)), cut(self.truth.balances)

    def forecast(self, c, key, i):
        """The members with the strengths ``c [M, 4]`` from the start ``i``: waves ``[H, M, D]`` and balances ``[H, M, 5]``."""
        m, T = self.m, self.truth.balances.shape[1]
        x0 = self.truth.x[i // T, i % T]

        def member(c, key):
            def one(s, k):
                s = m.step(s, c, k)
                return s, (m.track(s.x).reshape(-1), m.balances(s.x, c, s.chance))
            return jax.lax.scan(one, State(x0, m.noise(jax.random.fold_in(key, 10**6))), jax.random.split(key, self.H))[1]

        y, b = jax.vmap(member, out_axes=1)(c, jax.random.split(key, c.shape[0]))
        ok = jnp.isfinite(y).all(-1, keepdims=True) & (jnp.abs(y).max(-1, keepdims=True) < 1e3)
        return jnp.where(ok, y, 1e3), jnp.where(ok & jnp.isfinite(b), b, 1e3)

    def _one(self, q):
        c, key, i = q
        (Y, B), (y, b) = self.path(i), self.forecast(c, key, i)
        since = lambda f, F: (f - jnp.where(self.begins[:, None, None] > 0, f[self.begins - 1], F[0]), F[1:] - F[self.begins])  # noqa: E731
        out = []
        for f, F, band in (((b / self.unit), B / self.unit, self.each * len(BALANCES)), (y, Y, self.band), (y, Y, None)):
            f, F = (f, F[1:]) if band is not None else since(f, F)
            band = self.band if band is None else band
            far, near = jax.vmap(lambda u, v: shares(u, v, band))(f, F)  # [H, M, B]
            score = jax.vmap(lambda u, v: energy_score(u, v, band)[0])(f, F) if c.shape[0] > 1 else far.mean(1)
            out.append((far - near, score, near.mean(1), jnp.sqrt((band[None] * (f.mean(1) - F)[:, None] ** 2).sum(-1) / F.shape[-1])))
        return out

    def parts(self, coeffs, keys, starts):
        """``coeffs [A, E, M, 4]``: what every member brings, the energy score, the members' distance from each other and the error of their mean, each a list of the three parts
        ``[A, E, H, (M,) B]``."""
        if not hasattr(self, "_f"):
            self._f = jax.jit(lambda c, k, i: jax.lax.map(self._one, (c, k, i), batch_size=8))
        A, E = coeffs.shape[:2]
        again = np.tile(np.arange(E), A)
        r = self._f(jnp.asarray(coeffs, jnp.float32).reshape((A * E,) + coeffs.shape[2:]), keys[again], jnp.asarray(np.asarray(starts)[again], jnp.int32))
        r = [[np.asarray(v, np.float64).reshape((A, E) + v.shape[1:]) for v in part] for part in r]
        return [p[0] for p in r], None, [p[1] for p in r], [p[2] for p in r], [p[3] for p in r]

    def run(self, coeffs, keys, starts):
        """For ``population.learn``: the reward of every actor in three parts ``[A, E, M, 3]``, their sum over an ensemble ``[A, E]`` and the ensemble's score ``[A, E]`` (1 less the
        energy score in units of the equations' own)."""
        gain, _, score, *_ = self.parts(coeffs, keys, starts)
        w = [np.asarray(v) for v in self.weight]
        worth = np.stack([-np.clip(np.nan_to_num(g * v[None, None, :, None], nan=1e3), -20, 20).mean((2, 4)) for g, v in zip(gain, w)], -1)
        team = 1.0 - np.stack([np.clip(np.nan_to_num(s * v, nan=1e3), -20, 20).mean((2, 3)) for s, v in zip(score, w)], -1)
        return worth, worth.mean(-1).mean(-1), team.mean(-1)
