"""The latent heat that the grid does not see.

At 5.6 degrees nine tenths of ERA5's rain fall in cells that are not saturated on average (docs/chaos_loop.md, turn 30): the air condenses in the part of
a cell that is moister and rises faster than its mean. In the small environment of stage 1 what condenses in a cell is

    C = Phi(s / sigma) E[w+]        the share of the cell that is saturated x the mean of the air in it that rises,

with s the mean saturation deficit, sigma its scatter inside the cell and w the motion with the scatter that the small eddies give it. On the globe the
same product is read from what the primitive equations know: the season's rain of the place stands for the moist share and the small eddies' own ascent,
and the ascent of the grid's mean, with what it would condense in saturated air, for the rest,

    R(x) = a (season's rain) + b (condensed by the mean ascent)        mm a day, a and b for every latitude, learnt from ERA5.

What really falls departs from R by chance, and the variance of this chance is one law of R at all latitudes, k R^1.6. The part of the heating that follows
the state is in N(x) already; the chance is not, and it is a source of the chaos: heat that is released in the small, unseen, and that the primitive equations
turn into rising air, and the rising air into eddies.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

G, LATENT, CP, R_DRY, R_VAPOUR = 9.80665, 2.5e6, 1004.0, 287.05, 461.5
POWER = 1.6  # variance of the chance = size x (expected rain)^POWER
LEAST = 0.02  # mm a day
# where the heat is released, for sigma = 1/16, 3/16 .. 15/16: with these shares over the layers the primitive equations make of ERA5's rain what comes nearest to
# their errors of a day. The tropics and the rest of the globe agree, and so do two halves of the days
PROFILE = (0.05, 0.45, 1.60, 1.82, 1.66, 1.29, 0.85, 0.29)
LASTS = 0.4  # days: the e-folding time of the chance. ERA5's rain of six hours goes with that of the six hours before at 0.64 to 0.70, with those before them at 0.27 to 0.47
K_PER_MM = LATENT * G / (CP * 1.0e5)  # what a millimetre of rain warms the whole column by


def profile(sigma, dsig):
    """``PROFILE`` on the layers ``sigma`` of the thickness ``dsig``, with the mean 1."""
    h = np.interp(sigma, (np.arange(8) + 0.5) / 8.0, PROFILE)
    return h / (h * np.asarray(dsig)).sum()


class Rain(NamedTuple):
    season: Any  # [3, lon, lat] mm a day: what goes with 1 and with the sine and the cosine of the year (``residual.harmonics``)
    of_season: Any  # [lat] a
    of_ascent: Any  # [lat] b
    size: Any  # [lat] the variance of the chance at an expected rain of 1 mm a day, as far as the grid's waves can carry it
    colour: Any  # [l] the amplitude of the chance at every total wavenumber: a field of numbers of variance 1 for each has the variance 1 at every place
    profile: Any  # [layer] where in the column the heat is released; its mean over the mass is 1
    lasts: Any = LASTS  # days that the chance goes on; the size is that of a whole day's


def saturation(T, p):
    """kg/kg, over water and ice as ECMWF mixes them."""
    water = jnp.clip((T - 250.16) / 23.0, 0.0, 1.0) ** 2
    e = water * 611.21 * jnp.exp(17.502 * (T - 273.16) / (T - 32.19)) + (1.0 - water) * 611.21 * jnp.exp(22.587 * (T - 273.16) / (T + 0.7))
    return 0.622 * e / (p - 0.378 * e)


def condensed(T, w, p, dp):
    """``[lon, lat]`` mm a day that condense in the rising air of the grid if it is saturated. T (K), w = omega (Pa/s), p and dp (Pa): ``[layer, lon, lat]``."""
    q = saturation(T, p)
    by = q / p * (LATENT * R_DRY / (CP * R_VAPOUR * T) - 1.0) / (1.0 + LATENT**2 * q / (CP * R_VAPOUR * T**2))  # dq_s/dp of air that rises and condenses
    return (jnp.maximum(-w, 0.0) * jnp.maximum(by, 0.0) * dp).sum(0) / G * 86400.0


def expected(rain: Rain, year, ascent):
    """``[lon, lat]`` the rain of a day that the state lets one expect. ``year``: (1, sin, cos) of the time of the year; ``ascent``: ``condensed``."""
    of = jnp.maximum(jnp.tensordot(year, rain.season, 1), LEAST)
    return jnp.maximum(rain.of_season * of + rain.of_ascent * ascent, LEAST)


def field(hz, colour, numbers):
    """``[lon, lat]`` a random field with the ``colour`` from ``numbers [2, m, lat]`` of variance 1, one pair for every zonal wavenumber and latitude."""
    n, w = hz.nodal_shape[0], np.asarray(hz.quadrature_weights, np.float64).reshape(-1, hz.nodal_shape[1])[0]
    once = np.where(np.isin(np.arange(n // 2 + 1), (0, n // 2)), np.sqrt(2.0), 1.0).astype(np.float32)[:, None]  # the waves that have no sine
    white = jnp.fft.irfft(once * (numbers[0] + 1j * numbers[1]), n=n, axis=-2) * np.float32(np.sqrt(n / 2.0))
    return hz.to_nodal(hz.to_modal(white * jnp.asarray(1.0 / np.sqrt(w), jnp.float32)) * colour)


def chance(rain: Rain, hz, expects, numbers):
    """``[lon, lat]`` mm a day that fall beside what was to be expected: a draw."""
    return jnp.sqrt(rain.size * expects**POWER) * field(hz, rain.colour, numbers)


def learn(hz, fell, year, ascent, heights, near: int = 1, rounds: int = 3, seed: int = 0) -> tuple[Rain, dict]:
    """The law from days of the reanalysis on the grid ``hz`` of a model. fell: ``[day, lon, lat]`` mm in the day, year: ``[day, 3]``, ascent: ``[day, lon, lat]``, heights: ``profile``.
    The size is that with which the chance has the variance of ERA5's at every latitude after the model's truncation, which both lose a part to."""
    fell, year, ascent = (np.asarray(v, np.float64) for v in (fell, year, ascent))
    n, lon, lat = fell.shape
    season = np.linalg.lstsq(year, fell.reshape(n, -1), rcond=None)[0].reshape(3, lon, lat)
    of = np.maximum(np.tensordot(year, season, 1), LEAST)
    rows = [[k for k in range(lat) if abs(k - j) <= near] for j in range(lat)]
    ab, know, M = np.zeros((lat, 2)), np.zeros(lat), np.zeros_like(fell)
    for j in range(lat):
        A, y = np.stack([of[..., rows[j]].ravel(), ascent[..., rows[j]].ravel()], 1), fell[..., rows[j]].ravel()
        ab[j] = np.linalg.lstsq(A, y, rcond=None)[0]
        know[j] = 1.0 - ((y - np.maximum(A @ ab[j], LEAST)) ** 2).sum() / ((y - A[:, 0]) ** 2).sum()
        M[..., j] = np.maximum(ab[j, 0] * of[..., j] + ab[j, 1] * ascent[..., j], LEAST)
    f32 = lambda v: jnp.asarray(v, jnp.float32)  # noqa: E731
    modal, cut = jax.jit(jax.vmap(hz.to_modal)), jax.jit(jax.vmap(lambda f: hz.to_nodal(hz.to_modal(f))))
    over = lambda f, x: np.concatenate([np.asarray(f(f32(x[s:s + 256]))) for s in range(0, len(x), 256)])  # noqa: E731
    m_, l_ = (np.abs(np.asarray(v)) for v in hz.modal_mesh)
    each = np.asarray((m_ <= l_) & (l_ <= l_.max() - 1), np.float64)
    q = over(modal, (fell - M) / np.sqrt(M**POWER))
    colour = np.sqrt((q**2 * each).mean(0).sum(0) / np.maximum(each.sum(0), 1.0))
    colour[0] = 0.0  # the globe's mean is not left to chance
    colour = colour / np.sqrt((colour**2 * each.sum(0)).sum() / (4.0 * np.pi))
    real = (over(cut, fell - M) ** 2).mean((0, 1))
    wide = lambda v: np.array([v[r].mean() for r in rows])  # noqa: E731
    size, key = np.array([((fell - M)[..., r] ** 2).sum() / (M[..., r] ** POWER).sum() for r in rows]), jax.random.key(seed)
    raw, w = size, np.asarray(hz.quadrature_weights, np.float64).reshape(-1, lat)[0]
    draw = jax.jit(jax.vmap(lambda m, g: hz.to_nodal(hz.to_modal(jnp.sqrt(m**POWER) * field(hz, f32(colour), g)))))
    some = np.arange(0, n, max(1, n // 512))
    for i in range(rounds):
        g = jax.random.normal(jax.random.fold_in(key, i), (len(some), 2, lon // 2 + 1, lat))
        mine = np.concatenate([np.asarray(draw(f32(M[some[s:s + 128]] * size ** (1.0 / POWER)), g[s:s + 128])) for s in range(0, len(some), 128)])
        size = size * wide(real) / wide((mine**2).mean((0, 1)))
    return Rain(f32(season), f32(ab[:, 0]), f32(ab[:, 1]), f32(size), f32(colour), f32(heights)), dict(
        known=know, raw=raw, kept=(real * w).sum() / (((fell - M) ** 2).mean((0, 1)) * w).sum(), spectrum=(colour**2 * each.sum(0)) / (colour**2 * each.sum(0)).sum())


def save(path, rain: Rain):
    np.savez(path, **{k: np.asarray(v) for k, v in rain._asdict().items()})


def load(path) -> Rain:
    f = np.load(path)
    return Rain(*(jnp.asarray(f[k]) for k in Rain._fields))
