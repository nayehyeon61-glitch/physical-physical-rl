"""The effect of the chaos alone, on the globe as in the box: the same equations on a grid twice as fine.

In the box of stage 1 the truth is the given equation itself on a finer grid. What the coarse grid misses is then the hidden eddies and
nothing else. On the globe the truth is ERA5, and what the primitive equations miss in a day is hidden eddies and missing physics at once:
no reward can tell a term of the first from a term of the second. Here the primitive equations are run from a day of ERA5 on two grids,
T42 and T21, from the same waves of T21. Neither has more physics than the other, so

    D = (the day at T42) - (the day at T21),        on the waves of T21,

is what the eddies between the two grids do to the waves that T21 sees (as Agarwal et al. 2021 and Kitsios et al. 2016 read their closures
from pairs of runs). ``scripts/chaos/finer.py`` makes such days, ``Finer`` runs them, and ``in_place`` puts them into the bank of ERA5's days
in the place of what came: the truth of a world without missing physics, in which ``find_equation.py globe --finer`` looks for C alone.
"""
from __future__ import annotations

import datetime as dt
import functools
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import spherical_harmonic, time_integration

from ncore.chaos.models.earth import Earth, EarthParams
from ncore.chaos.wide import Wide


class Finer:
    """The two models over the same mountains, those that T21 can hold for the coarse one. Analyses come on the grid of the fine model."""

    def __init__(self, level, lat, z_surface, fine: str = "T42", coarse: str = "T21", drain: float = 0.0, **kw):
        """``lat`` and ``z_surface [longitude, latitude]`` as ``Earth`` takes them, on the grid of the fine analyses, whose every other place is the coarse grid's; ``drain``: the deaths that the
        coarse core is given (``Sphere.cut``)."""
        self.high, self.p = Earth(level, lat, z_surface, grid=fine, by_scale=False, **kw), EarthParams()
        half = 0.25 * (z_surface[::2, ::2] + z_surface[1::2, ::2] + z_surface[::2, 1::2] + z_surface[1::2, 1::2])
        self.low = low = Earth(level, 0.5 * (lat[::2] + lat[1::2]), half, grid=coarse, by_scale=False, **kw)
        hz, (self.M, self.L) = self.high.coords.horizontal, low.coords.horizontal.modal_shape
        self.keep = jnp.asarray((np.asarray(low.coords.horizontal.modal_axes[1]) <= self.L - 2)[None], jnp.float32)  # the last wavenumber is cut by the operators
        # the fine grid's own loss: the eighth derivative, a tenth of a day for its smallest wave
        self.high.filters = [time_integration.horizontal_diffusion_step_filter(hz, self.high.dt, tau=0.1 * self.high.day, order=4)]
        low.over(self.seen(self.high.oro))
        low.cut(drain)

    def seen(self, x):
        """A state of the fine grid on the waves of the coarse one."""
        return jax.tree.map(lambda v: v[..., : self.M, : self.L] * self.keep, x)

    @functools.partial(jax.jit, static_argnums=0)
    def begin(self, fields):
        """The state of the fine grid for an analysis ``{u, v, T, ps}``."""
        return self.high.from_data(fields)

    @functools.partial(jax.jit, static_argnums=0)
    def day(self, x):
        """A day later on the fine grid; and as numbers (``Earth.flat``) the waves of the coarse grid before, after, and what the coarse grid makes of those before."""
        now, y = self.seen(x), self.high.step(x, self.p)
        return y, self.low.flat(now), self.low.flat(self.seen(y)), self.low.flat(self.low.step(now, self.p))


def fine_days(folder, days=None):
    """Days of ERA5 as the numbers of the finer core, from the blocks that ``scripts/chaos/finer.py states`` has written: ``(days, x [n, D'])``, of all blocks or of these ``days`` in their order."""
    files = sorted(pathlib.Path(folder).glob("block*.npz"))
    if days is None:
        parts = [np.load(f) for f in files]
        return np.concatenate([f["day"] for f in parts]), np.concatenate([f["x"] for f in parts])
    there, want = {}, {int(d) for d in days}
    for f in files:
        g = np.load(f)
        mine = [i for i, d in enumerate(g["day"]) if int(d) in want]
        if mine:
            x = g["x"]
            there.update({int(g["day"][i]): x[i] for i in mine})
    return np.asarray(days), np.stack([there[int(d)] for d in days])


def parted(low, x):
    """States of the finer core of ``low`` (``Earth.follow``), as numbers ``[n, D']``: what the coarse grid sees of them ``[n, D]``, and the rest of each as states ``[n, ..]`` of the finer grid."""
    X = jax.vmap(low.beyond.unflat)(jnp.asarray(x))
    seen = jax.vmap(low.resolved)(X)
    return jax.vmap(low.flat)(seen), jax.tree.map(jnp.subtract, X, jax.vmap(low.lift)(seen))


def season(days):
    """The time of the year ``[.., 2]`` of days (ordinals), as the banks of states have it."""
    year = 2.0 * np.pi * np.vectorize(lambda d: dt.date.fromordinal(int(d)).timetuple().tm_yday)(days) / 365.0
    return np.stack([np.sin(year), np.cos(year)], -1).astype(np.float32)


def held(low, folder, days):
    """What was beyond the grid on these days of ERA5 (ordinals), from the blocks of ``fine_days``, as ``Earth.begun`` keeps it."""
    return dict(h=parted(low, fine_days(folder, days)[1])[1], context=jnp.asarray(season(days)))


def told(low, past, context, h):
    """What the past tells of the waves beyond the grid. ``past [K, D]``: what was seen on the days before, as numbers, and ``context [K, 2]``: their seasons. The hidden waves are ``h`` on the first of
    these days and live by their own equation (``Earth.follow``), while the seen ones are put back every day to what they were. Whatever ``h`` was, it is forgotten: the energy of the difference
    between two beginnings falls by a factor of 2.5 to 2.9 a day. What has come out is state of the present: the chance is the past that is not known."""
    def day(h, q):
        return low.step_with(low.unflat(q[0]), h, EarthParams(context=q[1]))[1], None
    return jax.lax.scan(day, h, (past, context))[0]


def in_place(att, m, file):
    """The world of the finer grid's days (``file``, from ``scripts/chaos/finer.py``) in the place of ERA5's. The coarse model ``m`` gets the finer one's mountains, as far as its waves hold
    them: over its own, which are smoother, every day would begin out of balance with the ground. The bank ``att`` gets the states of the file's days, and from every start of a path the tracks of
    what the fine grid makes of it. Over other mountains the surface pressure and the temperature differ by the same map on every day; all the other days of the bank get this map added, because
    the waves that stand still are read from them and the map would travel otherwise. Returns the bank, the rows of the days with their states a day later ``(rows, after [n, ..])``, and the
    rows where paths start."""
    f = np.load(file)
    m.over(f["mountains"])
    unflat = jax.vmap(m.unflat)
    rows, starts = f["rows"], f["starts"]
    now = unflat(jnp.asarray(f["now"]))
    states = jax.tree.map(lambda v, x: (v + (x - v[jnp.asarray(rows)]).mean(0)).at[jnp.asarray(rows)].set(x), att.states, now)
    H = f["paths"].shape[1] - 1
    if len(starts) > 1 and np.diff(np.sort(starts)).min() <= H:
        raise ValueError("the paths run into each other")
    track = jax.jit(jax.vmap(lambda x: m.track(m.unflat(x), None).reshape(-1)))(jnp.asarray(f["paths"].reshape(len(starts) * (H + 1), -1)))
    at = (starts[:, None] + np.arange(H + 1)).ravel()
    states = jax.tree.map(lambda v, x: v.at[jnp.asarray(starts)].set(x), states, unflat(jnp.asarray(f["paths"][:, 0])))
    return att._replace(states=states, track=att.track.at[jnp.asarray(at)].set(track)), (rows, unflat(jnp.asarray(f["after"]))), starts


def goes_on(before, now, weight, group):
    """How much of a day's error ``before [n, D]`` is found again in the next day's ``now``: one number for every ``group [D]``, given back for every entry (turn 67). At the start of a forecast
    yesterday's error is known, so this share of it can be added after the first day, once: carried on from day to day it narrows the ensemble (turn 24)."""
    a, b, k = np.asarray(before) * weight, np.asarray(now) * weight, int(np.max(group)) + 1
    return (np.bincount(group, (a * b).sum(0), k) / np.maximum(np.bincount(group, (a * a).sum(0), k), 1e-30))[group].astype(np.float32)


class FirstDay:
    """What a day on the finer grid tells of the error that the learnt physics leaves on the coarse one (turn 64). The waves between the two grids are known at the beginning of a forecast and lost
    after a day or two, so the finer grid is wanted for the first day only.

    The error left after a day is foretold from ``d`` = (the day on the finer grid) - (the day on the coarse one), both of the same analysis, less its season, by one matrix for every zonal
    wavenumber (``Wide``). What comes out is added to the state after the first day of every member."""

    PENALTIES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)

    def __init__(self, zonal, weight, wavenumber):
        self.w, self.wavenumber, self.wide = np.asarray(weight, np.float32), np.asarray(wavenumber), Wide(zonal, weight)

    def fit(self, d, left, context, look: float = 0.15, folds: int = 5):
        """``d, left [n, D]`` in the order of time and ``context [n, 2]``; the last share ``look`` of the days picks the penalties. Returns by how much of itself the energy of the error
        gets smaller on the days learnt from (by folds) and on those looked at."""
        n = len(d)
        H, cut = self._season(context), int((1 - look) * n)
        fit = lambda v: np.linalg.lstsq(H, v.astype(np.float64), rcond=None)[0]  # noqa: E731
        self.usual = fit(d * self.w)
        a, b = (d * self.w - H @ self.usual).astype(np.float32), (left * self.w - H @ fit(left * self.w)).astype(np.float32)
        out = self.wide._fit_operator(a, b, np.arange(cut), np.arange(cut, n), self.wavenumber, self.PENALTIES, folds)
        return [1.0 - float(((b[r] - out[r]) ** 2).sum() / (b[r] ** 2).sum()) for r in (slice(0, cut), slice(cut, n))]

    @staticmethod
    def _season(context):
        c = np.asarray(context, np.float64)
        return np.concatenate([np.ones((len(c), 1)), c], 1)

    def __call__(self, d, context):
        """What to add to the forecasts ``[n, D]`` after their first day."""
        a = (d * self.w - self._season(context) @ self.usual).astype(np.float32)
        return np.asarray(jax.vmap(self.wide.operator)(jnp.asarray(a))) / self.w


def cells(n: int, lat, lon: int, rows):
    """Means over the cells of a coarse grid: ``(over [lon, n], back [len(lat), len(rows)])`` for fields on ``n`` longitudes from 0 and the rows ``lat`` (degrees or radians); the coarse grid has
    ``lon`` longitudes from 0 and the rows ``rows``, both in the middles of their cells. ``over @ f @ back``."""
    deg = lambda v: np.degrees(np.asarray(v, float)) if np.abs(v).max() < 1.6 else np.asarray(v, float)  # noqa: E731
    lat, rows = deg(lat), deg(rows)
    half = 90.0 / len(rows)
    back = np.where(np.abs(lat[:, None] - rows[None]) <= half + 1e-6, np.cos(np.radians(lat))[:, None], 0.0)
    away = np.abs((np.arange(n)[None] * 360.0 / n - np.arange(lon)[:, None] * 360.0 / lon + 180.0) % 360.0 - 180.0)
    over = np.where(away < 180.0 / lon - 1e-6, 1.0, np.where(away < 180.0 / lon + 1e-6, 0.5, 0.0))
    return (over / over.sum(1, keepdims=True)).astype(np.float32), (back / back.sum(0)).astype(np.float32)


def longitudes(f, n):
    """Fields ``[.., longitude, latitude]`` on ``n`` longitudes, by the waves that both hold."""
    F = np.fft.rfft(np.asarray(f, np.float64), axis=-2)
    q = min(n // 2 + 1, F.shape[-2]) - 1
    G = np.zeros(F.shape[:-2] + (n // 2 + 1,) + F.shape[-1:], complex)
    G[..., :q, :] = F[..., :q, :]
    return (np.fft.irfft(G, n=n, axis=-2) * n / f.shape[-2]).astype(np.float32)


class Higher:
    """What a day of the primitive equations at ``waves`` (T63) does otherwise than one at T42, on the waves that the coarse model ``low`` sees (turn 77). Both start from one analysis that holds the
    waves of the finer, ``level``, ``lat`` and ``z_surface [longitude, latitude]`` as ``Earth`` takes them, and stand on T42's mountains: on its own, which are higher, the finer one would have
    another surface pressure from the start, and the difference of the two days would be one of the ground."""

    def __init__(self, low, level, lat, z_surface, waves: int = 63, rows: int = 48, minutes: float = 20.0, **kw):
        self.low, self.p, (self.M, self.L) = low, EarthParams(), low.coords.horizontal.modal_shape
        self.keep = jnp.asarray((np.asarray(low.coords.horizontal.modal_axes[1]) <= self.L - 2)[None], jnp.float32)
        name, grids = f"T{waves}", spherical_harmonic.Grid
        if not hasattr(grids, name):
            setattr(grids, name, classmethod(lambda cls, **kw: cls.construct(max_wavenumber=waves, gaussian_nodes=rows, **kw)))
        self.cores = []
        for grid, dt_minutes in ((name, minutes), ("T42", 30.0)):
            n = getattr(grids, grid)().longitude_nodes
            core = Earth(level, lat, longitudes(z_surface, n), grid=grid, by_scale=False, dt_minutes=dt_minutes, **kw)
            core.filters = [time_integration.horizontal_diffusion_step_filter(core.coords.horizontal, core.dt, tau=0.1 * core.day, order=4)]
            self.cores.append((core, n))
        high, mid = (c for c, _ in self.cores)
        m, l = mid.coords.horizontal.modal_shape
        high.over(jnp.zeros(high.coords.horizontal.modal_shape).at[:m, :l].set(mid.oro))
        self._days = [jax.jit(lambda f, c=c: self._day(c, f)) for c, _ in self.cores]

    def _day(self, core, fields):
        seen = lambda x: self.low.flat(jax.tree.map(lambda v: v[..., : self.M, : self.L] * self.keep, x))  # noqa: E731
        x = core.from_data(fields)
        return seen(x), seen(core.step(x, self.p))

    def small(self, reading, top: int = 30, days: int = 3):
        """``fields -> [1 + days, raw, longitude, latitude]``: what the waves beyond ``n = top`` of the finer core say of the weather in the cells of ``reading`` (``bench.Reading`` of that core,
        ``cells`` in the place of its own ways to the reanalysis), at the start and after every day (turn 79)."""
        core, n = self.cores[0]
        big = jnp.asarray(np.asarray(core.coords.horizontal.modal_axes[1]) <= top, jnp.float32)
        of = lambda x: reading.physical(x) - reading.physical(jax.tree.map(lambda v: v * big, x))  # noqa: E731

        def go(x, _):
            x = core.step(x, self.p)
            return x, of(x)

        def run(f):
            x = core.from_data(f)
            return jnp.concatenate([of(x)[None], jax.lax.scan(go, x, None, length=days)[1]])
        run = jax.jit(run)
        return lambda fields: np.asarray(run({k: jnp.asarray(longitudes(f, n)) for k, f in fields.items()}))

    def days(self, fields, only_high: bool = False):
        """``(start, a day later)`` as numbers of the coarse model (``Earth.flat``), of the finer core and (but for ``only_high``) of T42, for an analysis ``{u, v, T, ps}``."""
        return [tuple(np.asarray(v) for v in go({k: jnp.asarray(longitudes(f, n)) for k, f in fields.items()})) for go, (_, n) in list(zip(self._days, self.cores))[: 1 if only_high else 2]]
