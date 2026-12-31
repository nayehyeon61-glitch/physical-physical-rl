"""WeatherBench 2's scores (Rasp et al. 2024) for the forecasts of this package, on the reanalysis' own 64 x 32 grid.

The reward says whether an equation makes the density that the truth is drawn from; these are the numbers that every
weather model is compared by, so that what is found here can be read beside ECMWF's and NeuralGCM's forecasts of the same
days:

    RMSE     of the ensemble's mean and of a single run: the square root of the mean over the dates and the area of the squared error
    ACC      the correlation of the forecast's and the truth's anomalies from ERA5's climatology of 1990-2019, the mean over the dates
    CRPS     the fair (unbiased) one, so that ensembles of different sizes can be compared
    spread   the root of the members' mean variance, times sqrt(1 + 1/M), over the RMSE of the mean: 1 for a reliable ensemble

``measures`` gives them date by date, before any root is taken, so that two models can be compared on the same dates.

``Reading`` is what stands between the model and these numbers. The state of ``models.earth.Earth`` is vorticity, divergence,
temperature and surface pressure on eight layers, truncated at T21, over smoothed mountains and without water. z500, t850,
u850, v850 and the pressure at sea level follow from it by hydrostatics and interpolation; what the reading misses in
the same way every year (the water's part of the thickness, the cut mountains) is a map with the season's march, taken from the years the model
has learnt from. The air at 2 m and the wind at 10 m are no variables of this model: they are read from its lowest two
layers with a regression in every cell, on the same years. A state of the analysis read in this way has an error too (``floor``),
which no forecast of the model gets below.

That error is not small: on the first day it was 39 to 84 % of the squared error of a whole forecast (turn 50 of the loop). With ``full`` every
variable gets a regression on the column of air it stands in (the water that the model does not know goes with the warmth and the lift of the air),
and a model that follows the waves beyond its grid is read with them (a ``model`` of the finer grid, whose states are ``lift(x) + h``)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos.era5 import GRAVITY, R_DRY
from ncore.chaos.residual import harmonics

# name, the variable of the public stores, its pressure level (hPa), unit
VARIABLES = (("z500", "geopotential", 500, "m2/s2"), ("t850", "temperature", 850, "K"), ("u850", "u_component_of_wind", 850, "m/s"),
             ("v850", "v_component_of_wind", 850, "m/s"), ("t2m", "2m_temperature", None, "K"), ("msl", "mean_sea_level_pressure", None, "Pa"),
             ("u10", "10m_u_component_of_wind", None, "m/s"), ("v10", "10m_v_component_of_wind", None, "m/s"))
NAMES = tuple(v[0] for v in VARIABLES)
LAPSE = 0.0065  # K/m, below the lowest layer and below the ground


def area(lat) -> np.ndarray:
    """``[lat]`` WeatherBench 2's weights: the share of the sphere between the edges of a row, with the mean 1."""
    lat = np.asarray(lat, np.float64)
    order = np.argsort(lat)
    s = lat[order]
    edge = np.concatenate([[-np.pi / 2], 0.5 * (s[1:] + s[:-1]), [np.pi / 2]])
    w = np.empty_like(s)
    w[order] = np.sin(edge[1:]) - np.sin(edge[:-1])
    return w / w.mean()


def measures(members, truth, climate, w) -> dict:
    """The scores of one forecast: ``members [M, .., lon, lat]``, ``truth`` and ``climate [.., lon, lat]``, ``w [lat]``. Each ``[..]``:
    the squared error of the mean and of a member, the members' variance, the fair CRPS, the anomaly correlation, the mean error."""
    f, M = np.asarray(members, np.float64), len(members)
    mean = lambda x: (x * w).mean((-2, -1))  # noqa: E731
    fm, o, c = f.mean(0), np.asarray(truth, np.float64), np.asarray(climate, np.float64)
    between = 0.0
    if M > 1:  # the mean distance of two different members, from the sorted ones
        rank = (2.0 * np.arange(1, M + 1) - M - 1.0).reshape((M,) + (1,) * (f.ndim - 1))
        between = 2.0 * (rank * np.sort(f, 0)).sum(0) / (M * (M - 1))
    a, b = fm - c, o - c
    return dict(mse=mean((fm - o) ** 2), mse1=mean((f - o) ** 2).mean(0), var=mean(f.var(0, ddof=1)) if M > 1 else np.zeros(fm.shape[:-2]),
                crps=mean(np.abs(f - o).mean(0) - 0.5 * between), acc=mean(a * b) / np.sqrt(np.maximum(mean(a * a) * mean(b * b), 1e-30)), bias=mean(fm - o),
                members=np.full(fm.shape[:-2], M))


def wind(rec: dict, u: int = NAMES.index("u850"), v: int = NAMES.index("v850")) -> np.ndarray:
    """The squared error of the wind vector at 850 hPa (WeatherBench 2's headline for the wind)."""
    return rec["mse"][..., u] + rec["mse"][..., v]


def headline(rec: dict) -> dict:
    """The record of a model ``{measure: [dates, leads, variables]}`` as WeatherBench 2 gives it: ``[leads, variables]``. ``rmse`` is that of the
    ensemble's mean, which a small ensemble pays for with its noise; ``rmse_many`` is what the mean of endlessly many members of the
    same model would have, by which ensembles of different sizes can be compared."""
    M = np.asarray(rec["members"], np.float64).mean(0)
    rmse = np.sqrt(rec["mse"].mean(0))
    return dict(rmse=rmse, rmse_many=np.sqrt(np.maximum(rec["mse"].mean(0) - rec["var"].mean(0) / M, 0.0)), rmse_single=np.sqrt(rec["mse1"].mean(0)), acc=rec["acc"].mean(0), crps=rec["crps"].mean(0), bias=rec["bias"].mean(0),
                spread=np.sqrt(rec["var"].mean(0) * (1.0 + 1.0 / M)) / np.maximum(rmse, 1e-30))


def beside(one: dict, other: dict, key: str = "crps"):
    """``one`` beside ``other`` on the same dates: the difference of ``key`` in per cent of the other's mean (for the errors less is
    better) and its standard error over the dates, each ``[leads, variables]``. For "mse" half of it: the change of the RMSE."""
    d, m = one[key] - other[key], np.abs(other[key].mean(0))
    half = 0.5 if key.startswith("mse") else 1.0
    return 100.0 * half * d.mean(0) / m, 100.0 * half * d.std(0, ddof=1) / np.sqrt(len(d)) / m


def smooth(own, at) -> np.ndarray:
    """``[len(own), *at.shape]`` the cubic splines through one row of ``own`` each, at the rows ``at``."""
    from scipy.interpolate import CubicSpline
    order = np.argsort(own)
    y = np.empty((len(own),) + np.shape(at))
    y[order] = np.moveaxis(CubicSpline(own[order], np.eye(len(own)))(at), -1, 0)
    return y


class Reading:
    """The variables of ``VARIABLES`` from a state of ``Earth``, on the rows ``lat`` of the reanalysis."""
    OWN = ("z500", "t850", "u850", "v850", "msl")  # follow from the state; the others from the fields after them
    LOW = {"t2m": ("T8", "T7"), "u10": ("u8", "v8"), "v10": ("u8", "v8")}
    RAW = OWN + ("T8", "T7", "u8", "v8")
    WET = ("T8", "T7", "T6", "T5", "T4", "wet8", "wet7", "down7", "turn7")  # what the water in the air goes with
    FULL = {"z500": ("z500", "msl", *WET), "t850": ("t850", "msl", *WET), "u850": ("u850", "u8", "u7", "u6", "v8", "v7"), "v850": ("v850", "v8", "v7", "v6", "u8", "u7"),
            "msl": ("msl", "z500", *WET), "t2m": ("msl", "u8", "v8", *WET), "u10": ("u850", "u8", "u7", "v8", "T8", "T7", "msl"), "v10": ("v850", "v8", "v7", "u8", "T8", "T7", "msl")}

    def __init__(self, model, lat, points: int = 16, full: bool = False, cell: float = 0.0):
        """``full``: every variable is regressed on its column. ``cell``: the width (degrees) of the cells that the model's states were analysed from, where these are finer than those of ``lat``:
        a value of the reanalysis is the mean over its cell."""
        self.m, self.points, self.full = model, points, full
        self.uses = self.FULL if full else self.LOW
        self.raw = self.OWN + (("T8", "T7", "T6", "T5", "T4", "wet8", "wet7", "down7", "turn7", "u8", "u7", "u6", "v8", "v7", "v6") if full else ("T8", "T7", "u8", "v8"))
        self.back = np.stack([np.interp(np.asarray(lat), np.asarray(model.lat), row) for row in np.eye(len(model.lat))]).astype(np.float32)  # x @ back
        self.over, rows = None, 2 * len(lat)  # across @ x: from the model's meridians to those of the reanalysis
        n = model.coords.horizontal.nodal_shape[0]
        if cell or n != rows:
            wide = 2.0 * np.pi / rows
            aside = 0.5 * (wide - np.radians(cell)) if cell else 0.0  # the mean over a cell of two such halves is the mean of what stands in their middles
            m, far = np.arange(1, (n - 1) // 2 + 1), wide * np.arange(rows)[:, None] - 2.0 * np.pi / n * np.arange(n)[None]
            self.over = ((1.0 + 2.0 * (np.cos(m * far[..., None]) * np.cos(m * aside)).sum(-1)) / n).astype(np.float32)
            at, own = np.asarray(lat, np.float64), np.asarray(model.lat, np.float64)
            y = np.stack([np.clip(at - aside, own.min(), own.max()), np.clip(at + aside, own.min(), own.max())])
            g = np.stack([np.cos(at - aside), np.cos(at + aside)]).clip(1e-6)
            self.back = np.einsum("ho,iho->io", g / g.sum(0), smooth(own, y)).astype(np.float32)
        self.coef = None  # {variable: [regressors, lon, lat]}

    def physical(self, x):
        """``[RAW, lon, lat]`` what the state says by itself, on the model's own mountains."""
        m = self.m
        aux, u, v, T, ps = m._nodal(x)
        u, v, T, ps = u / m.ms, v / m.ms, T / m.K, ps[0] / m.Pa
        K, shape = T.shape[0], ps.shape
        ln = jnp.log(jnp.asarray(m.sigma, jnp.float32))[:, None] + jnp.log(ps).reshape(1, -1)  # ln p of the layers in every column
        col = lambda f: f.reshape(K, -1)  # noqa: E731
        warm = R_DRY * LAPSE / GRAVITY  # d ln T / d ln p under the lowest layer

        def at(f, target, below=0.0):  # linear in ln p; below the lowest layer the last value, for the temperature with the lapse rate
            y = jax.vmap(jnp.interp, (1, 1, 1), 1)(target, ln, f)
            return y * jnp.exp(below * jnp.maximum(target - ln[-1], 0.0))

        lp, p500, p850 = jnp.log(ps).reshape(1, -1), np.log(5.0e4), np.log(8.5e4)
        s = jnp.linspace(0.0, 1.0, self.points)[:, None]
        column = at(col(T), p500 + s * (lp - p500), warm)
        thick = ((column[1:] + column[:-1]) * 0.5).mean(0) * (lp[0] - p500)
        h = jnp.asarray(m.h).reshape(-1)
        ground = col(T)[-1] * jnp.exp(warm * (lp[0] - ln[-1]))
        one = jnp.full((1, lp.shape[1]), p850)
        out = [GRAVITY * h + R_DRY * thick, at(col(T), one, warm)[0], at(col(u), one)[0], at(col(v), one)[0],
               ps.reshape(-1) * jnp.exp(GRAVITY * h / (R_DRY * (ground + 0.5 * LAPSE * h)))]
        wet = lambda t: 1e-3 * 611.2 * jnp.exp(17.67 * (t - 273.15) / jnp.maximum(t - 29.65, 50.0))  # what vapour the air could hold (kPa)  # noqa: E731
        day = m.day / 86400.0 * 1.0e5  # rates in 1e-5 /s
        eight = np.stack([np.interp((np.arange(8) + 0.5) / 8.0, m.sigma, e) for e in np.eye(K)], 1)  # the numbers 1 to 8 are heights, whatever the layers of the core are
        eight[-1] = np.eye(K)[-1]  # and 8 is the air at the ground: the lowest layer
        T8, u8, v8 = (jnp.tensordot(jnp.asarray(eight.round(6), jnp.float32), f, 1) for f in (T, u, v))
        beside = {f"{n}{k + 1}": f[k] for n, f in (("T", T8), ("u", u8), ("v", v8)) for k in range(8)}
        if self.full:
            near = lambda f: jnp.tensordot(jnp.asarray(eight[-2].round(6), jnp.float32), f, 1) * day  # noqa: E731
            beside.update({"wet8": wet(T8[-1]), "wet7": wet(T8[-2]), "down7": near(aux.divergence), "turn7": near(aux.vorticity)})
        out = jnp.stack([y.reshape(shape) for y in out] + [beside[k].reshape(shape) for k in self.raw[len(self.OWN):]])
        return (out if self.over is None else jnp.einsum("oi,kil->kol", self.over, out)) @ self.back

    def fit(self, raw, truth, contexts, ridge: float = 1e-4):
        """``raw [N, RAW, lon, lat]`` (``physical`` of analysed states), ``truth [N, V, lon, lat]``, ``contexts [N, 2]``: in every cell the season's
        march of the difference, and for the variables that the model does not have the regression on its lowest layers."""
        S = np.asarray(jax.vmap(harmonics)(jnp.asarray(contexts)), np.float64)  # [N, 5]
        self.coef = {}
        for i, name in enumerate(NAMES):
            own = name in self.OWN
            X = [np.broadcast_to(S[:, k, None, None], raw.shape[:1] + raw.shape[2:]) for k in range(S.shape[1])]
            X += [np.asarray(raw[:, self.raw.index(f)], np.float64) for f in self.uses.get(name, ())]
            y = np.asarray(truth[:, i], np.float64) - (raw[:, self.raw.index(name)] if own else 0.0)
            X = np.stack(X)  # [q, N, lon, lat]
            mu = np.where(np.arange(len(X)) < S.shape[1], 0.0, 1.0)[:, None, None] * X.mean(1)  # the regressors about their means: a well-posed solution
            Z = X - mu[:, None]
            A = np.einsum("anxy,bnxy->xyab", Z, Z) / Z.shape[1]
            b = np.einsum("anxy,nxy->xya", Z, y) / Z.shape[1]
            A = A + ridge * np.eye(len(X)) * np.einsum("xyaa->xya", A)[..., None]
            c = np.moveaxis(np.linalg.solve(A, b[..., None])[..., 0], -1, 0)  # [q, lon, lat]
            c[0] -= (c * mu).sum(0)  # and back
            self.coef[name] = c.astype(np.float32)
        return self

    def dress(self, raw, context):
        """``[.., V, lon, lat]`` the variables from what the state says (``raw [.., RAW, lon, lat]``) and the time of the year."""
        s, out = harmonics(jnp.asarray(context)), []
        for name in NAMES:
            c = jnp.asarray(self.coef[name])
            y = jnp.tensordot(s, c[: s.shape[0]], 1) + (raw[self.raw.index(name)] if name in self.OWN else 0.0)
            out.append(y + sum(c[s.shape[0] + j] * raw[self.raw.index(f)] for j, f in enumerate(self.uses.get(name, ()))))
        return jnp.stack(out)

    def __call__(self, x, context):
        return self.dress(self.physical(x), context)

    def save(self, path):
        np.savez(path, back=self.back, full=self.full, **self.coef)

    def load(self, path):
        d = np.load(path)
        assert bool(d["full"] if "full" in d.files else False) == self.full, "the reading was learnt with other regressors"
        self.coef = {k: d[k] for k in NAMES}
        return self
