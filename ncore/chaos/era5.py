"""ERA5 itself as the truth: reading the reanalysis, and the physics of the reward computed from the data.

``Store`` reads a zarr (version 2) store of ERA5 on pressure levels without any zarr library: the public copies of
WeatherBench 2 (Rasp et al. 2024) on Google Cloud, or the same layout on a disk. ``WB2_64x32`` is the coarsest one:
6-hourly 1959-2023, 13 levels, 64 x 32 points, with u, v, T, the vertical velocity omega, the surface pressure and
the orography (its radiation fields are empty, so the heating is taken from the state, see below). Arrays come as
``[time, level, lon, lat]``.

``Globe`` is the reward's physics in pressure coordinates (Peixoto & Oort ch. 14; Frisius & Fraedrich 4.7.2), written
for fields ``[level, lon, lat]`` in SI units so that the reanalysis and a model interpolated to the same levels are read
in exactly the same way. Everything comes from the state: u, v, T, omega (and the surface pressure, the orography and
the column's heating where there are any). The vectors have the layout of the plane's and of ``models.sphere``:

    energy     A_Z, A_E, K_E, K_Z (J/kg), the generation G_Z by the heating (W/kg; the heating is the residual of the
               thermodynamic equation: for the data the sun's radiation and the latent heat together), the conversions
               A_Z -> A_E -> K_E -> K_Z and A_Z -> K_Z, the work of the mountains' pressure drag on the zonal wind
    geometry   the transfers of the Eliassen-Palm flux's two parts for the long and the cyclone waves, the lean of the
               troughs with latitude (upper, lower half) and with height, and the standing long wave against the
               mountains: its correlation with the orography and its quadrature (> 0: ridge upstream)
    wave       the eastward angular phase speed (radians per day) of zonal wavenumbers 1-6 in middle latitudes, from
               the turning of the wave between two states; with ``packets`` also the form of the wave trains in each
               hemisphere (north, south): the group speed of the cyclone waves' envelope (radians per day; Rossby
               waves carry their energy downstream faster than their troughs move), its rms height (m/s) and how
               much it is gathered in packets (the spread of the squared envelope along the latitude circle over
               its mean; 0 for an even wave train)
    entropy    -<Q' / T>, the entropy the heating takes out (heat in where it is warm, out where it is cold), the
               dissipation implied by the kinetic-energy budget over T, and a free place
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import plane
from ncore.chaos.spectral import Grid

PACKET = (4, 10)  # the zonal wavenumbers whose envelope is the wave packet (Lee & Held 1993; Zimin et al. 2003)
WB2_64x32 = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
RADIUS, GRAVITY, R_DRY, CP, KAPPA, P0 = 6.371e6, 9.80665, 287.0, 1004.0, 287.0 / 1004.0, 1.0e5


class Store:
    def __init__(self, root: str = WB2_64x32, cache: str | None = None):
        self.root, self.cache = root.rstrip("/"), cache
        self.meta = json.loads(self._get(".zmetadata"))["metadata"]
        self.level = self._array("level", (0,)).astype(np.float64) * 100.0  # Pa
        self.lat = np.radians(self._array("latitude", (0,)))
        self.lon = np.radians(self._array("longitude", (0,)))
        if "time/.zattrs" in self.meta:  # (a climatology has none)
            units = self.meta["time/.zattrs"]["units"]  # "hours since 1959-01-01"
            self.t0 = dt.datetime.fromisoformat(units.split("since")[1].strip()[:10])
            self.hours = int(units.split()[0] == "hours")
        self.step_hours = 6

    def _get(self, key: str) -> bytes:
        if not self.root.startswith("http"):
            return open(os.path.join(self.root, key), "rb").read()
        path = os.path.join(self.cache, key.replace("/", "__")) if self.cache else None
        if path and os.path.exists(path):
            return open(path, "rb").read()
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(f"{self.root}/{key}", timeout=120).read()
                break
            except Exception:  # noqa: BLE001
                if attempt == 3:
                    raise
        if path and key.count("/") == 0:  # only the small files are kept
            os.makedirs(self.cache, exist_ok=True)
            open(path, "wb").write(data)
        return data

    def _array(self, var: str, chunk: tuple) -> np.ndarray:
        import numcodecs
        z = self.meta[f"{var}/.zarray"]
        raw = self._get(f"{var}/" + ".".join(str(c) for c in chunk))
        if z["compressor"] is not None:
            raw = numcodecs.get_codec(z["compressor"]).decode(raw)
        return np.frombuffer(raw, dtype=z["dtype"]).reshape(z["chunks"])[tuple(slice(0, s) for s in z["shape"])] if len(z["shape"]) == 1 \
            else np.frombuffer(raw, dtype=z["dtype"]).reshape(z["chunks"])

    def index(self, day: dt.date, hour: int = 0) -> int:
        return ((dt.datetime(day.year, day.month, day.day) - self.t0).days * 24 + hour) // self.step_hours

    def read(self, var: str, start: dt.date, days: int, every_hours: int = 24, threads: int = 8) -> np.ndarray:
        """``days`` days of ``var`` from ``start`` at 00 UTC, one state every ``every_hours``: ``[T, (level,) lon, lat]``."""
        z = self.meta[f"{var}/.zarray"]
        if len(z["shape"]) == 2:
            return self._array(var, (0, 0))
        idx = self.index(start) + np.arange(days * 24 // every_hours) * (every_hours // self.step_hours)
        n = z["chunks"][0]
        chunks = sorted(set(idx // n))
        tail = (0,) * (len(z["shape"]) - 1)

        def one(c):
            a = self._array(var, (int(c),) + tail)
            return c, a[idx[idx // n == c] % n].astype(np.float32)

        with concurrent.futures.ThreadPoolExecutor(threads) as ex:
            parts = dict(ex.map(one, chunks))
        return np.concatenate([parts[c] for c in chunks])


class Globe:
    """The reward's physics for fields ``[level, lon, lat]`` on pressure levels ``p`` (Pa, top first) and latitudes
    ``lat`` (radians, south first)."""

    def __init__(self, p, lat, nlon: int, orography=None, p_surface: float = 1.013e5, packets: bool = False):
        self.p, self.lat, self.packets = np.asarray(p, np.float64), np.asarray(lat, np.float64), packets
        edges = np.concatenate([[0.0], 0.5 * (self.p[1:] + self.p[:-1]), [p_surface]])
        self.dm = (np.diff(edges) / p_surface).astype(np.float32)  # the share of the mass in every layer
        self.known = ((np.arange(len(self.p)) > 0) & (edges[1:] > 1.2501e4)).astype(np.float32)[:, None]  # the levels whose vertical motion is known (``energy_cycle``)
        half = 0.5 * np.gradient(self.lat)
        w = np.sin(self.lat + half) - np.sin(self.lat - half)
        self.w_lat = (w / w.sum()).astype(np.float32)
        self.cos, self.tan, self.sign = np.cos(self.lat).astype(np.float32), np.tan(self.lat).astype(np.float32), np.sign(self.lat).astype(np.float32)
        self.ddphi = np.gradient(np.eye(len(self.lat)), self.lat, axis=0).T.astype(np.float32)  # f @ ddphi = df/dphi
        self.ddp = np.gradient(np.eye(len(self.p)), self.p, axis=0).astype(np.float32)  # ddp @ f = df/dp
        self.pk = ((self.p / P0) ** KAPPA).astype(np.float32)[:, None]
        self.pl = self.p.astype(np.float32)[:, None]
        self.upper, self.lower = (self.p < 5.0e4).astype(np.float32), (self.p >= 5.0e4).astype(np.float32)
        self.mid = ((np.abs(self.lat) > np.radians(30)) & (np.abs(self.lat) < np.radians(60))).astype(np.float32)
        self.north = ((self.lat > np.radians(30)) & (self.lat < np.radians(60))).astype(np.float32)
        hemi = [self.w_lat * self.north, self.w_lat * self.mid * (1.0 - self.north)]
        self.w_hemi = np.stack([h / h.sum() for h in hemi]).astype(np.float32)  # [2, lat]: the middle latitudes, north and south
        self.analytic = np.zeros((nlon, 1), np.float32)
        self.analytic[PACKET[0]:PACKET[1] + 1] = 2.0  # twice the positive wavenumbers: the analytic signal of the cyclone waves
        self.g = Grid(nlon, len(self.lat))  # for the zonal Fourier helpers of ``plane`` only
        self.m = np.arange(1, nlon // 2 + 1, dtype=np.float32)
        self.h = None if orography is None else np.asarray(orography, np.float32)
        if self.h is not None:  # the mountains' slope to the east and their long waves
            k = np.fft.fftfreq(nlon, 1.0 / nlon)[:, None]
            self.dhdx = (np.real(np.fft.ifft(1j * k * np.fft.fft(self.h, axis=0), axis=0)) / (RADIUS * self.cos)).astype(np.float32)
            self.h_m = (np.fft.fft(self.h, axis=0) / nlon)[1:plane.LONG + 1].astype(np.complex64)
        self.mass = p_surface / GRAVITY  # kg/m^2: times a per-mass rate gives W/m^2

    def mean(self, a):
        """Mass-weighted global mean of a profile ``[level, lat]``."""
        return ((a * self.w_lat).sum(-1) * self.dm).sum()

    def above(self, f: dict):
        """``[level, lat]`` the share of the longitudes where a pressure level is above the ground (1 without ``ps``):
        the reanalysis is extrapolated below the ground, and that mass does not exist (Boer 1982)."""
        return (self.pl[:, :, None] < f["ps"][None]).mean(-2) if "ps" in f else jnp.ones((len(self.p), len(self.lat)))

    def _stability(self, Tz):
        Tg = (Tz * self.w_lat).sum(-1, keepdims=True)  # the mean over a pressure surface
        theta_g = Tg / self.pk
        gamma = -KAPPA * theta_g / (Tg * self.pl * (self.ddp @ theta_g))  # 1/K
        return Tg, gamma

    def heating(self, f: dict, prev: dict, dt_days: float = 1.0):
        """The zonal-mean heating ``[level, lat]`` (K/s) that the state asks for: the residual of the thermodynamic
        equation, d[T]/dt + mean and eddy advection - the adiabatic warming. For the reanalysis this is the sun's
        radiation, the release of latent heat and the heat from the ground together. (At the highest level it is not to be
        trusted, see ``energy_cycle``; the levels below take the eddies' vertical flux there as 0.)"""
        zm, cov = (lambda x: x.mean(-2)), (lambda x, y: (Grid.eddy(x) * Grid.eddy(y)).mean(-2))
        T, v, w = f["T"], f["v"], f["w"]
        Tz, vz, wz, vT, wT = zm(T), zm(v), zm(w), cov(v, T), cov(w, T) * self.known
        return ((Tz - zm(prev["T"])) / (dt_days * 86400.0) + vz * (Tz @ self.ddphi) / RADIUS + wz * (self.ddp @ Tz - KAPPA * Tz / self.pl)
                + ((vT * self.cos) @ self.ddphi) / (RADIUS * self.cos) + self.ddp @ wT - KAPPA * wT / self.pl)

    def energy_cycle(self, f: dict, prev: dict | None = None, dt_days: float = 1.0) -> dict:
        """f: u, v (m/s), T (K), w (omega, Pa/s) ``[level, lon, lat]``, optional ps (Pa, with the orography given to the
        Globe). ``prev``: the fields ``dt_days`` earlier, for the heating. Per unit mass: J/kg and W/kg (times ``mass``:
        per m^2). In a steady state G_ZA = C_ZA_EA + C_ZA_ZK, and all that reaches the kinetic energy is dissipated.

        What is made with the vertical motion is summed over the levels below 125 hPa. The motion comes out of the divergence, and the highest of eight
        layers reaches from the top of the air to there: the divergence that the reanalysis has at one height in it is not the layer's. Waves that travel up
        through the tropics have their divergence against their temperature there, and the reading makes -0.36 W/m^2 of it where the reanalysis' own vertical
        motion has -0.02 (docs/chaos_loop.md, turn 52)."""
        zm, cov = (lambda x: x.mean(-2)), (lambda x, y: (Grid.eddy(x) * Grid.eddy(y)).mean(-2))
        ddphi = lambda x: x @ self.ddphi  # noqa: E731
        u, v, T, w = f["u"], f["v"], f["T"], f["w"]
        uz, vz, Tz, wz = zm(u), zm(v), zm(T), zm(w)
        Tg, gamma = self._stability(Tz)
        Td, wd = Tz - Tg, wz - (wz * self.w_lat).sum(-1, keepdims=True)
        above = self.above(f)
        mean = lambda a: self.mean(a * above)  # noqa: E731
        known = lambda a: mean(a * self.known)  # noqa: E731
        o = {"E_ZA": 0.5 * CP * mean(gamma * Td**2), "E_EA": 0.5 * CP * mean(gamma * cov(T, T)),
             "E_EK": 0.5 * mean(cov(u, u) + cov(v, v)), "E_ZK": 0.5 * mean(uz**2 + vz**2),
             "C_ZA_EA": -CP * (mean(gamma * cov(v, T) * ddphi(Tz) / RADIUS) + known(gamma * self.pk * cov(w, T) * (self.ddp @ (Td / self.pk)))),
             "C_EA_EK": -R_DRY * known(cov(w, T) / self.pl), "C_ZA_ZK": -R_DRY * known(wd * Td / self.pl),
             "C_EK_ZK": mean(cov(u, v) * self.cos * ddphi(uz / self.cos) / RADIUS + cov(v, v) * ddphi(vz) / RADIUS - vz * cov(u, u) * self.tan / RADIUS)
             + known(cov(w, u) * (self.ddp @ uz) + cov(w, v) * (self.ddp @ vz))}
        zero = 0.0 * o["E_ZK"]
        o["G_ZA"], o["C_TOPO"], o["S_HEAT"] = zero, zero, zero
        if prev is not None:
            Q = self.heating(f, prev, dt_days)
            o["G_ZA"] = CP * known(gamma * (Q - (Q * self.w_lat).sum(-1, keepdims=True)) * Td)
            o["S_HEAT"] = -CP * known((Q - known(Q) / known(1.0 + 0.0 * Q)) / Tz)  # heat in where it is warm, out where it is cold: > 0
        if "ps" in f and self.h is not None:  # the pressure drag of the mountains on the atmosphere, -[p_s dh/dx], times [u] at the ground
            drag = -(Grid.eddy(f["ps"]) * self.dhdx).mean(-2)
            o["C_TOPO"] = (uz[-1] * drag * self.w_lat).sum() / self.mass
        return o

    def envelope(self, v):
        """``[2, lon]`` the squared envelope of the cyclone waves of ``v [lon, lat]`` in the middle latitudes, north and
        south: |v + i H(v)|^2 with the Hilbert transform H along the latitude circle."""
        e2 = jnp.abs(jnp.fft.ifft(jnp.fft.fft(v, axis=0) * self.analytic, axis=0)) ** 2
        return jnp.einsum("hy,xy->hx", self.w_hemi, e2)

    def packet(self, v, v0=None, dt_days: float = 1.0):
        """The wave trains of ``v [lon, lat]``: group speed (radians per day, from the move of the envelope's first three
        harmonics since ``v0``), rms envelope and gathering, each for north and south: ``[6]``."""
        e = self.envelope(v)
        cg = jnp.zeros(2)
        if v0 is not None:
            turn = (jnp.fft.fft(e, axis=-1) * jnp.conj(jnp.fft.fft(self.envelope(v0), axis=-1)))[:, 1:4]
            cg = (jnp.abs(turn) * (-jnp.angle(turn) / (self.m[:3] * dt_days))).sum(-1) / (jnp.abs(turn).sum(-1) + 1e-20)
        return jnp.concatenate([cg, jnp.sqrt(e.mean(-1)), e.std(-1) / (e.mean(-1) + 1e-9)])

    def blocks(self, f: dict, prev: dict | None = None, dt_days: float = 1.0) -> dict:
        """The four vectors. ``prev``: the fields one step (``dt_days``) earlier, for the phase speeds."""
        g, m = self.g, self.m
        e = self.energy_cycle(f, prev, dt_days)
        u, v, T = f["u"], f["v"], f["T"]
        zm = lambda x: x.mean(-2)  # noqa: E731
        ddphi = lambda x: x @ self.ddphi  # noqa: E731
        above = self.above(f)
        part = lambda prof, which: ((prof * above * self.w_lat).sum(-1) * self.dm * which).sum(-1)  # noqa: E731  [.., level, lat] -> a share of the mass
        band = lambda x_m: jnp.stack(plane._bands(x_m))  # noqa: E731
        mv = lambda a: jnp.moveaxis(a, 1, 0)  # noqa: E731  [level, M, lat] -> [M, level, lat]
        Tz, uz = zm(T), zm(u)
        _, gamma = self._stability(Tz)
        uv_m, vT_m, vv_m = plane._cov_m(g, u, v), plane._cov_m(g, v, T), plane._cov_m(g, v, v)
        conv_bt = band(jnp.moveaxis(part(-mv(uv_m) * self.cos * ddphi(uz / self.cos) / RADIUS, 1.0), 0, -1))
        conv_bc = band(jnp.moveaxis(part(-CP * gamma * mv(vT_m) * ddphi(Tz) / RADIUS, 1.0), 0, -1))
        # psi_m = v_m a cos(lat) / (i m): the waves of the stream function are read from the meridional wind
        flux = lambda which: band(jnp.moveaxis(part(mv(uv_m) * self.sign * self.cos, which), 0, -1))  # noqa: E731
        amp = lambda which: band(jnp.moveaxis(part(mv(vv_m) * self.cos**2, which), 0, -1) / m)  # noqa: E731  sum of m var_m(psi / a)
        tilt_h = jnp.stack([-flux(w_) / (amp(w_) + 1e-6) for w_ in (self.upper, self.lower)])
        layer = lambda x, which: (x * (which * self.dm)[:, None, None]).sum(0) / (which * self.dm).sum()  # noqa: E731
        a_up, a_lo = g.xfft(layer(v, self.upper))[1:g.nx // 2 + 1], g.xfft(layer(v, self.lower))[1:g.nx // 2 + 1]  # [M, lat]
        cross = ((a_up * jnp.conj(a_lo)) * (self.w_lat * self.mid)).sum(-1)
        co, quad = plane._bands(jnp.real(cross)), plane._bands(jnp.imag(cross))  # the upper wave to the west of the lower one: > 0
        tilt_v = jnp.stack([jnp.sin(jnp.arctan2(q, c)) for q, c in zip(quad, co)])
        topo = jnp.zeros(2)
        if self.h is not None:  # the standing long waves of the lower half against the mountains, 30-60 N
            psi_m = a_lo[:plane.LONG] * self.cos / (1j * m[:plane.LONG, None])
            wgt = self.w_lat * self.north
            norm = jnp.sqrt(((jnp.abs(psi_m) ** 2) * wgt).sum() * float(((np.abs(self.h_m) ** 2) * wgt).sum())) + 1e-9
            c = (psi_m * np.conj(self.h_m) * wgt).sum()
            topo = jnp.stack([jnp.real(c), jnp.imag(c)]) / norm  # psi = A cos(m x + theta), h = cos(m x): c ~ exp(i theta), ridge upstream for theta > 0
        geometry = jnp.concatenate([conv_bt, tilt_h.reshape(-1), conv_bc, tilt_v, -e["C_TOPO"][None], topo])
        wave = jnp.zeros(6)
        if prev is not None:
            b_up = g.xfft(layer(prev["v"], self.upper))[1:7]
            turn = ((a_up[:6] * jnp.conj(b_up)) * (self.w_lat * self.mid)).sum(-1)
            wave = -jnp.arctan2(jnp.imag(turn), jnp.real(turn)) / (m[:6] * dt_days)
        if self.packets:
            wave = jnp.concatenate([wave, self.packet(layer(v, self.upper), None if prev is None else layer(prev["v"], self.upper), dt_days)])
        Tmean = self.mean(Tz)
        entropy = jnp.stack([e["S_HEAT"], (e["C_EA_EK"] + e["C_ZA_ZK"]) / Tmean, 0.0 * Tmean])
        return {"energy": jnp.stack([e[k] for k in plane.ENERGY_KEYS]), "geometry": geometry, "wave": wave, "entropy": entropy}


# ---- the attractor of the reanalysis
def climatology(x, doy, window: int = 31):
    """The mean of ``x [N, ..]`` for every day of the year, smoothed over ``window`` days, at each of the N days."""
    x, doy = np.asarray(x, np.float64), np.asarray(doy) % 365
    tot, cnt = np.zeros((365,) + x.shape[1:]), np.zeros(365)
    np.add.at(tot, doy, x)
    np.add.at(cnt, doy, 1.0)
    clim = tot / np.maximum(cnt, 1.0).reshape((-1,) + (1,) * (x.ndim - 1))
    pad = window // 2
    ext = np.concatenate([clim[-pad:], clim, clim[:pad]])
    smooth = np.stack([ext[i:i + window].mean(0) for i in range(365)])
    return smooth[doy].astype(np.float32)


def analog_growth(track, doy, horizon: int, pairs: int = 400, season: int = 30, gap: int = 180, seed: int = 0, select=None, measure=None):
    """The growth of the distance between analogues: for ``pairs`` days the nearest other state of the same season
    (within ``season`` days of the year, at least ``gap`` days away), followed for ``horizon`` days. Returns the rms
    distance at every lead ``[horizon + 1]``, the rms distance of unrelated states of the same season and the rate
    ``a`` (per day) of Lorenz's law dE/dt = a E (1 - E / E_inf) fitted to the curve. ``select``, ``measure`` (masks
    over the track's numbers): the analogue is looked for in one part of the track and the distance is measured in
    another (the mean over that part)."""
    track, doy = np.asarray(track, np.float32), np.asarray(doy) % 365
    near = track if select is None else track[:, np.asarray(select, bool)]
    track = track if measure is None else track[:, np.asarray(measure, bool)]
    n = track.shape[0] - horizon - 1
    rng = np.random.default_rng(seed)
    starts = rng.choice(n, size=min(pairs, n), replace=False)
    curve, far = np.zeros(horizon + 1), []
    for i in starts:
        dd = np.abs(doy[:n] - doy[i])
        ok = np.where((np.minimum(dd, 365 - dd) <= season) & (np.abs(np.arange(n) - i) > gap))[0]
        if ok.size == 0:  # a day with no other year to look in
            continue
        j = ok[np.argmin(((near[ok] - near[i]) ** 2).mean(-1))]
        far.append(((track[ok] - track[i]) ** 2).mean())
        curve += ((track[i:i + horizon + 1] - track[j:j + horizon + 1]) ** 2).mean(-1)
    if not far:
        raise ValueError(f"no analogues: {track.shape[0]} states are too few for a gap of {gap} and a season of {season} days")
    growth, e_inf = np.sqrt(curve / len(far)), float(np.sqrt(np.mean(far)))
    y = np.clip(growth / e_inf, 1e-3, 0.98)
    lead = np.arange(horizon + 1)
    use = y < 0.95
    rate = float(np.polyfit(lead[use], np.log(y[use] / (1 - y[use])), 1)[0]) if use.sum() > 2 else float("nan")
    return growth, e_inf, rate


def lorenz_tube(e_inf: float, rate: float, eps: float, horizon: int):
    """The short-term attractor's radius at every lead for a first error of ``eps`` times ``e_inf`` under Lorenz's law."""
    return e_inf / (1.0 + (1.0 / eps - 1.0) * np.exp(-rate * np.arange(horizon + 1)))


def day_of_year(start: dt.date, n: int):
    """The day of the year (0-364) of ``n`` consecutive days from ``start``."""
    return np.array([min((start + dt.timedelta(days=int(i))).timetuple().tm_yday - 1, 364) for i in range(n)])


def attractor_from(feats: dict, fields, doy, w_lat, horizon: int = 32, ema_steps: int = 8, eps: float = 0.05, states=None, band=None,
                   turnover=None, **analogues):
    """The attractor of a reanalysis as the reward's region (``attractor.Attractor``) from what was read of it day by
    day: ``feats`` block -> ``[N, d]`` (``Globe.blocks``), ``fields`` a list of maps ``[N, lon, lat]`` that the
    short-term attractor is measured in, ``doy`` the days of the year, ``w_lat`` the latitudes' share of the area.

    The features are taken as anomalies from the mean of their day of the year (``offset``): the region is the
    attractor around the march of the seasons. The track is the maps in units of their anomalies' spread; the tube
    around a trajectory comes from the analogues (``analog_growth``, ``lorenz_tube``), since the atmosphere cannot be
    run twice (``analogues``: further arguments of ``analog_growth``). ``context`` tells the time of the year. Returns
    the attractor and a report (``track_sd``: the spreads).

    ``w_lat`` None: the ``fields`` are already numbers of equal weight (spherical-harmonic coefficients). ``band``
    ``[B, D]``: the scale, largest first, of every number of the track; then every scale gets its own tube, from
    analogues that are alike in that scale and the larger ones (what the smaller scales do is by then forgotten).
    The record is too short for analogues of the small scales (they start near saturation and show no growth): such a
    scale takes the rate of the next larger one times the ratio of their eddy-turnover rates ``turnover [B]``, which
    is how errors grow in a turbulence (Lorenz 1969); without ``turnover`` the same rate."""
    from ncore.chaos import attractor as A
    feats = {b: np.asarray(v) for b, v in feats.items()}
    n = len(doy)
    offset = {b: climatology(v, doy) for b, v in feats.items()}
    anom = {b: jnp.asarray(feats[b] - offset[b]) for b in feats}
    ema = A.running_mean(anom, ema_steps)
    mu, white, ref, d0 = A.cloud(ema)
    w = 1.0 if w_lat is None else np.sqrt(np.asarray(w_lat) * len(w_lat))
    anomaly = [np.asarray(x) - climatology(x, doy) for x in fields]
    sd = [float(a.std()) for a in anomaly]
    flat = np.concatenate([(a / s_ * w).reshape(n, -1) for a, s_ in zip(anomaly, sd)], -1)
    curve, e_inf, rate = analog_growth(flat, doy, horizon, **analogues)
    growth = lorenz_tube(e_inf, rate, eps, horizon)
    track = np.concatenate([(np.asarray(x) / s_ * w).reshape(n, -1) for x, s_ in zip(fields, sd)], -1).astype(np.float32)
    year = 2.0 * np.pi * np.asarray(doy) / 365.0
    by_scale, extra = {}, {}
    if band is not None:
        band = np.asarray(band, bool)
        part = np.sqrt(band.sum(-1) / band.shape[-1])  # the mean over a scale's numbers -> its part of the mean over all
        res = [analog_growth(flat, doy, horizon, select=band[:b + 1].any(0), measure=band[b], **analogues) for b in range(len(band))]
        e_b, rate_b = np.array([r[1] for r in res]) * part, np.array([r[2] for r in res])
        measured = np.isfinite(rate_b)
        for b in range(1, len(band)):
            if not measured[b]:
                rate_b[b] = rate_b[b - 1] * (1.0 if turnover is None else float(turnover[b] / turnover[b - 1]))
        g_b = np.stack([lorenz_tube(e, a, eps, horizon) for e, a in zip(e_b, rate_b)])
        by_scale = dict(band=jnp.asarray(band, jnp.float32), growth_b=jnp.asarray(g_b, jnp.float32), e_inf_b=jnp.asarray(e_b, jnp.float32))
        extra = dict(rate_b=rate_b, rate_measured=measured, analog_curve_b=np.stack([r[0] for r in res]) * part[:, None], e_inf_b=e_b)
    att = A.Attractor(states=states, track=jnp.asarray(track), ema=ema, obs_mu={b: v.mean(0) for b, v in anom.items()},
                      obs_sd={b: jnp.maximum(v.std(0), 1e-9) for b, v in anom.items()}, mu=mu, white=white, ref=ref, d0=d0,
                      growth=jnp.asarray(growth, jnp.float32), e_inf=jnp.asarray(e_inf, jnp.float32), eps=jnp.asarray(eps * e_inf, jnp.float32),
                      sigma=jnp.maximum(jnp.abs(jnp.asarray(feats["entropy"][:, :2])).mean(0), 1e-12), offset={b: jnp.asarray(v) for b, v in offset.items()},
                      context=jnp.asarray(np.stack([np.sin(year), np.cos(year)], -1), jnp.float32), **by_scale)
    return att, dict(features=feats, doy=np.asarray(doy), analog_curve=curve, e_inf=e_inf, rate=rate, track_sd=np.asarray(sd, np.float32), **extra)


def data_attractor(data: dict, lat, level, start: dt.date, horizon: int = 32, ema_steps: int = 8, eps: float = 0.05, batch: int = 64):
    """The attractor read straight from the reanalysis on its own levels and grid: daily fields ``data`` = {u, v, T, w:
    [N, level, lon, lat], ps: [N, lon, lat], zs: [lon, lat] (the surface's geopotential)} from the day ``start``. The
    track is the meridional wind at 500 hPa and the temperature at 850 hPa. Returns the attractor (of the days after
    the first), the Globe and the report of ``attractor_from``."""
    level = np.asarray(level)
    globe = Globe(level, lat, data["u"].shape[-2], orography=np.asarray(data["zs"]) / GRAVITY)
    n = data["u"].shape[0]
    dev = {k: jnp.asarray(data[k]) for k in ("u", "v", "T", "w", "ps")}
    feats = jax.jit(lambda idx: jax.lax.map(lambda i: globe.blocks({k: dev[k][i] for k in dev}, {k: dev[k][i - 1] for k in dev}), idx, batch_size=batch))(jnp.arange(1, n))
    k500, k850 = int(np.argmin(np.abs(level - 5.0e4))), int(np.argmin(np.abs(level - 8.5e4)))
    att, report = attractor_from(feats, [np.asarray(data["v"][1:, k500]), np.asarray(data["T"][1:, k850])], day_of_year(start, n)[1:], globe.w_lat,
                                 horizon, ema_steps, eps)
    return att, globe, report
