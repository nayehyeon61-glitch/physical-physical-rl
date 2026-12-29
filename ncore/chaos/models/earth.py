"""Stage 2 with the reanalysis as the truth: Dinosaur's primitive equations (the dynamical core of NeuralGCM) over the
real mountains, started from ERA5 and judged against ERA5 itself.

Nothing of the truth is a model here. The bank of the environment is the reanalysis: an episode starts from an analysed
state, the trajectory to follow for the predictable days is the analysed one, and the region of the reward is the
attractor of the analysed states (``era5.attractor_from``). Only the thing that is corrected is a model: the dry core
with Held & Suarez' forcing in the place of the real physics, which knows no seasons, no water and no unresolved
mountains. The correction terms are the ones of ``models.sphere`` and two more,

    season     the sun's place in the year: the radiative equilibrium is colder in one hemisphere (> 0: the north)
    moist      the heat of condensation: rising air in the troposphere is heated by a share of its adiabatic cooling
               (a smaller effective static stability where the air rises), the source of eddy available potential
               energy that a dry core does not have
    drag.oro   the drag of the mountains the grid does not resolve: friction in the lower layers, with their height

The model's state and the reanalysis are read in the same way (``read``, ``common``): on the model's rows, on its
layers and from there on pressure levels over a surface at 1000 hPa, with the model's truncation, and with the same
physics (``era5.Globe``). The one difference is the vertical velocity: the analysed omega for the data, the continuity
equation for the model.

With ``by_scale`` (the default) the state is also read by total wavenumber: the reward has a part "scale" (the spectrum
and the cascade of the vertical-mean flow, ``scales.Scales``), the waves' part has the form of the wave packets, and
the track is kept as spherical-harmonic coefficients sorted in three scales (``TRACK_BANDS``), so that every scale has
its own short-term attractor. ``by_scale=False`` is the reading of the first runs (``runs/chaos/earth``).

The scales that the truth forgets within a step cannot be carried as a trajectory; they are carried as a noise
(Hasselmann 1976). Two more terms, ``NOISE``, are the strengths of that noise in the cyclone waves and in the smaller
ones, and ``step`` takes a key: before the step every eddy of these scales is renewed in part (``kick``): it forgets a part of
itself at a rate of strength^2 times its own turnover rate and a random eddy of the same size takes that part's place,
the Langevin model of a turbulence. The noise so makes no energy. The turnover rate is what the errors of a scale grow
with in a turbulence (Lorenz 1969), so the strength is a number without units that means the same in every scale, and
the state itself says where on the attractor the noise is large. Without a key, or with these strengths at zero, the
model is the deterministic one.
"""
from __future__ import annotations

import datetime as dt

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import filtering, primitive_equations, scales, spherical_harmonic, vertical_interpolation

from ncore.chaos import era5
from ncore.chaos.era5 import GRAVITY, R_DRY, Globe
from ncore.chaos.models.sphere import Sphere, SphereParams
from ncore.chaos.scales import Scales
from ncore.chaos.spectral import Grid

TRACK_BANDS = ((0, 4), (5, 10), (11, 10**6))  # total wavenumbers of the planetary, the cyclone and the smaller waves

# name, scale of a unit action: K, K, share of the cooling of rising air, 1/day, 1/day, 1/day per km of mountain, share
# of the thermal relaxation rate; and of the noise terms: share of a full renewal at the turnover rate
NOISE = ("noise.cyclone", "noise.small")  # the scales of TRACK_BANDS after the first
TERMS = (("heat", 10.0), ("season", 10.0), ("moist", 0.5), ("drag.m", 0.5), ("drag.e", 0.5), ("drag.oro", 1.0), ("therm.m", 0.5), ("therm.e", 0.5),
         ("noise.cyclone", 0.5), ("noise.small", 0.5))


class Earth(Sphere):
    TERMS = TERMS
    needs_prev = True
    stochastic = True  # ``step`` takes a key
    noise_terms = NOISE

    def __init__(self, level, lat, zs, grid: str = "T21", layers: int = 8, dt_minutes: float = 30.0, step_hours: float = 24.0, by_scale: bool = True):
        """``level`` (Pa, top first), ``lat`` (radians, south first), ``zs`` ``[lon, lat]`` (the surface's geopotential,
        m^2/s^2): the levels, rows and orography of the reanalysis. Its longitudes must be the model's."""
        super().__init__(grid, layers, dt_minutes, step_hours)
        hz = self.coords.horizontal
        metre = float(self.specs.nondimensionalize(1.0 * scales.units.meter))
        self.Pa, self.step_days = self.p0 / 1.0e5, step_hours / 24.0
        self.level = np.asarray(level, np.float64)
        self.L = np.stack([np.interp(self.lat, np.asarray(lat), row) for row in np.eye(len(lat))]).astype(np.float32)  # x @ L: the data's rows -> the model's
        raw = (np.asarray(zs, np.float64) / GRAVITY) @ self.L
        self.oro = filtering.exponential_filter(hz, order=2)(hz.to_modal(jnp.asarray(raw * metre, jnp.float32)))
        self.h = np.asarray(hz.to_nodal(self.oro)) / metre  # metres: the mountains the model has
        self.dzs = (self.h - raw).astype(np.float32)  # how far its surface is above the analysed one
        self.primitive = primitive_equations.PrimitiveEquations(self.ref, self.oro, self.coords, self.specs)
        self.rough = (np.clip(self.h, 0.0, None) / 1000.0).astype(np.float32)[None]
        self.trop = (self.sigma > 0.25).astype(np.float32)[:, None, None]  # where water condenses
        self.p_read = self.sigma * 1.0e5  # the reading levels: the layers over a surface at 1000 hPa
        self.pc, self.pc_read = vertical_interpolation.PressureCoordinates(self.level), vertical_interpolation.PressureCoordinates(self.p_read)
        self._down = vertical_interpolation.vectorize_vertical_interpolation(vertical_interpolation.linear_interp_with_linear_extrap)
        self._flat = vertical_interpolation.vectorize_vertical_interpolation(vertical_interpolation.vertical_interpolation)
        self.globe = Globe(self.p_read, self.lat, hz.nodal_shape[0], orography=self.h, packets=by_scale)
        self.scales, self.band = (Scales(hz, self.globe.dm) if by_scale else None), None
        if by_scale:  # the track as the coefficients that the truncation keeps, and the scale of each
            m_mesh, l_mesh = (np.asarray(x).reshape(-1) for x in hz.modal_mesh)
            self.keep = np.nonzero((np.abs(m_mesh) <= l_mesh) & (l_mesh <= self.scales.top))[0]
            self.band = np.tile(np.stack([(l_mesh[self.keep] >= a) & (l_mesh[self.keep] <= b) for a, b in TRACK_BANDS]), (1, 2))
        self.w_sqrt = np.sqrt(self.globe.w_lat * len(self.lat)).astype(np.float32)
        # the noise: the eddies' coefficients (m != 0) of every total wavenumber, and the wavenumbers of each noise term
        m_mesh, l_mesh = (np.asarray(x) for x in hz.modal_mesh)
        self.l_axis = np.asarray(hz.modal_axes[1], np.float32)
        top = int(self.l_axis[-1]) - 1  # the last total wavenumber is cut by the grid's own operators
        eddies = (np.abs(m_mesh) <= l_mesh) & (m_mesh != 0) & (l_mesh <= top)
        self.eddies, self.eddies_n = eddies.astype(np.float32), np.maximum(eddies.sum(0), 1).astype(np.float32)
        self.noise_band = np.stack([(self.l_axis >= a) & (self.l_axis <= min(b, top)) for a, b in TRACK_BANDS[1:]]).astype(np.float32)  # [2, l]
        self.step_time = self.dt * self.substeps
        self.w500 = np.array([np.interp(5.0e4, self.p_read, e) for e in np.eye(layers)], np.float32)
        self.w850 = np.array([np.interp(8.5e4, self.p_read, e) for e in np.eye(layers)], np.float32)
        self.track_sd = np.ones(2, np.float32)  # set by ``bank``: the spread of the anomalies of the two maps

    # ---- the forcing: Held & Suarez' with a season and a drag over the mountains
    def forcing(self, state, p: SphereParams, a=None):
        hz, kappa = self.coords.horizontal, self.specs.kappa
        s = dict(zip(self.term_names, jnp.zeros(self.n_terms) if a is None else jnp.asarray(a) * self.term_scale))
        aux, u, v, T, ps = self._nodal(state)
        zm, ed = Grid.zonal, Grid.eddy
        kv_m, kv_e = (p.kf + s["drag.m"]) * self.per_day * self.bl, (p.kf + s["drag.e"]) * self.per_day * self.bl
        k_oro = s["drag.oro"] * self.per_day * self.bl * self.rough
        Fu, Fv = -kv_m * zm(u) - kv_e * ed(u) - k_oro * u, -kv_m * zm(v) - kv_e * ed(v) - k_oro * v
        pp = self.sigma[:, None, None] * ps / self.p0
        Teq = jnp.maximum(200.0 * self.K, pp**kappa * (315.0 * self.K - (p.dTy + s["heat"]) * self.K * self.sin_lat**2 - s["season"] * self.K * self.sin_lat
                                                       - 10.0 * self.K * jnp.log(pp) * self.cos_lat**2))
        kt = (p.ka + (p.ks - p.ka) * self.bl * self.cos_lat**4) * self.per_day
        Q = -kt * ((1.0 + s["therm.m"]) * zm(T - Teq) + (1.0 + s["therm.e"]) * ed(T - Teq))
        # omega (kappa T / p - dT/dp) is the adiabatic cooling of rising air; with p = sigma p_s it is w times ``stable``
        stable = jnp.maximum(kappa * T / self.sigma[:, None, None] - jnp.tensordot(self.ddsig, T, 1), 0.0)
        Q = Q - s["moist"] * jnp.minimum(self._omega(aux), 0.0) * stable * self.trop
        F = hz.to_modal(jnp.stack([Fu, Fv]) / self.cos_lat)
        tend = primitive_equations.State(vorticity=hz.curl_cos_lat((F[0], F[1])), divergence=hz.div_cos_lat((F[0], F[1])),
                                         temperature_variation=hz.to_modal(Q), log_surface_pressure=jnp.zeros_like(state.log_surface_pressure))
        return tend, (Fu, Fv, Q)

    # ---- the reanalysis and the model's state, read alike
    def on_layers(self, f: dict) -> dict:
        """A day of the reanalysis (u, v, T, optionally w = omega: ``[level, lon, lat]``, ps: ``[lon, lat]``, SI) on the
        model's rows and layers, with its truncation and over its mountains (the surface pressure moved hydrostatically
        to the model's smoothed orography)."""
        hz = self.coords.horizontal
        cut = lambda y: hz.to_nodal(hz.to_modal(y))  # noqa: E731
        g = {k: jnp.asarray(f[k]) @ self.L for k in ("u", "v", "T", "w") if k in f}
        ps = (jnp.asarray(f["ps"]) @ self.L) * jnp.exp(-GRAVITY * self.dzs / (R_DRY * g["T"][-1]))
        ps = jnp.exp(cut(jnp.log(ps)))
        s = vertical_interpolation.interp_pressure_to_sigma(g, self.pc, self.coords.vertical, ps[None], self._down)
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, *spherical_harmonic.uv_nodal_to_vor_div_modal(hz, s["u"], s["v"]))
        return {"u": u, "v": v, "T": cut(s["T"]), "ps": ps, **({"w": cut(s["w"])} if "w" in s else {})}

    def from_data(self, f: dict):
        """The model's state of a day of the reanalysis."""
        hz, s = self.coords.horizontal, self.on_layers(f)
        vor, div = spherical_harmonic.uv_nodal_to_vor_div_modal(hz, s["u"] * self.ms, s["v"] * self.ms)
        return primitive_equations.State(vorticity=vor, divergence=div, temperature_variation=hz.to_modal(s["T"] * self.K - self.ref[:, None, None]),
                                         log_surface_pressure=hz.to_modal(jnp.log(s["ps"] * self.Pa))[None])

    def _levels(self, s: dict) -> dict:
        f = vertical_interpolation.interp_sigma_to_pressure({k: s[k] for k in ("u", "v", "T", "w")}, self.pc_read, self.coords.vertical, s["ps"][None], self._flat)
        return {**f, "ps": s["ps"]}

    def common(self, f: dict) -> dict:
        """A day of the reanalysis as ``read`` gives a state of the model: on the reading levels."""
        return self._levels(self.on_layers(f))

    def read(self, x) -> dict:
        """The state as the reanalysis is read: u, v (m/s), T (K), w = omega (Pa/s) ``[level, lon, lat]``, ps (Pa)."""
        aux, u, v, T, ps = self._nodal(x)
        sp = ps[0] / self.Pa
        return self._levels(dict(u=u / self.ms, v=v / self.ms, T=T / self.K, w=self._omega(aux) * (self.day / 86400.0) * sp, ps=sp))

    def features(self, f: dict, prev: dict | None = None) -> dict:
        """The parts of the reward from fields on the reading levels (a state of the model or a day of the data)."""
        b = self.globe.blocks(f, prev, self.step_days)
        return b if self.scales is None else {**b, "scale": self.scales.block(f)}

    def blocks(self, x, p=None, a=None, prev=None):
        return self.features(self.read(x), None if prev is None else self.read(prev))

    def maps(self, f: dict):
        """The two maps the short-term attractor is measured in: the meridional wind at 500 hPa, the temperature at 850."""
        return jnp.tensordot(self.w500, f["v"], 1), jnp.tensordot(self.w850, f["T"], 1)

    def tracked(self, f: dict):
        """The two maps as the track keeps them: their spherical-harmonic coefficients (with ``by_scale``) or as they are."""
        hz = self.coords.horizontal
        return tuple(hz.to_modal(x).reshape(-1)[self.keep] for x in self.maps(f)) if self.scales is not None else self.maps(f)

    def track(self, x, p=None):
        v, T = self.tracked(self.read(x))
        w = 1.0 if self.scales is not None else self.w_sqrt
        return jnp.concatenate([(v / self.track_sd[0] * w).reshape(-1), (T / self.track_sd[1] * w).reshape(-1)])

    def _with(self, x, vorticity):
        return primitive_equations.State(vorticity=vorticity, divergence=x.divergence, temperature_variation=x.temperature_variation,
                                         log_surface_pressure=x.log_surface_pressure)

    # ---- the scales that are forgotten within a step, as a noise
    def turnover(self, vorticity):
        """``[l]`` how fast the eddies of every total wavenumber turn over, per unit of the model's time: sqrt(l^3 K(l)) / a
        as ``scales.Scales.turnover``, from the vertical-mean vorticity ``[layer, m, l]`` of the state itself."""
        z = (jnp.tensordot(self.dsig, vorticity, 1) ** 2 * self.eddies).sum(0) / (4.0 * np.pi)  # the eddies' mean square vorticity at every l
        return jnp.sqrt(0.5 * z * self.l_axis**2 / (self.l_axis + 1.0) + 1e-30)

    def kick(self, key, x, a):
        """Renew a part of every eddy of the noise terms' scales, as the Langevin model of a turbulence does (an
        Ornstein-Uhlenbeck step: Pope 2000 ch. 12): a coefficient c of total wavenumber l becomes

            keep c + sqrt(1 - keep^2) size xi,     keep = exp(-strength^2 x turnover rate of l x step)

        with ``size`` the root-mean-square coefficient of that wavenumber in the layer and xi a standard normal number,
        the same in every layer (an eddy is one column). What the eddy forgets and what is put in its place have the
        same energy on average, so the noise makes no energy. ``a``: the strengths of all terms; a noise has no
        negative strength. With the strength 1 an eddy is forgotten in its own turnover time; for a small strength the
        random part is the strength times sqrt(2 x turnover rate x step) of the eddy's size."""
        s = jnp.asarray(a) * self.term_scale
        strength = jax.nn.relu(jnp.stack([s[self.term_names.index(n)] for n in NOISE]))
        vor = x.vorticity
        size = jnp.sqrt((vor**2 * self.eddies).sum(-2) / self.eddies_n)  # [layer, l]
        keep = jnp.exp(-((strength @ self.noise_band) ** 2) * self.turnover(vor) * self.step_time)  # [l]
        new = jnp.sqrt(jnp.maximum(1.0 - keep**2, 0.0))
        xi = jax.random.normal(key, vor.shape[-2:])
        return self._with(x, vor + self.eddies * ((keep - 1.0) * vor + (new * size)[:, None, :] * xi))

    def step(self, x, p, a=None, key=None):
        """One step of the model; with a ``key`` the noise terms act first (``kick``)."""
        return super().step(x if key is None or a is None else self.kick(key, x, a), p, a)

    def perturb(self, key, x, size):
        """Add a random large-scale rotational wind (total wavenumbers 1-6, the same in every layer) that moves the
        track by ``size``: the uncertainty of an analysis."""
        hz = self.coords.horizontal
        dvor = hz.laplacian(hz.to_modal(jax.random.normal(key, hz.nodal_shape)) * self.large)[None] * jnp.ones((len(self.sigma), 1, 1))
        moved = jnp.sqrt(((self.track(self._with(x, x.vorticity + dvor)) - self.track(x)) ** 2).mean())  # the track is linear in the vorticity
        return self._with(x, x.vorticity + dvor * size / moved)


def series(model: Earth, data: dict, batch: int = 32):
    """Every state of the data (after the first) read as the model is read: the reward's features (from the state and
    the one before), the track's two maps, the model's state, and with ``by_scale`` the spectrum by total wavenumber
    (all of it and its zonal part). ``data`` = {u, v, T, w: [N, level, lon, lat], ps: [N, lon, lat]}."""
    dev = {k: jnp.asarray(data[k]) for k in ("u", "v", "T", "w", "ps")}
    pick = lambda i: {k: dev[k][i] for k in dev}  # noqa: E731

    def one(i):
        f, prev = model.common(pick(i)), model.common(pick(i - 1))
        spectrum = None if model.scales is None else model.scales.spectrum(model.scales.barotropic(f))
        return model.features(f, prev), model.tracked(f), model.from_data(pick(i)), spectrum

    return jax.jit(lambda idx: jax.lax.map(one, idx, batch_size=batch))(jnp.arange(1, dev["u"].shape[0]))


def band_turnover(model: Earth, k_eddy):
    """``[B]`` how fast the eddies of every scale of the track turn over (per day), from their mean spectrum ``[L]``."""
    rate, l = model.scales.turnover(k_eddy), model.scales.l
    return np.array([(rate * k_eddy)[(l >= a) & (l <= b)].sum() / max(k_eddy[(l >= a) & (l <= b)].sum(), 1e-12) for a, b in TRACK_BANDS])


def bank(model: Earth, data: dict, start: dt.date, horizon: int = 16, ema_steps: int = 8, eps: float = 0.05, batch: int = 32, **analogues):
    """The environment's bank from daily fields of the reanalysis, ``data`` = {u, v, T, w: [N, level, lon, lat], ps:
    [N, lon, lat]} from the day ``start``: the model's state of every day (where episodes start), and the attractor of
    the data read as the model is read. Sets the model's ``track_sd``. Returns the attractor and the report."""
    n = data["u"].shape[0]
    feats, maps, states, spectrum = series(model, data, batch)
    k_eddy = None if spectrum is None else np.asarray(spectrum[0] - spectrum[1]).mean(0)
    turnover = None if spectrum is None else band_turnover(model, k_eddy)
    att, report = era5.attractor_from(feats, list(maps), era5.day_of_year(start, n)[1:], None if model.scales is not None else model.globe.w_lat,
                                      horizon, ema_steps, eps, states, band=model.band, turnover=turnover, **analogues)
    if spectrum is not None:
        report.update(k_eddy=k_eddy, turnover=turnover)
    model.track_sd = report["track_sd"]
    return att, report


def load(data: str):
    """Daily fields written by ``scripts/chaos/era5_fetch.py``: the arrays (memory-mapped) and ``meta.json``."""
    import json
    import os
    meta = json.load(open(os.path.join(data, "meta.json")))
    return {k: np.load(os.path.join(data, k + ".npy"), mmap_mode="r") for k in ("u", "v", "T", "w", "ps", "zs")}, meta


def make_task(data: str, grid: str = "T21", layers: int = 8, horizon: int = 16, days: int = 0, by_scale: bool = True, **kw):
    """Stage 2 against the reanalysis in the directory ``data``: the dry core with Held & Suarez' forcing is corrected,
    ERA5 is the bank, the trajectory and the attractor. ``days``: use only the first so many days. ``by_scale``: read
    the state by total wavenumber as well (see the top of this file)."""
    from ncore.chaos.tasks import Task
    fields, meta = load(data)
    if days:
        fields = {k: (v if k == "zs" else v[:days]) for k, v in fields.items()}
    m = Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), fields["zs"], grid, layers, by_scale=by_scale)
    att, report = bank(m, fields, dt.date.fromisoformat(meta["start"]), horizon, **kw)
    # the agent's terms are the deterministic ones; the noise terms are for an ensemble (``env.EnsembleEnv``)
    return Task(m, None, SphereParams(), tuple(t for t in m.term_names if t not in NOISE), {}, horizon, {}, att, report, dict(clip=5.0))
