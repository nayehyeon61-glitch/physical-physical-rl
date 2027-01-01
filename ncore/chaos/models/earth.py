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
physics (``era5.Globe``). That includes the vertical velocity: a day of the bank is read as the model's state of that
day, omega from the continuity equation (``series`` with ``alike``, the default). The first runs took the analysed omega
for the data. Then the same day of ERA5 read as a state of the model had an eddy conversion 1.8 and a
production of entropy 2.8 spreads of the climate below the attractor's: a perfect forecast was outside the region of
the reward. The numbers of the cycle are therefore those of the winds the model keeps; the analysed conversion of eddy
available into eddy kinetic energy is larger by half (``common`` reads it).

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

import copy
import datetime as dt
import os
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import filtering, primitive_equations, scales, spherical_harmonic, vertical_interpolation

from ncore.chaos import era5
from ncore.chaos import rain as raining
from ncore.chaos.attractor import renewed, root
from ncore.chaos.era5 import GRAVITY, R_DRY, Globe
from ncore.chaos.models.sphere import Sphere
from ncore.chaos.residual import LAW, Corrected, harmonics
from ncore.chaos.scales import Scales
from ncore.chaos.spectral import Grid


class EarthParams(NamedTuple):
    """Held & Suarez' parameters (``models.sphere.SphereParams``), and what the errors learnt from the reanalysis need."""
    dTy: float = 60.0
    kf: float = 1.0
    ka: float = 1.0 / 40.0
    ks: float = 1.0 / 4.0
    context: Any = None  # the time of the year (sin, cos), which the environment tells at every step
    actor: Any = None  # the weights of the column's mean net, if an agent has made them its own (``apg``)
    hour: Any = 0  # the hour of the day (UTC) at which a march begins, for a physics of an hour (``ncore.chaos.hourly``)


TRACK_BANDS = ((0, 4), (5, 10), (11, 10**6))  # total wavenumbers of the planetary, the cyclone and the smaller waves

# name, scale of a unit action: K, K, share of the cooling of rising air, 1/day, 1/day, 1/day per km of mountain, share
# of the thermal relaxation rate; and of the noise terms: share of a full renewal at the turnover rate
NOISE = ("noise.cyclone", "noise.small")  # the scales of TRACK_BANDS after the first
TERMS = (("heat", 10.0), ("season", 10.0), ("moist", 0.5), ("drag.m", 0.5), ("drag.e", 0.5), ("drag.oro", 1.0), ("therm.m", 0.5), ("therm.e", 0.5),
         ("noise.cyclone", 0.5), ("noise.small", 0.5)) + LAW


class Earth(Corrected, Sphere):
    TERMS = TERMS
    needs_prev = True
    stochastic = True  # ``step`` takes a key
    alike = True  # the bank's days are read as the model's states are; False: with the analysed omega (the first runs)
    given = None  # a ``Residual`` whose season's part belongs to the given equations (``GlobeOps.finish``)
    rain = None  # the law of the rain that the grid does not see (``ncore.chaos.rain``), if it is known: birth.heat needs it
    physics = False  # and with it the part that the state foretells: the given equations are then P(x) + N(x), as NeuralGCM's are
    interrupted = None  # a physics of the hour (``ncore.chaos.hourly.Hourly``) for a core whose errors of a day are still to be learnt

    @property
    def hourly(self):
        """What is added to the equations every hour. The errors of a day (``residual``, ``given``) were learnt on a core that has it and are nothing without it: they bring it along."""
        errors = self.given if self.residual is None else self.residual
        return self.interrupted if errors is None else errors.hourly

    def __init__(self, level, lat, zs, grid: str = "T21", layers: int = 8, dt_minutes: float = 30.0, step_hours: float = 24.0, by_scale: bool = True):
        """``level`` (Pa, top first), ``lat`` (radians, south first), ``zs`` ``[lon, lat]`` (the surface's geopotential,
        m^2/s^2): the levels, rows and orography of the reanalysis. Its longitudes must be the model's."""
        super().__init__(grid, layers, dt_minutes, step_hours)
        hz = self.coords.horizontal
        metre = float(self.specs.nondimensionalize(1.0 * scales.units.meter))
        self.Pa, self.step_days = self.p0 / 1.0e5, step_hours / 24.0
        self.level = np.asarray(level, np.float64)
        self.L = np.stack([np.interp(self.lat, np.asarray(lat), row) for row in np.eye(len(lat))]).astype(np.float32)  # x @ L: the data's rows -> the model's
        self.metre, self.surface = metre, (np.asarray(zs, np.float64) / GRAVITY) @ self.L  # metres: the analysed surface
        self.over(filtering.exponential_filter(hz, order=2)(hz.to_modal(jnp.asarray(self.surface * metre, jnp.float32))))
        self.trop = (self.sigma > 0.25).astype(np.float32)[:, None, None]  # where water condenses
        self.p_read = self.sigma * 1.0e5  # the reading levels: the layers over a surface at 1000 hPa
        self.pc, self.pc_read = vertical_interpolation.PressureCoordinates(self.level), vertical_interpolation.PressureCoordinates(self.p_read)
        self._down = vertical_interpolation.vectorize_vertical_interpolation(vertical_interpolation.linear_interp_with_linear_extrap)
        self._flat = vertical_interpolation.vectorize_vertical_interpolation(vertical_interpolation.vertical_interpolation)
        self.globe = Globe(self.p_read, self.lat, hz.nodal_shape[0], orography=self.h, packets=by_scale)
        self.scales, self.band = (Scales(hz, self.globe.dm, held=self.held) if by_scale else None), None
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
        self.kept = np.nonzero(((np.abs(m_mesh) <= l_mesh) & (l_mesh <= top)).reshape(-1))[0]
        # of every number of ``flat``: its total wavenumber, its variable and layer, and its weight in the total energy
        # (m^2/s^2: winds from vorticity and divergence, cp T^2 / T_ref and R T_ref (ln p_s)^2, all over 2)
        self.wavenumber = np.tile(l_mesh.reshape(-1)[self.kept], 3 * layers + 1)
        self.mode_of = np.abs(m_mesh.reshape(-1)[self.kept])  # the zonal wavenumber of one layer's numbers
        self.zonal = np.tile(m_mesh.reshape(-1)[self.kept], 3 * layers + 1).astype(int)  # and of every number, below 0 for the sines
        self.part = np.repeat(np.arange(3 * layers + 1), self.kept.size)
        el, t_ref, R = np.maximum(l_mesh.reshape(-1)[self.kept], 1.0), float(np.mean(self.ref)), float(self.specs.R)
        wind = np.sqrt(self.dsig)[:, None] / np.sqrt(el * (el + 1.0))[None]
        heat = np.sqrt(self.dsig * R / self.specs.kappa / t_ref)[:, None] * np.ones_like(wind)
        self.weight = np.concatenate([wind, wind, heat, np.sqrt(R * t_ref) * np.ones((1, el.size))]).reshape(-1) / np.sqrt(8.0 * np.pi) / self.ms
        # and of every column: the energy of 1 m/s, 1 K and 1 of ln p_s, and the share of the globe it stands for
        cp_t, r_t = R / self.specs.kappa / t_ref * (self.K / self.ms) ** 2, R * t_ref / self.ms**2
        self.channel_weight = 0.5 * np.concatenate([self.dsig, self.dsig, self.dsig * cp_t, [r_t]])
        nlon, w = hz.nodal_shape[0], np.asarray(self.globe.w_lat, np.float64)
        self.area = np.tile(w / w.sum() / nlon, nlon)
        self.side = np.where(np.asarray(self.lat) >= 0, 1.0, -1.0).astype(np.float32)  # ``column``: the south is read in the mirror
        self.mirror_v = np.ones((3 * layers + 1, self.area.size), np.float32)  # what takes the fields of ``to_grid`` out of the mirror, and back into it
        self.mirror_v[layers:2 * layers] = np.tile(self.side, nlon)
        self.w500 = np.array([np.interp(5.0e4, self.p_read, e) for e in np.eye(layers)], np.float32)
        self.w850 = np.array([np.interp(8.5e4, self.p_read, e) for e in np.eye(layers)], np.float32)
        self.track_sd = np.ones(2, np.float32)  # set by ``bank``: the spread of the anomalies of the two maps

    def over(self, oro):
        """Puts these mountains (``[m, l]``, in the core's units) under the equations: its own, or those of a finer model as far as this grid holds them. The attractor's readings
        (``globe``) keep the ones they were made with."""
        self.oro = jnp.asarray(oro)
        self.h = np.asarray(self.coords.horizontal.to_nodal(self.oro)) / self.metre  # metres: the mountains the model has
        self.dzs = (self.h - self.surface).astype(np.float32)  # how far its surface is above the analysed one
        self.rough = (np.clip(self.h, 0.0, None) / 1000.0).astype(np.float32)[None]
        self.primitive = primitive_equations.PrimitiveEquations(self.ref, self.oro, self.coords, self.specs)
        if self.beyond is not None:
            self.beyond.over(self._ground())

    def _ground(self):
        """The mountains for the finer grid of :meth:`follow`: this grid's own, and beyond it those that came with the hidden waves (:meth:`hold`)."""
        return self._raise(self.oro) + (0.0 if self.unseen is None else self.unseen["oro"])

    def follow(self, grid: str = "T31", drain: float = 0.7, dt_minutes: float = 30.0):
        """The waves just beyond this grid live by the equations themselves. A step (a day) begins without them; they come out of the waves of this grid, are carried, turned and fed by them
        on the finer ``grid``, act back, and are forgotten when the step ends:

            C(X, t) = P_<[F(X + h) - F(X)],    dh/dt = P_>F(X + h) - drain S(t) (n / n_h)^8 h,    h = 0 at the beginning of a step.

        This is the memory of what the flow sends beyond the grid with an equation of its own (as the finite memories of Stinis and of Parish & Duraisamy have one). ``cut(lives=..)``, stage 1's
        back.2, is its first term, in which the hidden waves stand where they were made for a time that is given; on the globe the winds have carried them away by then. There is no constant
        in it but the deaths at the end of the finer grid, which are those of ``cut``. It costs a step of the finer grid. Beside it the core has no deaths of its own: they come about."""
        c = self._between(grid)
        lat, oro = np.arcsin(np.asarray(c.horizontal.nodal_axes[1])), self._ground()
        self.beyond = Earth(self.level, lat, np.asarray(c.horizontal.to_nodal(oro)) / self.metre * GRAVITY, grid, len(self.sigma), dt_minutes, 24.0 * self.step_days, by_scale=False)
        self.beyond.over(oro)
        self.beyond.cut(drain)

    unseen = None  # {"h": states [J, ..], "context": [J, 2], "oro": mountains, "mean": state}: what the attractor and the ground hold on the waves that this grid cannot hold
    begun = None  # {"h", "context"}: the same of the days that the runs begin with, where these waves are known
    near = 24  # so many days of the attractor, those nearest in the time of the year, are drawn from

    def _hidden(self, file):
        f = np.load(file)
        self._between(str(f["grid"]))
        h = primitive_equations.State(**{k: jnp.asarray(f[k]) for k in WAVE})
        if h.vorticity.shape[-2:] != self._raise(self.oro).shape[-2:]:
            raise ValueError("the hidden waves are of another grid")
        return f, dict(h=h, context=jnp.asarray(f["context"], jnp.float32))

    def hold(self, file, begun=None):
        """Reads the waves beyond the grid on days of the attractor (``scripts/chaos/finer.py hidden``): with them (and a term beyond.kept) a run of a core that follows them (:meth:`follow`, after
        this) begins, and it keeps them from step to step. Their pressure and temperature stand over the mountains of the same scales; over smoother ones every run would begin out of balance, so
        the finer grid gets these mountains. ``begun``: a file with what the days themselves held there from which the runs begin."""
        f, days = self._hidden(file)
        high = jnp.asarray(f["mountains"], jnp.float32)
        self.unseen = dict(days, oro=high - self._raise(self._lower(high)), mean=jax.tree.map(lambda v: v.mean(0), days["h"]))
        self.begun = None if begun is None else self._hidden(begun)[1]

    def nothing(self):
        return jax.tree.map(lambda v: jnp.zeros_like(v[0]), self.unseen["h"])

    @staticmethod
    def _one(key, days, near, p):
        there, J = days["context"], days["context"].shape[0]
        far = jnp.zeros(J) if getattr(p, "context", None) is None else ((there - jnp.asarray(p.context)) ** 2).sum(-1)
        i = jnp.argsort(far)[jax.random.randint(key, (), 0, min(near, J))]
        return jax.tree.map(lambda v: v[i], days["h"])

    def draw(self, key, p):
        """The hidden waves of a day of the attractor near the time of the year of ``p``."""
        return self._one(key, self.unseen, self.near, p)

    def first(self, key, p, which=None):
        """The hidden waves that a run begins with: those of its own first day, which is the number ``which`` of the days of ``begun`` or, if that is not told (-1), the one nearest in the time of
        the year; or if no such days are known a draw."""
        if self.begun is None:
            return self.draw(key, p)
        near = self._one(key, self.begun, 1, p)
        return near if which is None else jax.tree.map(lambda v, w: jnp.where(which >= 0, v[jnp.maximum(which, 0)], w), self.begun["h"], near)

    def renew(self, key, h, keep, p):
        """The hidden waves ``h`` after a part of them has died and others of the attractor have been born in their place: what departs from the mean (which the mountains hold in its place) goes on
        with a factor, and the new part has the energy that is lost. The factor is ``keep`` at the edge n_c of the grid and keep^((n / n_c)^2.9) at a wave n: in ERA5 the waves are renewed at the
        rate -2 ln(keep) (n / n_c)^2.9, one law inside and beyond the grid, with keep = .77 for a day (turn 46 of the loop)."""
        l = np.arange(h.vorticity.shape[-1]) / (self.l_axis[-1] - 1.0)
        return jax.tree.map(lambda u, m, w: renewed(u, m, w, keep, l), h, self.unseen["mean"], self.draw(key, p))

    @property
    def noise_terms(self):
        """The terms that need a ``key``: the renewal of the eddies, or in its place the learnt density of the errors."""
        return NOISE if self.residual is None else tuple(n for n, _ in LAW if n.startswith("err.noise"))

    # ---- the forcing: Held & Suarez' with a season and a drag over the mountains
    def forcing(self, state, p: EarthParams, a=None):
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

    # ---- a state as a vector: the coefficients the truncation keeps (``ncore.chaos.residual``)
    def flat(self, x):
        """``[D]`` vorticity, divergence, temperature of every layer and ln p_s, the coefficients |m| <= l <= top."""
        parts = (x.vorticity, x.divergence, x.temperature_variation, x.log_surface_pressure)
        return jnp.concatenate([v.reshape(v.shape[0], -1)[:, self.kept].reshape(-1) for v in parts])

    def unflat(self, v):
        """The state with these coefficients and no others."""
        K, k, shape = len(self.sigma), self.kept.size, self.coords.horizontal.modal_shape
        full = jnp.zeros((3 * K + 1, shape[0] * shape[1])).at[:, self.kept].set(jnp.asarray(v).reshape(3 * K + 1, k)).reshape((3 * K + 1,) + shape)
        return primitive_equations.State(vorticity=full[:K], divergence=full[K:2 * K], temperature_variation=full[2 * K:3 * K], log_surface_pressure=full[3 * K:])

    # ---- the globe as columns of air (``ncore.chaos.local``)
    def to_grid(self, v):
        """``[C, P]`` a vector of ``flat`` (a state or a difference of two) as fields: u, v (m/s) and T (K) of every
        layer and ln p_s. The southern hemisphere is given in the mirror (v changes its sign), as in ``column``."""
        hz, x = self.coords.horizontal, self.unflat(v)
        u, w = spherical_harmonic.vor_div_to_uv_nodal(hz, x.vorticity, x.divergence)
        f = jnp.concatenate([u / self.ms, w / self.ms * self.side, hz.to_nodal(x.temperature_variation) / self.K, hz.to_nodal(x.log_surface_pressure)])
        return f.reshape(f.shape[0], -1)

    @property
    def ground(self):
        """``[3, lon, lat]`` what does not change from day to day: the sine and the cosine of the latitude and the mountains (``ncore.chaos.wide``)."""
        shape = self.coords.horizontal.nodal_shape
        return np.stack([np.broadcast_to(np.asarray(v, np.float32), shape) for v in (self.sin_lat, self.cos_lat, self.rough[0])])

    def on_map(self, v):
        """``[5 K + 1, lon, lat]`` a vector of ``flat`` as maps, not in the mirror: u, v (m/s), T (K), vorticity and divergence (in the model's units) of every layer and ln p_s."""
        hz, x = self.coords.horizontal, self.unflat(v)
        u, w = spherical_harmonic.vor_div_to_uv_nodal(hz, x.vorticity, x.divergence)
        return jnp.concatenate([u / self.ms, w / self.ms, hz.to_nodal(x.temperature_variation) / self.K, hz.to_nodal(x.vorticity), hz.to_nodal(x.divergence),
                                hz.to_nodal(x.log_surface_pressure)])

    def from_grid(self, f):
        """The vector of ``flat`` of the fields of ``to_grid``."""
        hz, K = self.coords.horizontal, len(self.sigma)
        f = f.reshape((3 * K + 1,) + hz.nodal_shape)
        vor, div = spherical_harmonic.uv_nodal_to_vor_div_modal(hz, f[:K] * self.ms, f[K:2 * K] * self.side * self.ms)
        return self.flat(primitive_equations.State(vorticity=vor, divergence=div, temperature_variation=hz.to_modal(f[2 * K:3 * K] * self.K),
                                                   log_surface_pressure=hz.to_modal(f[3 * K:])))

    def column(self, x, context=None):
        """``[P, F]`` what tells the weather of every column: u, v, T, its horizontal gradient, vorticity and divergence
        of every layer, ln p_s, the mountains, the latitude and the season. The equations are the same in the mirror
        of the equator, so a southern column is read as a northern one half a year later: two hemispheres of examples."""
        hz, m, sec = self.coords.horizontal, self.side, self.day / 86400.0
        aux, u, v, T, ps = self._nodal(x)
        gx, gy = hz.cos_lat_grad(x.temperature_variation)
        flat2 = lambda y: jnp.broadcast_to(y, hz.nodal_shape)[None]  # noqa: E731
        ctx = jnp.zeros(2) if context is None else jnp.asarray(context)
        f = [u / self.ms / 10.0, v / self.ms / 10.0 * m, T / self.K / 30.0, hz.to_nodal(gx) / self.cos_lat / self.K / 30.0, hz.to_nodal(gy) / self.cos_lat / self.K / 30.0 * m,
             aux.vorticity * sec * 1.0e5 * m / 3.0, aux.divergence * sec * 1.0e5, jnp.log(ps / self.Pa / 1.0e5) * 10.0, flat2(self.rough[0]),
             flat2(jnp.abs(self.sin_lat)), flat2(self.cos_lat), flat2(ctx[0] * m), flat2(ctx[1] * m)]
        return jnp.concatenate([jnp.asarray(y).reshape((-1, self.area.size)) for y in f]).T

    def _levels(self, s: dict) -> dict:
        f = vertical_interpolation.interp_sigma_to_pressure({k: s[k] for k in ("u", "v", "T", "w")}, self.pc_read, self.coords.vertical, s["ps"][None], self._flat)
        return {**f, "ps": s["ps"]}

    def common(self, f: dict) -> dict:
        """A day of the reanalysis as ``read`` gives a state of the model: on the reading levels."""
        return self._levels(self.on_layers(f))

    def rising(self, aux):
        """omega / p_s on the layers as ``_omega``, with the convergence of the whole column taken out of every layer. In
        the atmosphere the winds of a column bring as much air as they take away but for a hundredth; those of an
        analysis on 13 levels do not, and the error grows in omega from the top to the ground. Without the column's part
        omega of an analysed state goes with the analysed omega at 0.81-0.87 between 300 and 800 hPa, with it
        at 0.37-0.73. The omega of a state that the model has made is changed by its surface pressure's tendency only."""
        ds = self.dsig[:, None, None]
        conv = aux.divergence + aux.u_dot_grad_log_sp
        down = -jnp.cumsum((conv - (conv * ds).sum(0)) * ds, 0)  # d(sigma)/dt at the lower boundary of every layer
        return self.sigma[:, None, None] * aux.u_dot_grad_log_sp + 0.5 * (down + jnp.concatenate([jnp.zeros_like(down[:1]), down[:-1]]))

    def condensing(self, x):
        """``[lon, lat]`` mm a day that would condense in the rising air of the state ``x`` if all of it were saturated."""
        aux, _, _, T, ps = self._nodal(x)
        ps = ps[0] / self.Pa
        return raining.condensed(T / self.K, self.rising(aux) * (self.day / 86400.0) * ps, self.sigma[:, None, None] * ps, self.dsig[:, None, None] * ps)

    def read(self, x) -> dict:
        """The state as the reanalysis is read: u, v (m/s), T (K), w = omega (Pa/s) ``[level, lon, lat]``, ps (Pa)."""
        aux, u, v, T, ps = self._nodal(x)
        sp, w = ps[0] / self.Pa, self.rising(aux) if self.alike else self._omega(aux)
        return self._levels(dict(u=u / self.ms, v=v / self.ms, T=T / self.K, w=w * (self.day / 86400.0) * sp, ps=sp))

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
        size = root((vor**2 * self.eddies).sum(-2) / self.eddies_n)  # [layer, l]; 0 where a wavenumber has no eddies
        keep = jnp.exp(-((strength @ self.noise_band) ** 2) * self.turnover(vor) * self.step_time)  # [l]
        new = root(1.0 - keep**2)
        xi = jax.random.normal(key, vor.shape[-2:])
        return self._with(x, vor + self.eddies * ((keep - 1.0) * vor + (new * size)[:, None, :] * xi))

    def turns(self, x):
        """``[l]`` how often the eddies of every total wavenumber that ``flat`` keeps turn over in a step."""
        return self.turnover(x.vorticity)[: self.wavenumber.max() + 1] * self.step_time

    def step(self, x, p, a=None, key=None):
        """One step of the model; with a ``key`` the noise terms act first (``kick``). With a ``residual`` the errors
        learnt from the data are made good at its end (``residual.Corrected``)."""
        y = super().step(x if key is None or a is None else self.kick(key, x, a), p, a)
        return y if self.residual is None else self.make_good(y, p.context, a, None if key is None else jax.random.fold_in(key, 1), p.actor, x)

    def step_with(self, x, h, p, a=None, key=None):
        """:meth:`step` of a core that follows the waves beyond the grid, from a state that holds the waves ``h`` there: the state a step later, and its own waves beyond the grid."""
        full = self.march(jax.tree.map(jnp.add, self.lift(x if key is None or a is None else self.kick(key, x, a)), h), p, a, self.substeps)
        y = self.resolved(full)
        h = self.put_right(full, jax.tree.map(jnp.subtract, full, self.lift(y)), p, self.residual)
        return y if self.residual is None else self.make_good(y, p.context, a, None if key is None else jax.random.fold_in(key, 1), p.actor, x), h

    def put_right(self, full, h, p, errors=None):
        """The waves ``h`` that the grid cannot hold at the end of a step, whose whole state is ``full``, with what the learnt ``errors`` (``Residual.far``) foretell of theirs added."""
        far = None if errors is None else errors.far
        return h if far is None else jax.tree.map(jnp.add, h, self.beyond.unflat(far(self.beyond.flat(full), p.context)))

    def perturb(self, key, x, size):
        """Add a random large-scale rotational wind (total wavenumbers 1-6, the same in every layer) that moves the
        track by ``size``: the uncertainty of an analysis."""
        hz = self.coords.horizontal
        dvor = hz.laplacian(hz.to_modal(jax.random.normal(key, hz.nodal_shape)) * self.large)[None] * jnp.ones((len(self.sigma), 1, 1))
        moved = jnp.sqrt(((self.track(self._with(x, x.vorticity + dvor)) - self.track(x)) ** 2).mean())  # the track is linear in the vorticity
        return self._with(x, x.vorticity + dvor * size / moved)


WAVE = ("vorticity", "divergence", "temperature_variation", "log_surface_pressure")


class GlobeOps:
    """What the terms of ``ncore.chaos.equation`` are made of, for a state of ``Earth``: the equations of the vorticity ("z") and of
    the temperature ("T") on every layer, with the same terms as in the box of stage 1. Lengths are in radii of the earth; the
    smallest scale the grid resolves is pi / l_max. The rates are read layer by layer."""

    def __init__(self, model: Earth, every: int):
        self.m, self.hz, self.every = model, model.coords.horizontal, int(every)
        self.k_c = float(model.wavenumber.max())
        self.delta = np.pi / self.k_c
        self.mode, l = (np.abs(np.asarray(q)) for q in self.hz.modal_mesh)
        self.means = ((self.mode == 0) & (l > 0) & (l < l.max())).astype(np.float32)  # the zonal mean, without that of the globe
        self.w = np.asarray(model.w_lat, np.float32)
        n = self.hz.nodal_shape[0]
        self.im = 1j * np.arange(n // 2 + 1, dtype=np.float32)[:, None]
        self.n, self.tan, self.sec = n, (model.sin_lat / model.cos_lat).astype(np.float32), (1.0 / model.cos_lat).astype(np.float32)
        self.coriolis = (2.0 * float(model.specs.angular_velocity) * model.sin_lat).astype(np.float32)
        # the pressure force of every layer, Phi + R T_ref ln p_s, to the temperature of every layer and ln p_s: T = -(1/R) dP/d ln sigma
        # between the neighbours, and what the lowest layer's P holds beyond its own geopotential is the surface pressure's
        K, R, ln = len(model.sigma), float(model.specs.R), np.log(np.asarray(model.sigma, np.float64))
        lo, hi = np.maximum(np.arange(K) - 1, 0), np.minimum(np.arange(K) + 1, K - 1)
        T = (np.eye(K)[lo] - np.eye(K)[hi]) / (R * (ln[hi] - ln[lo]))[:, None]
        low = primitive_equations.get_geopotential_weights_sigma(model.coords.vertical, R)[-1]
        self.mass = np.concatenate([T, (np.eye(K)[-1:] - low[None] @ T) / (R * float(np.mean(model.ref)))]).astype(np.float32)  # [K + 1, K]

    def _dx(self, f):
        """The zonal derivative of a grid field."""
        return jnp.fft.irfft(self.im * jnp.fft.rfft(f, axis=-2), n=self.n, axis=-2) * self.sec

    def look(self, x):
        hz = self.hz
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, x.vorticity, x.divergence)
        z, d = hz.to_nodal(x.vorticity), hz.to_nodal(x.divergence)
        ux, vx = self._dx(u) - v * self.tan, self._dx(v) + u * self.tan  # the covariant derivatives; the others from the
        zero = jnp.zeros_like(u)  # vorticity vx - uy and the divergence ux + vy
        out = dict(u=u, v=v, ux=ux, uy=vx - z, vx=vx, vy=d - ux, uxx=zero, uxy=zero, uyy=zero, vxx=zero, vxy=zero, vyy=zero)
        for q, f in (("z", x.vorticity), ("T", x.temperature_variation)):
            gx, gy = hz.cos_lat_grad(f)
            out[q] = jnp.stack([hz.to_nodal(gx) * self.sec, hz.to_nodal(gy) * self.sec, hz.to_nodal(hz.laplacian(f)), zero, zero])
        return {**out, "zx": out["z"][0], "zy": out["z"][1]}

    def rms(self, f):
        return root((f**2 * self.w).sum(-1, keepdims=True).mean(-2, keepdims=True))

    def _state(self, z=None, T=None):
        shape = (len(self.m.sigma),) + self.hz.modal_shape
        zero = jnp.zeros(shape)
        return primitive_equations.State(vorticity=zero if z is None else z, divergence=zero, temperature_variation=zero if T is None else T,
                                         log_surface_pressure=jnp.zeros((1,) + self.hz.modal_shape))

    def push(self, F, H, G):
        hz, out = self.hz, {}
        for q in set(F) | set(H) | set(G):
            d = 0.0
            if q in F:
                f = hz.to_modal(F[q] * self.sec)
                d = d - hz.div_cos_lat((f[0], f[1]))
            if q in H:
                d = d - hz.laplacian(hz.to_modal(H[q]))
            if q in G:
                d = d + hz.to_modal(G[q])
            out[q] = hz.clip_wavenumbers(d) * (1.0 if q == "T" else (np.asarray(hz.modal_mesh[1]) > 0))
        return self._state(**out)

    def back(self, x, past, h, strain=None):
        """What the flow sends beyond the grid acts back (the same term as in the box, there with its derivation), here in all the variables of the state: ``Sphere.reply``, which takes its own
        strain, the rms vorticity of the whole atmosphere."""
        if not hasattr(self.m, "_finer"):
            self.m.see()
        return jax.tree.map(lambda v: h * v, self.m.reply(x, past))

    def friction(self, x, slow, fric):
        d = {}
        for (q, p), c in fric.items():
            a, s = ((v.vorticity if q == "z" else v.temperature_variation) for v in (x, slow))
            part = {"a": lambda: a, "s": lambda: s, "f": lambda: a - s, "m": lambda: a * (self.mode == 0), "e": lambda: a * (self.mode != 0)}[p]()
            d[q] = d.get(q, 0.0) - c * part
        return self._state(**d)

    held = None  # the turnover rates, if they are not to follow the flow (a constant epsilon, for comparison)
    # {"z": D, "T": D}: over which depth (in sigma) the random numbers of a field stay alike; left out: one eddy for the whole column in the
    # renewal, and a new stress in every layer
    depth = {}

    def noise(self, key, field: str, shape):
        """``[.., layer, x, y]`` random numbers of variance 1, alike in layers that lie close to each other: the correlation of two layers
        is exp(-|sigma - sigma'| / D). The errors of a day are far from being the same in a whole column (a quarter to a half of their
        energy is), and just as far from being new in every layer (neighbours correlate by 0.6 to 0.75). Eddies that are the same in all
        layers move the pressure fields too much and the temperature too little. The backscatter of ECMWF had the same fault and the
        same cure (Palmer et al. 2009, 5.2.2)."""
        new, D = jax.random.normal(key, shape), self.depth.get(field, 0.0)
        if not D:
            return new
        s = np.asarray(self.m.sigma)
        like = np.exp(-np.abs(s[:, None] - s[None]) / D).astype(np.float32)
        return jnp.einsum("ij,...jxy->...ixy", jnp.asarray(np.linalg.cholesky(like)), new)

    def eddies(self, key, field: str, shape):
        """``[layer, m, l]`` the random eddies of the renewal: ``noise``, or without a depth one for the whole column."""
        if not self.depth.get(field, 0.0):
            return jnp.broadcast_to(jax.random.normal(key, shape[-2:]), shape)
        return self.noise(key, field, shape)

    balanced = False  # True: eddies that die or are born take the temperature and the surface pressure with them that belong to their wind

    def carry(self, d):
        """The change ``d`` of the state with the temperature and the surface pressure that belong to its eddies' vorticity, in geostrophic
        and hydrostatic balance: lap P = div(f grad psi), dP/d ln sigma = -R T. The eddies of the air keep this balance (their temperature
        and the balanced one correlate by 0.8 to 0.97), and so do the errors of a day in part. An eddy of wind alone is torn apart by
        gravity waves, and it leaves the temperature as it was."""
        hz, m = self.hz, self.m
        gx, gy = hz.cos_lat_grad(hz.inverse_laplacian(d.vorticity * m.eddies))
        F = tuple(hz.to_modal(self.coriolis * self.sec**2 * hz.to_nodal(g)) for g in (gx, gy))
        P = hz.inverse_laplacian(hz.div_cos_lat(F))
        Y = jnp.einsum("ij,j...->i...", self.mass, P) * m.eddies
        return primitive_equations.State(vorticity=d.vorticity, divergence=d.divergence, temperature_variation=d.temperature_variation + Y[:-1],
                                         log_surface_pressure=d.log_surface_pressure + Y[-1:])

    def turn(self, x):
        """``[l]`` how fast the eddies of every wavenumber turn over now in the vertical mean, per unit of time: what makes epsilon a
        function of time."""
        return self.m.turnover(x.vorticity) if self.held is None else self.held

    kin = False  # True: the newborn eddies are mixtures of the living ones

    def born(self, key, field: str, f):
        """``[layer, m, l]`` newborn eddies with the energy that the eddies of ``f`` have in every layer and at every total wavenumber:
        random numbers of that size (``eddies``), or with ``kin`` a random mixture of the living eddies of the same wavenumber,
        sum_m' f(m', l) g(m', m, l) / sqrt(n). A mixture has the same energy and also the vertical structure of the eddies of the day,
        so that what is born is like what has died, and there is nothing to set."""
        m = self.m
        if self.kin:
            g = jax.random.normal(key, f.shape[-2:-1] + f.shape[-2:])
            return jnp.einsum("kal,aml->kml", f * m.eddies, g) / jnp.sqrt(jnp.asarray(m.eddies_n))
        size = root((f**2 * m.eddies).sum(-2) / m.eddies_n)
        return size[:, None, :] * self.eddies(key, field, f.shape)

    waves = None  # in degrees of latitude: the newborn eddies are the living waves with new phases, alike over this distance
    wide = 40.0  # the same distance for births without a death

    year = np.array([1.0, 0.0, 0.0], np.float32)  # (1, sin, cos) of the time of the year, once ``at`` is told the day
    still = now = None  # ``season``: the waves that stand still, for the times of the year and for the day at hand

    def births(self, depth=(0.0, 0.0), balanced=False, kin=False, waves=None, learnt=None):
        """Sets how the eddies of a renewal are born. ``learnt()``: the states and the times of the year of the days that ``season``
        learns from; ``waves`` and the births without a death need them."""
        self.depth, self.balanced, self.kin, self.waves = dict(zip("zT", depth)), balanced, kin, waves
        if learnt is not None:
            self.season(*learnt())
        return self

    def season(self, states, context):
        """Learns from the days ``states`` the mean state of every time of the year (``still``), and how much energy the eddies that
        depart from it have as a rule and how fast they turn over (``usual``). The waves of the mean state are held in their places
        by the mountains and the coasts, so chance does not shift them: with ``waves`` only what departs from them dies and is born.
        (The surface pressure is the clearest case, for its waves are above all the mountains themselves.)"""
        H = harmonics(context)
        W = jnp.linalg.solve(H.T @ H, H.T)
        self.still = primitive_equations.State(**{k: jnp.tensordot(W, getattr(states, k), 1) for k in WAVE})
        self.now = jax.tree.map(lambda v: v[0], self.still)  # the year's mean, until ``at`` is told the day

        def one(q):
            x, h = q
            e = self.alive(jax.tree.map(lambda v, u: v - jnp.tensordot(h, u, 1), x, self.still))
            return e, self.m.turnover(x.vorticity), self.pace_of(e)

        self.usual = jax.tree.map(lambda v: v.mean(0), jax.lax.map(one, (primitive_equations.State(**{k: getattr(states, k) for k in WAVE}), H), batch_size=64))

    def at(self, p):
        """These operators on the day of the year that ``p`` stands for."""
        if self.still is None:
            return self
        new, h = copy.copy(self), harmonics(p.context)
        new.now = jax.tree.map(lambda v: jnp.tensordot(h, v[:h.shape[0]], 1), self.still)
        new.year = jnp.concatenate([h, jnp.zeros(3 - h.shape[0])])
        return new

    # how whole waves are born beside the living ones, the ``FORMS`` of ncore.chaos.equation (numbers, or traced in the search)
    thin = loose = lean = hold = pace = even = free = place = rise = late = bound = steep = drawn = 0.0
    parts = leans = evens = placing = binds = steeps = draws = False  # what the births can do at all: differ from layer to layer, lean the other way, spread, choose their places
    # what is known of the forms from ERA5's errors of one day (docs/chaos_loop.md, turns 15 to 19, 22, 25, 32 and 35): where the search begins
    measured = {"kept": 1.0, "memory": 1.0, "thin": 1.0 / 0.55, "loose": 0.5, "lean": 0.6, "hold": 1.0, "pace": 1.0, "even": 0.3, "free": 1.0, "place": 0.3, "rise": 2.7, "late": 1.0, "bound": 0.5, "steep": 0.5, "drawn": 0.5, "physics": 0.5, "chaos": 0.2, "mean": 0.27, "heat": 0.7}

    def able(self, forms):
        """These operators with births that can have the ``forms``."""
        new = copy.copy(self)
        new.parts, new.leans, new.evens, new.placing = "thin" in forms or "loose" in forms, "lean" in forms, "even" in forms or "free" in forms, "place" in forms
        new.binds, new.steeps, new.draws = "bound" in forms, "steep" in forms, "drawn" in forms
        return new

    def made(self, **how):
        """These operators with births of these forms: ``made(thin=1.8, lean=0.6)``."""
        new = copy.copy(self)
        new.__dict__.update(how)
        return new

    def numbers(self, key):
        """The random numbers of a birth: two for every zonal wavenumber and latitude, and two more for the waves that lean the other way."""
        return jax.random.normal(key, (4 if self.leans else 2, self.n // 2 + 1, np.size(self.m.sin_lat)))

    heats = False  # what the births can do besides: warm the air by a rain that the grid does not see

    def heated(self):
        """These operators with births of heat (birth.heat): the random numbers of the births then have a second part, for the rain."""
        if self.m.rain is None:
            raise ValueError("birth.heat needs the law of the rain that the grid does not see: scripts/chaos/rain.py writes it beside the data")
        new = copy.copy(self)
        new.heats = True
        return new

    def goes_on(self, memory):
        """How many steps of the environment the parts of ``chance`` go on: the births as long as born.memory says, the rain's chance as long as in ERA5."""
        return (memory, self.m.rain.lasts / self.m.step_days) if self.heats else memory

    def chance(self, key):
        """The random numbers of the births that are alike at all scales: ``numbers``, or if these births differ from layer to layer some for the wind and
        others for the temperature of every layer ``[2, layers, ..]``, which ``tied`` ties to each other. With births of heat a pair: these and the rain's."""
        if not self.parts:
            g = self.numbers(key)
        else:
            K = np.size(self.m.sigma)
            g = jax.vmap(self.numbers)(jax.random.split(key, 2 * K))
            g = g.reshape((2, K) + g.shape[1:])
        return (g, self.wet(jax.random.fold_in(key, 1))) if self.heats else g

    def wet(self, key):
        """The random numbers of the rain: two for every zonal wavenumber and latitude."""
        return jax.random.normal(key, (2, self.n // 2 + 1, np.size(self.m.sin_lat)))

    def tied(self, g):
        """The numbers of ``chance`` as the births take them: those of two layers are as like as exp(-thin |d ln sigma|), and the share ``loose`` of the
        temperature's is its own, the rest the wind's in the same layer. The births carry heat to the poles in so far as the two go together."""
        if not self.parts:
            return g
        ln = np.log(np.asarray(self.m.sigma, np.float64))
        like = jnp.exp(-self.thin * jnp.asarray(np.abs(ln[:, None] - ln), jnp.float32)) + 1e-4 * jnp.eye(ln.size)
        g = jnp.einsum("kq,vqcml->vkcml", jnp.linalg.cholesky(like), g)
        return jnp.stack([g[0], root(1.0 - self.loose) * g[0] + root(self.loose) * g[1]])

    def shape(self, d):
        """What a change ``d`` of the state looks like as eddies: numbers that are quadratic in it, averaged along the circles of latitude, for the
        planetary, the cyclone and the small waves in five belts of latitude. ``heat`` and ``momentum`` are the two parts of the Eliassen-Palm flux that the
        new eddies bring with them (v'T' and u'v' in the upper, the middle and the lower layers), ``wind`` and ``warmth`` their energies there, ``layers`` how much
        neighbouring layers have in common. A score of the state's numbers one by one, or of their distances, hardly sees any of this but the energies: it
        lies in how the variables, the latitudes and the layers go together."""
        m, hz, lat, K = self.m, self.hz, np.degrees(np.arcsin(np.asarray(self.m.sin_lat, np.float64))), np.size(self.m.sigma)
        edges = np.array([-90.0, -50.0, -20.0, 20.0, 50.0, 90.0])
        belts = np.stack([((lat > a) & (lat <= b)) * np.asarray(m.w_lat, np.float64) for a, b in zip(edges[:-1], edges[1:])])
        third = np.minimum(np.arange(K) * 3 // K, 2) == np.arange(3)[:, None]
        height = third * np.asarray(m.dsig, np.float64)
        belts, height = (jnp.asarray(v / v.sum(1, keepdims=True), jnp.float32) for v in (belts, height))
        l, out = np.asarray(m.l_axis), []
        for lo, hi in self.kinds:
            keep = m.eddies * ((l >= lo) & (l <= hi))
            u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, d.vorticity * keep, d.divergence * keep)
            T = hz.to_nodal(d.temperature_variation * keep)
            u, v, T = (q - q.mean(-2, keepdims=True) for q in (u / m.ms, v / m.ms, T / m.K))
            by = lambda a, b: jnp.einsum("bl,hk,kl->hb", belts, height, (a * b).mean(-2)).ravel()  # noqa: E731
            near = lambda a: jnp.einsum("bl,kl->b", belts, (a[1:] * a[:-1]).mean(-2)) / (K - 1)  # noqa: E731
            out.append({"heat": by(v, T), "momentum": by(u, v), "wind": 0.5 * (by(u, u) + by(v, v)), "warmth": by(T, T), "layers": jnp.concatenate([near(u) + near(v), near(T)])})
        return {k: jnp.concatenate([o[k] for o in out]) for k in out[0]}

    kinds = ((1, 4), (5, 10), (11, 17))  # the total wavenumbers of the planetary, the cyclone and the small waves

    def everywhere(self, d):
        """A change ``d`` of the state as it is found at every place, as the box reads it (``BoxOps.shape``): the wind, the vorticity and its gradient, and the temperature on every other
        layer, each number times the area that it stands for, so that a mean over the numbers is one over the globe."""
        hz, m, some = self.hz, self.m, slice(1, None, 2)
        area = jnp.asarray(np.asarray(m.w_lat) / np.mean(m.w_lat), jnp.float32)
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, d.vorticity[some], d.divergence[some])
        gx, gy = hz.cos_lat_grad(d.vorticity[some])
        grad = jnp.stack([hz.to_nodal(gx), hz.to_nodal(gy)]) * self.sec
        return dict(wind=(jnp.stack([u, v]) * area).ravel(), vorticity=(hz.to_nodal(d.vorticity[some]) * area).ravel(), gradient=(grad * area).ravel(),
                    warmth=(hz.to_nodal(d.temperature_variation[some]) * area).ravel())

    def mirror(self, x):
        """The eddies of ``x`` leaning the other way over the latitudes. Every zonal wavenumber is a sum of waves that each have one shape over the
        latitudes and one over the layers, uncorrelated with each other (the eigenvectors of the covariance of the layers' streamfunction). The
        shapes over the latitudes are replaced by their complex conjugates, those over the layers stay. So the energy at every total wavenumber
        and the phases of the layers beside each other, with which goes the flux of heat to the poles, stay as they are; the flux of momentum, which
        goes with the phases of the latitudes beside each other, changes its sign. The temperature and the surface pressure that belong to the winds
        go with them (``carry``); the largest waves (l < 4), which live in the tropics and have none, take what they have."""
        hz = self.hz
        zonal = np.asarray(hz.modal_axes[0])
        plus, minus = (np.array([int(np.nonzero(zonal == sign * k)[0][0]) for k in range(1, int(zonal.max()) + 1)]) for sign in (1, -1))
        waves = lambda v: v[..., plus, :] - 1j * v[..., minus, :]  # noqa: E731  [layer, m, l]: cos and sin as one complex number
        field = lambda c, v: jnp.zeros_like(v).at[..., plus, :].set(jnp.real(c)).at[..., minus, :].set(-jnp.imag(c))  # noqa: E731
        psi = waves(hz.inverse_laplacian(x.vorticity))
        psi = psi / (jnp.sqrt((jnp.abs(psi) ** 2).mean()) + 1e-30)
        U = jax.lax.stop_gradient(jnp.linalg.eigh(jnp.einsum("kml,qml->mkq", psi, jnp.conj(psi)))[1])
        turn = jnp.einsum("k,mkj->mj", jnp.asarray(self.m.dsig, jnp.float32), U)  # the phase of a shape over the layers is that of its mean
        U = U * (jnp.conj(turn) / (jnp.abs(turn) + 1e-12))[:, None, :]
        lean = lambda v: field(jnp.einsum("mkj,mqj,qml->kml", U, U, jnp.conj(waves(v))), v)  # noqa: E731
        none, held = {k: jnp.zeros_like(getattr(x, k)) for k in WAVE}, self.m.eddies * (self.m.l_axis >= 4)
        with_wind = lambda z: self.carry(primitive_equations.State(**{**none, "vorticity": z * self.m.eddies}))  # noqa: E731
        new, old = lean(x.vorticity), with_wind(x.vorticity)
        its = with_wind(new)
        p = x.log_surface_pressure - held * old.log_surface_pressure
        return primitive_equations.State(vorticity=new, divergence=lean(x.divergence), temperature_variation=lean(
            x.temperature_variation - held * old.temperature_variation) + held * its.temperature_variation,
            log_surface_pressure=field(jnp.conj(waves(p)), p) + held * its.log_surface_pressure)

    def spread_out(self, x):
        """By how much the newborn waves are stronger than the living ones ``x`` at every height and latitude ``[layer, 1, lat]``, so that the energy that is
        born there goes with the power 1 - ``even`` of the energy that lives there, the wind's with the wind's and the temperature's with the
        temperature's; and that the share of the living energy that is new goes with (|sin latitude| + 1/2)^-``free``. The energy that is born in the whole
        atmosphere stays what it is. The rotation of the earth holds the waves by the balance of their winds and temperatures. Near the equator it does not, and
        there ERA5 renews 8 % of the planetary waves' energy in a day, near the poles 2 % (docs/chaos_loop.md, turn 32)."""
        m, hz, lat = self.m, self.hz, np.arcsin(np.asarray(self.m.sin_lat, np.float64))
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, x.vorticity * m.eddies, x.divergence * m.eddies)
        near = np.exp(-0.5 * ((lat[:, None] - lat) / self.near) ** 2) * np.asarray(m.w_lat, np.float64)
        near = jnp.asarray(near / near.sum(1, keepdims=True), jnp.float32)
        air = jnp.asarray(np.asarray(m.dsig, np.float64)[:, None] * np.asarray(m.w_lat, np.float64), jnp.float32)
        free = jnp.asarray(np.abs(np.asarray(m.sin_lat, np.float64)) + 0.5, jnp.float32) ** -self.free

        def by(e):  # e: twice the energy at every place
            e = e.mean(-2)
            smooth = e @ near.T
            a = (smooth / smooth.mean() + 0.02) ** -self.even * free
            w = air if e.shape[0] > 1 else air[-1:]
            return root(a * (w * e).sum() / ((w * e * a).sum() + 1e-30))[:, None, :]

        wind = by(u**2 + v**2)
        return {"vorticity": wind, "divergence": wind, "temperature_variation": by(hz.to_nodal(x.temperature_variation * m.eddies) ** 2),
                "log_surface_pressure": by(hz.to_nodal(x.log_surface_pressure * m.eddies) ** 2)}

    def rephased(self, key, x, chance=None):
        """The eddies of ``x`` as the same waves with new phases: every zonal wavenumber is multiplied by a random complex number of
        variance 1, the same one in all layers and for all variables, and alike at latitudes closer than ``waves`` degrees. What is
        quadratic in the waves and averaged along a circle of latitude stays as it is in the mean: the energy at every latitude, the
        poleward flux of heat, and that of momentum as far as the phase turns slowly with latitude. So the newborn eddies have the EP
        flux of the living ones, live where they live, and have their winds, temperatures and pressures in the same balance.
        ``chance``: these random numbers and not the key's. They may differ from layer to layer and between wind and temperature (``tied``).
        ``lean``: this share of the newborn energy leans the other way (``mirror``), and the flux of momentum that is born is 1 - 2 lean times that of
        the living waves. A grown wave feeds the jets; what ERA5 gives birth to in a day carries heat to the poles as the living waves do
        (0.65 of theirs for the same energy) but takes momentum out of the jets (-0.21): it is a wave at the beginning of its life."""
        m, hz, lat = self.m, self.hz, np.degrees(np.arcsin(np.asarray(self.m.sin_lat, np.float64)))
        like = np.exp(-0.5 * ((lat[:, None] - lat[None]) / max(self.waves or self.wide, 1e-3)) ** 2) + 1e-4 * np.eye(lat.size)
        g = self.numbers(key) if chance is None else chance
        g = g @ jnp.asarray(np.linalg.cholesky(like).T / np.sqrt(2.0), jnp.float32)
        g = jnp.moveaxis(g[..., 0::2, :, :] + 1j * g[..., 1::2, :, :], -3, 0)  # [the living waves, those that lean the other way]
        to = lambda v: jnp.fft.rfft(hz.to_nodal(v * m.eddies), axis=-2)  # noqa: E731
        shares = ((x, 1.0),) if not self.leans else ((x, 1.0 - self.lean), (self.mirror(x), self.lean))
        by = self.spread_out(x) if self.evens else dict.fromkeys(WAVE, 1.0)

        def one(k):
            own = lambda g: g if g.ndim == 2 else g[1] if k == "temperature_variation" else g[0, -1:] if k == "log_surface_pressure" else g[0]  # noqa: E731
            return hz.to_modal(by[k] * jnp.fft.irfft(sum(root(share) * to(getattr(y, k)) * own(g[i]) for i, (y, share) in enumerate(shares)), n=self.n, axis=-2)) * m.eddies

        return primitive_equations.State(**{k: one(k) for k in WAVE})

    usual = None  # what the travelling eddies are in the mean over the attractor (``season``): their energy, their turnover rate and their pace

    def alive(self, x):
        """``{variable: [l]}`` the eddies' mean square in every variable at every total wavenumber, in the mean over the layers."""
        by = {k: (getattr(x, k) ** 2 * self.m.eddies).sum(-2) for k in WAVE}
        return {k: v[0] if v.shape[0] == 1 else jnp.tensordot(self.m.dsig, v, 1) for k, v in by.items()}

    @staticmethod
    def pace_of(e):
        """The one rate at which the day lives, from the eddies' mean squares ``e`` (``alive``): the geometric mean of the rate at which they turn,
        the rms of their vorticity, and of the rate at which they rise and sink, the rms of their divergence. All that ERA5 gives birth to in a day,
        winds and temperatures of all scales, is large or small together, and as large as this rate (the exponent is 1.0 +- 0.1 for each
        of the two rates, and together they foretell 0.6 of the common size on days not looked at)."""
        return jnp.sqrt(root(e["vorticity"].sum()) * root(e["divergence"].sum()))

    def bear(self, key, x, terms, h, chance=None):
        """Births without a death: in the time ``h`` the travelling waves get new ones beside them (``rephased``), whose energy in every
        variable at the total wavenumber l is about  2 h R (l / l_c)^p epsilon(t) E (E(t) / E)^(1 - hold)  for the term of power p, with E and R
        the usual energy and the usual turnover rate on the attractor, and epsilon(t) = (the pace of the day / the usual one)^pace
        (``pace_of``). With ``hold`` = ``pace`` = 1, as ERA5 has it, waves of the usual size are born, all together at the rate of the day.
        It is as well that a wavenumber's own living energy hardly enters: with the power 1 every storm would breed the next, and a run can
        leave the attractor for good. (About: a wave whose phase is new at every latitude has a part of its energy at the neighbouring l.)
        The power ``None`` is the same share at all wavenumbers, with the rate of the fastest eddies in the place of R (l / l_c)^p: the
        largest waves turn over in weeks, and yet a twentieth of their energy is new every day. The power "mean" is for what new waves do to
        the zonal mean (``on_the_mean``), as much in a step of the environment as their flux does in c steps, the power "heat" for the latent heat of c times
        ERA5's chance of rain (``latent``). ``chance``: the births at all wavenumbers, those of the mean and those of the heat take the random numbers given
        here (``chance``), which remember those of the step before (``goes_on``)."""
        means, heats, terms = [c for c, p in terms if p == "mean"], [c for c, p in terms if p == "heat"], [q for q in terms if q[1] not in ("mean", "heat")]
        whole = x
        l = self.m.l_axis / self.k_c
        x = primitive_equations.State(**{k: getattr(x, k) - (0.0 if self.now is None else getattr(self.now, k)) for k in WAVE})
        E, R, usually = self.usual
        e = self.alive(x)
        epsilon = (self.pace_of(e) / usually) ** self.pace
        x = primitive_equations.State(**{k: getattr(x, k) * (e[k] / jnp.maximum(E[k], 1e-30) + 1e-3) ** (-0.5 * self.hold) for k in WAVE})
        size = lambda those: root(2.0 * h * epsilon * sum(jax.nn.relu(c) ** 2 * (R.max() if p is None else R * l**p) for c, p in those))  # noqa: E731
        if chance is None and (self.parts or self.heats):
            chance = self.chance(jax.random.fold_in(key, 1))
        chance, wet = chance if self.heats else (chance, None)
        kinds = [(terms, None)] if chance is None else [([q for q in terms if q[1] is None], self.tied(chance)), ([q for q in terms if q[1] is not None], None)]
        bind = self.balance if self.binds else lambda v: v
        new = [jax.tree.map(lambda v: size(those) * v, bind(self.rephased(key, x, nu))) for those, nu in kinds if those]  # noqa: B023
        new = [self.placed(jax.tree.map(lambda *v: sum(v), *new), x)] if new and self.placing else new
        new = [self.stretched(jax.tree.map(lambda *v: sum(v), *new), whole)] if new and self.draws else new
        new = [self.strained(jax.tree.map(lambda *v: sum(v), *new), whole)] if new and self.steeps else new
        if means:
            push = sum(jax.nn.relu(c) for c in means) * root(h * self.m.step_time * epsilon)
            new.append(jax.tree.map(lambda v: push * v, self.on_the_mean(jax.random.fold_in(key, 2), x, chance)))
        if heats:
            new.append(self._state(T=sum(jax.nn.relu(c) for c in heats) * root(h * self.m.step_time) * self.latent(whole, wet)))
        return jax.tree.map(lambda *v: sum(v), *new)

    def risen(self, key, x, terms, h, chance=None):
        """The rising and sinking air that belongs to the births ``terms`` (alike at all scales) of the time ``h`` at its end: ``rise`` times the divergence that
        living waves of their size have. Heat that is set free below the grid lifts the air rather than warming it, and the air that rises is at every moment
        what the heating of that moment holds up (Sobel, Nilsson and Polvani 2001). So it is not put into the primitive equations as a push: without the heat they
        spread it as gravity waves within hours, and of the divergence that ERA5's days have and nothing foretold a quarter is left when the day ends
        (docs/chaos_loop.md, turn 35)."""
        new = self.bear(key, x, terms, h, chance)
        return primitive_equations.State(**{k: self.rise * new.divergence if k == "divergence" else jnp.zeros_like(getattr(new, k)) for k in WAVE})

    def on_the_mean(self, key, x, chance=None):
        """What waves of a new phase beside the travelling waves ``x`` do to the zonal mean per unit of time: -div([v* q~] + [v~ q*]) for the vorticity
        and the temperature, that is the divergence of an EP flux whose sign is chance. The eddies' flux of a day is the work of a few waves and never
        the flux of the climate, so the slow mean flow feels a noise with the covariance of the flux (Bouchet, Nardini and Tangarife 2013). What ERA5's days do to
        the zonal mean and nothing foretells has this pattern in latitude and height (docs/chaos_loop.md, turn 29). The new waves are deep ones, alike in all
        layers and with the winds and temperatures of the living ones. ``chance``: the random numbers of the births; the waves here stand a quarter of a wave aside from
        those, so that the two fluxes go on equally long and have nothing else to do with each other."""
        hz, m, plain = self.hz, self.m, copy.copy(self)
        plain.parts = plain.leans = plain.evens = False
        if chance is not None:
            g = chance if chance.ndim == 3 else chance[0, 0]
            chance = jnp.stack([-g[1], g[0]])
        y = plain.rephased(key, x, chance)
        v, w = (spherical_harmonic.vor_div_to_uv_nodal(hz, q.vorticity * m.eddies, q.divergence * m.eddies)[1] for q in (x, y))
        flux = lambda k: v * hz.to_nodal(getattr(y, k) * m.eddies) + w * hz.to_nodal(getattr(x, k) * m.eddies)  # noqa: E731
        div = lambda f: hz.div_cos_lat((jnp.zeros_like(x.vorticity), hz.to_modal(self.sec * f)))  # noqa: E731
        return self._state(z=-div(flux("vorticity")) * self.means, T=-div(flux("temperature_variation")) * self.means)

    def latent(self, x, wet):
        """The heating (the change of the temperature per unit of time) by the rain that falls beside what the state ``x`` lets one expect: a draw. How much that
        is grows with the expected rain, and this with the ascent of the grid's mean and with the season (``ncore.chaos.rain``). The primitive equations do the
        rest: air that is heated rises, air converges below and parts above it, and the earth's rotation makes vorticity of both. ``wet``: the random numbers."""
        m, r = self.m, self.m.rain
        mm = raining.chance(r, self.hz, raining.expected(r, self.year, m.condensing(x)), wet)  # a day
        heat = self.hz.to_modal(jnp.asarray(r.profile)[:, None, None] * mm * (raining.K_PER_MM * m.K / m.day))
        return self.hz.clip_wavenumbers(heat) * (m.l_axis > 0)  # the globe as a whole is not warmed by chance

    def balance(self, new):
        """The newborn eddies ``new`` with a temperature of which a part belongs to their wind (``carry``: thermal wind balance), so that the two parts correlate by
        ``bound``. The energy in every layer and at every total wavenumber stays what it was. Air that is new keeps this balance in part: for ERA5's errors of a day
        the correlation is 0.5 for waves of the size of cyclones. Without it, waves that are born shallow lose half of their wind to gravity waves within the day
        (docs/chaos_loop.md, turn 37)."""
        none = {k: jnp.zeros_like(getattr(new, k)) for k in WAVE}
        T, its = new.temperature_variation, self.carry(primitive_equations.State(**{**none, "vorticity": new.vorticity})).temperature_variation
        by = lambda a, b: (a * b * self.m.eddies).sum(-2, keepdims=True)  # noqa: E731
        size, c = by(T, T), self.bound
        its = its * root(size / (by(its, its) + 1e-30))
        both = root(1.0 - c**2) * T + c * its
        return primitive_equations.State(**{k: both * root(size / (by(both, both) + 1e-30)) if k == "temperature_variation" else getattr(new, k) for k in WAVE})

    near = 0.1256  # what counts as one place: a Gaussian of this width, in radii of the earth (800 km)

    def placed(self, new, x):
        """The newborn eddies ``new``, which are as strong everywhere on a circle of latitude, put where the living ones ``x`` are strong: the energy
        born at a place grows as the power ``place`` of the kinetic energy of the travelling eddies there (in the mean over the column, smoothed
        over ``near``), and its mean along the circle stays what it was. The factor is laid on the streamfunction and the velocity
        potential, not on the vorticity and the divergence, so that the winds stay in balance with the temperature and the pressure."""
        hz, m = self.hz, self.m
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, x.vorticity, x.divergence)
        e = hz.to_nodal(hz.to_modal(jnp.tensordot(m.dsig, u**2 + v**2, 1)) * jnp.asarray(np.exp(-0.5 * m.l_axis * (m.l_axis + 1.0) * self.near**2), jnp.float32))
        return self.laid(new, jnp.maximum(e, 0.02 * e.mean())[None] ** self.place)

    def strained(self, new, x):
        """The newborn eddies ``new`` put where the flow ``x`` strains itself: epsilon(x, t), the energy born at a place grows as the power ``steep`` of the
        strain |S(x, t)| of the layer there, and its mean along the circle of latitude stays what it was. In the box of stage 1 the errors of a step are born
        like that, in jumps where the flow strains itself (``BoxOps.places``); on the globe a day and a cell of 5.6 degrees have averaged most of it away
        (docs/chaos_loop.md, turn 37)."""
        L = self.look(x)
        S2 = (L["ux"] - L["vy"]) ** 2 + (L["uy"] + L["vx"]) ** 2
        return self.laid(new, (S2 / S2.mean(-2, keepdims=True) + 1e-3) ** (0.5 * self.steep))

    def strain(self, z, d):
        """``(ux - vy, uy + vx)`` of the winds with the vorticity ``z`` and the divergence ``d``: twice the strain that turns a circle into an ellipse."""
        hz = self.hz
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, z, d)
        return 2.0 * (self._dx(u) - v * self.tan) - hz.to_nodal(d), 2.0 * (self._dx(v) + u * self.tan) - hz.to_nodal(z)

    def stretched(self, new, x):
        """The newborn eddies ``new`` as what comes up from below the grid of the flow ``x`` (``BoxOps.laid``): a wave comes into sight where the flow draws it out, so
        a new wave at the angle a from the axis on which the layer stretches there has the amplitude 1 + ``drawn`` cos 2a, in all variables. The wave's own strain knows its
        angle: for a wind without divergence it is (-sin 2a', cos 2a') times the vorticity, a' the wave's angle from the east."""
        c = self.drawn
        s1, s2 = self.strain(x.vorticity, x.divergence)
        S = root(s1**2 + s2**2)
        s1, s2 = (v / (S + 1e-3 * S.mean((-1, -2), keepdims=True)) for v in (s1, s2))

        def turned(q):
            a, b = self.strain(q, jnp.zeros_like(q))
            here = slice(None) if q.shape[0] > 1 else slice(-1, None)
            return self.hz.to_modal(self.hz.to_nodal(q) + c * (s1[here] * b - s2[here] * a)) * self.m.eddies / root(1.0 + 0.5 * c**2)
        return primitive_equations.State(**{k: turned(getattr(new, k)) for k in WAVE})

    def laid(self, new, energy):
        """The eddies ``new`` with their energy laid out along the circles of latitude as ``energy [layer or 1, lon, lat]`` says; the mean along the circle stays."""
        hz, m, a = self.hz, self.m, root(energy / energy.mean(-2, keepdims=True))
        by = lambda f: hz.to_modal((a if f.shape[0] > 1 else a[-1:]) * hz.to_nodal(f)) * m.eddies  # noqa: E731
        turn = lambda f: hz.laplacian(by(hz.inverse_laplacian(f)))  # noqa: E731
        return primitive_equations.State(vorticity=turn(new.vorticity), divergence=turn(new.divergence), temperature_variation=by(new.temperature_variation),
                                         log_surface_pressure=by(new.log_surface_pressure))

    def fade(self, x, terms, h):
        """Deaths without a birth: in the time ``h`` the travelling waves lose the share 1 - exp(-c R(t) (l / l_c)^p h) of their amplitude at
        the total wavenumber l, in all layers and variables alike, with R(t) the turnover rate of the day. What stands still stays.
        This is the part of a forecast's eddies that the air turns out not to have. For P + N(x) it is nothing up to l = 12 and grows
        steeply above it, so it cannot be the half of a renewal whose births are needed at the larger scales too."""
        rate = self.turn(x) * sum(jax.nn.relu(c) * (self.m.l_axis / self.k_c) ** p for c, p in terms)
        return primitive_equations.State(**{k: self.m.eddies * jnp.expm1(-rate * h) * (getattr(x, k) - (0.0 if self.now is None else getattr(self.now, k))) for k in WAVE})

    def renew(self, key, x, ren, h, quiet=False):
        """Every eddy forgets a share of itself and a random one of the same size takes its place (``Earth.kick``)."""
        m, out = self.m, {}
        turn, l = self.turn(x), m.l_axis / self.k_c
        if self.waves is not None:  # the whole wave dies and is born, with everything that belongs to it
            z, T = (sum(jax.nn.relu(c) ** 2 * l**p for c, p in ren.get(q, [])) for q in "zT")
            x = primitive_equations.State(**{k: getattr(x, k) - (0.0 if self.now is None else getattr(self.now, k)) for k in WAVE})
            keep, new = {k: jnp.exp(-(z + (T if k == "temperature_variation" else 0.0)) * turn * h) for k in WAVE}, None if quiet else self.rephased(key, x)
            return primitive_equations.State(**{k: m.eddies * ((v - 1.0) * getattr(x, k) + (0.0 if quiet else root(1.0 - v**2) * getattr(new, k))) for k, v in keep.items()})
        for j, (q, terms) in enumerate(ren.items()):
            f = x.vorticity if q == "z" else x.temperature_variation
            keep = jnp.exp(-sum(jax.nn.relu(c) ** 2 * l**p for c, p in terms) * turn * h)
            new = 0.0 if quiet else self.born(key if self.kin else jax.random.fold_in(key, j), q, f)  # one mixture for all the fields
            out[q] = m.eddies * ((keep - 1.0) * f + root(1.0 - keep**2) * new)
        return self._state(**out)

    def advance(self, x, p, part=0):
        """The given equations for the time of one part of a step, its ``part``-th."""
        if self.m.hourly is not None:
            assert self.every % self.m.hour_steps == 0, "with a physics of an hour the terms come in whole hours"
            p = p._replace(hour=p.hour + part * (self.every // self.m.hour_steps))
        return self.m.march(x, p, None, self.every)

    @property
    def versions(self) -> int:
        """How many versions of the learnt physics a member can be made of (0: all members have the same)."""
        r = self.m.given
        return 0 if r is None or r.own is None or not self.m.physics else r.own.count

    def finish(self, x, p, own=None, began=None):
        """What the given equations miss in the same way every year (heating, water, the mountains the grid does not have): the
        season's part of the learnt errors (``residual``). It is no effect of chaos, so it is given and not looked for. With
        ``Earth.physics`` also what the state of the air foretells of the errors, column by column: a small learnt physics N(x)
        beside the primitive equations, so that what is left to the equation of the chaos is nearer to chaos. The deaths that the
        generating model has (``Residual.let_die``) are not given: they are for the equation to find. ``own [versions]``: the numbers of a member with a physics
        of its own (own.physics); ``began``: the state at which the step began, of which ``Way`` is told."""
        m, r = self.m, self.m.given
        if r is None:
            return x
        if m.physics:
            return jax.tree.map(jnp.add, x, m.unflat(r.increment(m.flat(x), p.context, model=m, dies=False, own=own, began=None if began is None else m.flat(began))))
        return jax.tree.map(jnp.add, x, m.unflat(harmonics(p.context) @ r.season))


def series(model: Earth, data: dict, batch: int = 32):
    """Every state of the data (after the first) read as the model is read: the reward's features (from the state and
    the one before), the track's two maps, the model's state, and with ``by_scale`` the spectrum by total wavenumber
    (all of it and its zonal part). ``data`` = {u, v, T, w: [N, level, lon, lat], ps: [N, lon, lat]}. With the model's
    ``alike`` a day is read from the model's state of it, so that a forecast without an error is on the attractor."""
    dev = {k: jnp.asarray(data[k]) for k in ("u", "v", "T", "w", "ps")}
    pick = lambda i: {k: dev[k][i] for k in dev}  # noqa: E731
    look = (lambda day: model.read(model.from_data(day))) if model.alike else model.common

    def one(i):
        f, prev = look(pick(i)), look(pick(i - 1))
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


def load(data: str, every_hours: int | None = 24):
    """Fields written by ``scripts/chaos/era5_fetch.py``: the arrays (memory-mapped) and ``meta.json``. A bank, a step of
    the task and an attractor take one state a day, so data with another interval are refused, unless ``every_hours`` is
    that interval or None (any)."""
    import json
    meta = json.load(open(os.path.join(data, "meta.json")))
    if every_hours is not None and meta.get("every_hours", 24) != every_hours:
        raise ValueError(f"{data} holds one state every {meta['every_hours']} hours, and one every {every_hours} is needed "
                         f"(era5_fetch.py --hour-step {every_hours})")
    return {k: np.load(os.path.join(data, k + ".npy"), mmap_mode="r") for k in ("u", "v", "T", "w", "ps", "zs")}, meta


def make_task(data: str, grid: str = "T21", layers: int = 8, horizon: int = 16, days: int = 0, by_scale: bool = True, residual: str | None = None,
              alike: bool = True, drain: float = 0.0, lives: float = 0.0, follow: str = "", **kw):
    """Stage 2 against the reanalysis in the directory ``data``: the dry core with Held & Suarez' forcing is corrected,
    ERA5 is the bank, the trajectory and the attractor. ``days``: use only the first so many days. ``by_scale``: read
    the state by total wavenumber as well (see the top of this file). ``residual``: the file of the model's errors
    learnt from the data (``scripts/chaos/learn_errors.py``), which are then made good under the agent's terms.
    ``alike``: read the data's vertical velocity as the model's (see the top of this file). ``drain``, ``lives``: above 0 the
    core runs without its filter (``Sphere.cut``); ``follow``: the finer grid on which the waves beyond the core's are followed (``Earth.follow``). Learnt errors know the core that they are the
    errors of, its layers too."""
    from ncore.chaos.tasks import Task
    fields, meta = load(data)
    if days:
        fields = {k: (v if k == "zs" else v[:days]) for k, v in fields.items()}
    errors = None
    if residual:
        from ncore.chaos.residual import Residual
        errors = Residual.load(residual)
        layers, drain, lives, follow = errors.layers, errors.drain, errors.lives, errors.follow
    m = Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), fields["zs"], grid, layers, by_scale=by_scale)
    m.alike = alike
    if errors is not None and errors.mountains is not None:
        m.over(errors.mountains)
    att, report = bank(m, fields, dt.date.fromisoformat(meta["start"]), horizon, **kw)
    if os.path.exists(os.path.join(data, "rain_law.npz")):
        m.rain = raining.load(os.path.join(data, "rain_law.npz"))
    m.residual = errors
    if drain:
        m.cut(drain, lives)
    if follow:
        m.follow(follow, drain)
    # the agent's terms are the deterministic ones; the noise terms are for an ensemble (``env.EnsembleEnv``), and the
    # strengths of the learnt errors for a model that has them
    learnt = () if m.residual is None else tuple(n for n, _ in LAW if n not in m.noise_terms)
    terms = tuple(t for t in m.term_names if t in learnt or not t.startswith(("err.", "noise.")))
    return Task(m, None, EarthParams(), terms, {}, horizon, {}, att, report, dict(clip=5.0))
