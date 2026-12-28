"""A second environment for the edit model's reinforcement: the Dinosaur spectral core (design.md §63.9).

``CoreReward`` judges a written term inside N-core. A term that helps there may only repair a habit of our own
discretisation, so the same term is put into another primitive-equation core that shares none of N-core's numerics:
Dinosaur (the dynamical core of NeuralGCM; JAX, spectral, σ layers). The term enters as an ``ExplicitODE`` composed
with the moist primitive equations (``time_integration.compose_equations``, the way Dinosaur's own Held–Suarez forcing
does), and the reward is the same as in ``core_reward``:

    reward = mean over the scored fields of (E₀ − E) / E₀  −  λ · mean of max(0, A₀ − A),   −1 on a blow-up.

Differences from the N-core environment, all on purpose or for lack of the piece: no Π field, no noise and no physics
beside the term (the bare-core order); equidistant σ layers; the state variables of a term are rebuilt from Dinosaur's
state (ω/p from the continuity equation at the layer centres); a coefficient profile per N-core layer is interpolated
in the layer index. Needs ``jax`` and the ``dinosaur`` package (or its checkout on ``NCORE_DINOSAUR``).
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np

from ncore.discovery import grammar as G
from ncore.discovery import periods
from ncore.discovery.eq_integral import split_terms
from ncore.discovery.regimes import gate_fields

KAPPA_T, FIELDS = 250.0, (("t", 850), ("t", 500), ("z", 500))


def _dinosaur():
    path = os.environ.get("NCORE_DINOSAUR", "")
    if path and path not in sys.path:
        sys.path.insert(0, path)
    import jax

    jax.config.update("jax_enable_x64", False)
    from dinosaur import (coordinate_systems, filtering, primitive_equations, scales, sigma_coordinates,
                          spherical_harmonic, time_integration, vertical_interpolation)

    from dinosaur import jax_numpy_utils  # its preset gives wrong transforms on Blackwell GPUs, as in ngcm_reward._modules (12-24)
    jax_numpy_utils.FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST

    return dict(jax=jax, cs=coordinate_systems, filtering=filtering, pe=primitive_equations, scales=scales,
                sigma=sigma_coordinates, sh=spherical_harmonic, ti=time_integration, vi=vertical_interpolation)


class DinoReward:
    def __init__(self, data: str, n_dates: int = 4, days: int = 1, grid: str = "T21", layers: int = 13,
                 dt_minutes: float | None = None, lam: float = 1.0, fields=FIELDS, clim_window: int = 15, log=print):
        self.m = m = _dinosaur()
        jnp, units = m["jax"].numpy, m["scales"].units
        self.data, self.days, self.lam, self.log, self.fields = data, int(days), float(lam), log, fields
        st = np.load(os.path.join(data, "static.npz"))
        self.lev, self.dlat, self.dlon = st["levels"].astype(np.float64), st["lat"], st["lon"]
        self.coords = m["cs"].CoordinateSystem(getattr(m["sh"].Grid, grid)(), m["sigma"].SigmaCoordinates.equidistant(layers))
        hz = self.coords.horizontal
        self.lon = np.degrees(np.asarray(hz.nodal_axes[0]))
        self.lat = np.degrees(np.arcsin(np.asarray(hz.nodal_axes[1])))
        self.ps = ps = m["pe"].PrimitiveEquationsSpecs.from_si()
        nd = lambda q: float(ps.nondimensionalize(q))  # noqa: E731  (the nondimensional size of one SI unit)
        self.k = {"K": nd(1.0 * units.degK), "s_inv": nd(1.0 / units.second), "Pa": nd(1.0 * units.pascal),
                  "m": nd(1.0 * units.meter), "ms": nd(1.0 * units.meter / units.second),
                  "gz": nd(1.0 * units.meter**2 / units.second**2), "Ks": nd(1.0 * units.degK / units.second)}
        self.sig = np.asarray(self.coords.vertical.centers)
        self.dsig = np.asarray(self.coords.vertical.layer_thickness)
        self.ref = np.full(layers, KAPPA_T * self.k["K"])
        self.pc = m["vi"].PressureCoordinates(self.lev * 100.0 * self.k["Pa"])
        oro = self._grid(st["geopotential_at_surface"]) / 9.80616 * self.k["m"]
        self.oro = m["filtering"].exponential_filter(hz, order=2)(hz.to_modal(jnp.asarray(oro)))
        # metres by which the model's (truncated, filtered) surface lies above the analysed one
        self.dzs = (np.asarray(hz.to_nodal(self.oro)) - oro) / self.k["m"]
        self.eq = m["pe"].MoistPrimitiveEquations(self.ref, self.oro, self.coords, ps)
        if dt_minutes is None:  # 5 minutes at T170 (Dinosaur's ERA5 notebook), longer on coarser grids, 20 at most
            dt_minutes = float(min(20.0, 5.0 * 256 / hz.latitude_nodes))
            dt_minutes = 1440.0 / round(1440.0 / dt_minutes)
        self.dt = nd(dt_minutes * units.minute)
        self.steps_per_day = int(round(1440.0 / dt_minutes))
        tau = nd(8.6 / (2.4 ** np.log2(hz.latitude_nodes / 128)) * units.hour)
        self.filters = [m["ti"].horizontal_diffusion_step_filter(hz, dt=self.dt, tau=tau, order=2)]
        lon2, lat2 = np.meshgrid(np.radians(self.lon), np.radians(self.lat), indexing="ij")
        gates = gate_fields(lon2.ravel(), lat2.ravel(), st["land_sea_mask"], self.dlat, self.dlon)
        self.gates = {k: jnp.asarray(v.numpy().reshape(lon2.shape)[None], dtype=jnp.float32) for k, v in gates.items()}
        self.window = int(clim_window)

        year = periods.fit_years()[-1]
        self.dates = [dt.date.fromisoformat(d) for d in periods.dates_over([year], n_dates + 2)[1:-1]]
        x0, aux, start = [], [], []
        for day in self.dates:
            s, tbar, lnps_bar = self._state(day)
            x0.append(s)
            aux.append((tbar, lnps_bar))
            start.append(self._targets(self._read(day)))
        tm = m["jax"].tree.map
        self.x0 = tm(lambda *a: jnp.stack(a), *x0)
        self.tbar = jnp.stack([a[0] for a in aux])
        self.lnps_bar = jnp.stack([a[1] for a in aux])
        self.w = np.cos(np.radians(self.lat))[None, None, None, :]
        self._cache = {}
        # The way to σ layers and back is not exact (13 layers, a truncated orography: 14 m of z500 and 1.2 K of t850
        # before any step), and that error is the same with and without a term. So a forecast is scored as the
        # analysed start plus the change the core made of it.
        self.shift = np.stack(start) - self._fields0(self.x0)
        self.truth = self._truth(self.days)[:, -1]
        self.clim = np.stack([self._targets(self._clim(d + dt.timedelta(days=self.days))) for d in self.dates])
        self.base = self._score(self.run(None)[:, -1])
        if self.base is None:
            raise RuntimeError("the Dinosaur core without a term did not finish its run")
        log(f"dinosaur reward: {grid}, {layers} layers, {len(self.dates)} start days × {self.days} d, base error "
            f"{np.round(self.base[0], 4).tolist()}, activity {np.round(self.base[1], 3).tolist()}")

    def _truth(self, days: int, n: int | None = None) -> np.ndarray:
        """ERA5 at the end of each day, [N, D, F, lon, lat] (cached)."""
        key = ("truth", days, n)
        if key not in self._cache:
            self._cache[key] = np.stack([np.stack([self._targets(self._read(d + dt.timedelta(days=k)))
                                                   for k in range(1, days + 1)]) for d in self.dates[:n]])
        return self._cache[key]

    # ---- data: [level, lat, lon] of the stored days → [level, lon, lat] on the Gaussian grid
    def _grid(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        lat_ok = np.clip(self.lat, self.dlat[0], self.dlat[-1])
        f = np.apply_along_axis(lambda c: np.interp(lat_ok, self.dlat, c), -2, a)
        if len(self.dlon) != len(self.lon) or np.abs(self.dlon - self.lon).max() > 1e-6:
            f = np.apply_along_axis(lambda r: np.interp(self.lon, self.dlon, r, period=360.0), -1, f)
        return np.swapaxes(f, -1, -2)

    SIX = [50, 100, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]  # channels z, q, t, u, v on these levels; 61: sp

    def _raw(self, year: int, j: int, hour: int = 12) -> dict | None:
        """The stored day ``j``. With NCORE_SIX (a folder of <year>.npy, [4 · days, 67, 121, 240], 00/06/12/18 UTC): the
        snapshot at ``hour``. NCORE_DATA holds DAILY MEANS: against a model started at 12 UTC they are no truth (z500
        106 m²/s² off before any step, as much as a day's forecast error; found 12-24)."""
        six = os.environ.get("NCORE_SIX", "")
        if six:
            p, i = os.path.join(six, f"{year}.npy"), 4 * j + hour // 6
            if not os.path.exists(p):
                return None
            a = np.load(p, mmap_mode="r")
            if i >= a.shape[0]:
                return None
            if [int(v) for v in self.lev] != self.SIX:
                raise ValueError("NCORE_SIX and static.npz name different levels")
            x = np.asarray(a[i], dtype=np.float64)[:, 1:-1]  # without the pole rows, as static.npz
            return {**{v: x[12 * k:12 * k + 12] for k, v in enumerate("zqtuv")}, "sp": x[61]}
        out = {}
        for v in ("u", "v", "t", "z", "q", "sp"):
            p = os.path.join(self.data, str(year), f"{v}.npy")
            if not os.path.exists(p):
                return None
            a = np.load(p, mmap_mode="r")
            if j >= a.shape[0]:
                return None
            out[v] = np.asarray(a[j], dtype=np.float64)
        return out

    def _read(self, day: dt.date) -> dict:
        r = self._raw(day.year, (day - dt.date(day.year, 1, 1)).days)
        if r is None:
            raise FileNotFoundError(f"{self.data} has no {day}")
        return self._on_model_surface({v: self._grid(a) for v, a in r.items()})

    def _on_model_surface(self, r: dict) -> dict:
        """The surface pressure moved hydrostatically to the model's orography (ln pₛ −= g Δz / (R T), T of the lowest
        analysed level above the surface): with the analysed pₛ over a smoothed orography the column starts out of
        balance and the first steps of z500 are that adjustment, not weather."""
        t_low = r["t"][-1]
        return {**r, "sp": r["sp"] * np.exp(-9.80616 * self.dzs / (287.05 * t_low))}

    def _clim(self, day: dt.date) -> dict:
        """The mean of the days within ``window`` of the day of year, over at most eight of the climatology years."""
        years = [y for y in periods.clim_years() if os.path.exists(os.path.join(self.data, str(y), "t.npy"))]
        years = years[:: max(1, len(years) // 8)][:8] or [day.year]
        j0, acc, n = (day - dt.date(day.year, 1, 1)).days, None, 0
        for y in years:
            for j in range(j0 - self.window, j0 + self.window + 1, 3):
                r = self._raw(y, j % 365)
                if r is None:
                    continue
                acc = r if acc is None else {v: acc[v] + r[v] for v in r}
                n += 1
        return self._on_model_surface({v: self._grid(a / n) for v, a in acc.items()})

    def _targets(self, r: dict) -> np.ndarray:
        return np.stack([r[v][list(self.lev).index(p)] for v, p in self.fields]).astype(np.float32)

    def _to_sigma(self, r: dict, names) -> dict:
        sp = r["sp"] * self.k["Pa"]
        return self.m["vi"].interp_pressure_to_sigma({v: r[v] for v in names}, self.pc, self.coords.vertical, sp)

    def _state(self, day: dt.date):
        m, k, hz = self.m, self.k, self.coords.horizontal
        jnp = m["jax"].numpy
        r = self._read(day)
        f = self._to_sigma(r, ("u", "v", "t", "q"))
        f32 = lambda a: jnp.asarray(np.asarray(a), dtype=jnp.float32)  # noqa: E731
        vor, div = m["sh"].uv_nodal_to_vor_div_modal(hz, f32(f["u"] * k["ms"]), f32(f["v"] * k["ms"]))
        s = m["pe"].State(vorticity=vor, divergence=div,
                          temperature_variation=hz.to_modal(f32(f["t"] * k["K"] - self.ref[:, None, None])),
                          log_surface_pressure=hz.to_modal(f32(np.log(r["sp"] * k["Pa"])[None])),
                          tracers={"specific_humidity": hz.to_modal(f32(f["q"]))})
        c = self._clim(day)
        tbar = f32(np.asarray(self._to_sigma(c, ("t",))["t"]))  # K on the σ layers
        return s, tbar, f32(np.log(c["sp"])[None])

    # ---- the term's variables from Dinosaur's state, in SI units (the definitions of PiTarget.features)
    def _features(self, state, tbar, lnps_bar) -> dict:
        m, k, hz = self.m, self.k, self.coords.horizontal
        jnp, pe = m["jax"].numpy, m["pe"]
        aux = pe.compute_diagnostic_state_sigma(state, self.coords)
        T = (aux.temperature_variation + self.ref[:, None, None]) / k["K"]
        lnps = hz.to_nodal(state.log_surface_pressure)
        p = jnp.asarray(self.sig, jnp.float32)[:, None, None] * jnp.exp(lnps) / k["Pa"]
        dsig = jnp.asarray(self.dsig, jnp.float32)[:, None, None]
        g = aux.divergence + aux.u_dot_grad_log_sp
        dlnps_dt = -(g * dsig).sum(0, keepdims=True)
        sd = jnp.pad(aux.sigma_dot_full, [(1, 1), (0, 0), (0, 0)])
        omega_p = (0.5 * (sd[1:] + sd[:-1]) / jnp.asarray(self.sig, jnp.float32)[:, None, None]
                   + dlnps_dt + aux.u_dot_grad_log_sp) / k["s_inv"]
        Ta = T - tbar
        lns = jnp.asarray(np.log(self.sig), jnp.float32)
        Tz = jnp.gradient(T, axis=0) / jnp.gradient(lns)[:, None, None]
        Tm = jnp.broadcast_to((Ta * dsig).sum(0, keepdims=True) / dsig.sum(), Ta.shape)
        Pa = jnp.broadcast_to(lnps - jnp.log(k["Pa"]) - lnps_bar, Ta.shape)
        return {"T": T, "q": aux.tracers["specific_humidity"], "omega_p": omega_p, "p": p, "Ta": Ta, "Tz": Tz,
                "Tm": Tm, "Z": aux.vorticity / k["s_inv"], "D": aux.divergence / k["s_inv"], "Pa": Pa, **self.gates}

    # ---- the wind in the terms (12-24): U = the wind as three Cartesian components, each a smooth scalar on the sphere, so that every operator of the
    # grammar acts on it as on a scalar, poles included; the result is laid back onto the sphere. A term without U acts on the temperature.
    @staticmethod
    def has_wind(node) -> bool:
        return node.tok == "U" or any(DinoReward.has_wind(c) for c in node.kids)

    def _axes(self):
        lo, la = np.meshgrid(np.radians(self.lon), np.radians(self.lat), indexing="ij")
        east = np.stack([-np.sin(lo), np.cos(lo), 0 * lo])
        north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
        return east.astype(np.float32), north.astype(np.float32)

    def _flow_ctx(self, state, ctx: dict) -> dict:
        m, k, hz = self.m, self.k, self.coords.horizontal
        u, v = m["sh"].vor_div_to_uv_nodal(hz, state.vorticity, state.divergence)
        u, v = u / k["ms"], v / k["ms"]
        inv = lambda x: hz.to_nodal(hz.inverse_laplacian(x)) / k["s_inv"] / k["m"] ** 2  # noqa: E731  m²/s
        return {**ctx, "u": u, "v": v, "Ke": (u * u + v * v) / 2, "Psi": inv(state.vorticity), "Chi": inv(state.divergence)}

    def tendencies(self, terms, state, tbar, lnps_bar):
        """Σ of ``terms`` [(node with one ``cz``, profile)] as a State tendency: K/s for the temperature, m/s² for the wind. A third
        entry "latent": the heating is condensation, so the water goes: dq/dt = −(c_p / L_v) dT/dt. Without it rising × q feeds itself and
        blows up within days (12-24)."""
        m, k, hz = self.m, self.k, self.coords.horizontal
        jax, pe = m["jax"], m["pe"]
        jnp = jax.numpy
        z = jax.tree.map(jnp.zeros_like, state)
        ctx = self._features(state, tbar, lnps_bar)
        if any(set(G.tokens_of(t[0])) & {*G.FLOW_LEAVES} for t in terms):
            ctx = self._flow_ctx(state, ctx)
        dT, wind, wet = 0.0, 0.0, 0.0
        for node, coef, *kind in terms:
            if self.has_wind(node):
                e, n = self._axes()
                c = [self._evaluate(node, {**ctx, "U": ctx["u"] * e[i] + ctx["v"] * n[i]}, coef) for i in range(3)]
                wind = wind + jnp.stack([sum(x * a[i] for i, x in enumerate(c)) for a in (e, n)])
            else:
                h = self._evaluate(node, ctx, coef)
                dT, wet = dT + h, wet + h if kind == ["latent"] else wet
        vor, div, tv = z.vorticity, z.divergence, z.temperature_variation
        if not isinstance(wind, float):
            wind = wind * k["ms"] * k["s_inv"]
            vor, div = m["sh"].uv_nodal_to_vor_div_modal(hz, wind[0], wind[1])
        if not isinstance(dT, float):
            tv = hz.to_modal(dT * k["Ks"])
        return pe.State(vorticity=vor, divergence=div, temperature_variation=tv, log_surface_pressure=z.log_surface_pressure,
                        tracers=z.tracers if isinstance(wet, float) else {**z.tracers, "specific_humidity": hz.to_modal(-1004.6 / 2.501e6 * wet * k["s_inv"])})

    def _evaluate(self, node, ctx: dict, coef):
        m, k, hz = self.m, self.k, self.coords.horizontal
        jnp = m["jax"].numpy
        L, pos, one = ctx["T"].shape[0], [0], jnp.ones_like(ctx["T"])

        def rec(n):
            t = n.tok
            if t == "c":
                pos[0] += 1
                return coef[pos[0] - 1]
            if t == "cz":
                pos[0] += L
                c = coef[pos[0] - L:pos[0]] if coef.ndim == 1 else coef  # a field [1 or L, lon, lat]: eps(x, t) of the stochastic terms
                return c[:, None, None] if coef.ndim == 1 else c
            if t in G.CONST:
                return jnp.float32(G.CONST[t])
            if t in G.STATE or t in G.GATES or t in G.FLOW_LEAVES:
                return ctx[t]
            a = [rec(c) for c in n.kids]
            if t in ("Add", "Sub", "Mul", "Div"):
                return {"Add": a[0] + a[1], "Sub": a[0] - a[1], "Mul": a[0] * a[1]}.get(t, None) if t != "Div" else a[0] / a[1]
            if t in G.FLOW_BINARY:
                (ax, ay), (bx, by) = (hz.cos_lat_grad(hz.to_modal(x * one)) for x in a)  # cos φ · gradient on the unit sphere
                ax, ay, bx, by = (hz.to_nodal(x) for x in (ax, ay, bx, by))
                return (ax * bx + ay * by if t == "Adv" else ax * by - ay * bx) * hz.sec2_lat * k["m"] ** 2
            if t == "Neg":
                return -a[0]
            if t == "Exp":
                return jnp.exp(jnp.minimum(a[0], 50.0))
            if t in ("Log", "Tanh", "Sqrt"):
                return {"Log": jnp.log, "Tanh": jnp.tanh, "Sqrt": jnp.sqrt}[t](a[0])
            if t == "Sq":
                return a[0] * a[0]
            if t == "Lap":
                return hz.to_nodal(hz.laplacian(hz.to_modal(a[0] * one))) * k["m"] ** 2
            if t == "Dl":
                return hz.to_nodal(hz.d_dlon(hz.to_modal(a[0] * one)))
            raise ValueError(t)

        return rec(node) * one

    # ---- runs
    def _post(self, s):
        m, k, hz = self.m, self.k, self.coords.horizontal
        jnp, pe = m["jax"].numpy, m["pe"]
        T = hz.to_nodal(s.temperature_variation) + self.ref[:, None, None]
        q = hz.to_nodal(s.tracers["specific_humidity"])
        sp = jnp.exp(hz.to_nodal(s.log_surface_pressure))
        gz = pe.get_geopotential_on_sigma(
            T, q, nodal_orography=hz.to_nodal(self.oro), sigma=self.coords.vertical,
            gravity_acceleration=self.ps.gravity_acceleration, ideal_gas_constant=self.ps.ideal_gas_constant,
            water_vapor_gas_constant=self.ps.water_vapor_gas_constant)
        # below the model's surface the pressure levels are extrapolated linearly, as the reanalysis has values there
        on_p = m["vi"].interp_sigma_to_pressure(
            {"t": T / k["K"], "z": gz / k["gz"]}, self.pc, self.coords.vertical, sp,
            m["vi"].vectorize_vertical_interpolation(m["vi"].linear_interp_with_linear_extrap))
        return jnp.stack([on_p[v][list(self.lev).index(p)] for v, p in self.fields])

    def _fields0(self, x0) -> np.ndarray:
        jax = self.m["jax"]
        return np.asarray(jax.jit(jax.vmap(self._post))(x0))

    def run(self, term, x0=None, days: int | None = None, rows=None) -> np.ndarray:
        """The scored fields at the end of each day, [B, D, F, lon, lat], from the start states ``x0`` (default: the
        analysed starts; ``rows`` names the start day of each state when ``x0`` is given). ``term`` = (body with one
        ``cz``, profile) or None. Not finite where a run blew up."""
        m, k, hz = self.m, self.k, self.coords.horizontal
        jax, pe, ti = m["jax"], m["pe"], m["ti"]
        jnp = jax.numpy
        days = self.days if days is None else int(days)
        x0 = self.x0 if x0 is None else x0
        rows = np.arange(len(self.dates)) if rows is None else np.asarray(rows)

        def one(s0, tbar, lnps_bar):
            eq = self.eq
            if term is not None:
                terms = term if isinstance(term, list) else [term]  # several terms at once: a list
                outer = self

                class Term(ti.ExplicitODE):
                    def explicit_terms(self, state):
                        return outer.tendencies(terms, state, tbar, lnps_bar)

                eq = ti.compose_equations([self.eq, Term()])
            step = ti.step_with_filters(ti.imex_rk_sil3(eq, self.dt), self.filters)
            return ti.trajectory_from_step(step, outer_steps=days, inner_steps=self.steps_per_day,
                                           post_process_fn=self._post)(s0)[1]

        out = np.asarray(jax.jit(jax.vmap(one))(x0, self.tbar[rows], self.lnps_bar[rows]))
        return out + self.shift[rows][:, None]

    def _score(self, o, rows=slice(None)):
        """Error and activity of the fields ``o`` [N, F, lon, lat] at the scored day, over the anomaly's variance."""
        if not np.isfinite(o).all():
            return None
        t, c = self.truth[rows], self.clim[rows]
        den = ((t - c) ** 2 * self.w).sum((0, 2, 3))
        return ((o - t) ** 2 * self.w).sum((0, 2, 3)) / den, np.sqrt(((o - c) ** 2 * self.w).sum((0, 2, 3)) / den)

    def term(self, expr: str, coef):
        """(body with one ``cz``, profile on Dinosaur's layers) of ``expr`` = Mul(c or cz, body) with its fitted
        coefficient(s) (K/s per unit of the body; per N-core layer for ``cz``), or None when the expression is not
        one term with one coefficient."""
        jnp = self.m["jax"].numpy
        node = G.parse(G.from_text(expr))
        coef = np.asarray(coef, dtype=np.float64).ravel()
        try:
            terms = split_terms(node) if node.tok == "Mul" else []
        except ValueError:
            terms = []
        if len(terms) != 1 or coef.size == 0:
            return None
        L = len(self.sig)
        if coef.size > 1:  # a profile over N-core's layers → Dinosaur's, by the place in the column
            coef = np.interp(np.linspace(0, 1, L), np.linspace(0, 1, coef.size), coef)
        prof = jnp.asarray(np.broadcast_to(coef, (L,)), dtype=jnp.float32)
        return G.parse(["Mul", "cz", *G.tokens_of(terms[0])]), prof

    def __call__(self, expr: str, coef) -> float | None:
        """The one-run reward (as ``CoreReward``); None when the expression is not one term with one coefficient."""
        term = self.term(expr, coef)
        if term is None:
            return None
        sc = self._score(self.run(term)[:, -1])
        if sc is None:
            return -1.0
        gain = float(((self.base[0] - sc[0]) / self.base[0]).mean())
        lost = float(np.maximum(0.0, self.base[1] - sc[1]).mean())
        return gain - self.lam * lost

    # ---- the distribution of equations as an ensemble (design.md §63.10)
    def _perturbed(self, n_members: int, amp: float, seed: int):
        """Start states with white temperature noise of ``amp`` K (member m, start day n) → [M·N] states."""
        jax, hz = self.m["jax"], self.coords.horizontal
        jnp = jax.numpy
        rng = np.random.default_rng(seed)
        N = len(self.dates)
        tv = self.x0.temperature_variation
        d = rng.normal(0.0, amp * self.k["K"], (n_members, N, tv.shape[1], *hz.nodal_shape)).astype(np.float32)
        dm = jax.vmap(jax.vmap(hz.to_modal))(jnp.asarray(d))
        rep = lambda a: jnp.broadcast_to(a[None], (n_members, *a.shape))  # noqa: E731
        xs = jax.tree.map(rep, self.x0)
        xs = xs.replace(temperature_variation=xs.temperature_variation + dm) if hasattr(xs, "replace") else \
            type(xs)(**{**xs.asdict(), "temperature_variation": xs.temperature_variation + dm})
        return xs  # leaves [M, N, …]

    def _crps(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fair CRPS per field [F] of the members ``x`` [M, N, D, F, lon, lat] against ``y`` [N, D, F, lon, lat]."""
        M = x.shape[0]
        w = self.w[None]
        a = np.abs(x - y[None]).mean(0)
        b = sum(np.abs(x[i] - x[j]) for i in range(M) for j in range(i + 1, M)) / (M * (M - 1))
        return ((a - b) * w).sum((0, 1, 3, 4)) / (w * np.ones_like(a)).sum((0, 1, 3, 4))

    def _growth(self, pert: np.ndarray, ctrl: np.ndarray) -> float:
        """Growth rate per day of the difference between a perturbed run and its twin, [N, D, F, …] each: the slope
        of ln d(t) from day 1 to the last day, d = the rms difference of a field, mean over fields and start days."""
        d = np.sqrt((((pert - ctrl) ** 2) * self.w[None]).sum((3, 4)) / (self.w.sum() * pert.shape[3]))  # [N, D, F]
        D = d.shape[1]
        if D < 2 or not np.isfinite(d).all() or (d <= 0).any():
            return float("nan")
        return float((np.log(d[:, -1] / d[:, 0]) / (D - 1)).mean())

    def ensemble(self, cands, days: int = 3, amp: float = 0.1, seed: int = 0, mu: float = 1.0) -> dict:
        """The reward of a SET of equations, the samples of the edit model's distribution, run as one ensemble: member
        m is the core with equation m from a start perturbed by white temperature noise (``amp`` K). Returned per
        member, all relative to the same ensemble without any term:

            det     the one-run reward of the equation's unperturbed twin at the last day
            shared  (CRPS₀ − CRPS) / CRPS₀ of the whole ensemble (the same for every member)
            loo     M · (CRPS of the ensemble without the member − CRPS) / CRPS₀: what the member adds to the set;
                    counted only up to zero for a member whose own run is worse than the core's (det < 0): in an
                    under-dispersed ensemble the CRPS pays any member for being different, also a wrong one
            guard   max(0, 1 − λ/λ₀): the growth rate of small differences the equation removed (the butterfly guard)
            reward  det + shared + loo − μ · guard,   −1 for a member that blew up

        ``cands`` = [(expr, coef)]; a member whose expression is not one term gets reward None."""
        jax = self.m["jax"]
        jnp = jax.numpy
        M, N = len(cands), len(self.dates)
        if M < 3:
            raise ValueError("an ensemble of equations needs at least three members")
        truth = self._truth(days)
        key = ("ens", M, days, amp, seed)
        if key not in self._cache:  # the ensemble without a term: the unperturbed starts and the M perturbed sets
            xp = self._perturbed(M, amp, seed)
            flat = jax.tree.map(lambda a, b: jnp.concatenate([a, b.reshape((M * N, *b.shape[2:]))]), self.x0, xp)
            rows = np.tile(np.arange(N), M + 1)
            o = self.run(None, flat, days, rows)
            self._cache[key] = (xp, o[:N], o[N:].reshape(M, N, *o.shape[1:]))
        xp, ctrl0, pert0 = self._cache[key]
        crps0 = self._crps(pert0, truth)
        lam0 = [self._growth(pert0[i], ctrl0) for i in range(M)]
        res = [dict(expr=e, det=None, loo=None, guard=None, growth=None, reward=None, failed=False) for e, _ in cands]
        pert, ok = [None] * M, []
        for i, (expr, coef) in enumerate(cands):
            term = self.term(expr, coef)
            if term is None:
                continue
            x = jax.tree.map(lambda a, b: jnp.concatenate([a, b[i]]), self.x0, xp)
            o = self.run(term, x, days, np.tile(np.arange(N), 2))
            if not np.isfinite(o).all():
                res[i].update(failed=True, reward=-1.0)
                continue
            ctrl, pert[i] = o[:N], o[N:]
            sc = self._score(ctrl[:, self.days - 1]) if days >= self.days else None
            if sc is not None:
                res[i]["det"] = float(((self.base[0] - sc[0]) / self.base[0]).mean()
                                      - self.lam * np.maximum(0.0, self.base[1] - sc[1]).mean())
            lam = self._growth(pert[i], ctrl)
            res[i]["growth"] = lam
            res[i]["guard"] = float(max(0.0, 1.0 - lam / lam0[i])) if np.isfinite(lam) and lam0[i] > 0 else 0.0
            ok.append(i)
        out = dict(members=res, crps0=crps0.tolist(), growth0=float(np.nanmean(lam0)), shared=None, crps=None,
                   spread_error=None, spread_error0=None)
        se = lambda x: float(np.sqrt((x.var(0, ddof=1) * self.w[None]).mean()  # noqa: E731
                                     / (((x.mean(0) - truth) ** 2) * self.w[None]).mean()))
        out["spread_error0"] = se(pert0)
        if len(ok) >= 3:
            x = np.stack([pert[i] for i in ok])
            crps = self._crps(x, truth)
            out["crps"], out["shared"] = crps.tolist(), float(((crps0 - crps) / crps0).mean())
            out["spread_error"] = se(x)
            for j, i in enumerate(ok):
                rest = self._crps(np.delete(x, j, 0), truth)
                loo = float(len(ok) * ((rest - crps) / crps0).mean())
                res[i]["loo_raw"] = loo
                res[i]["loo"] = min(loo, 0.0) if (res[i]["det"] or 0.0) < 0 else loo
                res[i]["reward"] = (res[i]["det"] or 0.0) + out["shared"] + res[i]["loo"] - mu * res[i]["guard"]
        else:
            for i in ok:
                res[i]["reward"] = (res[i]["det"] or 0.0) - mu * res[i]["guard"]
        return out

    # ---- a long run: does the equation survive, and is the mean state it settles into nearer the analysed one
    def stability(self, expr: str, coef, days: int = 30, n_dates: int = 1) -> dict | None:
        """The equation in runs of ``days`` from the first ``n_dates`` start days, against the same runs without it:

            reward = (E₀ − E)/E₀ − λ · max(0, A₀ − A),   −1 when the run blows up

        E: the squared error of the fields' means over the last third of the run against ERA5's means of the same
        days (the drift of the mean state), A: the amplitude of the departures from the zonal mean over the analysed
        one (a run that survives by going flat is not stable in the sense meant)."""
        term = self.term(expr, coef)
        if term is None:
            return None
        jax = self.m["jax"]
        n = min(n_dates, len(self.dates))
        x0, rows = jax.tree.map(lambda a: a[:n], self.x0), np.arange(n)
        truth = self._truth(days, n)
        k0 = days - max(1, days // 3)

        def stats(o):
            w = self.w[None]
            err = (((o[:, k0:].mean(1) - truth[:, k0:].mean(1)) ** 2) * self.w).sum((0, 2, 3))
            eddy = lambda a: np.sqrt((((a - a.mean(-2, keepdims=True)) ** 2) * w).mean((0, 1, 3, 4)))  # noqa: E731
            return err, eddy(o[:, k0:]) / eddy(truth[:, k0:])

        key = ("long", days, n)
        if key not in self._cache:
            o = self.run(None, x0, days, rows)
            if not np.isfinite(o).all():
                raise RuntimeError(f"the Dinosaur core without a term does not survive {days} days")
            self._cache[key] = stats(o)
        e0, a0 = self._cache[key]
        o = self.run(term, x0, days, rows)
        bad = ~np.isfinite(o).all((0, 2, 3, 4))
        if bad.any():
            return dict(reward=-1.0, failed_day=int(np.argmax(bad)) + 1, drift=None, eddy=None, eddy0=a0.tolist())
        e, a = stats(o)
        return dict(reward=float(((e0 - e) / e0).mean() - self.lam * np.maximum(0.0, a0 - a).mean()), failed_day=None,
                    drift=((e0 - e) / e0).tolist(), eddy=a.tolist(), eddy0=a0.tolist())
