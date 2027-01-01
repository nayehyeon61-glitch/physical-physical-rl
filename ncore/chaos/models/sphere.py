"""Stage 2, the global atmosphere: Dinosaur's primitive equations (the dynamical core of NeuralGCM) with Held & Suarez'
forcing, as a model with a correction, and the reward's physics on the sphere.

The truth is the core with Held & Suarez' (1994) forcing: a relaxation of the temperature to a radiative equilibrium
that is warm at the equator and cold at the poles (the sun's differential heating) and a friction near the ground. An
imperfect model has a wrong equator-to-pole difference or wrong rates (``SphereParams``). The correction terms act on
the same processes, on the zonal mean (``.m``) and on the eddies (``.e``) apart.

``blocks`` gives the same four vectors as the plane's models, in the same order, so that what a policy learnt there has
the same meaning here:

    energy     the Lorenz cycle (Peixoto & Oort ch. 14; Frisius & Fraedrich 4.7.2): A_Z, A_E, K_E, K_Z, the generation
               G_Z by the heating, the conversions A_Z -> A_E -> K_E -> K_Z and A_Z -> K_Z, (a place for the mountains)
    geometry   the Eliassen-Palm flux's two parts as transfers between the zonal mean and the eddies, for the long waves
               (zonal wavenumbers 1-5) and the cyclone waves; the lean of the troughs with latitude (momentum flux) in the
               upper and the lower half, and with height (heat flux)
    wave       the eastward angular phase speed of zonal wavenumbers 1-6 in middle latitudes
    entropy    the production implied by the heating, -<Q' / T> with Q' the heating without its global mean (the atmosphere
               takes heat where it is warm and gives it where it is cold, W/kg/K), the frictional production
               <dissipation> / T, the share of the mass where friction does work on the flow instead of taking it

Pressure is sigma times a constant surface pressure in the budgets, so they close to a few per cent, not to round-off.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import (coordinate_systems, primitive_equations, primitive_equations_states, scales, sigma_coordinates,
                      spherical_harmonic, time_integration, xarray_utils)

from ncore.chaos import plane
from ncore.chaos.spectral import Grid


class SphereParams(NamedTuple):
    dTy: float = 60.0  # K, equator-to-pole difference of the radiative equilibrium: the sun's differential heating
    kf: float = 1.0  # 1/day, friction at the ground
    ka: float = 1.0 / 40.0  # 1/day, thermal relaxation aloft
    ks: float = 1.0 / 4.0  # 1/day, thermal relaxation at the ground on the equator


# name, scale of a unit action: K of dTy, 1/day of friction, share of the thermal relaxation rate
TERMS = (("heat", 10.0), ("drag.m", 0.5), ("drag.e", 0.5), ("therm.m", 0.5), ("therm.e", 0.5))


class _Forcing(time_integration.ExplicitODE):
    def __init__(self, sphere, p, a):
        self.sphere, self.p, self.a = sphere, p, a

    def explicit_terms(self, state):
        return self.sphere.forcing(state, self.p, self.a)[0]


class Sphere:
    TERMS = TERMS
    drain, lives = 0.0, 0.0  # above 0: the core without its filter (``cut``)
    beyond = None  # the core on a finer grid on which the waves that this grid cannot hold are followed during a step (``Earth.follow``)
    remat = False  # True: a gradient through a step computes its short steps again instead of keeping them
    hourly = None  # what the equations miss in an hour, added to them every hour (``ncore.chaos.hourly``)

    def __init__(self, grid: str = "T21", layers: int = 8, dt_minutes: float = 30.0, step_hours: float = 24.0, sigma_b: float = 0.7):
        units = scales.units
        self.coords = c = coordinate_systems.CoordinateSystem(getattr(spherical_harmonic.Grid, grid)(), sigma_coordinates.SigmaCoordinates.equidistant(layers))
        self.specs = ps = primitive_equations.PrimitiveEquationsSpecs.from_si()
        nd = lambda q: float(ps.nondimensionalize(q))  # noqa: E731
        self.K, self.per_day, self.ms, self.day = nd(1.0 * units.degK), nd(1.0 / units.day), nd(1.0 * units.meter / units.second), nd(1.0 * units.day)
        self.p0 = nd(1e5 * units.pascal)
        init, aux = primitive_equations_states.isothermal_rest_atmosphere(coords=c, physics_specs=ps, p0=1e5 * units.pascal, p1=5e3 * units.pascal)
        self._init, self.ref = init, aux[xarray_utils.REF_TEMP_KEY]
        self.primitive = primitive_equations.PrimitiveEquations(self.ref, primitive_equations.truncated_modal_orography(aux[xarray_utils.OROGRAPHY], c), c, ps)
        self.dt, self.substeps = nd(dt_minutes * units.minute), int(round(step_hours * 60.0 / dt_minutes))
        cutoff, hz = 0.8, c.horizontal
        self.filters = [time_integration.exponential_step_filter(hz, self.dt, tau=0.0087504, order=1.5, cutoff=cutoff)]
        self.held = int(cutoff * (hz.total_wavenumbers - 1))  # the last total wavenumber that the filter leaves alone; it clears those after the next in a step
        self.sigma, self.dsig = np.asarray(c.vertical.centers), np.asarray(c.vertical.layer_thickness)
        self.sin_lat = np.asarray(hz.nodal_axes[1])
        self.lat, self.cos_lat = np.arcsin(self.sin_lat), np.asarray(hz.cos_lat)
        self.w_lat = np.asarray(hz.quadrature_weights)[0] / np.asarray(hz.quadrature_weights)[0].sum()  # [lat], sums to 1
        self.ddphi = np.gradient(np.eye(len(self.lat)), self.lat, axis=0).T.astype(np.float32)  # f @ ddphi = df/dphi along the last axis
        self.ddsig = np.gradient(np.eye(layers), self.sigma, axis=0).astype(np.float32)  # ddsig @ f = df/dsigma along the first axis
        self.bl = np.maximum(0.0, (self.sigma - sigma_b) / (1.0 - sigma_b))[:, None, None]  # the boundary layer's share
        self.upper, self.lower = (self.sigma < 0.5).astype(np.float32), (self.sigma >= 0.5).astype(np.float32)
        self.mid = ((np.abs(self.lat) > np.radians(30)) & (np.abs(self.lat) < np.radians(60))).astype(np.float32)
        self.fgrid = Grid(*hz.nodal_shape)  # only for the zonal Fourier helpers of ``plane`` (longitude is the next-to-last axis)
        m_mesh, l_mesh = hz.modal_mesh
        self.large = ((np.asarray(l_mesh) >= 1) & (np.asarray(l_mesh) <= 6)).astype(np.float32)
        self.term_names, self.n_terms = tuple(t[0] for t in self.TERMS), len(self.TERMS)
        self.term_scale = np.array([t[1] for t in self.TERMS], np.float32)

    def cut(self, drain: float, lives: float = 0.0, power: float = 8.0, beyond: str = "T31"):
        """Takes the core's own filter away, which clears every wave beyond ``held`` at every short step. The equations are then cut at the last wavenumber n_c of the grid and nowhere
        before, and what the flow sends beyond it goes as the waves' deaths do: at the rate drain S(t) (n / n_c)^power, S(t) the rms vorticity (turns 42 and 43 of the loop).

        ``lives``: above 0 a part of it comes back. The waves n > n_c that the equations F make out of those of the grid live on for the time tau_n = lives (n_c / n)^2 / S(t), and

            C(X) = P_<[F'(X) tau P_>F(X)]

        is what they do meanwhile to the waves of the grid (stage 1's back.2). It is read on the finer grid ``beyond`` (:meth:`reply`)."""
        m, l = (np.asarray(v) for v in self.coords.horizontal.modal_axes)
        top = int(l[-1]) - 1  # the last total wavenumber is cut by the grid's own operators
        kept, rate = jnp.asarray((np.abs(m)[:, None] <= top) & (l[None] <= top), jnp.float32), jnp.asarray(drain * self.dt * (l / top) ** power, jnp.float32)

        def lose(_, x):
            strain = jnp.sqrt((x.vorticity**2).sum((-1, -2)).mean() / (4.0 * np.pi))
            return jax.tree.map(lambda q: q * kept * jnp.exp(-strain * rate), x)

        self.filters, self.drain, self.lives = [lose], float(drain), float(lives)
        if lives:
            self.see(beyond)

    def see(self, beyond: str = "T31"):
        """Makes ready the finer grid on which :meth:`reply` reads what the equations make beyond their own."""
        c, top = self._between(beyond), int(np.asarray(self.coords.horizontal.modal_axes[1])[-1]) - 1
        m2, l2 = (np.asarray(v) for v in c.horizontal.modal_axes)
        hidden = ~((np.abs(m2)[:, None] <= top) & (l2[None] <= top)) & (l2[None] < l2[-1])
        self._share = lambda power: jnp.asarray(np.where(hidden, (top / np.maximum(l2[None], 1.0)) ** power, 0.0), jnp.float32)
        with jax.ensure_compile_time_eval():  # a term may ask for it first while a step is being compiled, and it must outlive that
            self._finer = primitive_equations.PrimitiveEquations(self.ref, self._raise(self.primitive.orography), c, self.specs)

    def _between(self, beyond: str):
        """The finer grid, and how the waves of this one stand in its numbers and are taken out of them."""
        m, l = (np.asarray(v) for v in self.coords.horizontal.modal_axes)
        c, (M, L), top = coordinate_systems.CoordinateSystem(getattr(spherical_harmonic.Grid, beyond)(), self.coords.vertical), self.coords.horizontal.modal_shape, int(l[-1]) - 1
        kept = np.asarray((np.abs(m)[:, None] <= top) & (l[None] <= top), np.float32)
        self._raise = lambda v: jnp.zeros(v.shape[:-2] + c.horizontal.modal_shape, v.dtype).at[..., :M, :L].set(v * kept)
        self._lower = lambda v: v[..., :M, :L] * kept
        return c

    def lift(self, x):
        """The state as :meth:`march` takes it: itself, or on the finer grid with nothing beyond its own waves."""
        return x if self.beyond is None else jax.tree.map(self._raise, x)

    def resolved(self, X):
        """The waves of this grid in a state that :meth:`march` has made."""
        return X if self.beyond is None else jax.tree.map(self._lower, X)

    def reply(self, x, past=None):
        """The tendency by the waves beyond the grid that live on (:meth:`cut`). ``past``: ``[(lives, power)]`` in place of the core's own life of them, lives (n_c / n)^power / S(t)."""
        strain, X = jnp.sqrt((x.vorticity**2).sum((-1, -2)).mean() / (4.0 * np.pi)), jax.tree.map(self._raise, x)
        life = sum(c * self._share(q) for c, q in (((self.lives, 2.0),) if past is None else past)) / strain
        hidden = jax.tree.map(lambda v: v * life, self._finer.explicit_terms(X))
        return jax.tree.map(self._lower, jax.jvp(self._finer.explicit_terms, (X,), (hidden,))[1])

    # ---- the forcing: Held & Suarez' with the parameters ``p`` and the correction ``a``
    def _nodal(self, state):
        c, hz = self.coords, self.coords.horizontal
        aux = primitive_equations.compute_diagnostic_state_sigma(state=state, coords=c)
        u, v = aux.cos_lat_u[0] / self.cos_lat, aux.cos_lat_u[1] / self.cos_lat
        T = self.ref[:, None, None] + aux.temperature_variation
        ps = jnp.exp(hz.to_nodal(state.log_surface_pressure))
        return aux, u, v, T, ps

    def forcing(self, state, p: SphereParams, a=None):
        """The tendency of the state by friction and heating, and the same as nodal fields (Fu, Fv, Q)."""
        hz, kappa = self.coords.horizontal, self.specs.kappa
        s = jnp.zeros(self.n_terms) if a is None else jnp.asarray(a) * self.term_scale
        aux, u, v, T, ps = self._nodal(state)
        zm, ed = Grid.zonal, Grid.eddy
        kv_m, kv_e = (p.kf + s[1]) * self.per_day * self.bl, (p.kf + s[2]) * self.per_day * self.bl
        Fu, Fv = -kv_m * zm(u) - kv_e * ed(u), -kv_m * zm(v) - kv_e * ed(v)
        pp = self.sigma[:, None, None] * ps / self.p0
        Teq = jnp.maximum(200.0 * self.K, pp**kappa * (315.0 * self.K - (p.dTy + s[0]) * self.K * self.sin_lat**2
                                                       - 10.0 * self.K * jnp.log(pp) * self.cos_lat**2))
        kt = (p.ka + (p.ks - p.ka) * self.bl * self.cos_lat**4) * self.per_day
        Q = -kt * ((1.0 + s[3]) * zm(T - Teq) + (1.0 + s[4]) * ed(T - Teq))
        F = hz.to_modal(jnp.stack([Fu, Fv]) / self.cos_lat)  # the force as cos(lat) F / cos(lat)^2, as Dinosaur's operators want it
        tend = primitive_equations.State(vorticity=hz.curl_cos_lat((F[0], F[1])), divergence=hz.div_cos_lat((F[0], F[1])),
                                         temperature_variation=hz.to_modal(Q), log_surface_pressure=jnp.zeros_like(state.log_surface_pressure))
        return tend, (Fu, Fv, Q)

    def _equation(self, p, a):
        return time_integration.compose_equations([self.primitive, _Forcing(self, p, a)])

    def march(self, x, p: SphereParams, a, n: int, every: int = 4):
        """``n`` short steps; the reply of the waves beyond the grid is read anew every ``every`` of them. With a core ``beyond`` the state is one of :meth:`lift` and stays one. With a physics of an
        hour ``n`` is a whole number of hours, the first of which is ``p.hour``."""
        if self.hourly is not None:
            m = self.hour_steps
            assert n % m == 0, "the physics of an hour is added after whole hours"
            return jax.lax.scan(lambda x, k: (self.hourly.add(self._march(x, p, a, m, min(every, m)), p.context, (p.hour + k) % 24, self), None), x, jnp.arange(n // m))[0]
        return self._march(x, p, a, n, every)

    @property
    def hour_steps(self) -> int:
        """The short steps of an hour."""
        return max(1, round(self.day / 24.0 / self.dt))

    def _march(self, x, p, a, n, every):
        if self.beyond is not None:
            return self.beyond.march(x, p, a, n * round(self.dt / self.beyond.dt), every)
        f = time_integration.step_with_filters(time_integration.imex_rk_sil3(self._equation(p, a), self.dt), self.filters)

        def some(u, _):
            push = self.reply(u) if self.lives else None
            one = lambda v, _: (f(v) if push is None else jax.tree.map(lambda q, r: q + self.dt * r, f(v), push), None)  # noqa: E731
            return jax.lax.scan(jax.checkpoint(one) if self.remat else one, u, None, length=every if self.lives else n)[0], None

        assert not self.lives or n % every == 0, "the short steps come in parts of ``every``"
        return jax.lax.scan(some, x, None, length=n // every if self.lives else 1)[0]

    def step(self, x, p: SphereParams, a=None):
        return self.resolved(self.march(self.lift(x), p, a, self.substeps))

    # ---- states
    def rest(self, key, p):
        x = self._init(key)
        return primitive_equations.State(vorticity=x.vorticity, divergence=x.divergence, temperature_variation=x.temperature_variation,
                                         log_surface_pressure=x.log_surface_pressure)

    def _psi(self, vorticity):
        return self.coords.horizontal.to_nodal(self.coords.horizontal.inverse_laplacian(vorticity))

    def track(self, x, p):
        return self._psi(x.vorticity) / self.ms  # the stream function of every layer (m/s times the radius)

    def perturb(self, key, x, size):
        """Add a random large-scale stream function (total wavenumbers 1-6) of rms ``size`` (the units of ``track``)."""
        hz = self.coords.horizontal
        r = hz.to_modal(jax.random.normal(key, (len(self.sigma),) + hz.nodal_shape)) * self.large
        r = r * size * self.ms / jnp.sqrt((hz.to_nodal(r) ** 2).mean())
        return x.replace(vorticity=x.vorticity + hz.laplacian(r)) if hasattr(x, "replace") else primitive_equations.State(
            vorticity=x.vorticity + hz.laplacian(r), divergence=x.divergence, temperature_variation=x.temperature_variation,
            log_surface_pressure=x.log_surface_pressure)

    # ---- the reward's physics
    def _omega(self, aux):
        """omega / p_s on the layers (per unit of the model's time), from the continuity equation."""
        sdot = jnp.pad(aux.sigma_dot_full, ((1, 1), (0, 0), (0, 0)))  # d(sigma)/dt at all layer boundaries, 0 at top and ground
        conv = aux.divergence + aux.u_dot_grad_log_sp
        dlnps = -(conv * self.dsig[:, None, None]).sum(0)
        return self.sigma[:, None, None] * (dlnps + aux.u_dot_grad_log_sp) + 0.5 * (sdot[1:] + sdot[:-1])

    def fields(self, x, p: SphereParams, a=None):
        """Nodal fields in SI units ``[layer, lon, lat]``: u, v (m/s), T (K), w = omega / p_s (1/s), Q (K/s), Fu, Fv
        (m/s^2), psi and its tendency dpsi (m/s and m/s^2, times the radius)."""
        aux, u, v, T, ps = self._nodal(x)
        _, (Fu, Fv, Q) = self.forcing(x, p, a)
        w = self._omega(aux)
        eq = self._equation(p, a)
        dvor = eq.explicit_terms(x).vorticity + eq.implicit_terms(x).vorticity
        sec = self.day / 86400.0  # nondimensional time units per second
        return dict(u=u / self.ms, v=v / self.ms, T=T / self.K, w=w * sec, Q=Q / self.K * sec, Fu=Fu / self.ms * sec, Fv=Fv / self.ms * sec,
                    psi=self._psi(x.vorticity) / self.ms, dpsi=self._psi(dvor) / self.ms * sec)

    def _mean(self, a):
        """Mass-weighted global mean of a zonal-mean profile ``[layer, lat]`` (or of a field ``[layer, lon, lat]``)."""
        a = a.mean(-2) if a.ndim == 3 else a
        return ((a * self.w_lat).sum(-1) * self.dsig).sum()

    def energy_cycle(self, f: dict) -> dict:
        """The Lorenz cycle in J/kg and W/kg. The budgets (steady state, up to the sigma-for-pressure approximation and the
        model's own diffusion): G_Z = C_ZA_EA + C_ZA_ZK, G_E + C_ZA_EA = C_EA_EK, C_EA_EK = C_EK_ZK + D_E,
        C_EK_ZK + C_ZA_ZK = D_Z."""
        R, cp, kappa, radius = 287.0, 1004.0, self.specs.kappa, 6.371e6
        zm = lambda x: x.mean(-2)  # noqa: E731  [layer, lat]
        cov = lambda x, y: (Grid.eddy(x) * Grid.eddy(y)).mean(-2)  # noqa: E731
        area = lambda x: (x * self.w_lat).sum(-1, keepdims=True)  # noqa: E731  the mean over a sigma surface
        ddphi = lambda x: x @ self.ddphi  # noqa: E731
        sig = self.sigma[:, None]
        u, v, T, w = f["u"], f["v"], f["T"], f["w"]
        uz, vz, Tz, wz = zm(u), zm(v), zm(T), zm(w)
        Tg = area(Tz)
        theta_g = Tg * sig**-kappa
        dth = self.ddsig @ theta_g  # d(theta)/d(sigma) of the global mean, < 0
        gamma = -kappa * theta_g / (Tg * sig * dth)  # 1/K
        Td, wd = Tz - Tg, wz - area(wz)
        theta_d = Td * sig**-kappa
        dth_d = self.ddsig @ theta_d
        cosl, tanl = self.cos_lat, np.tan(self.lat)
        o = {"E_ZA": 0.5 * cp * self._mean(gamma * Td**2), "E_EA": 0.5 * cp * self._mean(gamma * cov(T, T)),
             "E_EK": 0.5 * self._mean(cov(u, u) + cov(v, v)), "E_ZK": 0.5 * self._mean(uz**2 + vz**2),
             "C_ZA_EA": -cp * self._mean(gamma * (cov(v, T) * ddphi(Tz) / radius + sig**kappa * cov(w, T) * dth_d)),
             "C_EA_EK": -R * self._mean(cov(w, T) / sig), "C_ZA_ZK": -R * self._mean(wd * Td / sig),
             "C_EK_ZK": self._mean(cov(u, v) * cosl * ddphi(uz / cosl) / radius + cov(v, v) * ddphi(vz) / radius - vz * cov(u, u) * tanl / radius
                                   + cov(w, u) * (self.ddsig @ uz) + cov(w, v) * (self.ddsig @ vz)),
             "G_ZA": cp * self._mean(gamma * (zm(f["Q"]) - area(zm(f["Q"]))) * Td), "G_EA": cp * self._mean(gamma * cov(f["Q"], T)),
             "D_ZK": -self._mean(uz * zm(f["Fu"]) + vz * zm(f["Fv"])), "D_EK": -self._mean(cov(u, f["Fu"]) + cov(v, f["Fv"])),
             "C_TOPO": 0.0 * Tg.sum()}
        return o

    def blocks(self, x, p: SphereParams, a=None):
        f = self.fields(x, p, a)
        g, radius, cp, kappa = self.fgrid, 6.371e6, 1004.0, self.specs.kappa
        e = self.energy_cycle(f)
        u, v, T, psi = f["u"], f["v"], f["T"], f["psi"]
        sign = np.sign(self.lat)
        zm = lambda x: x.mean(-2)  # noqa: E731
        ddphi = lambda x: x @ self.ddphi  # noqa: E731
        half = lambda prof, which: ((prof * self.w_lat).sum(-1) * self.dsig * which).sum(-1)  # noqa: E731  [.., layer, lat] -> one half of the mass
        both = lambda prof: half(prof, self.upper + self.lower)  # noqa: E731
        band = lambda x_m: jnp.stack(plane._bands(x_m))  # noqa: E731  [.., M] -> (long, cyclone)
        uv_m, vT_m = plane._cov_m(g, u, v), plane._cov_m(g, v, T)  # [layer, M, lat]
        var_m = plane._cov_m(g, psi, psi)
        m = np.arange(1, g.nx // 2 + 1, dtype=np.float32)
        Tz, uz = zm(T), zm(u)
        Tg = (Tz * self.w_lat).sum(-1, keepdims=True)
        sig = self.sigma[:, None]
        gamma = -kappa * (Tg * sig**-kappa) / (Tg * sig * (self.ddsig @ (Tg * sig**-kappa)))
        mv = lambda a_: jnp.moveaxis(a_, 1, 0)  # noqa: E731  [layer, M, lat] -> [M, layer, lat]
        conv_bt = band(jnp.moveaxis(both(-mv(uv_m) * self.cos_lat * ddphi(uz / self.cos_lat) / radius), 0, -1))
        conv_bc = band(jnp.moveaxis(both(-cp * gamma * mv(vT_m) * ddphi(Tz) / radius), 0, -1))
        # the lean of the troughs with latitude: the poleward momentum flux over m var(psi), upper and lower half
        flux = lambda which: band(jnp.moveaxis(half(mv(uv_m) * sign * self.cos_lat, which), 0, -1))  # noqa: E731
        amp = lambda which: band(jnp.moveaxis(half(mv(var_m), which), 0, -1) * m)  # noqa: E731
        tilt_h = jnp.stack([-flux(w_) / (amp(w_) + 1e-6) for w_ in (self.upper, self.lower)])  # [2, 2], d(phase)/d(latitude), poleward flux < 0
        # the lean with height: the phase of the upper half's wave before the lower half's (westward > 0), middle latitudes
        up = (psi * (self.upper * self.dsig)[:, None, None]).sum(0) / (self.upper * self.dsig).sum()
        lo = (psi * (self.lower * self.dsig)[:, None, None]).sum(0) / (self.lower * self.dsig).sum()
        a_up, a_lo = g.xfft(up)[1:g.nx // 2 + 1], g.xfft(lo)[1:g.nx // 2 + 1]  # [M, lat]
        cross = ((a_up * jnp.conj(a_lo)) * (self.w_lat * self.mid)).sum(-1)
        co, quad = plane._bands(jnp.real(cross)), plane._bands(jnp.imag(cross))  # the upper wave to the west of the lower one: > 0
        tilt_v = jnp.stack([jnp.sin(jnp.arctan2(q, c)) for q, c in zip(quad, co)])
        geometry = jnp.concatenate([conv_bt, tilt_h.reshape(-1), conv_bc, tilt_v, jnp.zeros(3)])  # the last three: the mountains' place
        # phase speeds: d(arg a)/dt of the upper half's stream function, zonal wavenumbers 1-6, radians per day to the east
        d_up = (f["dpsi"] * (self.upper * self.dsig)[:, None, None]).sum(0) / (self.upper * self.dsig).sum()
        da = g.xfft(d_up)[1:7]
        wgt = self.w_lat * self.mid
        rot = -(jnp.imag(da * jnp.conj(a_up[:6])) * wgt).sum(-1)
        wave = 86400.0 * rot / (m[:6] * ((jnp.abs(a_up[:6]) ** 2) * wgt).sum(-1) + 1e-6)
        diss = -(u * f["Fu"] + v * f["Fv"])
        heat = f["Q"] - self._mean(f["Q"])  # the heating without its global mean: what moves heat from warm to cold places
        entropy = jnp.stack([-cp * self._mean(heat / T), self._mean(diss) / Tg.mean(), self._mean((diss < 0).astype(T.dtype))])
        energy = jnp.stack([e[k] for k in plane.ENERGY_KEYS])
        return {"energy": energy, "geometry": geometry, "wave": wave, "entropy": entropy}


def make_task(grid: str = "T21", layers: int = 8, bank: int = 768, horizon: int = 24, **kw):
    """The twin experiment of stage 2: the model's sun is too weak (an equator-to-pole difference of 50 K for 60 K) and
    its friction too strong (1.5 for 1 per day)."""
    from ncore.chaos.tasks import Task
    m = Sphere(grid, layers)
    return Task(m, SphereParams(), SphereParams(dTy=50.0, kf=1.5), m.term_names, {"heat": 1.0, "drag.m": -1.0, "drag.e": -1.0}, horizon,
                dict(n=bank, spinup=300, twins=16, batch=16))
