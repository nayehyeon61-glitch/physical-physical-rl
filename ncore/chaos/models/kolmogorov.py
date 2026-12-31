"""Stage 1, local turbulence: HydroGym's Kolmogorov flow (``hydrogym.jax.envs.kolmogorov``) as a model with a correction.

The flow is HydroGym's own: its ``FlowConfig`` (Reynolds number, stirring sin(k y) in x), its pseudo-spectral equation
and its Runge-Kutta / Crank-Nicolson solver. The truth is that flow as it is. An imperfect model is the same flow with a
wrong stirring strength, a wrong viscosity or a friction that is not there (``KolmoParams``). The correction terms are
HydroGym's four actuators a_i sin(k_i y) (its action space), and a viscosity and a friction on top; they enter through
the equation's ``control_term``, the place where HydroGym applies its control.

A second kind of imperfection is the one every model of the atmosphere has: the grid is too coarse (``local``). The
truth is HydroGym's flow on a fine grid; the model is the same equation on a coarse one, started from the truth's large
scales, and what it misses in a step (the stresses of the scales it does not have) is learnt from pairs of the truth's
states as in stage 2 (``ncore.chaos.residual``). There the strengths of the learnt parts follow a law of the scale that
is written in numbers without units, so what is found here can be carried to the globe.

x is the direction of the stirred jets, so the zonal mean of the reward's physics is the mean over x: the stirring makes
zonal kinetic energy, the jets' instability hands it to the eddies (here the eddies take from the mean flow, the other
way round than in the atmosphere, where they are fed by heat and give to the jet), viscosity dissipates both.
"""
from __future__ import annotations

import copy
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hydrogym.jax.envs.kolmogorov import FlowConfig, PseudoSpectralNavierStokes2D
from hydrogym.jax.solvers.base import RungeKuttaCrankNicolson

from ncore.chaos import attractor as A
from ncore.chaos import plane
from ncore.chaos.residual import LAW, Corrected
from ncore.chaos.spectral import Grid


class KolmoParams(NamedTuple):
    dforce: float = 0.0  # error of the stirring's strength, as a share of HydroGym's sin(k y)
    dnu: float = 0.0  # error of the viscosity
    drag: float = 0.0  # a linear friction that HydroGym's flow does not have
    actor: Any = None  # the weights of the column's mean net, if an agent has made them its own (``apg``)


# name, scale of a unit action
TERMS = (("force1", 0.2), ("force2", 0.2), ("force3", 0.2), ("force4", 0.2), ("visc", 0.01), ("drag", 0.05)) + LAW


class _Equation(PseudoSpectralNavierStokes2D):
    """HydroGym's equation; the control is a function ``omega_hat -> vorticity source`` instead of a force field."""

    def control_term(self, omega_hat, control_field=None):
        return jnp.zeros_like(omega_hat) if control_field is None else control_field(omega_hat)


class Kolmogorov(Corrected):
    layers = 1
    stochastic = True  # ``step`` takes a key (which only a model with a ``residual`` uses)
    parts = 1  # in how many equal parts of a step the errors are made good: more than one if they were learnt for a shorter step

    def __init__(self, n: int = 64, Re: float = 40.0, k: int = 4, dt: float = 5e-3, substeps: int = 100, modes: tuple = (4, 5, 6, 7)):
        self.flow = FlowConfig(Re=Re, k=k, grid_size=(n, n))
        self.eq = _Equation(self.flow)
        self.solver = RungeKuttaCrankNicolson(self.flow, dt, 1, self.eq)
        self.grid, self.dt, self.substeps = Grid(n, n), float(dt), int(substeps)
        self.band, self.by_scale = None, True  # ``[B, D]`` the scales the track is sorted in (``local``); then the features have a part "scale"
        y, zero = self.eq.y, jnp.zeros((n, n // 2 + 1), jnp.complex64)
        native = PseudoSpectralNavierStokes2D.control_term  # a force (a sin(k y), 0) as HydroGym turns it into a source
        self.actuators = jnp.stack([native(self.eq, zero, (jnp.sin(kk * y), jnp.zeros_like(y))) for kk in modes])
        self.stir = self.eq.forcing_term()
        self.term_names, self.n_terms = tuple(t[0] for t in TERMS), len(TERMS)
        self.term_scale = np.array([t[1] for t in TERMS], np.float32)
        # a state as a vector: real and imaginary part of the modes the grid resolves, one of every pair k, -k
        g = self.grid
        half = (g.mask > 0) & (g.K2 > 0) & ((g.KY > 0) | (g.KX > 0))
        self.kept = np.nonzero(half.reshape(-1))[0]
        K = np.sqrt(g.K2.reshape(-1)[self.kept])
        self.shell, self.step_time = np.round(K).astype(int), self.dt * self.substeps
        self.in_band = np.stack([(np.arange(self.shell.max() + 1) >= max(a, 1)) & (np.arange(self.shell.max() + 1) <= b) for a, b in LOCAL_BANDS]).astype(np.float32)
        self.wavenumber, self.part = np.tile(self.shell, 2), np.zeros(2 * K.size, int)
        self.weight = np.tile(1.0 / K, 2) / n**2  # the sum of (weight x number)^2 is the kinetic energy, the mean of |u|^2 / 2
        self.channel_weight, self.area = np.full(2, 0.5), np.full(n * n, 1.0 / (n * n))
        self.mirror = np.array([((-i) % n) * (n // 2 + 1) for i in range(1, n // 2)]), np.array([i * (n // 2 + 1) for i in range(1, n // 2)])

    # ---- the eddies beyond the grid: the term ``beyond``, the same as on the globe (``Earth.follow``)
    beyond = None  # the model on the finer grid
    unseen = begun = None  # ``[J, N, N // 2 + 1]`` what the attractor holds there; the same of the days that runs begin with, where it is known

    def follow(self, grid: int = 48):
        """The eddies just beyond this grid live by the equation itself on a finer ``grid``. Those of this grid carry, strain and feed them, and they act back:

            C(zeta, t) = P_<[F(zeta + h) - F(zeta)],    dh/dt = P_>F(zeta + h).

        There is no constant in it: the viscosity is their death (on the globe, which has none, the deaths of ``Sphere.cut`` are). It costs a step of the finer grid."""
        self.beyond = Kolmogorov(int(grid), self.flow.Re, self.flow.k, self.dt, self.substeps)

    def lift(self, w_hat):
        """The state on the finer grid of :meth:`follow`, with nothing beyond its own eddies."""
        if self.beyond is None:
            return w_hat
        n, N = self.grid.nx, self.beyond.grid.nx
        rows = np.r_[0:n // 2, N - n // 2:N]
        full = jnp.zeros(w_hat.shape[:-2] + (N, N // 2 + 1), jnp.complex64)
        return full.at[..., rows[:, None], np.arange(n // 2 + 1)].set((w_hat * self.grid.mask).astype(jnp.complex64)) * (N / n) ** 2

    def resolved(self, w_hat):
        return w_hat if self.beyond is None else filtered(self.beyond, self, w_hat)

    def nothing(self):
        return jnp.zeros((self.beyond.grid.nx, self.beyond.grid.nx // 2 + 1), jnp.complex64)

    def told(self, states, unit: float, p: KolmoParams = KolmoParams()):
        """What the past tells of the eddies beyond the grid: what each of the ``states`` ``[n, ..]`` of a run, ``unit`` of time apart, holds there by all that came before it (the first: nothing).
        The hidden eddies live by their own equation while the seen ones are put back to what they were. Whatever they began with is forgotten: the energy of the difference between two beginnings
        falls by a factor of 3 in half a unit of time (on the globe by 2.5 to 2.9 a day, ``finer.told``)."""
        def go(h, x):
            full = self.beyond.run(self.lift(x) + h, p, None, round(unit / self.dt))
            return full - self.lift(self.resolved(full)), h
        return jax.lax.scan(go, self.nothing(), jnp.asarray(states))[1]

    def draw(self, key, p=None):
        return self.unseen[jax.random.randint(key, (), 0, self.unseen.shape[0])]

    def first(self, key, p=None, which=None):
        """The eddies beyond the grid that a run begins with: its own, which are the number ``which`` of ``begun``, or if they are not known (-1) those of another state of the attractor."""
        other = self.draw(key, p)
        return other if which is None or self.begun is None else jnp.where(which >= 0, self.begun[jnp.maximum(which, 0)], other)

    def renew(self, key, h, keep, p=None):
        """As ``Earth.renew`` (``attractor.renewed``)."""
        edge = float(np.abs(self.grid.KX[self.grid.mask > 0]).max())
        return A.renewed(h, self.unseen.mean(0), self.draw(key, p), keep, np.sqrt(self.beyond.grid.K2) / edge)

    def step_with(self, w_hat, h, p, a=None, key=None):
        """:meth:`step` of a model that follows the eddies beyond its grid, from a state that holds ``h`` there: the state a step later, and its own eddies beyond the grid."""
        for i in range(self.parts):
            full = self.beyond.run(self.lift(w_hat) + h, p, a, self.substeps // self.parts)
            w_hat = self.resolved(full)
            h = full - self.lift(w_hat)
            if self.residual is not None:
                w_hat = self.make_good(w_hat, None, a, key if key is None or self.parts == 1 else jax.random.fold_in(key, i), p.actor)
        return w_hat, h

    # ---- the interface of ``residual.Corrected``
    def flat(self, w_hat):
        c = w_hat.reshape(-1)[self.kept]
        return jnp.concatenate([c.real, c.imag])

    def unflat(self, v):
        c, n = v[: self.kept.size] + 1j * v[self.kept.size:], self.grid.nx
        full = jnp.zeros(n * (n // 2 + 1), jnp.complex64).at[self.kept].set(c)
        return full.at[self.mirror[0]].set(jnp.conj(full[self.mirror[1]])).reshape(n, n // 2 + 1)  # ky = 0 holds both k and -k

    # ---- the box as points with the flow around them (``ncore.chaos.local``)
    def to_grid(self, v):
        """``[2, P]`` a vector of ``flat`` as the wind u, v."""
        g, psi = self.grid, self.grid.inv_lap(self.unflat(v))
        return jnp.stack([g.ifft(-g.dy(psi)), g.ifft(g.dx(psi))]).reshape(2, -1)

    def from_grid(self, f):
        g, (u, v) = self.grid, f.reshape(2, self.grid.nx, self.grid.ny)
        return self.flat(g.dx(g.fft(v)) - g.dy(g.fft(u)))

    def column(self, w_hat, context=None, reach: int = 0, sent: bool = False):
        """``[P, F]`` the wind, its shear and strain, the vorticity and its gradient at every point, and the stirring; with a ``reach`` the vorticity of so many cells
        around it on every side as well, and with ``sent`` what the flow sends beyond the grid does to it from there (``BoxOps.replies``)."""
        g, psi = self.grid, self.grid.inv_lap(w_hat)
        u, v = -g.dy(psi), g.dx(psi)
        y = g.ifft(jnp.stack([u, v, g.dx(u), g.dy(u), g.dx(v), w_hat, g.dx(w_hat), g.dy(w_hat), self.stir]))
        around = [jnp.roll(y[5], (i, j), (0, 1)) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) if i or j]
        y = jnp.concatenate([y, *([jnp.stack(around)] if around else []), *([BoxOps(self, 1).replies(w_hat)] if sent else [])])
        return y.reshape(y.shape[0], -1).T

    def lay(self, v, w_hat):
        """The numbers ``v`` of a random field (``flat``) laid out as the errors of a step are when it ends in the flow ``w_hat``: strong where the flow strains itself and small
        waves are rife, and along the axis on which it stretches (``BoxOps.laid``, ``BoxOps.ended``)."""
        ops = BoxOps(self, 1).able(BoxOps.ended).made(**BoxOps.ended)
        return self.flat(self.grid.fft(ops.laid(self.grid.ifft(self.unflat(v)), w_hat)))

    def turns(self, w_hat):
        """``[k]`` how often the eddies of every wavenumber turn over in a step: sqrt(k^3 E(k)) x step, with E(k) the
        kinetic energy in the shell k."""
        e = (self.flat(w_hat) * self.weight) ** 2
        E = jnp.zeros(int(self.shell.max()) + 1).at[self.wavenumber].add(e)
        return jnp.sqrt(jnp.arange(E.shape[0]) ** 3 * E + 1e-20) * self.step_time

    def _sources(self, w_hat, p: KolmoParams, a):
        """(exchange with the outside: stirring, irreversible: viscosity and friction) that the model has on top of HydroGym's."""
        s = jnp.zeros(self.n_terms) if a is None else jnp.asarray(a) * self.term_scale
        force = p.dforce * self.stir + (s[:4, None, None] * self.actuators).sum(0)
        return force, (p.dnu + s[4]) * self.grid.lap(w_hat) - (p.drag + s[5]) * w_hat

    def run(self, w_hat, p: KolmoParams, a, substeps: int):
        f = self.solver.RK4_CN(control_field=lambda w: sum(self._sources(w, p, a)))
        return jax.lax.scan(lambda x, _: (f(x), None), w_hat, None, length=substeps)[0]

    def step(self, w_hat, p: KolmoParams, a=None, key=None):
        if self.beyond is not None:  # as on the globe: a step begins with nothing beyond the grid
            return self.step_with(w_hat, self.nothing(), p, a, key)[0]
        if self.residual is None:
            return self.run(w_hat, p, a, self.substeps)
        for i in range(self.parts):
            w_hat = self.make_good(self.run(w_hat, p, a, self.substeps // self.parts), None, a, key if key is None or self.parts == 1 else jax.random.fold_in(key, i), p.actor)
        return w_hat

    def tendency(self, w_hat, p: KolmoParams, a=None):
        return self.eq.nonlinear_terms(w_hat, lambda w: sum(self._sources(w, p, a))) + self.eq.linear_terms(w_hat)

    def fields(self, w_hat, p: KolmoParams, a=None):
        """Physical fields for ``ncore.chaos.plane``. psi is minus HydroGym's stream function (zeta = lap(psi), u = -psi_y)."""
        g = self.grid
        psi = g.inv_lap(w_hat)
        force, mech = self._sources(w_hat, p, a)
        mech = mech + self.eq.linear_terms(w_hat)
        one = lambda x: g.ifft(x)[None]  # noqa: E731
        return dict(psi=one(psi), dpsi=one(g.inv_lap(self.tendency(w_hat, p, a))), u=one(-g.dy(psi)), v=one(g.dx(psi)), zeta=one(w_hat), q=one(w_hat),
                    mech=one(mech), force=one(self.stir + force), irr_pv=one(mech), beta=0.0)

    def blocks(self, w_hat, p, a=None):
        b = plane.feature_blocks(self.grid, self.fields(w_hat, p, a))
        return b if self.band is None or not self.by_scale else {**b, "scale": self.scale_block(w_hat)}

    def scale_block(self, w_hat):
        """The turbulence by wavenumber, as ``scales.Scales.block`` on the globe: the logarithm of the kinetic energy in the
        three scales of the track, the slope of the spectrum of the smaller half, and the fluxes of energy (to the large
        scales: < 0) and of enstrophy (to the small ones: > 0) through the two borders between the scales, by the flow
        that the grid resolves."""
        g, top = self.grid, int(self.shell.max()) + 1
        E = jnp.zeros(top).at[self.wavenumber].add((self.flat(w_hat) * self.weight) ** 2)
        psi = g.inv_lap(w_hat)
        gain = self.flat(-g.jacobian(psi, w_hat)) * self.flat(w_hat) * self.weight**2  # dE/dt of every number / 2
        T = 2.0 * jnp.zeros(top).at[self.wavenumber].add(gain)
        k = np.arange(top, dtype=np.float32)
        fit = (k >= 5) & (k <= 10)
        x = np.where(fit, np.log(np.maximum(k, 1.0)), 0.0)
        x = np.where(fit, x - x[fit].mean(), 0.0)
        slope = (x * jnp.log(E + 1e-12)).sum() / (x**2).sum()
        flux = lambda t: jnp.stack([-(t * (k <= b)).sum() for _, b in LOCAL_BANDS[:-1]])  # noqa: E731
        return jnp.concatenate([jnp.log(jnp.asarray(self.in_band) @ E + 1e-8), slope[None], flux(T), flux(T * k**2)])

    def track(self, w_hat, p):
        if self.band is not None:  # the wind of every resolved mode: the distance of two states is an energy
            return self.flat(w_hat) * self.weight * np.sqrt(2.0 * self.weight.size)
        return self.grid.ifft(self.grid.inv_lap(w_hat))

    def perturb(self, key, w_hat, size):
        """Add a random large-scale flow: a stream function of rms ``size``, or (``local``) a wind of rms ``size``."""
        g = self.grid
        k = np.sqrt(np.asarray(g.K2))
        r = g.ifft(((k >= 1) & (k <= 6)) * g.fft(jax.random.normal(key, (g.nx, g.ny))))
        dw = g.lap(g.fft(r)).astype(w_hat.dtype)
        unit = jnp.sqrt((r**2).mean()) if self.band is None else jnp.sqrt(2.0 * ((self.flat(dw) * self.weight) ** 2).sum())
        return w_hat + (size / unit) * dw

    def rest(self, key, p):
        return self.perturb(key, self.flow.initialize_state().astype(jnp.complex64), 0.1)


class BoxOps:
    """What the terms of ``ncore.chaos.equation`` are made of, for a state of ``Kolmogorov`` (the vorticity's ``rfft2``)."""

    def __init__(self, model: Kolmogorov, every: int):
        self.m, self.g, self.every = model, model.grid, int(every)
        g = self.g
        self.k_c = float(np.abs(g.KX[g.mask > 0]).max())
        self.delta = np.pi / self.k_c
        self.eddies = (np.abs(g.KX) > 0) & (g.mask > 0)
        shell = np.round(np.sqrt(g.K2)).astype(int)
        self.shell = np.minimum(shell, model.shell.max())
        self.count = np.maximum(np.bincount(self.shell.reshape(-1), self.eddies.reshape(-1), minlength=model.shell.max() + 1), 1.0)
        n = g.nx  # twice the grid holds all that a product of two resolved waves makes, and what comes back of it without an error
        self.fine, self.rows = type(g)(2 * n, 2 * n, g.lx, g.ly), np.r_[0:n // 2 + 1, 3 * n // 2 + 1:2 * n]
        held = np.zeros((2 * n, n + 1), bool)
        held[self.rows, : n // 2 + 1] = g.mask > 0
        k = np.sqrt(self.fine.K2)
        self.beyond = np.where(held | (k == 0), 0.0, self.k_c / np.maximum(k, 1e-9)).astype(np.float32)  # k_c / k of the waves beyond the grid, 0 for those that it holds

    def look(self, w_hat):
        g, psi = self.g, self.g.inv_lap(w_hat)
        X, Y = 1j * g.KX, 1j * g.KY
        u, v = -Y * psi, X * psi
        f = g.ifft(jnp.stack([u, v, X * u, Y * u, X * v, X * X * u, X * Y * u, Y * Y * u, X * X * v, Y * Y * v,
                              X * w_hat, Y * w_hat, X * X * w_hat, X * Y * w_hat, Y * Y * w_hat]))
        q = f[10:15]
        return dict(u=f[0], v=f[1], ux=f[2], uy=f[3], vx=f[4], vy=-f[2], uxx=f[5], uxy=f[6], uyy=f[7], vxx=f[8], vxy=-f[5], vyy=f[9], zx=q[0], zy=q[1], z=q)

    @staticmethod
    def rms(f):
        return A.root((f**2).mean((-2, -1), keepdims=True))

    def push(self, F, H, G):
        g, d = self.g, jnp.zeros((self.g.nx, self.g.ny // 2 + 1), jnp.complex64)
        if "z" in F:
            f = g.fft(F["z"])
            d = d - g.dx(f[0]) - g.dy(f[1])
        if "z" in H:
            d = d - g.lap(g.fft(H["z"]))
        if "z" in G:
            d = d + g.fft(G["z"])
        return (d * g.mask * (g.K2 > 0)).astype(jnp.complex64)

    def over(self, x):
        """The flow on a grid of twice the points, where a product of two of its waves has room: (the wind, the gradient of the vorticity)."""
        G, n = self.fine, self.g.nx
        z = jnp.zeros((2 * n, n + 1), x.dtype).at[self.rows, : n // 2 + 1].set(x * self.g.mask) * 4.0
        return self.breeze(z), G.ifft(jnp.stack([G.dx(z), G.dy(z)]))

    def breeze(self, z):
        """The wind of a vorticity on the doubled grid."""
        psi = self.fine.inv_lap(z)
        return self.fine.ifft(jnp.stack([-self.fine.dy(psi), self.fine.dx(psi)]))

    def carried(self, flow, J):
        """u(J).grad zeta and u.grad J, waves of the doubled grid: how eddies J carry the vorticity of the ``flow`` (``over``), and how it carries theirs."""
        G, (u, slope) = self.fine, flow
        return G.fft(jnp.stack([(self.breeze(J) * slope).sum(0), (u * G.ifft(jnp.stack([G.dx(J), G.dy(J)]))).sum(0)]))

    def inside(self, z):
        """The waves of the doubled grid that the grid of the model holds."""
        n = self.g.nx
        return z[..., self.rows, : n // 2 + 1] * self.g.mask / 4.0

    def share(self, p):
        """(k_c / k)^p for the waves beyond the grid: how much longer or shorter these live than one at its edge."""
        return jnp.where(self.beyond > 0, self.beyond, 1.0) ** p * (self.beyond > 0)

    def back(self, x, past, h, strain=1.0):
        """What the flow sends beyond the grid, and what it does from there. The product u.grad zeta of the resolved flow has waves that the grid cannot hold, and the given equations lose
        them at every moment. In the truth they live on for a time and carry the flow and are carried by it. With J = (u.grad zeta) beyond the grid, held for the time tau, the hidden eddies are
        -tau J, and what they do to the resolved ones is the given equations' own product once more,

            tau [u(J).grad zeta + u.grad J],    tau = c (k_c / k)^p / S,

        the first term of the memory that is left when the hidden eddies are taken out of the equations (the t-model of Chorin, Hald and Kupferman 2002, there with tau = t; with a finite
        memory: Parish and Duraisamy 2017). It takes enstrophy and energy from the resolved flow, at the rates tau |J_k|^2 and tau |J_k|^2 / k^2 summed over the hidden waves, and never
        gives any. ``h``: the time over which it acts; ``strain``: S."""
        flow = self.over(x)
        J = self.fine.fft((flow[0] * flow[1]).sum(0)) * sum(c * self.share(p) for c, p in past)
        return (h / strain * self.inside(self.carried(flow, J).sum(0))).reshape(x.shape).astype(x.dtype)

    def replies(self, x):
        """``[6, n, n]`` what the flow sends beyond the grid does to it from there, in the units of a tendency of the vorticity: the two products of ``back`` for hidden eddies that all live as
        long (p = 0) and for those that live the shorter the smaller they are (p = 2), and the two products of what the flow has made of the latter a time 1 / S later."""
        flow, S = self.over(x), jnp.sqrt((self.g.ifft(x) ** 2).mean())
        J = self.fine.fft((flow[0] * flow[1]).sum(0)) / S
        first = self.carried(flow, J * self.share(2.0))
        return self.g.ifft(self.inside(jnp.concatenate([self.carried(flow, J * self.share(0.0)), first, self.carried(flow, first.sum(0) * self.share(2.0) / S)])))

    def friction(self, x, slow, fric):
        part = {"a": lambda: x, "s": lambda: slow, "f": lambda: x - slow, "m": lambda: x * (self.g.KX == 0), "e": lambda: x * (self.g.KX != 0)}
        d = jnp.zeros_like(x)
        for (_, p), c in fric.items():
            d = d - jnp.squeeze(c) * part[p]()
        return d

    held = None  # the turnover rates, if they are not to follow the flow (a constant epsilon, for comparison)

    def turn(self, x):
        """[k] how fast the eddies of every wavenumber turn over now, per unit of time: what makes epsilon a function of time."""
        return self.m.turns(x) / self.m.step_time if self.held is None else self.held

    steep = drawn = rife = along = 0.0
    measured = {"steep": 0.6, "drawn": 0.5, "rife": 0.33, "along": 1.0}  # where a search begins (docs/chaos_loop.md, turn 39)
    ended = {"steep": 0.6, "drawn": 0.4, "rife": 0.33, "along": 0.2}  # what the errors of a step are laid out like when it ends: by then the flow has turned them
    placing = draws = False
    small = 6  # the first wavenumber of the small waves

    def able(self, forms):
        """These operators with births that can have the ``forms``: here they can choose their places and the axis along which they stand (``laid``)."""
        new = copy.copy(self)
        new.placing, new.draws = "steep" in forms or "rife" in forms, "drawn" in forms or "along" in forms
        return new

    def made(self, **how):
        """These operators with births of these forms."""
        new = copy.copy(self)
        new.__dict__.update(how)
        return new

    @staticmethod
    def near(f):
        """The mean of ``f [.., x, y]`` over a cell and its neighbours (1 2 1 along both sides)."""
        for axis in (-2, -1):
            f = 0.5 * f + 0.25 * (jnp.roll(f, 1, axis) + jnp.roll(f, -1, axis))
        return f

    def there(self, x):
        """What the flow ``x`` tells a newborn eddy at every place: the strain |S| of the neighbourhood and the axis on which it stretches; the mean square gradient n of
        the small waves that are there and the axis along which these stand, as long as they agree (1: all alike, 0: none). An axis is the cosine and the sine of twice its angle."""
        a, g = self.look(x), self.g
        strain = self.near(jnp.stack([a["ux"] - a["vy"], a["uy"] + a["vx"]]))
        S = A.root((strain**2).sum(0)) + 1e-9
        few = x * (self.shell >= self.small)
        gx, gy = g.ifft(jnp.stack([g.dx(few), g.dy(few)]))
        n = self.near(gx**2 + gy**2) + 1e-9
        return S, strain / S, n, self.near(jnp.stack([gx**2 - gy**2, 2.0 * gx * gy])) / n

    def laid(self, xi, x):
        """White noise ``xi [x, y]`` laid out as what comes up from below the grid of the flow ``x``. An eddy that is smaller than a cell comes into sight where the
        flow draws its waves out: the wavenumber k of an eddy that the strain S carries along changes at the rate -k.S.k / |k|, and across the edge of what the grid
        resolves only those characteristics come in on which it falls. It is a piece of the same filaments as the small waves that can be seen there, so these tell where
        there is something to come up, and along which axis it stands. The energy that is born at a place grows with the power ``steep`` of the strain and the
        power ``rife`` of the energy of the small waves' gradient; a wave at the angle a from the axis on which the flow stretches and b from the small waves that are there has the
        amplitude 1 + ``drawn`` cos 2a + ``along`` g cos 2b (g: how much these agree, ``there``). The mean energy stays what it was. In the box the errors of a step that the
        deaths leave ask for the small waves' axis and not for the strain's: the flow turns what is born to its own axis by itself (docs/chaos_loop.md, turn 39)."""
        S, axis, n, own = self.there(x)
        w = (S**2 / (S**2).mean()) ** (0.5 * self.steep) * (n / n.mean()) ** self.rife if self.placing else jnp.ones_like(S)
        if self.draws:  # cos 2a of every wave: cos 2(its angle) and sin 2(its angle) beside those of the axis
            g, D = self.g, self.drawn * axis + self.along * own
            f, K2 = g.fft(xi), jnp.maximum(g.K2, 1e-12)
            xi = xi + D[0] * g.ifft(f * (g.KX**2 - g.KY**2) / K2) + D[1] * g.ifft(f * 2.0 * g.KX * g.KY / K2)
            return A.root(w / (w * (1.0 + 0.5 * (D**2).sum(0))).mean()) * xi
        return A.root(w / w.mean()) * xi

    def shape(self, d):
        """A change ``d`` of the state as it is found at every place: its wind, its vorticity and the gradient of that. Each number is scored by itself (``generate.births`` with
        ``given``): the distance of two whole states hardly shows that eddies are born at the wrong place or stand across the ones that are there, the numbers of the places do."""
        g, psi = self.g, self.g.inv_lap(d)
        f = g.ifft(jnp.stack([-g.dy(psi), g.dx(psi), d, g.dx(d), g.dy(d)]))
        return dict(wind=f[:2].ravel(), vorticity=f[2].ravel(), gradient=f[3:].ravel())

    def renew(self, key, x, ren, h, quiet=False):
        """Every eddy forgets a share of itself and a random one of the same size takes its place (``Earth.kick``)."""
        top, turn = self.m.shell.max() + 1, self.turn(x)
        k = np.arange(top, dtype=np.float32) / self.k_c
        rate = sum(jax.nn.relu(c) ** 2 * k**p for c, p in ren["z"]) * turn
        size = A.root(jnp.zeros(top).at[self.shell].add(jnp.abs(x) ** 2 * self.eddies) / self.count)  # rms coefficient in the shell
        keep = jnp.exp(-rate * h)
        xi = jax.random.normal(key, (self.g.nx, self.g.ny))
        xi = self.g.fft(self.laid(xi, x) if self.placing or self.draws else xi) / self.g.nx
        new = 0.0 if quiet else (A.root(1.0 - keep**2) * size)[self.shell]
        return (self.eddies * ((keep[self.shell] - 1.0) * x + new * xi)).astype(x.dtype)

    def advance(self, x, p, part=0):
        f = self.m.solver.RK4_CN(control_field=lambda w: sum(self.m._sources(w, p, None)))
        for _ in range(self.every):
            x = f(x)
        return x

    def farther(self, model):
        """These operators at the end of the grid on which the ``model`` follows the eddies beyond its own (``Kolmogorov.follow``)."""
        return BoxOps(model.beyond, self.every).made(placing=self.placing, draws=self.draws, held=self.held)


# ---- the model with too coarse a grid, and the bank of a truth on a fine one
LOCAL_BANDS = ((0, 2), (3, 6), (7, 10**6))  # wavenumbers of the largest scales, those around the stirring, and the smaller


def filtered(fine: Kolmogorov, coarse: Kolmogorov, w_hat):
    """The modes of a fine state that the coarse grid resolves, as a state of the coarse model."""
    n, N = coarse.grid.nx, fine.grid.nx
    rows = np.r_[0:n // 2, N - n // 2:N]
    return (w_hat[..., rows, :][..., : n // 2 + 1] * (n / N) ** 2 * coarse.grid.mask).astype(jnp.complex64)


def truth_run(fine: Kolmogorov, coarse: Kolmogorov, key, n: int = 4000, spinup: int = 200, twins: int = 48, leads: int = 48, eps: float = 0.02):
    """A long run of the fine flow, one state per step of ``fine``, as the coarse grid sees it: ``states [n, ..]``; and
    pairs of runs that start ``eps`` apart (a share of the size of the attractor, in the largest scales), as the energy
    of their difference in every wavenumber: ``apart [leads + 1, k]``."""
    p = KolmoParams()
    k0, k1 = jax.random.split(key)
    step = jax.jit(lambda u, length: jax.lax.scan(lambda x, _: (lambda y: (y, y))(fine.step(x, p)), u, None, length=length), static_argnums=1)
    x = step(fine.rest(k0, p), spinup)[0]
    states, starts, every = [], [], n // twins
    for _ in range(twins):
        starts.append(x)
        x, xs = step(x, every)
        states.append(np.asarray(filtered(fine, coarse, xs)))
    states, x = np.concatenate(states), jnp.stack(starts)
    wind = lambda u: coarse.flat(filtered(fine, coarse, u)) * coarse.weight  # noqa: E731
    size = np.sqrt(2.0 * np.mean([np.sum(np.asarray(wind(s) - wind(t)) ** 2) for s, t in zip(starts, starts[len(starts) // 2:] + starts[: len(starts) // 2])]))
    near = jax.vmap(lambda k, u: fine.perturb(k, u, 1.0))(jax.random.split(k1, twins), x)
    psi = jax.vmap(lambda u, v: jnp.sqrt(2.0 * ((wind(u) - wind(v)) ** 2).sum()))(near, x)  # the wind of a stream function of size one
    y = x + (near - x) * (eps * size / psi)[:, None, None]
    both = jax.jit(jax.vmap(lambda u: fine.step(u, p)))
    shell = lambda d: np.bincount(coarse.wavenumber, (np.asarray(d) ** 2).mean(0), minlength=int(coarse.shell.max()) + 1)  # noqa: E731
    apart = [shell(jax.vmap(wind)(y) - jax.vmap(wind)(x))]
    for _ in range(leads):
        x, y = both(x), both(y)
        apart.append(shell(jax.vmap(wind)(y) - jax.vmap(wind)(x)))
    return states, np.stack(apart)


def local_bank(coarse: Kolmogorov, states, apart, stride: int, horizon: int, ema_steps: int = 8, k: int = 5) -> A.Attractor:
    """The bank of the environment for the coarse model with steps ``stride`` times those of ``truth_run``: every
    ``stride``-th state, its features read as the model is read, and the short-term attractor of every scale from the
    truth's own pairs of runs. Sets the scales the model's track is sorted in."""
    coarse.band = np.stack([(coarse.wavenumber >= a) & (coarse.wavenumber <= b) for a, b in LOCAL_BANDS]).astype(np.float32)
    s, p = jnp.asarray(states[::stride]), KolmoParams()
    feats = jax.jit(lambda u: jax.lax.map(lambda x: coarse.blocks(x, p), u, batch_size=64))(s)
    track = jax.jit(jax.vmap(lambda x: coarse.track(x, p)))(s)
    n, D = track.shape
    far = np.asarray((track[: n // 2] - track[n - n // 2:]) ** 2)
    e_b = np.sqrt((far.mean(0) @ coarse.band.T) / D)
    of = np.stack([(np.arange(apart.shape[1]) >= a) & (np.arange(apart.shape[1]) <= b) for a, b in LOCAL_BANDS])
    grow = np.sqrt(2.0 * apart[:: stride][: horizon + 1] @ of.T).T  # the mean square difference of the winds in every scale
    ema = A.running_mean(feats, ema_steps)
    mu, white, ref, d0 = A.cloud(ema, k)
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    return A.Attractor(s, track, ema, {b: v.mean(0) for b, v in feats.items()}, {b: jnp.maximum(v.std(0), 0.05 * jnp.abs(v.mean(0)) + 1e-6) for b, v in feats.items()},
                       mu, white, ref, d0, f32(np.sqrt((grow**2).sum(0))), f32(np.sqrt((e_b**2).sum())), f32(np.sqrt((grow[:, 0] ** 2).sum())),
                       jnp.maximum(jnp.abs(feats["entropy"][:, :2]).mean(0), 1e-6), band=f32(coarse.band), growth_b=f32(grow), e_inf_b=f32(e_b))
