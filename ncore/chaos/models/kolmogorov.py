"""Stage 1, local turbulence: HydroGym's Kolmogorov flow (``hydrogym.jax.envs.kolmogorov``) as a model with a correction.

The flow is HydroGym's own: its ``FlowConfig`` (Reynolds number, stirring sin(k y) in x), its pseudo-spectral equation
and its Runge-Kutta / Crank-Nicolson solver. The truth is that flow as it is. An imperfect model is the same flow with a
wrong stirring strength, a wrong viscosity or a friction that is not there (``KolmoParams``). The correction terms are
HydroGym's four actuators a_i sin(k_i y) (its action space), and a viscosity and a friction on top; they enter through
the equation's ``control_term``, the place where HydroGym applies its control.

x is the direction of the stirred jets, so the zonal mean of the reward's physics is the mean over x: the stirring makes
zonal kinetic energy, the jets' instability hands it to the eddies (here the eddies take from the mean flow, the other
way round than in the atmosphere, where they are fed by heat and give to the jet), viscosity dissipates both.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hydrogym.jax.envs.kolmogorov import FlowConfig, PseudoSpectralNavierStokes2D
from hydrogym.jax.solvers.base import RungeKuttaCrankNicolson

from ncore.chaos import plane
from ncore.chaos.spectral import Grid


class KolmoParams(NamedTuple):
    dforce: float = 0.0  # error of the stirring's strength, as a share of HydroGym's sin(k y)
    dnu: float = 0.0  # error of the viscosity
    drag: float = 0.0  # a linear friction that HydroGym's flow does not have


# name, scale of a unit action
TERMS = (("force1", 0.2), ("force2", 0.2), ("force3", 0.2), ("force4", 0.2), ("visc", 0.01), ("drag", 0.05))


class _Equation(PseudoSpectralNavierStokes2D):
    """HydroGym's equation; the control is a function ``omega_hat -> vorticity source`` instead of a force field."""

    def control_term(self, omega_hat, control_field=None):
        return jnp.zeros_like(omega_hat) if control_field is None else control_field(omega_hat)


class Kolmogorov:
    layers = 1

    def __init__(self, n: int = 64, Re: float = 40.0, k: int = 4, dt: float = 5e-3, substeps: int = 100, modes: tuple = (4, 5, 6, 7)):
        self.flow = FlowConfig(Re=Re, k=k, grid_size=(n, n))
        self.eq = _Equation(self.flow)
        self.solver = RungeKuttaCrankNicolson(self.flow, dt, 1, self.eq)
        self.grid, self.dt, self.substeps = Grid(n, n), float(dt), int(substeps)
        y, zero = self.eq.y, jnp.zeros((n, n // 2 + 1), jnp.complex64)
        native = PseudoSpectralNavierStokes2D.control_term  # a force (a sin(k y), 0) as HydroGym turns it into a source
        self.actuators = jnp.stack([native(self.eq, zero, (jnp.sin(kk * y), jnp.zeros_like(y))) for kk in modes])
        self.stir = self.eq.forcing_term()
        self.term_names, self.n_terms = tuple(t[0] for t in TERMS), len(TERMS)
        self.term_scale = np.array([t[1] for t in TERMS], np.float32)

    def _sources(self, w_hat, p: KolmoParams, a):
        """(exchange with the outside: stirring, irreversible: viscosity and friction) that the model has on top of HydroGym's."""
        s = jnp.zeros(self.n_terms) if a is None else jnp.asarray(a) * self.term_scale
        force = p.dforce * self.stir + (s[:4, None, None] * self.actuators).sum(0)
        return force, (p.dnu + s[4]) * self.grid.lap(w_hat) - (p.drag + s[5]) * w_hat

    def step(self, w_hat, p: KolmoParams, a=None):
        f = self.solver.RK4_CN(control_field=lambda w: sum(self._sources(w, p, a)))
        return jax.lax.scan(lambda u, _: (f(u), None), w_hat, None, length=self.substeps)[0]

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
        return plane.feature_blocks(self.grid, self.fields(w_hat, p, a))

    def track(self, w_hat, p):
        return self.grid.ifft(self.grid.inv_lap(w_hat))

    def perturb(self, key, w_hat, size):
        """Add a random large-scale stream function of rms ``size``."""
        g = self.grid
        k = np.sqrt(np.asarray(g.K2))
        r = g.ifft(((k >= 1) & (k <= 6)) * g.fft(jax.random.normal(key, (g.nx, g.ny))))
        return w_hat + g.lap(g.fft(size * r / jnp.sqrt((r**2).mean()))).astype(w_hat.dtype)

    def rest(self, key, p):
        return self.perturb(key, self.flow.initialize_state().astype(jnp.complex64), 0.1)
