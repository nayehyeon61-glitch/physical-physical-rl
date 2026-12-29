"""Lorenz's 1963 convection model: the smallest strange attractor (Strogatz ch. 9), for tests of the learning loop.

    dx/dt = sigma (y - x)        x: how fast the convection rolls turn (its kinetic energy x^2 / 2)
    dy/dt = x (rho - z) - y      y: the temperature difference between rising and sinking air
    dz/dt = x y - beta z         z: how far the mean temperature profile is bent from the conducting one

It has the three parts of the reward in the small: an energy cycle (the heating rho makes y, x y turns it to motion and
bends the profile, sigma and beta dissipate), a shape (the two lobes) and a time structure (the turning around a lobe,
and a phase-space volume that shrinks at the rate sigma + 1 + beta: the entropy production of the model).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class L63Params(NamedTuple):
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0


# name, scale of a unit action. The first four are corrections to sigma, rho, beta and to the damping of y; the rest
# are other terms an equation could have (x.y: a term y in dx/dt, z.x2: a term x^2 in dz/dt, ..), for the structure search.
TERMS = (("sigma", 2.0), ("rho", 4.0), ("beta", 0.5), ("damp", 0.5), ("x.y", 2.0), ("x.1", 2.0), ("y.xz", 0.1), ("y.1", 2.0),
         ("z.xy", 0.1), ("z.1", 2.0), ("x.yz", 0.05), ("z.x2", 0.05))


class Lorenz63:
    def __init__(self, dt: float = 0.01, substeps: int = 5):
        self.dt, self.substeps = float(dt), int(substeps)
        self.term_names, self.n_terms = tuple(t[0] for t in TERMS), len(TERMS)
        self.term_scale = np.array([t[1] for t in TERMS], np.float32)

    def _coef(self, p, a):
        s = jnp.zeros(self.n_terms) if a is None else jnp.asarray(a) * self.term_scale
        return (p.sigma + s[0], p.rho + s[1], p.beta + s[2], 1.0 + s[3]), s

    def rhs(self, x, p, a=None):
        (sig, rho, beta, damp), s = self._coef(p, a)
        X, Y, Z = x[0], x[1], x[2]
        return jnp.stack([sig * (Y - X) + s[4] * Y + s[5] + s[10] * Y * Z,
                          X * (rho - Z) - damp * Y - s[6] * X * Z + s[7],
                          X * Y - beta * Z + s[8] * X * Y + s[9] + s[11] * X**2])

    def step(self, x, p, a=None):
        def rk4(u, _):
            k1 = self.rhs(u, p, a)
            k2 = self.rhs(u + 0.5 * self.dt * k1, p, a)
            k3 = self.rhs(u + 0.5 * self.dt * k2, p, a)
            k4 = self.rhs(u + self.dt * k3, p, a)
            return u + self.dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), None
        return jax.lax.scan(rk4, x, None, length=self.substeps)[0]

    def blocks(self, x, p, a=None):
        (sig, _, beta, damp), _ = self._coef(p, a)
        d = self.rhs(x, p, a)
        X, Y, Z = x[0], x[1], x[2]
        return {"energy": jnp.stack([0.5 * X**2, 0.5 * Y**2, Z, X * Y]),
                "geometry": jnp.stack([jnp.abs(X), jnp.abs(Y), jnp.abs(X - Y)]),
                "wave": jnp.stack([(X * d[1] - Y * d[0]) / (X**2 + Y**2 + 1.0), 0.1 * d[2]]),
                # the rate at which phase-space volume shrinks, the dissipation, and no local breaking in three numbers
                "entropy": jnp.stack([sig + damp + beta, 0.01 * (sig * X**2 + damp * Y**2 + beta * Z**2), 0.0 * X])}

    def track(self, x, p):
        return x

    def perturb(self, key, x, size):
        return x + size * jax.random.normal(key, x.shape)

    def rest(self, key, p):
        return jnp.ones(3) + 0.1 * jax.random.normal(key, (3,))
