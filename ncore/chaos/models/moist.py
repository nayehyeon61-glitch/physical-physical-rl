"""Stage 1 with latent heat: HydroGym's Kolmogorov flow in a stratified layer with water in it.

The flow is the one of ``kolmogorov`` (HydroGym's equation, stirring and viscosity), seen from the side: x is horizontal and y is up. It carries a buoyancy b and a humidity, of
which only its distance from saturation xi is needed (saturation falls with height, so xi grows where the air rises). What is too much condenses and gives its heat back to the
flow, as in the Rainy-Benard model (Vallis, Parker & Tobias 2019):

    d zeta / dt = HydroGym's flow + db/dx
    d b / dt    = -u . grad b - N2 v + LAM (C - its mean at the same height) - b / tb + nu lap b
    d xi / dt   = -u . grad xi + v - C + E + nu lap xi            C = max(xi, 0) / tc,   E = max(-xi, 0) / te

Dry air that rises feels the stratification N2, saturated air feels N2 - LAM: if that is negative the latent heat stirs the flow.

A coarse grid has the same equations and lets water condense only where its own xi is above 0. Inside a cell that is not saturated on average some of the air is, and it is the
rising part. What it condenses is the hidden latent heat (``Moist.hidden``):

    C = Phi(xi / s) (v Phi(v / r) + r phi(v / r)) = (the saturated share of the cell) x (the mean of the rising air in it),

Phi and phi the normal distribution and its density, s and r the scatter of the humidity and of the vertical wind inside a cell, which the cells around it tell:
s = a D |grad xi|, r = b D |grad v|, with D = pi / k_c the smallest scale of the grid. Around this mean the condensation is a matter of chance: its variance is k C^power, and
the chance goes on for a while. ``inside`` learns these numbers from fields of a fine grid.

The terms that a coarse grid may have beside its equations (``TERMS``), each with a strength c for reinforcement learning to set (``ncore.chaos.population``):

    mix      - c lap(D^4 / pi^2 |S| lap q)                      stage 1's mixing of the smallest scales, for zeta, b and xi
    renew    eddies of wavenumber k die at the rate c R_k(t) (k / k_c)^8 and are born again somewhere else, with all they carry; stage 1's chaos term eps_k(t) C.
             What is born brings no water above saturation (``Moist.held``): a chance that did would make rain
    hidden   c x the condensation by the law in the place of the grid's own where it is the larger one, in b and in xi
    chance   c x its chance
    back     - nu_b lap zeta with nu_b = c x (the energy that the mixing takes from the wind) / (the mean of zeta^2): with c = 1 the wind gets back, at its larger scales, all that
             the mixing takes from it at the small ones. In two dimensions the inside of the cells passes enstrophy down and keeps no energy (Kraichnan 1976; Jansen & Held 2014)
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos.models.kolmogorov import KolmoParams, Kolmogorov

TERMS = ("mix", "renew", "hidden", "chance", "back")
BALANCES = ("kinetic energy", "energy of the buoyancy", "work of the buoyancy", "work of the latent heat", "condensation")


class Water(NamedTuple):
    """The numbers of the moist layer."""
    N2: float = 1.0
    lam: float = 3.0
    tc: float = 0.05
    te: float = 32.0
    tb: float = 5.0


class Inside(NamedTuple):
    """What is known of the inside of a cell."""
    a: Any = 0.5  # the scatter of the humidity in units of D |grad xi|
    b: Any = 0.5  # that of the vertical wind in units of D |grad v|
    size: Any = 1.0  # what condenses beside the law's
    k: Any = 0.1  # the variance of the chance is k C^power
    power: Any = 1.0
    lasts: Any = 0.3  # the chance goes on for this long


class State(NamedTuple):
    x: Any  # [3, n, n // 2 + 1] zeta, b, xi
    chance: Any  # [n, n] the chance of the condensation, of unit variance


def share(z):
    return jnp.maximum(0.5 * (1.0 + jax.scipy.special.erf(z / 2**0.5)), 0.0)  # rounding may bring it below 0


def rising(v, r):
    """The mean of what is above 0 of a normal distribution (mean v, scatter r)."""
    z = v / r
    return jnp.maximum(v * share(z) + r * jnp.exp(-0.5 * z**2) / (2.0 * np.pi) ** 0.5, 0.0)


class Moist:
    """The moist layer on ``n x n`` points. ``step`` takes ``every`` of time; with strengths ``c [5]`` the coarse grid has the ``TERMS``."""

    limit = True  # what is born brings no water above saturation

    def __init__(self, n: int, water: Water = Water(), Re: float = 300.0, dt: float = 0.00625, every: float = 0.25, inside: Inside = Inside()):
        self.flow = Kolmogorov(n=n, Re=Re, dt=dt, substeps=1)
        self.n, self.g, self.w, self.nu, self.inside = n, self.flow.grid, water, 1.0 / Re, inside
        self.substeps, self.every, self.dt = int(round(every / dt)), float(every), float(dt)
        g, h = self.g, n // 2
        K = np.sqrt(np.asarray(g.K2))
        held = np.asarray(g.mask) > 0
        self.shell = np.where(held, np.round(K), 0).astype(int)
        self.k_c = int(np.asarray(jnp.abs(g.KX))[held].max())
        self.D = np.pi / self.k_c
        self.twice = np.where((np.arange(h + 1) > 0) & (np.arange(h + 1) < h), 2.0, 1.0)  # a number stands for the waves k and -k
        self.norm = float(np.sqrt((held * self.twice).sum()) / n)

    # ---- the pieces
    def points(self, x):
        """u, v and xi on the grid."""
        g, psi = self.g, self.g.inv_lap(x[0])
        return g.ifft(-g.dy(psi)), g.ifft(g.dx(psi)), g.ifft(x[2])

    def visible(self, X):
        """What condenses because the grid's own air is saturated."""
        return jnp.maximum(X, 0.0) / self.w.tc

    def hidden(self, x, inside: Inside | None = None):
        """What condenses in cells that need not be saturated on average, by the law."""
        g, q, (_, v, X) = self.g, self.inside if inside is None else inside, self.points(x)
        size = lambda f: self.D * jnp.sqrt(g.ifft(g.dx(f)) ** 2 + g.ifft(g.dy(f)) ** 2 + 1e-12)  # noqa: E731
        return q.size * share(X / (q.a * size(x[2]) + 1e-4)) * rising(v, q.b * size(g.dx(g.inv_lap(x[0]))) + 1e-4)

    def condensed(self, x, c=None, chance=None):
        """All that condenses, on the grid."""
        C = self.visible(self.g.ifft(x[2]))
        if c is None:
            return C
        H = self.hidden(x)
        spread = 0.0 if chance is None else c[3] * jnp.sqrt(self.inside.k * (H + 1e-9) ** self.inside.power) * chance
        return jnp.maximum(C, c[2] * H + spread)  # the law is for all that condenses in a cell: what the grid sees must not be counted twice

    def rate(self, x, c=None, chance=None):
        g, w = self.g, self.w
        u, v, X = self.points(x)
        C = self.condensed(x, c, chance)
        E = jnp.maximum(-X, 0.0) / w.te
        carried = lambda q: -(u * g.ifft(g.dx(q)) + v * g.ifft(g.dy(q)))  # noqa: E731
        heat = w.lam * (C - C.mean(0, keepdims=True))
        out = jnp.stack([self.flow.tendency(x[0], KolmoParams()) + g.dx(x[1]),
                         g.fft(carried(x[1]) - w.N2 * v + heat) * g.mask + self.nu * g.lap(x[1]) - x[1] / w.tb,
                         g.fft(carried(x[2]) + v - C + E) * g.mask + self.nu * g.lap(x[2])])
        if c is not None:
            U, V = g.fft(u), g.fft(v)
            S = jnp.sqrt(4.0 * g.ifft(g.dx(U)) ** 2 + (g.ifft(g.dy(U)) + g.ifft(g.dx(V))) ** 2 + 1e-12)
            mixed = c[0] * self.D**4 / np.pi**2 * jax.vmap(lambda q: g.lap(g.fft(S * g.ifft(g.lap(q))) * g.mask))(x)
            out = (out - mixed).at[0].add(-c[4] * self.returned(x[0], mixed[0]) * g.lap(x[0]))
        return out

    def returned(self, zeta, mixed):
        """The negative viscosity that gives the wind the energy back that ``- mixed`` takes from it."""
        mean = lambda p, q: (jnp.real(jnp.conj(p) * q) * self.twice).sum() / self.n**4  # noqa: E731
        return jnp.maximum(-mean(self.g.inv_lap(zeta), mixed), 0.0) / (mean(zeta, zeta) + 1e-9)

    # ---- a step
    def noise(self, key):
        """A field of unit variance made of the waves that the grid holds."""
        return self.g.ifft(self.g.fft(jax.random.normal(key, (self.n, self.n))) * self.g.mask) / self.norm

    def turns(self, x):
        """How often the eddies of every number of the state turn over in a unit of time: sqrt(k^3 E(k))."""
        e = jnp.abs(x[0]) ** 2 * self.twice / jnp.maximum(self.g.K2, 1.0) / self.n**4 / 2.0 * self.g.mask
        E = jnp.zeros(int(self.shell.max()) + 1).at[self.shell].add(e)
        return jnp.sqrt(jnp.arange(E.shape[0]) ** 3 * E + 1e-20)[self.shell]

    def renewed(self, x, c, key):
        """Eddies die at the rate c R_k (k / k_c)^8, and others like them are born somewhere else."""
        stay = jnp.exp(-c * self.turns(x) * (self.shell / self.k_c) ** 8 * self.every)
        r = self.g.fft(jax.random.normal(key, (self.n, self.n)))
        y = stay * x + jnp.sqrt(jnp.maximum(1.0 - stay**2, 0.0)) * (r / (jnp.abs(r) + 1e-12)) * x
        return y.at[2].set(self.held(y[2], stay * x[2])) if self.limit else y

    def held(self, water, before):
        """``water`` where it is no more above saturation than ``before``; what is too much goes to the air at the same height that is not saturated."""
        X, top = self.g.ifft(water), jnp.maximum(self.g.ifft(before), 0.0)
        Y = jnp.minimum(X, top)
        room = jnp.maximum(-Y, 0.0)
        Y = Y + room * jnp.minimum((X - Y).mean(0, keepdims=True) / (room.mean(0, keepdims=True) + 1e-9), 1.0)
        return self.g.fft(Y) * self.g.mask

    def step(self, s: State, c=None, key=None) -> State:
        """``every`` of time. ``c [5]``: the strengths of the ``TERMS`` (None: the equations as they are); ``key``: the terms' chance (None: without it)."""
        chance = None if c is None or key is None else s.chance

        def rk4(x, _):
            h = self.dt
            k1 = self.rate(x, c, chance)
            k2 = self.rate(x + 0.5 * h * k1, c, chance)
            k3 = self.rate(x + 0.5 * h * k2, c, chance)
            k4 = self.rate(x + h * k3, c, chance)
            return x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

        x = jax.lax.scan(rk4, s.x, None, length=self.substeps)[0]
        if chance is None:
            return State(x, s.chance)
        m = jnp.exp(-self.every / self.inside.lasts)
        return State(self.renewed(x, c[1], jax.random.fold_in(key, 0)), m * s.chance + jnp.sqrt(1.0 - m**2) * self.noise(jax.random.fold_in(key, 1)))

    # ---- states
    def begin(self, key):
        """HydroGym's flow at rest, dry and without a buoyancy."""
        z = self.flow.rest(key, KolmoParams()).astype(jnp.complex64)
        return State(jnp.stack([z, 0.0 * z, 0.0 * z]), jnp.zeros((self.n, self.n)))

    def onto(self, coarse: "Moist", f):
        """Spectral fields ``[.., n, n // 2 + 1]`` as a coarser grid sees them: its waves and no others."""
        h = coarse.n // 2
        return jnp.concatenate([f[..., :h, :h + 1], f[..., -h:, :h + 1]], -2) * (coarse.n / self.n) ** 2 * coarse.g.mask

    def balances(self, x, c=None, chance=None):
        """``[5]`` ``BALANCES``: the energies, the work that the buoyancy does on the flow and the latent heat on the buoyancy, and how much condenses."""
        (u, v, _), b, C = self.points(x), self.g.ifft(x[1]), self.condensed(x, c, chance)
        return jnp.stack([0.5 * (u**2 + v**2).mean(), 0.5 * (b**2).mean() / self.w.N2, (b * v).mean(), self.w.lam * (b * (C - C.mean(0, keepdims=True))).mean() / self.w.N2, C.mean()])

    def track(self, x):
        """``[2, N]`` the waves of the wind and of the buoyancy as numbers whose squares add up to the energy."""
        a = jnp.stack([x[0] / jnp.sqrt(jnp.maximum(self.g.K2, 1.0)), x[1] / self.w.N2**0.5]) * jnp.sqrt(self.twice / 2.0) / self.n**2 * self.g.mask
        return jnp.concatenate([a.real.reshape(2, -1), a.imag.reshape(2, -1)], -1)


def learn_inside(m: Moist, x, C, steps: int = 200, rate: float = 0.05):
    """The numbers of the hidden condensation from what a fine grid did: its fields ``x [T, 3, ..]`` and its condensation ``C [T, ..]`` as the grid of ``m`` sees them (in order of
    time, one step apart; several runs one after the other are ``[R, T, ..]``). Returns ``Inside`` and the share of the condensation's variance that the law knows."""
    x, C = (jnp.asarray(v)[None] if v.ndim == d else jnp.asarray(v) for v, d in ((x, 4), (C, 3)))
    R, T = C.shape[:2]
    X, Y = x.reshape((R * T,) + x.shape[2:]), jax.vmap(m.g.ifft)(C.reshape((R * T,) + C.shape[2:]))
    seen = lambda f: m.g.ifft(m.g.fft(f) * m.g.mask)  # noqa: E731
    law = lambda v, q: jax.vmap(lambda z: seen(m.hidden(z, Inside(*jnp.exp(v)))))(q)  # noqa: E731
    some = jnp.arange(0, R * T, max(1, R * T // 256))
    loss = jax.jit(jax.value_and_grad(lambda v: ((law(v, X[some]) - Y[some]) ** 2).mean() / Y[some].var()))
    v = jnp.log(jnp.array([0.5, 0.5, 1.0]))
    m1 = m2 = jnp.zeros(3)
    for i in range(steps):  # Adam
        g = loss(v)[1]
        m1, m2 = 0.9 * m1 + 0.1 * g, 0.99 * m2 + 0.01 * g**2
        v = v - rate * (m1 / (1 - 0.9 ** (i + 1))) / (jnp.sqrt(m2 / (1 - 0.99 ** (i + 1))) + 1e-9)
    q = Inside(*(float(a) for a in jnp.exp(v)))
    H = np.asarray(jax.lax.map(lambda z: m.hidden(z, q), X, batch_size=64), np.float64)
    left = np.asarray(Y, np.float64) - np.asarray(jax.vmap(seen)(jnp.asarray(H, jnp.float32)), np.float64)
    order = np.array_split(np.argsort(H.ravel()), 24)
    mean, var = np.array([[H.ravel()[o].mean(), (left.ravel()[o] ** 2).mean()] for o in order]).T
    use = mean > 0.03 * mean.max()
    power, k = np.polyfit(np.log(mean[use]), np.log(var[use]), 1)
    unit = (left / np.sqrt(np.exp(k) * (H + 1e-9) ** power)).reshape((R, T) + H.shape[1:])
    big = (H > 0.03 * mean.max()).reshape(unit.shape)
    both = big[:, 1:] & big[:, :-1]
    memory = (unit[:, 1:] * unit[:, :-1])[both].mean() / (unit[big] ** 2).mean()
    return q._replace(k=float(np.exp(k)), power=float(power), lasts=float(-m.every / np.log(np.clip(memory, 1e-3, 0.999)))), 1.0 - float(loss(v)[0])
