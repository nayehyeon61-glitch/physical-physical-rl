"""A two-layer quasi-geostrophic beta-plane model with orography and radiative relaxation: the smallest flow that holds
all three parts the reward has to teach (energy, geometry, time).

    q1 = lap(psi1) + F (psi2 - psi1),   q2 = lap(psi2) + F (psi1 - psi2)            (relative PV of the two layers)
    dq1/dt + J(psi1, q1) + beta dpsi1/dx                = + F R                    + hyperviscosity + correction
    dq2/dt + J(psi2, q2) + beta dpsi2/dx + J(psi2, h_b) = - F R - r lap(psi2)      + hyperviscosity + correction
    R = (psi1 - psi2 - 2 tau_eq(y)) / tau_rad

* energy: R is the heating by the sun's differential radiation (a relaxation of the temperature tau = (psi1 - psi2) / 2
  to tau_eq). It makes zonal available potential energy, baroclinic instability moves it to the eddies and to their
  motion, and the eddies' momentum flux feeds the jet: E_ZA -> E_EA -> E_EK -> E_ZK (Frisius & Fraedrich 4.7.3).
* geometry: h_b = f0 h / H2 is a mountain range under the jet. It forces stationary Rossby waves whose phase against
  the mountain decides the form drag (Charney & Eliassen 1949; F&F 3.10).
* time: beta carries Rossby waves, nu = U k - beta k / K^2 for the barotropic mode (F&F 3.8), and the flow is chaotic.

Units: the domain is 2 pi x 2 pi. With L = 4456 km (a latitude circle at 45 N is 2 pi L) and U = 10 m/s the time unit
is 5.2 days, beta = 32 is the earth's at 45 N, F = 20 is a Rossby radius of 700 km and r = 1 a spin-down time of 5 days.

A correction is a sum of TERMS with strengths ``a``: the action of the reinforcement learning. Every term is the
tendency of one physical process, so a wrong parameter of the model is repaired by one or two strengths, and the same
strengths can depend on the state (the policy). ``.m`` acts on the main stream (zonal mean), ``.e`` on the eddies.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import plane
from ncore.chaos.spectral import Grid, imex_step


class QGParams(NamedTuple):
    beta: float = 32.0  # the planetary vorticity gradient
    F: float = 20.0  # k_d^2 / 2 (equal layers)
    r_ek: float = 1.0  # Ekman drag on the lower layer
    tau_rad: float = 6.0  # radiative relaxation time
    shear_eq: float = 4.0  # U1 - U2 of the radiative equilibrium at the jet axis: the strength of the sun's forcing
    topo: float = 4.0  # f0 h / H2 at the mountain top


# name, kind ("mech" = a force in the vorticity equation, "therm" = a heating), part, scale of a unit action, irreversible?
# Irreversible terms (friction, mixing, thermal damping) are the ones the second law speaks about; beta and topo are
# conservative (they do no work: <psi c> = 0) and heat is an exchange with the outside (the sun).
TERMS = (("drag1.m", "mech", "m", 1.0, True), ("drag1.e", "mech", "e", 1.0, True), ("drag2.m", "mech", "m", 1.0, True),
         ("drag2.e", "mech", "e", 1.0, True), ("therm.m", "therm", "m", 0.2, True), ("therm.e", "therm", "e", 0.2, True),
         ("heat", "therm", "m", 0.2, False), ("beta", "mech", "e", 8.0, False), ("topo.m", "mech", "m", 4.0, False),
         ("topo.e", "mech", "e", 4.0, False), ("visc.m", "mech", "m", 0.01, True), ("visc.e", "mech", "e", 0.01, True))
TERM_NAMES = tuple(t[0] for t in TERMS)


class QG:
    layers = 2

    def __init__(self, grid: Grid | None = None, dt: float = 0.005, substeps: int = 40, hyper_rate: float = 20.0, hyper_order: int = 4,
                 jet_y0: float = np.pi, jet_kappa: float = 2.0, topo_m: int = 2, topo_kappa: float = 2.0):
        self.grid = g = grid or Grid(64, 64)
        self.dt, self.substeps = float(dt), int(substeps)
        kcut = (2 / 3) * min(np.abs(g.KX).max(), np.abs(g.KY).max())
        self.hyper = (-hyper_rate * (g.K2 / kcut**2) ** hyper_order).astype(np.float32)  # diagonal, implicit
        y = np.asarray(g.y, np.float64)
        jet = np.exp(jet_kappa * (np.cos(y - jet_y0) - 1.0))
        shear = jet - jet.mean()  # U1 - U2 of the equilibrium for shear_eq = 1, zero mean so that tau_eq is periodic
        ky = 2 * np.pi * np.fft.rfftfreq(g.ny, g.ly / g.ny)
        s_hat = np.fft.rfft(shear)
        tau = np.fft.irfft(np.where(ky > 0, -0.5 * s_hat / (1j * np.maximum(ky, 1e-30)), 0.0), n=g.ny)  # -2 dtau/dy = shear
        self.shear_unit = (shear / shear.max()).astype(np.float32)
        self.tau_eq_unit = np.broadcast_to((tau / shear.max()).astype(np.float32)[None, :], (g.nx, g.ny)).copy()
        self.hb_unit = (np.cos(topo_m * np.asarray(g.X, np.float64)) * np.exp(topo_kappa * (np.cos(np.asarray(g.Y, np.float64) - jet_y0) - 1.0))).astype(np.float32)
        self.tau_eq_hat, self.hb_hat = np.fft.rfft2(self.tau_eq_unit).astype(np.complex64), np.fft.rfft2(self.hb_unit).astype(np.complex64)
        self.is_mean = (np.asarray(g.KX) == 0).astype(np.float32)  # the zonal-mean modes
        self.term_names, self.n_terms = TERM_NAMES, len(TERMS)
        self.term_scale = np.array([t[3] for t in TERMS], np.float32)
        self.term_irr = np.array([t[4] for t in TERMS], np.float32)
        self.step = jax.jit(self._step)
        self.tendency = jax.jit(self._tendency)

    # ---- inversion: q -> psi
    def invert(self, q_hat, F):
        g = self.grid
        bt = -g.K2inv * 0.5 * (q_hat[0] + q_hat[1])  # barotropic (psi1 + psi2) / 2
        bc = -0.5 * (q_hat[0] - q_hat[1]) / (g.K2 + 2.0 * F)  # baroclinic tau = (psi1 - psi2) / 2
        return jnp.stack([bt + bc, bt - bc])

    def pv(self, psi_hat, F):
        g = self.grid
        return jnp.stack([g.lap(psi_hat[0]) + F * (psi_hat[1] - psi_hat[0]), g.lap(psi_hat[1]) + F * (psi_hat[0] - psi_hat[1])])

    # ---- the terms of a correction: [K, 2, nx, nyh] forces in the vorticity equations and [K, nx, nyh] heatings R
    def terms(self, psi_hat):
        g, part = self.grid, {"m": self.is_mean, "e": 1.0 - self.is_mean}
        zeta = g.lap(psi_hat)
        z = jnp.zeros_like(psi_hat[0])
        body = {"drag1": jnp.stack([-zeta[0], z]), "drag2": jnp.stack([z, -zeta[1]]), "beta": -g.dx(psi_hat),
                "topo": jnp.stack([z, -g.jacobian(psi_hat[1], self.hb_hat)]), "visc": g.lap(zeta)}
        heat = {"therm": psi_hat[0] - psi_hat[1], "heat": -2.0 * self.tau_eq_hat + z}
        mech, therm = [], []
        for name, kind, p, _, _ in TERMS:
            b = name.split(".")[0]
            mech.append(body[b] * part[p] if kind == "mech" else jnp.zeros_like(psi_hat))
            therm.append(heat[b] * part[p] if kind == "therm" else z)
        return jnp.stack(mech), jnp.stack(therm)

    def parts(self, q_hat, p: QGParams, a=None):
        """Everything the right-hand side is made of, in spectral space. ``a``: strengths of TERMS in units of their scale."""
        g = self.grid
        psi = self.invert(q_hat, p.F)
        R = (psi[0] - psi[1] - 2.0 * p.shear_eq * self.tau_eq_hat) / p.tau_rad
        z = jnp.zeros_like(psi[0])
        mech = jnp.stack([z, -p.r_ek * g.lap(psi[1])])  # the model's own forces: Ekman drag
        cm, cr, im, ir = jnp.zeros_like(psi), z, jnp.zeros_like(psi), z
        if a is not None:
            tm, tr = self.terms(psi)
            s = jnp.asarray(a) * self.term_scale
            cm, cr = jnp.einsum("k,klxy->lxy", s, tm), jnp.einsum("k,kxy->xy", s, tr)
            im, ir = jnp.einsum("k,klxy->lxy", s * self.term_irr, tm), jnp.einsum("k,kxy->xy", s * self.term_irr, tr)
        adv = jnp.stack([g.jacobian(psi[0], q_hat[0]), g.jacobian(psi[1], q_hat[1]) + p.topo * g.jacobian(psi[1], self.hb_hat)])
        return dict(psi=psi, R=R, mech=mech, corr_mech=cm, corr_R=cr, irr_mech=im, irr_R=ir, adv=adv, beta=p.beta * g.dx(psi))

    def _explicit(self, q_hat, p, a):
        o = self.parts(q_hat, p, a)
        heat = p.F * (o["R"] + o["corr_R"])
        return -o["adv"] - o["beta"] + jnp.stack([heat, -heat]) + o["mech"] + o["corr_mech"]

    def _tendency(self, q_hat, p, a=None):
        return self._explicit(q_hat, p, a) + self.hyper * q_hat

    def _step(self, q_hat, p, a=None):
        """One step of the reinforcement learning: ``substeps`` time steps with the strengths ``a`` held."""
        f = lambda u, _: (imex_step(u, lambda v: self._explicit(v, p, a), self.hyper, self.dt), None)  # noqa: E731
        return jax.lax.scan(f, q_hat, None, length=self.substeps)[0]

    # ---- states
    def rest(self, key, p: QGParams, noise: float = 0.05):
        """The radiative equilibrium with a small random eddy field (rms ``noise`` in psi, total wavenumbers 2-8) on it."""
        g = self.grid
        tau = p.shear_eq * self.tau_eq_hat
        k = np.sqrt(np.asarray(g.K2))
        band = ((k >= 2) & (k <= 8)).astype(np.float32)
        r = g.ifft(band * g.fft(jax.random.normal(key, (2, g.nx, g.ny))))
        r = noise * r / jnp.sqrt((r**2).mean())
        return self.pv(jnp.stack([tau, -tau]) + g.fft(r), p.F).astype(jnp.complex64)

    def run(self, q_hat, p: QGParams, steps: int, a=None):
        """``steps`` steps of the reinforcement learning, the state after each: ``[steps, 2, nx, nyh]``."""
        f = lambda u, _: (lambda v: (v, v))(self._step(u, p, a))  # noqa: E731
        return jax.lax.scan(f, q_hat, None, length=steps)

    def fields(self, q_hat, p: QGParams, a=None):
        """Physical-space fields for the diagnostics of ``ncore.chaos.plane``. The hyperviscosity acts on q, so it is a
        force on the vorticity (``hyper * zeta``) and a heating (R_h = -2 hyper tau) at once; both are booked."""
        g = self.grid
        o = self.parts(q_hat, p, a)
        psi = o["psi"]
        dq = self._tendency(q_hat, p, a)
        dpsi = self.invert(dq, p.F)
        tau, dtau, bt = 0.5 * (psi[0] - psi[1]), 0.5 * (dpsi[0] - dpsi[1]), 0.5 * (psi[0] + psi[1])
        R_h = -2.0 * self.hyper * tau
        R = o["R"] + o["corr_R"] + R_h
        W = -2.0 * p.F * (dtau + g.jacobian(bt, tau)) - p.F * R  # f0 w / H1 at the interface, from the temperature equation
        hyper_mech = self.hyper * g.lap(psi)
        sub = o["mech"] + hyper_mech  # the model's own irreversible forces: Ekman drag and hyperviscosity
        heat = lambda r: p.F * jnp.stack([r, -r])  # noqa: E731  a heating as a PV tendency of the two layers
        R_damp = (psi[0] - psi[1]) / p.tau_rad + R_h + o["irr_R"]  # the part of the heating that damps what is there
        return dict(psi=g.ifft(psi), dpsi=g.ifft(dpsi), u=g.ifft(-g.dy(psi)), v=g.ifft(g.dx(psi)), zeta=g.ifft(g.lap(psi)), q=g.ifft(q_hat),
                    W=g.ifft(W), R=g.ifft(R), mech=g.ifft(sub + o["corr_mech"]), hb=p.topo * self.hb_unit, F=p.F, beta=p.beta,
                    irr_pv=g.ifft(sub + o["irr_mech"] + heat(R_damp)), corr_pv=g.ifft(o["corr_mech"] + heat(o["corr_R"])))

    # ---- what the attractor and the environment ask of a model (``ncore.chaos.attractor``)
    def blocks(self, q_hat, p: QGParams, a=None):
        return plane.feature_blocks(self.grid, self.fields(q_hat, p, a))

    def track(self, q_hat, p: QGParams):
        return self.grid.ifft(self.invert(q_hat, p.F))

    def perturb(self, key, q_hat, size, F: float = QGParams().F):
        """Add a random large-scale stream function of rms ``size`` to both layers."""
        g = self.grid
        k = np.sqrt(np.asarray(g.K2))
        r = g.ifft(((k >= 1) & (k <= 6)) * g.fft(jax.random.normal(key, (2, g.nx, g.ny))))
        return q_hat + self.pv(g.fft(size * r / jnp.sqrt((r**2).mean())), F).astype(q_hat.dtype)
