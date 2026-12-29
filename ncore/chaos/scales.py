"""Turbulence at the largest scales: the state read by total wavenumber on the sphere.

The energy cycle of ``era5.Globe`` splits the flow in two, the zonal mean and the eddies. Here the same energy is
followed through all the scales the grid has. The vertical mean of the wind (the barotropic part) is a two-dimensional
flow on a rotating sphere, and its own advection moves energy and enstrophy between the total wavenumbers l without
making or losing any (Fjortoft 1953; Pope 2000 ch. 6 for the cascade in three dimensions):

    sum_l T_E(l) = 0,   sum_l T_Z(l) = 0,   T_Z(l) = l (l + 1) / a^2  T_E(l)

so energy can only go to the large scales if enstrophy goes to the small ones. What a large-scale turbulence is, is
said by a few numbers (``block``, the reward's part "scale"):

    K_zonal, K(l in bands)   kinetic energy of the zonal flow and of the eddies in the planetary, the cyclone and the
                             smaller waves (J/kg)
    slope                    of the eddies' spectrum beyond l = 8: -3 where enstrophy cascades (Charney 1971)
    Pi_E, Pi_Z at two l      the flux of energy and of enstrophy through the two borders of the bands, to larger l
                             (1e-5 W/kg, 1e-15 1/s^3): energy up the scales (< 0), enstrophy down (> 0)
    centre                   the wavenumber where the eddies' energy sits

``rhines`` is where the turning of an eddy is as slow as a Rossby wave of its size (Rhines 1975): beyond it the flow is
turbulence, below it waves, and the cascade of energy to the large scales stops there. ``rotation`` reads the Rossby
waves themselves: the eastward angular phase speed of every total wavenumber, against Rossby & Haurwitz' law
``haurwitz``,  c(l) = w_s - 2 (Omega + w_s) / (l (l + 1)),  for waves on a flow that turns as a solid body at w_s.

Everything is computed from fields ``[level, lon, lat]`` on Dinosaur's grid, so a model's state and the reanalysis
read by ``models.earth`` are read alike. That holds for the wavenumbers that the model can carry. A core clears the last ones of its grid with
a filter in every step, and whatever is asked of them (the slope above all, a fit on logarithms that hangs on its ends) is
answered by the filter: ``held`` is the last wavenumber that ``block`` looks at.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from dinosaur import spherical_harmonic

RADIUS, OMEGA = 6.371e6, 7.292e-5
BANDS = ((1, 4), (5, 10), (11, 10**6))  # planetary, cyclone and smaller waves: total wavenumbers, both ends in
KEYS = ("K_ZONAL", "K_PLANET", "K_CYCLONE", "K_SMALL", "SLOPE", "PI_E_1", "PI_E_2", "PI_Z_1", "PI_Z_2", "CENTRE")


class Scales:
    def __init__(self, hz, dm, bands=BANDS, held: int | None = None):
        """``hz``: Dinosaur's horizontal grid (of radius 1); ``dm`` ``[level]``: the layers' share of the mass; ``held``: the last
        total wavenumber that the reward's part looks at (all of the grid's if not given)."""
        self.hz, self.dm, self.bands = hz, np.asarray(dm, np.float32) / float(np.sum(dm)), bands
        m, l = hz.modal_axes
        self.m, self.l = np.asarray(m), np.asarray(l, np.float32)
        self.top = int(l[-1]) - 1  # the last total wavenumber is cut by the grid's own operators
        self.held = self.top if held is None else min(int(held), self.top)
        keep = (self.l >= 1) & (self.l <= self.top)
        self.inv = np.where(keep, 1.0 / np.maximum(self.l * (self.l + 1.0), 1.0), 0.0).astype(np.float32)  # 1 / (l (l + 1))
        self.zonal = (self.m == 0).astype(np.float32)[:, None]
        self.band = np.stack([(self.l >= a) & (self.l <= b) & keep for a, b in bands]).astype(np.float32)  # [B, L]
        self.edge = [b for _, b in bands[:-1]]  # the fluxes are read between a band and the next
        fit = (self.l >= 8) & (self.l <= self.held)
        x = np.log(np.maximum(self.l, 1.0))
        self.fit_w = np.where(fit, x - x[fit].mean(), 0.0).astype(np.float32)
        self.fit_w /= float((self.fit_w**2).sum())  # slope = sum fit_w * log K(l)
        self.cos = np.asarray(hz.cos_lat, np.float32)
        self.m_pos = np.abs(self.m[1::2]).astype(np.float32)[:, None]  # [M, 1] the zonal wavenumbers 1..M

    # ---- the barotropic flow and its spectrum
    def barotropic(self, f: dict):
        """The vorticity of the vertical-mean wind, modal, in m/s per radian of the unit sphere (a times the vorticity)."""
        u, v = jnp.tensordot(self.dm, f["u"], 1), jnp.tensordot(self.dm, f["v"], 1)
        return spherical_harmonic.uv_nodal_to_vor_div_modal(self.hz, u, v)[0]

    def spectrum(self, vor):
        """``[L]`` the kinetic energy (J/kg) of every total wavenumber, and the part of it in the zonal flow (m = 0)."""
        e = vor**2
        return e.sum(-2) * self.inv / (8.0 * np.pi), (e * self.zonal).sum(-2) * self.inv / (8.0 * np.pi)

    def transfer(self, vor):
        """``[L]`` what every total wavenumber gains by the flow's advection of its own vorticity: energy T_E (W/kg)
        and enstrophy T_Z (1/s^3). Both sum to zero over l."""
        hz = self.hz
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, vor, jnp.zeros_like(vor))
        z = hz.to_nodal(vor)
        tend = -hz.div_cos_lat((hz.to_modal(u * z / self.cos), hz.to_modal(v * z / self.cos))) / RADIUS
        t = (vor * tend).sum(-2) / (4.0 * np.pi)
        return t * self.inv, t * (self.inv > 0) / RADIUS**2

    @staticmethod
    def flux(t):
        """``[L]`` the flux through every l to the larger wavenumbers: what the wavenumbers above l gain."""
        return t.sum(-1, keepdims=True) - jnp.cumsum(t, -1)

    def rhines(self, k_eddy):
        """The total wavenumber where turbulence gives way to Rossby waves, a sqrt(beta / 2U) with beta at 45 degrees
        and U the eddies' rms speed (from their energy ``k_eddy``, J/kg)."""
        return jnp.sqrt(RADIUS * OMEGA * np.cos(np.pi / 4) / jnp.sqrt(2.0 * k_eddy + 1e-9))

    def turnover(self, k_eddy):
        """``[L]`` the rate (per day) at which an eddy of every total wavenumber turns over, sqrt(l^3 K(l)) / a from the
        eddies' spectrum ``k_eddy [L]`` (J/kg): the eddy's speed sqrt(l K(l)) over its size a / l (Pope 2000, 6.5). In
        a turbulence the errors of a scale grow at this rate (Lorenz 1969)."""
        return np.sqrt(self.l**3 * np.asarray(k_eddy)) / RADIUS * 86400.0

    def profile(self, f: dict, prev: dict | None = None, dt_days: float = 1.0) -> dict:
        """Every total wavenumber of a state, for the diagnosis: the energy ``k`` and its zonal part ``kz`` (J/kg), the
        gains ``t_e`` (W/kg) and ``t_z`` (1/s^3), and with ``prev`` the phase speed ``c`` (radians per day) next to
        Rossby & Haurwitz' ``c_rh`` for the flow's own solid-body turning."""
        vor = self.barotropic(f)
        k, kz = self.spectrum(vor)
        t_e, t_z = self.transfer(vor)
        out = dict(k=k, kz=kz, t_e=t_e, t_z=t_z, c_rh=self.haurwitz(self.super_rotation(vor)))
        if prev is not None:
            out["c"] = self.rotation(vor, self.barotropic(prev), dt_days)
        return out

    # ---- the Rossby waves by total wavenumber
    def rotation(self, vor, prev, dt_days: float = 1.0):
        """``[L]`` the eastward angular phase speed (radians per day) of every total wavenumber, the energy-weighted
        mean over the zonal wavenumbers of the turning of (l, m) between two states ``dt_days`` apart."""
        a, b, a0, b0 = vor[1::2], vor[2::2], prev[1::2], prev[2::2]  # a cos(m lon) + b sin(m lon) = Re (a - i b) exp(i m lon)
        re, im = a * a0 + b * b0, a * b0 - b * a0  # (a - i b) conj(a0 - i b0)
        w = jnp.sqrt(re**2 + im**2)
        return (w * (-jnp.arctan2(im, re) / (self.m_pos * dt_days))).sum(-2) / (w.sum(-2) + 1e-20)

    def super_rotation(self, vor):
        """The angular speed (rad/s) of the solid-body turning in the zonal flow: its part (l, m) = (1, 0)."""
        return vor[0, 1] * np.sqrt(3.0 / (4.0 * np.pi)) / (2.0 * RADIUS)

    def haurwitz(self, w_s):
        """``[L]`` Rossby & Haurwitz' phase speed (radians per day) on a flow turning at ``w_s`` (rad/s)."""
        return (w_s - 2.0 * (OMEGA + w_s) * self.inv) * 86400.0

    # ---- the reward's part
    def block(self, f: dict):
        vor = self.barotropic(f) * (self.l <= self.held)
        k, kz = self.spectrum(vor)
        ke = k - kz
        t_e, t_z = self.transfer(vor)
        pi_e, pi_z = self.flux(t_e) * 1.0e5, self.flux(t_z) * 1.0e15
        slope = (self.fit_w * jnp.log(jnp.maximum(ke, 0.0) + 1e-12)).sum()  # k - kz can be a rounding error below 0 where there are no eddies
        centre = (self.l * ke).sum() / (ke.sum() + 1e-12)
        return jnp.concatenate([kz.sum()[None], self.band @ ke, slope[None], jnp.stack([pi_e[e] for e in self.edge]),
                                jnp.stack([pi_z[e] for e in self.edge]), centre[None]])
