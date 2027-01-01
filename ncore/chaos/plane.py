"""The three parts of the reward on a doubly periodic plane (one barotropic layer or two quasi-geostrophic layers).

* ``energy_cycle``  the Lorenz energy cycle of the quasi-geostrophic system (Frisius & Fraedrich 4.7.3, eqs. 4.228-4.247):
                    the sun's heating makes zonal available potential energy, E_ZA -> E_EA -> E_EK -> E_ZK;
* ``ep_flux``       the Eliassen-Palm flux: the transfer from the zonal mean to the eddies is E . grad[u] (F&F 4.252);
* ``geometry``      the shape of the waves that makes that flux, wavenumber by wavenumber (F&F 4.255-4.258): a flux is
                    amplitude^2 x tilt of the troughs, and over a mountain the phase of the wave against it is the form
                    drag (Charney & Eliassen; F&F 3.10);
* ``waves``         the phase speed of every zonal wavenumber beside the Rossby wave's nu / k = U - beta / K^2 (F&F 3.8);
* ``entropy``       the production of entropy by the irreversible processes D, d eta / dt + div(u eta) = eta'(q) D + ..:
                    Evans' entropy / entropy-flux pair (PDE 11.4) with eta = q^2 / 2, and the energy form that is F&F's
                    entropy production (1.117, 1.253) times the temperature. The second law holds in the mean, so it
                    is returned as a mean and as the share of the area where it is broken.

All take the dict of physical fields that a model's ``fields`` returns: psi, u, v, zeta, q ``[L, nx, ny]``; for two
layers W (f0 w / H1 at the interface), R (the heating, as a relaxation of psi1 - psi2) and F; mech (the forces in the
vorticity equations), hb (orography as lower-layer PV), beta; irr_pv (the PV tendency of all irreversible processes, the
model's own and the correction's); dpsi (the tendency of psi); for one layer force (the stirring of the vorticity).

Signs: u = -psi_y, v = psi_x. A wave psi = A(y) cos(m x + theta) has [u*v*] = -(m A^2 / 2) theta_y: troughs that lean
from south-west to north-east (theta_y < 0) carry westerly momentum to the north. With theta_1 - theta_2 > 0 (a westward
tilt with height) the heat flux [v* tau*] is poleward. With theta - theta_h > 0 the ridge stands upstream of the mountain
and the flow is dragged.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ncore.chaos.spectral import Grid

LONG = 5  # zonal wavenumbers 1..5 are the long waves (orographic, blocking), above them the cyclone waves (F&F p. 284)


def _cov(g: Grid, a, b):
    """Zonal covariance [a* b*] of two fields, ``[..., ny]``."""
    return (g.eddy(a) * g.eddy(b)).mean(-2)


def _cov_m(g: Grid, a, b):
    """[a* b*] by zonal wavenumber, ``[..., M, ny]`` for m = 1..nx // 2; its sum over m is ``_cov`` (F&F 4.256-4.258)."""
    c = jnp.real(g.xfft(a) * jnp.conj(g.xfft(b)))  # [..., nx, ny], rows m = 0, 1, .., -2, -1
    M = g.nx // 2
    pos, neg = c[..., 1:M + 1, :], jnp.flip(c[..., g.nx - M:, :], -2)  # m = 1..M and -1..-M
    twice = (np.arange(1, M + 1) < M) | (g.nx % 2 == 1)  # an even grid holds the Nyquist wavenumber once
    return pos + jnp.where(twice[:, None], neg, 0.0)


def _bands(x_m):
    """``[..., M]`` over zonal wavenumbers -> (long waves, cyclone waves)."""
    return x_m[..., :LONG].sum(-1), x_m[..., LONG:].sum(-1)


def energy_cycle(g: Grid, f: dict) -> dict:
    """Amounts and flows of the energy cycle, per unit mass (domain and layer mean). The budgets close:

        dE_ZA/dt = G_ZA - C_ZA_EA - C_ZA_ZK              dE_EA/dt = G_EA + C_ZA_EA - C_EA_EK
        dE_EK/dt = G_EK + C_EA_EK - C_EK_ZK - C_TOPO - D_EK      dE_ZK/dt = G_ZK + C_ZA_ZK + C_EK_ZK + C_TOPO - D_ZK

    C_TOPO is the part of the transfer from the eddies to the zonal flow that the form stress of the orography makes
    (negative when westerlies are dragged: the zonal flow feeds the standing wave)."""
    psi, u, v = f["psi"], f["u"], f["v"]
    L = psi.shape[0]
    mean, zm, ed = g.mean, g.zonal, g.eddy
    uz = zm(u)
    o = {"E_ZK": 0.5 * mean(uz**2).mean(0), "E_EK": 0.5 * mean(ed(u) ** 2 + ed(v) ** 2).mean(0),
         "C_EK_ZK": (_cov(g, u, v) * g.ddy(uz)[..., 0, :]).mean(-1).mean(0)}
    if "mech" in f:
        o["D_ZK"] = mean(zm(psi) * zm(f["mech"])).mean(0)
        o["D_EK"] = mean(ed(psi) * ed(f["mech"])).mean(0)
    if "force" in f:  # a mechanical forcing of the vorticity (one layer: the stirring that keeps the flow going)
        o["G_ZK"] = -mean(zm(psi) * zm(f["force"])).mean(0)
        o["G_EK"] = -mean(ed(psi) * ed(f["force"])).mean(0)
    if "hb" in f:
        o["C_TOPO"] = (uz[-1, 0] * _cov(g, v[-1], f["hb"])).mean() / L
    if L == 2:
        F, tau, vb = f["F"], 0.5 * (psi[0] - psi[1]), 0.5 * (v[0] + v[1])
        o.update({"E_ZA": F * mean(zm(tau) ** 2), "E_EA": F * mean(ed(tau) ** 2),
                  "C_ZA_EA": -2.0 * F * (_cov(g, vb, tau) * g.ddy(zm(tau))[0]).mean()})
        if "W" in f:
            o.update({"C_EA_EK": mean(ed(tau) * ed(f["W"])), "C_ZA_ZK": mean(zm(tau) * zm(f["W"]))})
        if "R" in f:
            o.update({"G_ZA": -F * mean(zm(tau) * zm(f["R"])), "G_EA": -F * mean(ed(tau) * ed(f["R"]))})
    return o


def energy_tendencies(o: dict) -> dict:
    """The right-hand sides of the four budgets from ``energy_cycle``'s output (a term that is not there counts zero)."""
    z = lambda k: o.get(k, 0.0)  # noqa: E731
    return {"E_ZA": z("G_ZA") - z("C_ZA_EA") - z("C_ZA_ZK"), "E_EA": z("G_EA") + z("C_ZA_EA") - z("C_EA_EK"),
            "E_EK": z("G_EK") + z("C_EA_EK") - z("C_EK_ZK") - z("C_TOPO") - z("D_EK"),
            "E_ZK": z("G_ZK") + z("C_ZA_ZK") + z("C_EK_ZK") + z("C_TOPO") - z("D_ZK")}


def ep_flux(g: Grid, f: dict) -> dict:
    """The Eliassen-Palm flux of the layers as profiles over y: ``Ey`` of every layer (-[u*v*]), ``Ez`` at the interface
    (2 F [v* tau*], upward for a poleward heat flux), ``Eb`` at the ground (-[v* hb*], the form stress of the orography);
    ``pv_flux`` = [v* q*] of every layer, which is the divergence of E (F&F 4.262, the orography counted in q); ``conv``
    = E . grad[u], the transfer of energy from the zonal mean to the eddies at every y (F&F 4.252): its mean is
    C_ZA_EA - C_EK_ZK of ``energy_cycle``."""
    psi, u, v = f["psi"], f["u"], f["v"]
    L = psi.shape[0]
    uz = g.zonal(u)[..., 0, :]
    Ey = -_cov(g, u, v)  # [L, ny]
    zero = jnp.zeros_like(Ey[0])
    o = {"Ey": Ey, "conv_bt": (Ey * g.ddy(uz)).mean(0), "conv_bc": zero, "Ez": zero, "Eb": zero}
    if L == 2:
        o["Ez"] = 2.0 * f["F"] * _cov(g, 0.5 * (v[0] + v[1]), 0.5 * (psi[0] - psi[1]))
        o["conv_bc"] = 0.5 * o["Ez"] * (uz[0] - uz[1])
    if "hb" in f:
        o["Eb"] = -_cov(g, v[-1], f["hb"])
    faces = [zero, o["Ez"], o["Eb"]] if L == 2 else [zero, o["Eb"]]  # E_z at the lid, (the interface,) the ground
    o["pv_flux"] = g.ddy(Ey) + jnp.stack([faces[i] - faces[i + 1] for i in range(L)])
    o["conv"] = o["conv_bt"] + o["conv_bc"]
    return o


def geometry(g: Grid, f: dict) -> dict:
    """The shape of the waves and what it does to the energy, for the long waves and the cyclone waves ``[2]``:

    conv_bt, conv_bc   the transfer zonal mean -> eddies by the momentum flux and by the heat flux (E . grad[u] by band)
    conv_topo          the transfer zonal flow -> standing wave by the form drag (-C_TOPO by band)
    tilt_h ``[L, 2]``  d(theta)/dy of the troughs of every layer, weighted with the amplitude: [u*v*] = -m var(psi) theta_y
    tilt_v             theta_1 - theta_2, the lean of the troughs with height (radians; westward > 0)
    topo ``[2]``       the lowest layer's wave against the orography: correlation (1: ridge over the mountain, -1: trough
                       over it) and quadrature (> 0: ridge upstream, the flow is dragged)."""
    psi, u, v = f["psi"], f["u"], f["v"]
    L = psi.shape[0]
    uz = g.zonal(u)[..., 0, :]  # [L, ny]
    m = np.arange(1, g.nx // 2 + 1, dtype=np.float32)
    uv_m = _cov_m(g, u, v)  # [L, M, ny]
    var_m = _cov_m(g, psi, psi).mean(-1)  # [L, M]
    o = {"conv_bt": jnp.stack(_bands((-uv_m * g.ddy(uz)[:, None, :]).mean(-1).mean(0))),
         "tilt_h": jnp.stack([-a / (b + 1e-12) for a, b in zip(_bands(uv_m.mean(-1)), _bands(m * var_m))], -1)}
    z2 = jnp.zeros(2, psi.dtype)
    o.update(conv_bc=z2, conv_topo=z2, tilt_v=z2, topo=z2)
    if L == 2:
        vt_m = _cov_m(g, 0.5 * (v[0] + v[1]), 0.5 * (psi[0] - psi[1]))  # [M, ny]
        o["conv_bc"] = jnp.stack(_bands((f["F"] * vt_m * (uz[0] - uz[1])).mean(-1)))
        quad, co = _bands(-_cov_m(g, v[0], psi[1]).mean(-1) / m), _bands(_cov_m(g, psi[0], psi[1]).mean(-1))
        o["tilt_v"] = jnp.stack([jnp.arctan2(q, c) for q, c in zip(quad, co)])
    if "hb" in f:
        hb = f["hb"] + 0.0 * psi[-1]
        vh_m, ph_m = _cov_m(g, v[-1], hb), _cov_m(g, psi[-1], hb).mean(-1)
        o["conv_topo"] = jnp.stack(_bands(-(uz[-1] * vh_m).mean(-1) / L))
        norm = jnp.sqrt(var_m[-1].sum() * _cov_m(g, hb, hb).mean(-1).sum()) + 1e-12
        o["topo"] = jnp.stack([ph_m.sum() / norm, -(vh_m.mean(-1) / m).sum() / norm])
    return o


def waves(g: Grid, f: dict, n: int = 6) -> dict:
    """How fast the waves of zonal wavenumbers 1..n move to the east (barotropic stream function), weighted with their
    amplitude: ``c`` from the tendency of the phase, d(arg a)/dt = Im(a_t conj(a)) / |a|^2 for every Fourier mode a(m, l),
    and ``c_rossby`` = U - beta / (m^2 + l^2), the linear Rossby wave in the zonal wind U where the wave is."""
    psi, dpsi = f["psi"].mean(0), f["dpsi"].mean(0)
    a, da = g.fft(psi)[1:n + 1], g.fft(dpsi)[1:n + 1]  # [n, nyh]: m = 1..n, l >= 0 (l < 0 is the conjugate of -m)
    b, db = jnp.conj(g.fft(psi)[-n:][::-1]), jnp.conj(g.fft(dpsi)[-n:][::-1])  # the modes (m, -l)
    m = np.arange(1, n + 1, dtype=np.float32)[:, None]
    l = np.arange(a.shape[-1])
    once = np.where((l == 0) | (2 * l == g.ny), 0.5, 1.0).astype(np.float32)  # there a and b are one and the same mode
    w = once * (jnp.abs(a) ** 2 + jnp.abs(b) ** 2)
    rot = -once * (jnp.imag(da * jnp.conj(a)) + jnp.imag(db * jnp.conj(b)))  # omega |a|^2
    c = rot.sum(-1) / (m[:, 0] * w.sum(-1) + 1e-20)
    amp = _cov_m(g, psi, psi)[:n]  # [n, ny]
    U = (amp * g.zonal(f["u"].mean(0))[0]).sum(-1) / (amp.sum(-1) + 1e-20)
    k2 = np.asarray(g.K2)[1:n + 1]
    return {"c": c, "c_rossby": U - f.get("beta", 0.0) * (w / k2).sum(-1) / (w.sum(-1) + 1e-20), "amp": jnp.sqrt(amp.mean(-1))}


def entropy(g: Grid, f: dict, noise_var=0.0) -> dict:
    """The production of entropy by the irreversible processes D (``irr_pv``: friction, mixing, thermal damping, the
    model's own and a correction's), as the second law in the form of a partial differential equation.

    For a convex eta(q) the PV equation gives d eta/dt + div(u eta) = eta'(q) (D + reversible terms + exchange): an
    entropy / entropy-flux pair (Evans, PDE 11.4). With eta = q^2 / 2 the mean of -q D is the rate at which potential
    enstrophy is mixed away, ``sigma_Z`` >= 0. ``sigma_E`` = mean of psi D is the energy the same processes dissipate,
    which is F&F's entropy production (1.117, 1.253) times the temperature. Both hold in the mean only: locally and
    for a while the production may be negative (backscatter), which is why this is a constraint on the statistics.
    ``broken`` is the share of the area where the local production -q D is negative. A white noise of variance
    ``noise_var`` in q per unit time adds noise_var / 2 to the potential enstrophy (the Ito term) and is taken off."""
    q, psi, irr = f["q"], f["psi"], f["irr_pv"]
    local = -(q * irr).mean(0)
    return {"sigma_Z": g.mean(local) - 0.5 * noise_var, "sigma_E": g.mean((psi * irr).mean(0)), "broken": (local < 0).mean()}


ENERGY_KEYS = ("E_ZA", "E_EA", "E_EK", "E_ZK", "G_ZA", "C_ZA_EA", "C_EA_EK", "C_EK_ZK", "C_ZA_ZK", "C_TOPO")
ENERGY_KEYS_1 = ("E_ZK", "E_EK", "G_ZK", "C_EK_ZK", "D_ZK", "D_EK")


def feature_blocks(g: Grid, f: dict) -> dict:
    """The state as the parts of the reward read it: the vectors "energy" (amounts and flows of the cycle), "geometry"
    (the shape of the waves and the transfers it makes), "wave" (phase speeds) and "entropy" (sigma_Z, sigma_E, broken)."""
    L = f["psi"].shape[0]
    e, geo, w, s = energy_cycle(g, f), geometry(g, f), waves(g, f), entropy(g, f)
    energy = jnp.stack([e[k] for k in (ENERGY_KEYS if L == 2 else ENERGY_KEYS_1) if k in e])
    shape = [geo["conv_bt"], geo["tilt_h"].reshape(-1)]
    if L == 2:
        shape += [geo["conv_bc"], jnp.sin(geo["tilt_v"])]
    if "hb" in f:
        shape += [geo["conv_topo"][:1], geo["topo"]]
    return {"energy": energy, "geometry": jnp.concatenate(shape), "wave": w["c"],
            "entropy": jnp.stack([s["sigma_Z"], s["sigma_E"], s["broken"]])}
