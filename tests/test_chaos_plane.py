"""The physics the reward is made of: the two-layer model's energy cycle closes, the Eliassen-Palm flux is the transfer
between the zonal mean and the eddies, Rossby waves move as the theory says and the second law holds in the mean."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import plane  # noqa: E402
from ncore.chaos.models.qg import QG, QGParams  # noqa: E402
from ncore.chaos.spectral import Grid  # noqa: E402

RES = ("E_ZA", "E_EA", "E_EK", "E_ZK")


@pytest.fixture(scope="module")
def flow():
    """A spun-up turbulent state on a small grid (about 150 days from the radiative equilibrium)."""
    m, p = QG(Grid(32, 32), dt=0.01, substeps=20), QGParams()
    q = m.run(m.rest(jax.random.key(0), p), p, 150)[0]
    assert bool(jnp.isfinite(q).all())
    return m, p, q


@pytest.mark.parametrize("corrected", [False, True])
def test_energy_budgets_close(flow, corrected):
    m, p, q = flow
    a = 0.3 * jax.random.normal(jax.random.key(1), (m.n_terms,)) if corrected else None
    cyc = plane.energy_cycle(m.grid, m.fields(q, p, a))
    rhs = plane.energy_tendencies(cyc)

    def reservoirs(x):
        e = plane.energy_cycle(m.grid, m.fields(x, p, a))
        return jnp.stack([e[k] for k in RES])

    _, lhs = jax.jvp(reservoirs, (q,), (m._tendency(q, p, a),))  # dE/dt along the model's own tendency
    scale = max(abs(float(cyc[k])) for k in ("G_ZA", "C_ZA_EA", "C_EA_EK", "C_EK_ZK", "D_EK", "D_ZK"))
    for k, l in zip(RES, lhs):
        assert abs(float(l - rhs[k])) < 1e-3 * scale, (k, float(l), float(rhs[k]))


def test_cycle_runs_forward(flow):
    """Sun -> zonal available potential -> eddy available potential -> eddy kinetic -> zonal kinetic energy, in the
    mean over a stretch of the attractor (the single terms change sign from day to day)."""
    m, p, q = flow
    qs = m.run(q, p, 60)[1]
    cyc = jax.vmap(lambda x: plane.energy_cycle(m.grid, m.fields(x, p)))(qs)
    mean = {k: float(v.mean()) for k, v in cyc.items()}
    for k in ("G_ZA", "C_ZA_EA", "C_EA_EK", "C_EK_ZK", "D_EK", "D_ZK"):
        assert mean[k] > 0, (k, mean)
    assert mean["E_ZA"] > mean["E_EA"] and mean["G_EA"] < 0  # radiation damps the eddies' temperature


def test_ep_flux_is_the_transfer(flow):
    m, p, q = flow
    g, f = m.grid, m.fields(q, p)
    cyc, ep, geo = plane.energy_cycle(g, f), plane.ep_flux(g, f), plane.geometry(g, f)
    np.testing.assert_allclose(float(ep["conv"].mean()), float(cyc["C_ZA_EA"] - cyc["C_EK_ZK"]), rtol=1e-3, atol=1e-5)
    # the divergence of E is the eddies' flux of potential vorticity (the orography counted in the lower layer's)
    qtot = f["q"] + jnp.stack([jnp.zeros_like(f["hb"]), f["hb"]])
    vq = jnp.stack([plane._cov(g, f["v"][i], qtot[i]) for i in range(2)])
    assert float(jnp.abs(vq - ep["pv_flux"]).max()) < 0.02 * float(jnp.abs(vq).max())
    # the bands of the geometry add up to the whole
    np.testing.assert_allclose(float(geo["conv_bt"].sum()), float(ep["conv_bt"].mean()), rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(float(geo["conv_bc"].sum()), float(ep["conv_bc"].mean()), rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(float(geo["conv_topo"].sum()), -float(cyc["C_TOPO"]), rtol=1e-3, atol=1e-5)


def test_tilt_makes_the_momentum_flux():
    """psi = A cos(m x + theta(y)): [u*v*] = -(m A^2 / 2) theta_y, and tilt_h reads theta_y back."""
    g = Grid(32, 32)
    mm, A, slope = 3, 0.7, 0.4
    theta = slope * np.sin(g.Y)  # periodic, theta_y = slope cos(y)
    psi = jnp.asarray(A * np.cos(mm * g.X + theta))[None]
    ph = g.fft(psi)
    f = dict(psi=psi, u=g.ifft(-g.dy(ph)), v=g.ifft(g.dx(ph)))
    uv = plane._cov(g, f["u"], f["v"])[0]
    np.testing.assert_allclose(np.asarray(uv), -(mm * A**2 / 2) * slope * np.cos(g.y), atol=2e-4)
    assert float(jnp.abs(plane._cov_m(g, f["u"], f["v"]).sum(-2)[0] - uv).max()) < 1e-5
    # an amplitude-weighted mean of theta_y, taken where the zonal wind is sheared the same way as the tilt
    f["u"] = f["u"] + jnp.asarray(np.cos(g.Y))[None]
    geo = plane.geometry(g, f)
    assert abs(float(geo["tilt_h"][0, 0])) < 1e-4  # theta_y = slope cos(y) has zero mean
    assert float(geo["conv_bt"][0]) != 0.0 and float(geo["conv_bt"][1]) == pytest.approx(0.0, abs=1e-6)


def test_wave_against_the_mountain():
    """A ridge upstream (west) of the mountain drags the flow: quadrature > 0, the form stress takes westerly momentum."""
    g = Grid(32, 32)
    hb = jnp.asarray(np.cos(2 * g.X))
    for shift, sign in ((0.5, 1.0), (-0.5, -1.0)):
        psi = jnp.asarray(np.cos(2 * g.X + shift))[None]  # the ridge at x = -shift / 2: upstream for shift > 0
        ph = g.fft(psi)
        f = dict(psi=psi, u=g.ifft(-g.dy(ph)) + 1.0, v=g.ifft(g.dx(ph)), hb=hb)
        geo, cyc = plane.geometry(g, f), plane.energy_cycle(g, f)
        assert np.sign(float(geo["topo"][1])) == sign
        assert float(geo["topo"][0]) == pytest.approx(np.cos(shift), abs=1e-4)
        assert np.sign(float(cyc["C_TOPO"])) == -sign  # westerlies lose energy to the standing wave when dragged


def test_rossby_phase_speed():
    """A single barotropic Rossby wave of the model moves at -beta / K^2 (F&F 3.169)."""
    m = QG(Grid(32, 32), hyper_rate=0.0)
    p = QGParams(r_ek=0.0, tau_rad=1e9, shear_eq=0.0, topo=0.0)
    psi = jnp.asarray(1e-3 * np.cos(2 * m.grid.X) * np.cos(m.grid.Y))
    q = m.pv(m.grid.fft(jnp.stack([psi, psi])), p.F)
    w = plane.waves(m.grid, m.fields(q, p))
    assert float(w["c"][1]) == pytest.approx(-p.beta / 5.0, rel=1e-3)
    assert float(w["c_rossby"][1]) == pytest.approx(-p.beta / 5.0, rel=1e-3)


def test_phase_speed_counts_every_mode_once():
    """Two Rossby waves with the same variance, (2, 0) and (2, 1): the mean of their speeds, -beta (1/4 + 1/5) / 2. The
    first is its own mirror image in l and must not count twice; the second is the pair (2, 1), (2, -1)."""
    g, beta = Grid(32, 32), 32.0
    a, b = np.cos(2 * g.X), np.sqrt(2.0) * np.cos(2 * g.X) * np.cos(g.Y)  # equal variance
    turn_a, turn_b = beta * 2 / 4.0, beta * 2 / 5.0  # d/dt cos(2 x + w t) = -w sin(2 x + w t): to the west
    da, db = -turn_a * np.sin(2 * g.X), -turn_b * np.sqrt(2.0) * np.sin(2 * g.X) * np.cos(g.Y)
    f = dict(psi=jnp.asarray(a + b)[None], dpsi=jnp.asarray(da + db)[None], u=jnp.zeros((1, 32, 32)), beta=beta)
    w = plane.waves(g, f)
    assert float(w["c"][1]) == pytest.approx(-7.2, rel=1e-4)
    assert float(w["c_rossby"][1]) == pytest.approx(-7.2, rel=1e-4)


def test_second_law_in_the_mean(flow):
    m, p, q = flow
    s = plane.entropy(m.grid, m.fields(q, p))
    assert float(s["sigma_Z"]) > 0 and float(s["sigma_E"]) > 0
    assert 0.0 < float(s["broken"]) < 1.0  # locally the production is negative somewhere: the law is statistical
    anti = np.zeros(m.n_terms, np.float32)
    anti[m.term_names.index("drag2.e")] = -3.0  # a correction that is a negative friction three times the model's own
    assert float(plane.entropy(m.grid, m.fields(q, p, anti))["sigma_E"]) < float(s["sigma_E"])
    blocks = plane.feature_blocks(m.grid, m.fields(q, p))
    assert blocks["energy"].shape == (10,) and blocks["entropy"].shape == (3,) and blocks["wave"].shape == (6,)
    assert all(bool(jnp.isfinite(v).all()) for v in blocks.values())
