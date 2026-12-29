"""The state by total wavenumber: the spectrum and the cascade of a two-dimensional flow on the sphere, Rossby &
Haurwitz' waves, wave packets, and the roadmap's conditions by scale. Analytic flows, no data."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402
from dinosaur import spherical_harmonic  # noqa: E402

from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import era5, roadmap  # noqa: E402
from ncore.chaos.scales import OMEGA, RADIUS, Scales  # noqa: E402

W_S = 2.0e-6  # rad/s, a solid-body turning of the zonal flow


@pytest.fixture(scope="module")
def sc():
    return Scales(spherical_harmonic.Grid.T21(), np.ones(1))


def solid_body(sc):
    return jnp.zeros(sc.hz.modal_shape).at[0, 1].set(2.0 * RADIUS * W_S / np.sqrt(3.0 / (4.0 * np.pi)))


def test_a_solid_body_rotation_is_the_first_wavenumber(sc):
    """u = a w_s cos(lat): the kinetic energy (a w_s)^2 / 3 is all in l = 1 and zonal; the wind gives the same vorticity."""
    vor = solid_body(sc)
    k, kz = sc.spectrum(vor)
    assert float(k[1]) == pytest.approx((RADIUS * W_S) ** 2 / 3.0, rel=1e-4) and float(k.sum() - k[1]) < 1e-6 and float(kz[1]) == pytest.approx(float(k[1]))
    assert float(sc.super_rotation(vor)) == pytest.approx(W_S, rel=1e-5)
    u = RADIUS * W_S * sc.cos[None, :] * np.ones((sc.hz.nodal_shape[0], 1), np.float32)
    assert float(sc.super_rotation(sc.barotropic({"u": jnp.asarray(u[None]), "v": jnp.zeros((1,) + u.shape)}))) == pytest.approx(W_S, rel=1e-4)


def test_the_advection_only_moves_energy_and_enstrophy_between_the_scales(sc):
    """For any flow the gains of all total wavenumbers sum to nothing, of energy and of enstrophy (the cascade's two
    constraints); the flux through the last wavenumber is therefore zero."""
    m, l = sc.hz.modal_mesh
    amp = np.where((l >= 1) & (l <= sc.top) & (np.abs(m) <= l), 30.0 / (1.0 + l) ** 1.5, 0.0)
    vor = jnp.asarray(amp * np.asarray(jax.random.normal(jax.random.key(0), sc.hz.modal_shape)), jnp.float32)
    t_e, t_z = sc.transfer(vor)
    assert abs(float(t_e.sum())) < 0.01 * float(jnp.abs(t_e).sum()) and abs(float(t_z.sum())) < 0.01 * float(jnp.abs(t_z).sum())
    assert float(jnp.abs(t_e).max()) > 0 and abs(float(sc.flux(t_e)[sc.top])) < 0.01 * float(jnp.abs(sc.flux(t_e)).max())


@pytest.mark.parametrize("m,l", [(4, 5), (2, 7)])
def test_a_rossby_haurwitz_wave_keeps_its_energy_and_turns_by_the_law(sc, m, l):
    """One harmonic on a solid-body flow is an exact solution: no wavenumber gains anything, and the wave turns to the
    east at w_s (1 - 2 / (l (l + 1))) without the planet's own turning; with it, by ``haurwitz``."""
    hz = sc.hz
    vor = solid_body(sc).at[2 * m - 1, l].set(20.0)
    t_e, _ = sc.transfer(vor)
    k, _ = sc.spectrum(vor)
    assert float(jnp.abs(t_e).max()) < 1e-6 * float(k.sum()) ** 1.5 / RADIUS
    u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, vor, jnp.zeros_like(vor))
    tend = -hz.div_cos_lat((hz.to_modal(u * hz.to_nodal(vor) / sc.cos), hz.to_modal(v * hz.to_nodal(vor) / sc.cos))) / RADIUS
    hour = 1.0 / 24.0
    c = float(sc.rotation(vor + 3600.0 * tend, vor, hour)[l])
    assert c == pytest.approx(W_S * (1.0 - 2.0 / (l * (l + 1))) * 86400.0, rel=5e-3)
    assert float(sc.haurwitz(W_S)[l]) == pytest.approx((W_S - 2.0 * (OMEGA + W_S) / (l * (l + 1))) * 86400.0, rel=1e-5)


def test_the_block_and_the_turning_of_a_moved_pattern(sc):
    """A field moved one grid point to the east has turned by that angle in every total wavenumber; the reward's part
    has the layout of ``scales.KEYS``, and Rhines' scale falls as the eddies get faster."""
    from ncore.chaos.scales import KEYS
    m, l = sc.hz.modal_mesh
    amp = np.where((l >= 1) & (l <= sc.top) & (np.abs(m) <= l), 30.0 / (1.0 + l) ** 1.5, 0.0)
    f = sc.hz.to_nodal(jnp.asarray(amp * np.asarray(jax.random.normal(jax.random.key(1), sc.hz.modal_shape)), jnp.float32))
    c = sc.rotation(sc.hz.to_modal(jnp.roll(f, 1, 0)), sc.hz.to_modal(f), 1.0)
    assert np.allclose(np.asarray(c[3:12]), 2.0 * np.pi / f.shape[0], rtol=1e-3)
    u, v = spherical_harmonic.vor_div_to_uv_nodal(sc.hz, sc.hz.to_modal(f), jnp.zeros(sc.hz.modal_shape))
    b = sc.block({"u": u[None], "v": v[None]})
    assert b.shape == (len(KEYS),) and bool(jnp.isfinite(b).all()) and float(b[2]) > 0
    assert float(sc.rhines(100.0)) < float(sc.rhines(25.0)) and float(sc.rhines(100.0)) == pytest.approx(4.82, rel=0.01)


def test_what_the_cores_filter_clears_is_not_asked_about(sc):
    """The reward's part must not hang on wavenumbers that the core empties in every step: with ``held`` a field reads alike before and
    after the filter; without, the filter alone makes the spectrum steeper by more than the reanalysis' own spread."""
    from ncore.chaos.scales import KEYS
    m, l = sc.hz.modal_mesh
    amp = np.where((l >= 1) & (l <= sc.top) & (np.abs(m) <= l), 30.0 / (1.0 + l) ** 1.5, 0.0)
    vor = jnp.asarray(amp * np.asarray(jax.random.normal(jax.random.key(3), sc.hz.modal_shape)), jnp.float32)
    f = lambda z: dict(zip("uv", (q[None] for q in spherical_harmonic.vor_div_to_uv_nodal(sc.hz, z, jnp.zeros_like(z)))))  # noqa: E731
    whole, cleared = f(vor), f(vor * (sc.l <= 18))
    held = Scales(sc.hz, np.ones(1), held=17)
    assert np.allclose(held.block(whole), held.block(cleared), rtol=1e-3, atol=0.05)  # the winds on the grid mix neighbours by a few hundredths of a slope
    i = KEYS.index("SLOPE")
    assert float(sc.block(cleared)[i]) < float(sc.block(whole)[i]) - 1.0 and abs(float(held.block(whole)[i] - sc.block(whole)[i])) < 0.8


def test_a_wave_packet_moves_with_its_group_speed():
    """A train of zonal wavenumber 7 inside an envelope: the envelope's speed is found whatever the troughs do, an even
    train is not gathered, and the envelope's height is the wave's amplitude."""
    nlon, lat = 64, np.radians(-90.0 + 180.0 / 32 * (np.arange(32) + 0.5))
    globe = era5.Globe(np.array([2.5e4, 7.5e4]), lat, nlon, packets=True)
    lon = 2.0 * np.pi * np.arange(nlon) / nlon

    def train(centre, phase, kappa):
        return jnp.asarray((8.0 * np.exp(kappa * (np.cos(lon - centre) - 1.0)) * np.cos(7 * (lon - phase)))[:, None] * np.ones((1, len(lat))), jnp.float32)

    cg, cp = 0.5, 0.1  # radians per day
    p = np.asarray(globe.packet(train(1.0 + cg, cp, 3.0), train(1.0, 0.0, 3.0), 1.0))
    assert p[0] == pytest.approx(cg, rel=0.03) and p[1] == pytest.approx(cg, rel=0.03) and p[4] > 0.5
    even = np.asarray(globe.packet(train(0.0, cp, 0.0), train(0.0, 0.0, 0.0), 1.0))
    assert even[2] == pytest.approx(8.0, rel=0.01) and even[4] < 1e-3
    wave = globe.blocks({k: jnp.ones((2, nlon, len(lat))) * x for k, x in (("u", 10.0), ("v", 0.0), ("T", 250.0), ("w", 0.0))})["wave"]
    assert wave.shape == (12,)


def test_the_roadmap_follows_the_scales_as_they_are_lost():
    """Three scales whose errors grow at different rates: the stages are the leads at which half of each is lost,
    smallest first, then the whole horizon; with one scale that holds everything the reward is the plain one."""
    H = 16
    rates, e_b = np.array([0.3, 0.5, 0.9]), np.array([0.4, 1.0, 0.8])
    growth_b = np.stack([era5.lorenz_tube(e, a, 0.05, H) for e, a in zip(e_b, rates)])
    att = A.Attractor(None, None, {"energy": None}, None, None, None, None, None, None, jnp.asarray(np.sqrt((growth_b**2).sum(0))), jnp.asarray(np.sqrt((e_b**2).sum())),
                      None, None, band=jnp.ones((3, 6)), growth_b=jnp.asarray(growth_b), e_inf_b=jnp.asarray(e_b))
    c = roadmap.conditions(att)
    halves = [s["lead_half"] for s in c["scales"]]
    assert halves[0] > halves[1] > halves[2] and halves[2] == pytest.approx(np.log(19.0 / (1.0 / np.sqrt(0.5) - 1.0)) / 0.9, abs=0.3)
    assert sum(s["share"] for s in c["scales"]) == pytest.approx(1.0) and c["follow"][0] > 0.99 > c["follow"][-1]
    assert roadmap.stages(att) == sorted({int(np.ceil(h)) for h in halves} | {H})
    assert roadmap.lead_below([1.0, 0.8, 0.4, 0.1], 0.5) == pytest.approx(1.75)
    g = roadmap.gate([2.0, 2.2, 1.9, 2.4], [1.0, 1.3, 1.1, 1.2])
    assert g["passed"] and g["better_in"] == 4 and not roadmap.gate([1.0, 2.0, 0.5, 1.4], [1.1, 1.2, 1.3, 1.0])["passed"]
