"""The law of the rain that the grid does not see (``ncore.chaos.rain``): learnt back from days that were made with it."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import rain  # noqa: E402


@pytest.fixture(scope="module")
def grid():
    from dinosaur import spherical_harmonic
    return spherical_harmonic.Grid.T21()


def test_air_that_rises_condenses_what_a_moist_adiabat_leaves():
    """The moisture that a saturated parcel loses along its adiabat, and nothing where the air sinks."""
    T, p, up, dp = np.full((1, 1, 2), 290.0), 9.0e4, np.array([[[-0.1, 0.1]]]), 1.0e4
    mm = np.asarray(rain.condensed(jnp.asarray(T), jnp.asarray(up), p, dp))[0]
    q = lambda T, p: float(rain.saturation(jnp.float32(T), p))  # noqa: E731
    # by hand: 100 Pa up; dT from cp dT = (R T / p) dp - L dq
    lo, hi = -2.0, 2.0
    for _ in range(30):
        dT = 0.5 * (lo + hi)
        lo, hi = (lo, dT) if rain.CP * dT + rain.LATENT * (q(290.0 + dT, p - 100.0) - q(290.0, p)) > rain.R_DRY * 290.0 / p * -100.0 else (dT, hi)
    hand = (q(290.0, p) - q(290.0 + dT, p - 100.0)) / 100.0 * 0.1 * dp / rain.G * 86400.0
    assert mm[1] == 0.0
    np.testing.assert_allclose(mm[0], hand, rtol=0.05)
    np.testing.assert_allclose(q(293.16, 1.0e5) * 1000.0, 14.7, rtol=0.02)  # g/kg at 20 degrees


def test_random_fields_have_the_variance_one_at_every_place(grid):
    l = np.asarray(grid.modal_axes[1], np.float64)
    colour = np.where((l > 0) & (l < l.max()), np.exp(-l / 12.0), 0.0)
    each = np.minimum(2 * l + 1, grid.modal_shape[0])
    colour = colour / np.sqrt((colour**2 * each).sum() / (4 * np.pi))
    n, lon, lat = 600, *grid.nodal_shape
    g = jax.random.normal(jax.random.key(0), (n, 2, lon // 2 + 1, lat))
    f = np.asarray(jax.vmap(lambda v: rain.field(grid, jnp.asarray(colour, jnp.float32), v))(g))
    np.testing.assert_allclose((f**2).mean((0, 1)), 1.0, atol=0.12)
    np.testing.assert_allclose((f**2).mean(), 1.0, atol=0.03)


def test_the_law_is_learnt_back_from_days_made_with_it(grid):
    """Days whose rain is a (season's) + b (condensed by the ascent) + the chance: a, b, the size of the chance and its share by wavenumber come back."""
    lon, lat = grid.nodal_shape
    n, rng, l = 720, np.random.default_rng(0), np.asarray(grid.modal_axes[1], np.float64)
    year = 2 * np.pi * np.arange(n) / 360
    year = np.stack([np.ones(n), np.sin(year), np.cos(year)], 1)
    season = np.stack([4.0 + 2.0 * np.cos(np.linspace(-3, 3, lat)) * np.ones((lon, 1)), np.ones((lon, lat)), 0.5 * np.ones((lon, lat))])
    ascent = rng.gamma(0.5, 4.0, (n, lon, lat))
    ascent -= np.tensordot(year, np.linalg.lstsq(year, ascent.reshape(n, -1), rcond=None)[0].reshape(3, lon, lat), 1) - 2.0  # it has no season of its own
    ascent = np.maximum(ascent, 0.0)
    colour = np.where((l > 0) & (l < l.max()), 1.0, 0.0)
    colour = colour / np.sqrt((colour**2 * np.minimum(2 * l + 1, grid.modal_shape[0])).sum() / (4 * np.pi))
    f32 = lambda v: jnp.asarray(v, jnp.float32)  # noqa: E731
    true = rain.Rain(f32(season), f32(np.full(lat, 0.6)), f32(np.full(lat, 0.8)), f32(np.full(lat, 0.3)), f32(colour), f32(np.ones(8)))
    R = np.asarray(jax.vmap(lambda y, a: rain.expected(true, y, a))(f32(year), f32(ascent)))
    fell = R + np.asarray(jax.vmap(lambda r, g: rain.chance(true, grid, r, g))(f32(R), jax.random.normal(jax.random.key(1), (n, 2, lon // 2 + 1, lat))))
    law, told = rain.learn(grid, fell, year, ascent, np.ones(8))
    np.testing.assert_allclose(np.asarray(law.of_ascent), 0.8, atol=0.05)
    np.testing.assert_allclose(np.asarray(law.size)[2:-2].mean(), 0.3, rtol=0.1)
    got = np.asarray(jax.vmap(lambda y, a: rain.expected(law, y, a))(f32(year), f32(ascent)))
    assert np.abs(got - R).mean() < 0.05 * R.mean()
    assert np.abs(np.asarray(law.colour)[2:-1] / colour[2:-1] - 1.0).max() < 0.2 and told["kept"] > 0.7


def test_the_heights_have_the_mean_one():
    for k in (8, 16):
        s = (np.arange(k) + 0.5) / k
        h = rain.profile(s, np.full(k, 1.0 / k))
        np.testing.assert_allclose(h.mean(), 1.0, rtol=1e-6)
        assert 0.3 < s[h.argmax()] < 0.6
