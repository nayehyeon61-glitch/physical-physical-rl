"""Stage 1 with latent heat: the moist layer, the condensation that hides inside a cell, and the game in which its strength is learnt."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos.models.moist import Inside, Moist, State, Water, learn_inside, rising, share
from ncore.chaos.water import Game, Truth

WATER = Water(N2=1.0, lam=3.0, te=8.0)


@pytest.fixture(scope="module")
def spun():
    """A coarse moist layer that has run for a while, with all its terms."""
    m = Moist(24, WATER, dt=0.0125, inside=Inside(0.4, 0.4, 1.0, 0.1, 1.0, 0.3))
    c = jnp.array([0.015, 0.6, 1.0, 1.0, 0.5])
    s = jax.vmap(m.begin)(jax.random.split(jax.random.key(0), 3))

    @jax.jit
    def run(s, key):
        def one(s, k):
            s = m.step(s, c, k)
            return s, (s.x, m.balances(s.x, c, s.chance))
        return jax.vmap(lambda s, k: jax.lax.scan(one, s, jax.random.split(k, 120)))(s, jax.random.split(key, 3))

    s, (x, b) = run(s, jax.random.key(1))
    assert np.isfinite(np.asarray(b)).all()
    return m, c, x[:, 40:], b[:, 40:]


def test_the_law_is_the_mean_of_a_cell_in_which_only_the_saturated_air_that_rises_condenses():
    r = np.random.default_rng(0)
    xi, v = -0.5 + r.normal(size=400_000), 0.3 + 2.0 * r.normal(size=400_000)
    assert float(share(-0.5) * rising(0.3, 2.0)) == pytest.approx((np.maximum(v, 0.0) * (xi > 0)).mean(), rel=0.01)
    z = jnp.linspace(-60.0, 60.0, 4001)
    assert float(share(z).min()) >= 0.0 and float(rising(z, 1.0).min()) >= 0.0  # and never below zero by rounding


def test_heat_stirs_the_air_only_where_it_condenses_and_adds_none_on_average():
    m = Moist(24, WATER, dt=0.025)
    g = m.g
    xi = jnp.where(jnp.arange(24)[:, None] < 5, 0.2, -0.2) * jnp.ones((1, 24))  # a cloud from the bottom to the top
    x = jnp.stack([jnp.zeros((24, 13), jnp.complex64), jnp.zeros((24, 13), jnp.complex64), g.fft(xi) * g.mask])
    db = g.ifft(m.rate(x)[1])
    assert abs(float(db.mean())) < 1e-4 * float(jnp.abs(db).max())
    assert float(db[2].mean()) > 0 > float(db[14].mean())  # warm in the cloud, and less than the mean of its height outside


def test_without_strengths_the_terms_do_nothing(spun):
    m, _, x, _ = spun
    s = State(x[0, -1], jnp.zeros((24, 24)))
    a, b, c = m.step(s), m.step(s, jnp.zeros(5)), m.step(s, jnp.zeros(5), jax.random.key(3))
    assert float(jnp.abs(a.x - b.x).max()) < 1e-3 * float(jnp.abs(a.x).max())
    assert float(jnp.abs(a.x - c.x).max()) < 1e-3 * float(jnp.abs(a.x).max())


def test_renewed_eddies_keep_their_energy_and_what_they_carry(spun):
    m, _, x, _ = spun
    y = jax.vmap(lambda k: m.renewed(x[0, -1], 5.0, k))(jax.random.split(jax.random.key(4), 400))
    e = lambda q: (jnp.abs(q) ** 2 * m.twice).sum((-1, -2))  # noqa: E731
    np.testing.assert_allclose(np.asarray(e(y).mean(0) / e(x[0, -1])), 1.0, atol=0.05)
    work = lambda q: float((m.g.ifft(q[1]) * m.points(q)[1]).mean())  # noqa: E731
    assert np.mean([work(q) for q in y[:60]]) == pytest.approx(work(x[0, -1]), abs=0.25 * abs(work(x[0, -1])) + 0.02)
    small = m.shell >= m.k_c - 1
    moved = lambda pick: float((jnp.abs(y - x[0, -1]) ** 2 * pick).sum() / (jnp.abs(x[0, -1]) ** 2 * pick * len(y)).sum())  # noqa: E731
    assert moved(small) > 0.5 > 0.05 > moved((m.shell <= 3) & (m.shell > 0))  # the small ones are renewed and the large ones stay


def test_what_is_born_makes_no_rain_and_keeps_the_water(spun):
    m, _, x, _ = spun
    top = jnp.maximum(m.g.ifft(x[0, -1, 2]), 0.0)
    wet = lambda q: jnp.maximum(m.g.ifft(q) - top, 0.0).mean()  # noqa: E731
    keys = jax.random.split(jax.random.key(6), 40)
    held = jax.vmap(lambda k: m.renewed(x[0, -1], 5.0, k)[2])(keys)
    m.limit = False
    free = jax.vmap(lambda k: m.renewed(x[0, -1], 5.0, k)[2])(keys)
    m.limit = True
    assert float(jax.vmap(wet)(held).mean()) < 0.35 * float(jax.vmap(wet)(free).mean())  # what is left are the waves that the grid does not hold
    level = lambda q: m.g.ifft(q).mean(0)  # noqa: E731
    np.testing.assert_allclose(np.asarray(jax.vmap(level)(held).mean(0)), np.asarray(jax.vmap(level)(free).mean(0)), atol=0.02)  # as much water at every height


def test_the_wind_gets_back_the_energy_that_the_mixing_takes(spun):
    m, _, x, _ = spun
    x = x[0, -1]
    power = lambda c: float(-(jnp.real(jnp.conj(m.g.inv_lap(x[0])) * m.rate(x, jnp.array(c))[0]) * m.twice).sum() / m.n**4)  # noqa: E731
    none, mixed, back = power([0.0] * 5), power([0.05, 0.0, 0.0, 0.0, 0.0]), power([0.05, 0.0, 0.0, 0.0, 1.0])
    assert mixed < none - 1e-3 and back == pytest.approx(none, abs=0.02 * (none - mixed))


def test_the_energy_that_the_track_and_the_balances_tell_is_the_same(spun):
    m, _, x, b = spun
    t = np.asarray(m.track(x[1, 7]))
    np.testing.assert_allclose((t**2).sum(-1), np.asarray(m.balances(x[1, 7]))[:2], rtol=1e-4)
    assert m.onto(m, x[1, 7]).shape == x[1, 7].shape and float(jnp.abs(m.onto(m, x[1, 7]) - x[1, 7] * m.g.mask).max()) < 1e-3


def test_the_law_of_the_hidden_condensation_is_found_again(spun):
    m, _, x, _ = spun
    g, true = m.g, Inside(0.4, 0.4, 1.0, 0.1, 1.0, 0.3)
    C = jax.lax.map(lambda q: g.fft(m.hidden(q, true)) * g.mask, x.reshape((-1,) + x.shape[2:]), batch_size=32).reshape(x.shape[:2] + x.shape[3:])
    q, knows = learn_inside(m, x, C)
    assert knows > 0.99 and [q.a, q.b, q.size] == pytest.approx([0.4, 0.4, 1.0], rel=0.15)


def test_the_reward_knows_the_strength_of_the_hidden_heat(spun):
    """A twin experiment: the truth is the coarse layer with its terms. An ensemble with the truth's strengths has a better score than one without the hidden heat, and the actors'
    votes point to it from a strength that is too weak."""
    m, c, x, b = spun
    game = Game(m, Truth(x, b), horizon=6, marks=(2, 4))
    starts = game.starts[::9][:12]
    keys = jax.random.split(jax.random.key(5), len(starts))
    arms = np.stack([np.tile(np.asarray(v, float), (len(starts), 4, 1)) for v in (c, [0.015, 0.6, 0.0, 0.0, 0.5], [0.015, 0.6, 3.0, 1.0, 0.5])])
    worth, ret, team = game.run(arms, keys, starts)
    assert worth.shape == (3, len(starts), 4, 3) and np.isfinite(worth).all()
    right, none, much = team.mean(1)
    assert right > none and right > much
