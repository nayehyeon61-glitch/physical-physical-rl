"""The errors a model makes in one step, learnt from pairs of the truth's states (``ncore.chaos.residual``)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos import attractor as A
from ncore.chaos.residual import LAW, Residual, law


class Toy:
    """Twelve numbers in three scales; the model halves them in a step."""
    wavenumber = np.repeat([1, 2, 3], 4)
    part = np.tile([0, 1], 6)
    weight = np.tile([1.0, 0.1], 6)


def world(n=3000, seed=0):
    """Pairs (x, the truth's step less the model's) with a season, a part that the state makes and a noise whose first
    number is not Gaussian and is larger where the state's first number is positive."""
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * rng.random(n)
    c = np.stack([np.sin(phase), np.cos(phase)], -1)
    x = rng.normal(size=(n, 12)) * np.r_[2.0, np.ones(11)] / Toy.weight + 3.0 * c[:, :1]  # the first number is the leading pattern
    season = np.zeros((3, 12))
    season[0, 0], season[1, 5] = 0.8, 4.0  # everywhere in the year, and with the sine of the year
    back = np.zeros((12, 12))
    back[0, 0], back[4, 6] = 0.3, -0.2
    noise = 0.3 * rng.normal(size=(n, 12)) / Toy.weight
    noise[:, 0] = np.sign(rng.normal(size=n)) * (0.4 + 0.4 * (x[:, 0] - 3 * c[:, 0] > 0)) + 0.05 * rng.normal(size=n)
    r = season[0] + c @ season[1:] + (x - 3.0 * c[:, :1]) @ back + noise
    return x, r, c, season, noise


@pytest.fixture(scope="module")
def learnt():
    x, r, c, season, noise = world()
    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    report = res.fit(x, r, c, jax.random.key(0), patterns=10, state_patterns=12, flow_patterns=2, flow_state=2, lam=1e-3, steps=3000, hidden=(64, 64))
    return res, report, (x, r, c, season, noise)


def test_the_three_parts_are_told_apart(learnt):
    res, report, (x, r, c, season, noise) = learnt
    assert np.abs((np.asarray(res.season) - season) * Toy.weight).max() < 0.05
    s, m, _, _ = res.parts(x, r, c)
    left = (r - s - m - noise) * Toy.weight  # nothing but the noise is left
    assert np.sqrt((left**2).mean()) < 0.05
    assert report["taken_off_by_season_and_state"][0] > report["taken_off_by_season"][0] + 0.05  # the state's part acts in the first two scales


def test_the_flow_holds_what_a_gaussian_cannot(learnt):
    """The noise's first number has two peaks whose distance the state sets: the flow has to beat the Gaussian on pairs
    it has not learnt, and its draws must have the size of the truth's noise where the state says so."""
    res, report, (x, r, c, season, noise) = learnt
    assert report["kept_step"] > 0 and report["loss_looked_at"] < report["loss_looked_at_gaussian"] - 0.02
    keys = jax.random.split(jax.random.key(1), 400)
    size = {}
    for sign in (-1.0, 1.0):
        x0 = jnp.asarray(np.r_[sign * 2.0, np.zeros(11)], jnp.float32)
        ctx = jnp.asarray([0.0, 1.0])
        draws = jax.vmap(lambda k: res.increment(x0, ctx, noise=1.0, key=k))(keys) - res.increment(x0, ctx)
        size[sign] = np.asarray(draws)[:, 0].std()
        assert np.allclose(np.asarray(draws)[:, 1:].std(0) * Toy.weight[1:], 0.3, atol=0.1)
    assert size[1.0] > 1.35 * size[-1.0]


def test_strengths_by_wavenumber_and_the_file(learnt, tmp_path):
    res, _, (x, r, c, _, _) = learnt
    x0, ctx, key = jnp.asarray(x[0], jnp.float32), jnp.asarray(c[0], jnp.float32), jax.random.key(3)
    base, quiet = res.increment(x0, ctx), res.increment(x0, ctx, noise=jnp.asarray([0.0, 0.0, 1.0, 0.0]), key=key)
    moved = np.abs(np.asarray(quiet - base)) > 1e-6
    assert moved[4:8].all() and not moved[:4].any() and not moved[8:].any()  # only wavenumber 2 has a noise
    res.save(tmp_path / "e.npz")
    again = Residual.load(tmp_path / "e.npz")
    assert np.allclose(res.increment(x0, ctx, noise=1.0, key=key), again.increment(x0, ctx, noise=1.0, key=key), atol=1e-5)


def test_eddies_that_the_truth_does_not_have_die(tmp_path):
    """Of the eddies of the forecast's last scale the truth has a share of 0.6. A mean that reads one large pattern does not see that, and
    a draw of what is left comes on top of all of them: the next state has almost twice the truth's energy there. With the deaths it is the truth's."""
    rng, n, m = np.random.default_rng(1), 4000, 3000
    phase = 2 * np.pi * rng.random(n)
    c = np.stack([np.sin(phase), np.cos(phase)], -1)
    x = rng.normal(size=(n, 12)) * np.r_[3.0, np.ones(11)] / Toy.weight
    keep = np.r_[np.ones(8), np.full(4, 0.6)]
    r = (keep - 1.0) * x + rng.normal(size=(n, 12)) * np.where(keep < 1.0, 0.8, 0.2) / Toy.weight
    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    res.fit(x[:m], r[:m], c[:m], jax.random.key(0), patterns=10, state_patterns=1, flow_patterns=2, flow_state=1, steps=250, hidden=(16,))
    energy = lambda y: ((np.asarray(y) * Toy.weight)[:, 8:] ** 2).mean()  # noqa: E731
    keys, truth = jax.random.split(jax.random.key(2), n - m), energy((x + r)[m:])
    step = lambda q: x[m:] + jax.vmap(lambda a, b, k: q.increment(a, b, noise=1.0, key=k))(jnp.asarray(x[m:], jnp.float32), jnp.asarray(c[m:], jnp.float32), keys)  # noqa: E731
    assert energy(step(res)) > 1.6 * truth
    dies = res.let_die(x[m:], r[m:], c[m:], None, np.ones(12, bool), np.zeros(12, int))["dies"][0]
    assert dies[3] == pytest.approx(0.4, abs=0.04) and max(dies[1:3]) < 0.02
    res.save(tmp_path / "e.npz")
    assert energy(step(Residual.load(tmp_path / "e.npz"))) == pytest.approx(truth, rel=0.06)


def test_the_law_is_one_at_rest_and_sees_scales_only_by_numbers_without_units():
    turn, size = jnp.asarray([0.1, 0.7, 0.7]), jnp.asarray([0.3, 0.3, 0.6])
    season, noise, mean = law(jnp.zeros(len(LAW)), turn, size)
    assert season == 1.0 and np.allclose(noise, 1.0) and np.allclose(mean, 1.0)
    _, noise, _ = law(jnp.zeros(len(LAW)).at[2].set(1.0).at[3].set(-1.0), turn, size)
    assert np.allclose(noise, turn * 0.3 / size, rtol=1e-5)


def test_an_excess_in_sizes_of_the_attractor():
    """A part of two numbers and one of ten, both one standard deviation outside: in inside-distances the reward of the
    small part is nothing and in sizes of the attractor both parts say about the same."""
    rng = np.random.default_rng(0)
    feats = {"entropy": jnp.asarray(rng.normal(size=(4000, 2)), jnp.float32), "energy": jnp.asarray(rng.normal(size=(4000, 10)), jnp.float32)}
    mu, white, ref, d0 = A.cloud(feats)
    one = jnp.zeros(())
    att = A.Attractor(None, None, feats, {}, {}, mu, white, ref, d0, one, one, one, one)
    out = {b: jnp.full(v.shape[1], 4.0 / np.sqrt(v.shape[1])) for b, v in feats.items()}  # four standard deviations from the centre
    old, new = ({b: float(A.region(t, b, out[b])[0]) for b in feats} for t in (att, A.sized(att)))
    assert old["entropy"] < 0.1 < 0.4 < new["entropy"]
    assert abs(new["entropy"] - new["energy"]) < 0.35
    inside = {b: float(A.region(A.sized(att), b, jnp.zeros(v.shape[1]))[0]) for b, v in feats.items()}
    assert min(inside.values()) == 1.0


class Line:
    """Sixty-four places with two numbers each. The columns tell the state at the place."""
    P = 64
    wavenumber, part, weight = np.repeat([1, 2], 32).tolist() * 2, np.repeat([0, 1], 64), np.ones(128) / 8.0
    channel_weight, area = np.full(2, 0.5), np.full(64, 1.0 / 64)
    flat = unflat = staticmethod(lambda v: v)
    to_grid = staticmethod(lambda v: v.reshape(2, 64))
    from_grid = staticmethod(lambda f: f.reshape(-1))
    column = staticmethod(lambda x, context=None: x.reshape(2, 64).T)


def test_columns_find_what_patterns_of_the_whole_cannot(tmp_path):
    """The error's second number at a place is the square of the state's first number there, and the noise is three
    times as large where that number is positive, and alike in neighbouring places. No linear pattern of the whole
    line sees either; the columns do, and the draws keep the likeness of neighbours. The columns learn from the last 700 pairs only, the
    patterns from all of them."""
    rng, n = np.random.default_rng(0), 1200
    x = rng.normal(size=(n, 2, 64))
    smooth = lambda e: sum(np.roll(e, k, -1) for k in range(-2, 3)) / np.sqrt(5.0)  # noqa: E731
    noise = smooth(rng.normal(size=(n, 2, 64))) * np.where(x[:, :1] > 0, 0.6, 0.2)
    r = noise + np.stack([np.zeros((n, 64)), 0.5 * (x[:, 0] ** 2 - 1.0)], 1)
    res = Residual(Line, ((1, 1), (2, 2)))
    report = res.fit(x.reshape(n, -1), r.reshape(n, -1), None, jax.random.key(0), Line, patterns=100, state_patterns=32, recent=700,
                     columns=dict(steps=1000, batch=1024, hidden=(48, 48), check=250, lr=3e-3))
    assert report["column_mean"]["looked_at"] < 0.75 * report["column_mean"]["without"]
    assert report["column_flow"]["looked_at"] < report["column_flow"]["without"] - 0.02
    x0 = jnp.asarray(x[0].reshape(-1), jnp.float32)
    base = np.asarray(res.increment(x0, model=Line)).reshape(2, 64)
    assert np.corrcoef(base[1], x[0, 0] ** 2)[0, 1] > 0.95
    draws = np.asarray(jax.vmap(lambda k: res.increment(x0, noise=1.0, key=k, model=Line))(jax.random.split(jax.random.key(1), 300))).reshape(-1, 2, 64) - base
    size = draws.std(0).mean(0)
    strong, weak = x[0, 0] > 0.3, x[0, 0] < -0.3
    assert size[strong].mean() > 1.8 * size[weak].mean()
    pair = strong & np.roll(strong, -1)
    assert np.mean([np.corrcoef(draws[:, 0, i], draws[:, 0, (i + 1) % 64])[0, 1] for i in np.nonzero(pair)[0]]) > 0.5
    # each wavenumber of the net's mean is believed as far as it was right, and the draws have the energy of the errors
    assert res.trust.shape == res.level.shape == (3,) and (0.7 < res.trust[1:]).all() and (abs(res.level[1:] - 1.0) < 0.15).all()
    res.save(tmp_path / "errors.npz")
    again = Residual.load(tmp_path / "errors.npz")
    for r in (res, again):
        r.out = np.asarray(r.increment(x0, noise=1.0, key=jax.random.key(5), model=Line))
    np.testing.assert_allclose(res.out, again.out, rtol=1e-5)


def test_draws_that_remember_have_the_density_of_those_that_do_not(learnt, tmp_path):
    """The errors of two steps go together for one kind of numbers and not for the other: so do the draws of the generating model from step to step,
    and every single one of them is as large as without a memory."""
    import copy

    from ncore.chaos.generate import Generator
    res = copy.copy(learnt[0])
    res.flow = None  # the Gaussian alone: what a flow makes of it, it makes of every step's by itself
    rng, kind = np.random.default_rng(2), Toy.part
    size = np.asarray(jax.vmap(res._gauss)(jax.random.split(jax.random.key(5), 4000))).std(0)
    first, new = rng.normal(size=(2, 4000, 12)) * size
    then = np.where(kind == 0, 0.6 * first + 0.8 * new, new)
    res.remember(first, then, kind)
    assert np.allclose(np.asarray(res.memory), np.where(kind == 0, 0.6, 0.0), atol=0.04)
    res.save(tmp_path / "e.npz")
    np.testing.assert_allclose(Residual.load(tmp_path / "e.npz").memory, res.memory)

    class Model:
        residual, chance, term_names, n_terms, term_scale = res, None, (), 0, np.zeros(0)

        def step(self, x, p, a=None, key=None):
            return 0.0 * x + self.residual.increment(x, jnp.asarray([0.0, 1.0]), 0.0, 0.0, None if key is None else 1.0, key, gauss=self.chance)

    gen = Generator(Model())
    s = jax.vmap(lambda k: gen.wake(k, jnp.zeros(12)))(jax.random.split(jax.random.key(6), 4000))
    days = []
    for t in range(3):
        s = jax.vmap(lambda q, k: gen.step(q, None, None, k))(s, jax.random.split(jax.random.key(7 + t), 4000))
        days.append(np.asarray(s.x))
    both = lambda a, b: (a * b).mean(0) / np.sqrt((a**2).mean(0) * (b**2).mean(0))  # noqa: E731
    np.testing.assert_allclose(both(days[0], days[1]), np.asarray(res.memory), atol=0.06)
    np.testing.assert_allclose(both(days[0], days[2]), np.asarray(res.memory) ** 2, atol=0.06)
    np.testing.assert_allclose(days[2].std(0), size, rtol=0.05)
