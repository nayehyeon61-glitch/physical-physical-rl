"""The errors a model makes in one step, learnt from pairs of the truth's states (``ncore.chaos.residual``)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos import attractor as A
from ncore.chaos.residual import LAW, Residual, harmonics, law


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


def test_the_deaths_in_what_is_foretold_are_not_given(tmp_path):
    """The same world, and now a mean that reads all of the state: it has the deaths in its weights. The generating model keeps them; the given equations, which get what is
    foretold without the deaths, have the whole waves, and only what comes from other waves is made good."""
    rng, n, m = np.random.default_rng(1), 4000, 3000
    x = rng.normal(size=(n, 12)) / Toy.weight
    keep = np.r_[np.ones(8), np.full(4, 0.6)]
    fed = 0.3 * x[:, [3]] * Toy.weight[3] * np.r_[np.zeros(4), np.ones(8)] / Toy.weight
    r = (keep - 1.0) * x + fed + 0.1 * rng.normal(size=(n, 12)) / Toy.weight
    r[:, 5] -= 0.5 * x[:, 5]  # one of the variables of the second scale loses something alone: that is no death
    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    res.fit(x[:m], r[:m], None, jax.random.key(0), patterns=10, state_patterns=12, flow_patterns=2, flow_state=1, lam=1e-3, steps=0)
    found = res.find_deaths(x[m:], None, None, np.ones(12, bool), Toy.part)
    assert found["spared"][3] == pytest.approx(0.4, abs=0.03) and max(found["spared"][1:3]) < 0.02 and found["variables"][1][2] > 0.2
    res.save(tmp_path / "e.npz")
    again = Residual.load(tmp_path / "e.npz")
    off = lambda y, truth: float(np.sqrt((((np.asarray(y) - truth) * Toy.weight) ** 2).mean()))  # noqa: E731
    made = lambda **kw: jax.vmap(lambda v: again.increment(v, **kw))(jnp.asarray(x[m:], jnp.float32))  # noqa: E731
    assert off(made(), r[m:]) < 0.12 and off(made(dies=False), (r - (keep - 1.0) * x)[m:]) < 0.12


def test_what_is_lost_beside_the_deaths_is_given(tmp_path):
    """Three scales, two variables. The truth takes 0.3 from both variables of the smallest scale (a death), 0.2 more from its second variable, and 0.1 from all of the largest scale, which is
    too large for a death. The mean reads one large pattern and sees none of it. The given equations get the last two and leave the first."""
    rng, n, m = np.random.default_rng(3), 6000, 3000
    x = rng.normal(size=(n, 12)) * np.r_[3.0, np.ones(11)] / Toy.weight
    keep = np.where(Toy.wavenumber == 1, 0.9, 1.0) * np.where(Toy.wavenumber == 3, 0.7, 1.0) * np.where((Toy.wavenumber == 3) & (Toy.part == 1), 0.8, 1.0)
    r = (keep - 1.0) * x + 0.1 * rng.normal(size=(n, 12)) / Toy.weight
    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    res.fit(x[:m], r[:m], None, jax.random.key(0), patterns=10, state_patterns=1, flow_patterns=2, flow_state=1, steps=0)
    given = lambda q: np.stack([np.asarray(q.increment(v, None, dies=False)) for v in jnp.asarray(x[m:m + 200], jnp.float32)]) + x[m:m + 200]  # noqa: E731
    before = given(res)
    found = res.let_fade(x[m:], r[m:], None, None, np.ones(12, bool), Toy.part, small=3)
    assert found["dies"][3] == pytest.approx(0.3, abs=0.02) and found["dies"][1] == found["dies"][2] == 0.0
    wants = np.where(Toy.wavenumber == 1, 0.9, 1.0) * np.where((Toy.wavenumber == 3) & (Toy.part == 1), 0.8, 1.0)
    rest = np.r_[1, 3:12]  # the first number is in the pattern that the mean reads, and what it loses is known there; the third has a rate with it
    assert np.allclose(np.asarray(res.fades)[rest], wants[rest], atol=0.03)
    res.save(tmp_path / "e.npz")
    after = given(Residual.load(tmp_path / "e.npz"))
    assert np.allclose((after * before).sum(0) / (before**2).sum(0), np.asarray(res.fades), atol=1e-3)
    assert np.allclose(np.asarray(res.increment(jnp.asarray(x[m], jnp.float32), None)), before[0] - x[m], atol=1e-4 * np.abs(x[m]).max())  # the generating model has its own deaths


def test_the_memory_of_the_errors_is_counted_once(tmp_path):
    """Waves that lose 0.1 in a step and errors that remember 0.4 of the step before. A regression on the state alone finds waves that live longer, (a + rho) / (1 + a rho) instead of a, and with
    errors that remember on top of them the free runs have more than twice the energy of the truth. With the borrowed life given back they have the truth's."""
    rng, a, rho, n, m = np.random.default_rng(5), 0.9, 0.4, 24000, 16000

    def run(live, start=None):
        x, e, out = np.zeros(12), np.zeros(12), []
        for z in rng.normal(size=(n, 12)):
            out.append(x)
            e = rho * e + z
            x = live(x) + e
        return np.array(out)

    x = run(lambda v: a * v) / Toy.weight
    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    res.fit(x[:m], x[1:m + 1] - x[:m], None, jax.random.key(0), patterns=10, state_patterns=12, flow_patterns=2, flow_state=1, lam=1e-4, steps=0)
    found = res.give_back(x[m:-1], x[m + 1:] - x[m:-1], None, None, Toy.part)
    want = (a + rho) / (1.0 + a * rho) - a
    assert np.allclose(np.array(found["borrowed"])[:, 1:], want, atol=0.012) and np.allclose(np.array(found["remembers"])[:, 1:], rho, atol=0.05)
    res.save(tmp_path / "e.npz")
    again, zero = Residual.load(tmp_path / "e.npz"), np.zeros(12, np.float32)
    by = lambda q: (lambda M: (lambda v: v + M @ (v / Toy.weight) * Toy.weight))(np.stack([np.asarray(q.increment(jnp.asarray(e), None)) - np.asarray(q.increment(jnp.asarray(zero), None))  # noqa: E731
                                                                                          for e in np.eye(12, dtype=np.float32)], -1))
    energy = lambda v: float((v[200:] ** 2).mean())  # noqa: E731
    truth, once = energy(x * Toy.weight), energy(run(by(again)))
    again.borrowed = None
    assert once == pytest.approx(truth, rel=0.12) and energy(run(by(again))) > 1.8 * truth


def test_the_zonal_mean_comes_back_as_slowly_as_the_truth(tmp_path):
    """The truth's zonal mean comes back by 0.1 a day, that of the free runs by 0.02, and it wanders twice as far; the other waves of both are the same. What is added is the rate that
    lacks, in the zonal mean alone, and runs with it wander as far as the truth."""
    rng, n, zonal = np.random.default_rng(3), 20000, np.tile([0, 0, 1, -1], 3)

    def run(back, n=n):
        x, out = np.zeros(12), []
        for z in rng.normal(size=(n, 12)):
            out.append(x)
            x = (1.0 - np.where(zonal == 0, back, 0.1)) * x + z
        return np.array(out) / Toy.weight

    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    days, when = run(0.1) + 5.0 * np.sin(2 * np.pi * np.arange(n) / 365.25)[:, None], np.arange(n)
    res.season = res.clim = jnp.zeros((3, 12))
    res.come_back(days, when, [(run(0.02), np.arange(n))], zonal == 0, before=15000)
    add = np.asarray(res.borrowed)
    assert np.allclose(add[zonal == 0], 0.08, atol=0.025) and (add[zonal != 0] == 0).all()
    far = lambda v: float(np.abs(v[:, zonal == 0] * Toy.weight[zonal == 0]).mean())  # noqa: E731
    assert far(run(0.02 + add)) == pytest.approx(far(run(0.1)), rel=0.12) and far(run(0.02)) > 1.7 * far(run(0.1))


def test_what_leaves_the_attractor_is_brought_back_and_nothing_else(tmp_path):
    """The zonal mean of the truth stays within a few of its own sizes. Inside of its range the edge adds nothing, for a state far outside it takes the given share of what lies outside
    away, and a learnt part that points outwards there no longer runs away. The other waves are never touched."""
    rng, zonal, C = np.random.default_rng(4), np.tile([0, 0, 1, -1], 3), np.zeros((3, 12))
    days = np.where(zonal == 0, 1.0 + 0.2 * np.arange(12), 6.0) * rng.normal(size=(4000, 12)) / Toy.weight
    res = Residual(Toy, ((1, 1), (2, 2), (3, 3)))
    context = np.zeros((4000, 2), np.float32)
    res.fit(days[:500], 1e-3 * rng.normal(size=(500, 12)), context[:500], jax.random.key(0), patterns=10, state_patterns=12, flow_patterns=2, flow_state=1, steps=0)
    res.season, res.clim, res.mean = jnp.asarray(C, jnp.float32), jnp.asarray(C, jnp.float32), jnp.zeros_like(res.mean)
    found = res.stay_inside(days, context, zonal == 0, keep=0.9999, most=0.995, pull=0.5)
    assert found["patterns"] == (zonal == 0).sum() and found["share_outside"] == pytest.approx(0.01, abs=0.003)
    res.save(tmp_path / "e.npz")
    res = Residual.load(tmp_path / "e.npz")
    add = lambda v: np.asarray(res.increment(jnp.asarray(v / Toy.weight, jnp.float32), context[0])) * Toy.weight
    one = np.eye(12)[0]
    assert np.abs(add(1.5 * one)).max() < 1e-5 and np.abs(add(50.0 * np.eye(12)[2])).max() < 1e-5
    assert add(20.0 * one)[0] == pytest.approx(-0.5 * (20.0 - 2.6), rel=0.05)

    def run(edge):
        x = one * 2.0
        for z in rng.normal(size=(300, 12)):
            x = x + 0.08 * x * (zonal == 0) + 0.1 * z + (add(x) if edge else 0.0)
        return np.abs(x[zonal == 0]).max()
    assert run(True) < 12.0 and run(False) > 1e3  # the widest range is 2.6 x 2.8
    # and what is learnt is asked at the edge: far outside it says what it says there
    res.mean = jnp.asarray(rng.normal(size=res.mean.shape), jnp.float32)
    told = lambda v: add(v) + np.asarray(res.outside(jnp.asarray(v / Toy.weight, jnp.float32))) * Toy.weight  # noqa: E731
    pattern = np.asarray(res.edge["back"])[0] * Toy.weight  # along one pattern, or the others are not yet at their own edges
    far = told(20.0 * pattern)
    assert np.allclose(far, told(40.0 * pattern), atol=1e-4) and np.abs(told(1.0 * pattern) - told(2.0 * pattern)).max() > 1e-3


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


class Laid(Line):
    """The same places, and a law that lays noise out: two neighbours get the same number where the first number of the state there is positive, and opposite ones elsewhere."""
    @staticmethod
    def lay(v, x):
        f, sign = v.reshape(2, 32, 2), jnp.where(x.reshape(2, 64)[0, ::2] > 0, 1.0, -1.0)[:, None]
        return ((f + sign * f[..., ::-1]) / jnp.sqrt(2.0)).reshape(-1)


def test_noise_that_is_laid_out_brings_what_a_column_cannot_see(tmp_path):
    """The errors of two neighbours are alike or opposite, and the state says which. The error of one place alone is the same Gaussian in both cases, so the
    columns' flow has nothing to learn, and the global Gaussian knows only the mean of the two, no likeness at all. Started from noise that is laid out first, the draws know."""
    rng, n = np.random.default_rng(0), 1000
    x = jnp.asarray(rng.normal(size=(n, 128)), jnp.float32)
    r = 0.3 * np.asarray(jax.vmap(Laid.lay)(jnp.asarray(rng.normal(size=(n, 128)), jnp.float32), x))
    alike, found = np.asarray(x[0, :64:2] > 0), {}
    for lays in (False, True):
        res = Residual(Laid, ((1, 1), (2, 2)))
        res.fit(np.asarray(x), r, None, jax.random.key(0), Laid, patterns=100, state_patterns=16, lays=lays, columns=dict(steps=250, batch=256, hidden=(16,), check=250))
        res.save(tmp_path / "errors.npz")
        again = Residual.load(tmp_path / "errors.npz")
        assert again.lays == lays
        draws = np.asarray(jax.vmap(lambda k: again.increment(x[0], noise=1.0, key=k, model=Laid))(jax.random.split(jax.random.key(1), 400))).reshape(-1, 2, 64)
        a, b = (lambda d: (d[..., ::2], d[..., 1::2]))(draws - draws.mean(0))
        both = (a * b).mean((0, 1)) / np.sqrt((a**2).mean((0, 1)) * (b**2).mean((0, 1)))
        found[lays] = both[alike].mean() - both[~alike].mean()
    assert found[False] < 0.3 and found[True] > 1.5, found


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
    assert Residual.follow == ""
    res.drain, res.follow = 0.7, "T31"  # errors know the core that they are the errors of
    res.save(tmp_path / "e.npz")
    again = Residual.load(tmp_path / "e.npz")
    np.testing.assert_allclose(again.memory, res.memory)
    assert (again.drain, again.lives, again.follow) == (0.7, 0.0, "T31")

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


def test_draws_are_as_large_as_the_day_is_fast(learnt, tmp_path):
    """The energy of a draw goes with sqrt(R D), the rates at which the forecast's waves turn and at which they rise and sink, and is what it was in
    the mean over the days."""
    import copy
    res, rng = copy.copy(learnt[0]), np.random.default_rng(0)
    res.flow, res.memory, res.part = None, None, np.repeat([0, 1, 2, 3], 3)  # one layer: vorticity, divergence, temperature; the surface pressure
    waves, n = np.ones(12, bool), res.wavenumber
    waves[0] = False  # a zonal mean, which has no pace
    context = np.stack([np.sin(np.arange(400.0)), np.cos(np.arange(400.0))], -1).astype(np.float32)
    clim = np.asarray(harmonics(context)) @ np.asarray(res.clim)
    away = rng.normal(size=(400, 12)) * np.exp(0.3 * rng.normal(size=(400, 1)))
    res.keep_pace((clim + away).astype(np.float32), context, waves)
    rms = lambda k: np.sqrt((((away * res.weight) ** 2 * n * (n + 1.0))[:, (res.part == k) & waves]).sum(1))  # noqa: E731
    want = np.sqrt(rms(0) * rms(1))
    pace = np.asarray(jax.vmap(res.pace)(jnp.asarray(away, jnp.float32)))
    np.testing.assert_allclose(pace, want / want.mean(), rtol=1e-3)
    res.save(tmp_path / "e.npz")
    np.testing.assert_allclose(Residual.load(tmp_path / "e.npz").paces, res.paces)
    plain, key = copy.copy(res), jax.random.key(2)
    plain.paces = None
    for i in (3, 7):
        draw = [r.increment(jnp.asarray(clim[i] + away[i], jnp.float32), jnp.asarray(context[i]), 0.0, 0.0, 1.0, key) for r in (res, plain)]
        np.testing.assert_allclose(draw[0], np.sqrt(pace[i]) * np.asarray(draw[1]), rtol=1e-3, atol=1e-6)


def test_what_the_day_before_has_brought_is_known_at_the_start(learnt):
    """It can be read from the last two states, it goes on as far as the errors remember, and only the rest of the next step's error is drawn."""
    import copy

    from ncore.chaos.equation import Pair, WithEquation, unknown
    from ncore.chaos.generate import Generator
    res = copy.copy(learnt[0])
    res.flow, res.memory = None, jnp.asarray(np.where(Toy.part == 0, 0.6, 0.0), jnp.float32)

    class Model(Toy):
        residual, chance, term_names, n_terms, term_scale, dt, substeps = res, None, (), 0, np.zeros(0), 1.0, 2
        flat = unflat = staticmethod(lambda v: v)

        def perturb(self, key, x, size):
            return x + size

        def step(self, x, p, a=None, key=None):
            x = 0.5 * x
            return x if self.residual is None else x + self.residual.increment(x, jnp.asarray([0.0, 1.0]), 1.0, 1.0, None if key is None else 1.0, key, gauss=self.chance)

    m, rng = Model(), np.random.default_rng(3)
    x, brought = [rng.normal(size=12)], rng.normal(size=(5, 12)).astype(np.float32)
    for e in brought:
        x.append(np.asarray(m.step(jnp.asarray(x[-1], jnp.float32), None)) + e)
    context = np.tile([0.0, 1.0], (6, 1))
    e = res.yesterday(m, None, jnp.asarray(np.stack(x), jnp.float32), context, [2, 5])
    np.testing.assert_allclose(e, brought[[1, 4]], atol=1e-5)
    # the flow matching model: its members agree on what goes on and differ in the rest
    gen, n = Generator(m), 4000
    start = Pair(jnp.asarray(x[5], jnp.float32), None, last=jnp.asarray(e[1]))
    s = jax.vmap(lambda k: gen.wake(k, start))(jax.random.split(jax.random.key(0), n))
    y = np.asarray(jax.vmap(lambda q, k: gen.step(q, None, None, k).x)(s, jax.random.split(jax.random.key(1), n))) - np.asarray(m.step(start.x, None))
    size = np.asarray(jax.vmap(res._gauss)(jax.random.split(jax.random.key(5), n))).std(0)
    np.testing.assert_allclose(y.mean(0), res.memory * e[1], atol=5 * float((size / np.sqrt(n)).max()))
    np.testing.assert_allclose(y.std(0), size * np.sqrt(1 - np.asarray(res.memory) ** 2), rtol=0.06)
    # an equation: the same part goes on beside its terms, less of it every day; another analysis reads another error
    ops = type("Ops", (), dict(delta=1.0, advance=lambda self, x, p, part=0: x))()
    eq = WithEquation(m, ops, (), 1.0, 1)
    eq.lasts, eq.change = res.memory, lambda x, slow, c, key=None, chance=None: jnp.zeros_like(x)
    one = eq.step(Pair(start.x, start.x, last=start.last), None)
    two = eq.step(one, None)
    np.testing.assert_allclose(one.x - start.x, res.memory * e[1], atol=1e-5)
    np.testing.assert_allclose(two.x - one.x, res.memory**2 * e[1], atol=1e-5)
    np.testing.assert_allclose(eq.perturb(jax.random.key(0), start, 0.25).last - start.last, 0.25, atol=1e-6)
    # what is known of a memory at the end of a step, when its mean over the step is known
    t = np.arange(400) / 400.0
    K = np.exp(-np.abs(t[:, None] - t))
    assert abs(unknown(1.0) - np.sqrt(1.0 - np.exp(t - 1.0).mean() ** 2 / K.mean())) < 5e-3
