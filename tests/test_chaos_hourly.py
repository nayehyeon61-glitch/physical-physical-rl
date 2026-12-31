"""The physics of an hour (``ncore.chaos.hourly``): added at its hour, learnt from the errors of hours, taught along a trajectory, kept with the errors of a day. About a minute on a CPU."""
import copy

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos.equation import Pair, WithEquation, vocabulary  # noqa: E402
from ncore.chaos.hourly import HOURS, Hourly, groups, held, learn, teach, usual  # noqa: E402
from ncore.chaos.models.earth import Earth, EarthParams, GlobeOps  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402

LEVEL = np.array([50, 200, 500, 850, 1000.0]) * 100.0
LAT = np.radians(-90.0 + 180.0 / 32 * (np.arange(32) + 0.5))
K, NOW = 3, jnp.asarray([0.6, 0.8])


@pytest.fixture(scope="module")
def earth():
    return Earth(LEVEL, LAT, np.zeros((64, 32)), layers=K, step_hours=6.0)


def weather(m, key, size=1.0):
    """A jet and random waves, in the numbers of ``flat``."""
    f = m.flat(m.rest(jax.random.key(1), None))
    wave = jax.random.normal(key, f.shape) * jnp.asarray((m.wavenumber > 0) & (m.wavenumber < 9)) * jnp.asarray(np.where(m.part < K, 3e-2, np.where(m.part < 2 * K, 1e-3, np.where(m.part < 3 * K, 2e-3, 1e-4))))
    return (f + size * wave).astype(jnp.float32)


def physics(m, key=None, trust=0.0, **mean):
    """A physics of the hour with a net that says nothing (or, with a ``key``, anything) and means at some hours ``{h3: vector}``."""
    D, C = m.weight.size, 5 * K + 1
    table = np.zeros((HOURS, 3, D), np.float32)
    for h, v in mean.items():
        table[int(h[1:]), 0] = np.asarray(v) * m.weight * Hourly.UNIT
    net = Hourly.begin(jax.random.key(0), m, width=8)
    if key is not None:
        net[-2] = (0.1 * jax.random.normal(key, net[-2][0].shape), net[-2][1])
    one = np.ones((C, 1, 1))
    return Hourly(dict(mean=jnp.asarray(table.reshape(3 * HOURS, D)), net=net, trust=jnp.full(D, trust, jnp.float32)), clim=np.zeros((3 * HOURS, D)), mu=0 * one, sd=one, odd=one, size=1e-3 * one)


def test_it_is_added_when_its_hour_is_over(earth):
    m, x = copy.copy(earth), earth.unflat(weather(earth, jax.random.key(2)))
    push = np.asarray(weather(earth, jax.random.key(3)) - weather(earth, jax.random.key(3), 0.0))
    p = EarthParams(context=NOW, hour=22)
    bare = m.flat(m.march(x, p, None, 12))
    m.interrupted = physics(m)
    np.testing.assert_allclose(m.flat(m.march(x, p, None, 12)), bare, rtol=1e-6)  # nothing to add: the same equations
    m.interrupted = physics(m, h0=push)
    two, three = (m.flat(m.march(x, p, None, 2 * n)) for n in (2, 3))
    np.testing.assert_allclose(two, earth.flat(earth.march(x, p, None, 4)), rtol=1e-6)  # 22 and 23 o'clock have nothing
    np.testing.assert_allclose(three - earth.flat(earth.march(x, p, None, 6)), push, atol=1e-5 * np.abs(push).max() + 1e-6)  # the hour that begins at midnight has
    with pytest.raises(AssertionError):
        m.march(x, p, None, 3)


def test_the_equation_tells_the_hour(earth):
    """The terms and the given equations take turns; every part of the step knows its hours."""
    m, x = copy.copy(earth), earth.unflat(weather(earth, jax.random.key(2)))
    m.interrupted = physics(m, jax.random.key(5), trust=1.0, h3=np.asarray(weather(earth, jax.random.key(3)) - weather(earth, jax.random.key(3), 0.0)))
    whole = m.flat(m.march(x, EarthParams(context=NOW), None, m.substeps))
    for every in (2, 4):
        eq = WithEquation(m, GlobeOps(m, every), vocabulary(("z",), second=False)[:1], 5.0 * m.day, every)
        s = eq.step(Pair(x, x), EarthParams(context=NOW), jnp.zeros(1))
        np.testing.assert_allclose(m.flat(s.x), whole, rtol=2e-4, atol=1e-6)
    assert float(jnp.abs(whole - earth.flat(earth.march(x, EarthParams(context=NOW), None, m.substeps))).max()) > 1e-5


def test_learnt_from_the_errors_of_hours(earth):
    """An error that the weather at a place tells (a drag on every departure from the mean) and one that comes back every day at the same hour, under noise."""
    m, B, n = earth, 20, 12
    day = 730000.0 + 5.0 * np.arange(B)[:, None] + np.arange(n) / HOURS
    context = np.stack([np.sin(2 * np.pi * day / 365), np.cos(2 * np.pi * day / 365)], -1).astype(np.float32)
    rng, D = np.random.default_rng(0), m.weight.size
    unit = np.where(m.wavenumber > 0, 1.0 / (m.weight * np.sqrt(1.0 + m.wavenumber)), 0.0) * 1e-3
    mean = np.asarray(weather(m, jax.random.key(3), 0.0))
    X = (mean + unit * (rng.normal(size=(B, 1, D)) + 0.3 * rng.normal(size=(B, n, D)))).astype(np.float32)  # weather that lasts
    daily = np.zeros((HOURS, D), np.float32)
    daily[:, m.part == 3 * K - 1] = 1e-3 * np.sin(2 * np.pi * np.arange(HOURS) / HOURS)[:, None]
    hour = np.round((day % 1) * HOURS).astype(int) % HOURS
    R = (-0.1 * (X - mean) + daily[hour] + 0.03 * unit * rng.normal(size=X.shape)).astype(np.float32)
    p, report = learn(m, day, context, X, R, jax.random.key(0), around=2, steps=80, batch=8, lr=5e-3, width=16, hold=0.2)
    share, trust = (np.array(report[k]).reshape(4, 5) for k in ("share", "trust"))
    assert share[:3].min() > 0.25 and share[:3].mean() > 0.4  # vorticity, divergence, temperature
    assert np.abs(share[3]).max() < 0.1 and trust.min() >= 0  # this pressure's departures are smaller than the last digit of its mean: nothing to learn, nothing said
    learnt = np.asarray(usual(jnp.asarray(context[3, 5]), hour[3, 5]) @ p.weights["mean"]) / Hourly.UNIT / m.weight
    hot = (m.part == 3 * K - 1) & (m.wavenumber < 9)
    assert abs(learnt[hot].mean() - daily[hour[3, 5]][hot].mean()) < 2e-4
    assert groups(m).max() == 19 and set(groups(m)[m.part == 3 * K]) == {15, 16, 17, 18, 19}


def test_held_to_the_reanalysis(earth):
    """What it takes to hold the equations is what they miss; with the true physics in the run nothing is left to hold, and a net goes on from another on its scales."""
    m, n = earth, 14
    push = np.asarray(weather(m, jax.random.key(3)) - weather(m, jax.random.key(3), 0.0)) * 0.2
    hour = lambda v, c: m.march(v, EarthParams(context=c), None, 2)  # noqa: E731
    true = physics(m, **{f"h{h}": push for h in range(HOURS)})

    def path(v, h):
        y = hour(v, NOW)
        y = jax.tree.map(jnp.add, y, m.unflat(true(m.flat(y), NOW, h, m)))
        return y, y
    x0 = m.unflat(weather(m, jax.random.key(4)))
    x = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), x0, jax.lax.scan(path, x0, jnp.arange(n))[1])
    c, h, W = jnp.tile(NOW, (n, 1)), jnp.arange(n), np.asarray(m.weight)
    X, R = held(hour, m, x, c, h, None, 2.0)
    off = lambda v: float((((np.asarray(v) - push) * W) ** 2).sum() / ((push * W) ** 2).sum())  # noqa: E731
    assert off(R[0]) > 0.3 and off(R[-1]) < 0.15  # it takes some hours to find the balance
    Y, S = held(hour, m, x, c, h, true, 2.0)
    assert max(off(v) for v in S) < 1e-3
    np.testing.assert_allclose(m.flat(jax.tree.map(lambda v: v[-1], x)), Y[-1] + push, rtol=1e-4, atol=1e-5)
    day, two = 730000.0 + np.arange(n) / HOURS, lambda v: np.stack([np.asarray(v)] * 4)
    p, _ = learn(m, two(day), two(c), two(Y), two(S), jax.random.key(0), around=2, steps=1, batch=2, width=16, hold=0.25, go_on=true)
    assert p.weights["net"][0][0].shape == true.weights["net"][0][0].shape and p.size.shape == true.size.shape


def test_taught_along_a_trajectory(earth):
    """The truth is the model with a push at every hour: the errors of whole runs find it."""
    m, true = copy.copy(earth), copy.copy(earth)
    push = np.asarray(weather(m, jax.random.key(3)) - weather(m, jax.random.key(3), 0.0)) * 0.2
    true.interrupted = physics(m, **{f"h{h}": push for h in range(HOURS)})
    c = jnp.tile(NOW, (6, 1))

    def path(x):
        def go(v, h):
            y = true.flat(true.march(true.unflat(v), EarthParams(context=NOW, hour=h), None, 2))
            return y, y
        return jnp.concatenate([x[None], jax.lax.scan(go, x, jnp.arange(5))[1]])

    X = np.asarray(jax.jit(jax.vmap(path))(jax.vmap(lambda k: weather(m, k))(jax.random.split(jax.random.key(8), 3))))

    def run(w, x, context, hour, n):
        def go(v, h):
            y = m.flat(m.march(m.unflat(v), EarthParams(context=context), None, 2))
            y = y + begun(y, context, h, m, w)
            return y, y
        return jax.lax.scan(go, x, hour + jnp.arange(n))[1]

    begun, said = physics(m, trust=1.0), []
    off = lambda w: float((((np.asarray(run(w, jnp.asarray(X[0, 0]), NOW, 0, 4))[-1] - X[0, 4]) * m.weight) ** 2).sum())  # noqa: E731
    before = off(begun.weights)
    after = teach(begun, m, X, np.tile(730000.0 + np.arange(6) / HOURS, (3, 1)), np.tile(np.asarray(c), (3, 1, 1)), run, lambda x: x, window=2, updates=16, batch=2, lr=2e-2, keep=0.7,
                  log=lambda *v: said.append(v))
    assert off(after.weights) < 0.7 * before and said


def test_the_errors_of_a_day_bring_it_along(earth, tmp_path):
    m, p = copy.copy(earth), physics(earth, jax.random.key(5), trust=0.7, h3=np.ones(earth.weight.size))
    np.savez(tmp_path / "hour.npz", **p.arrays())
    q, x = Hourly.load(np.load(tmp_path / "hour.npz")), weather(earth, jax.random.key(2))
    np.testing.assert_allclose(q(x, NOW, 3, m), p(x, NOW, 3, m), rtol=1e-6)
    np.savez(tmp_path / "none.npz", a=1)
    assert Hourly.load(np.load(tmp_path / "none.npz")) is None
    rng, D = np.random.default_rng(0), m.weight.size
    X, R = (rng.normal(size=(60, D)).astype(np.float32) * 1e-3 for _ in range(2))
    res = Residual(m, ((0, 4), (5, 10), (11, 10**6)))
    res.fit(X, R, np.tile(np.asarray(NOW), (60, 1)), jax.random.key(0), patterns=8, state_patterns=4, flow_patterns=4, flow_state=2, steps=2, check=1, hidden=(8,))
    assert m.hourly is None
    m.given = res
    assert m.hourly is None  # errors of the equations alone
    res.hourly = q
    res.save(tmp_path / "errors.npz")
    m.given = Residual.load(tmp_path / "errors.npz")
    assert m.given.layers == len(m.sigma)  # the errors know the layers of the core that they are the errors of
    np.testing.assert_allclose(m.hourly(x, NOW, 3, m), p(x, NOW, 3, m), rtol=1e-6)
    m.residual, m.given = m.given, None
    assert m.hourly is m.residual.hourly
