"""A world without missing physics (``ncore.chaos.finer``): the same equations on two grids, and the memory term of stage 1 as a term of the globe's equation. A few hours of the model, about a
minute on a CPU."""
import copy
import datetime as dt
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import bench, generate  # noqa: E402
from ncore.chaos.finer import Finer, Higher, cells, in_place, longitudes, season, told  # noqa: E402
from ncore.chaos.models.earth import Earth, EarthParams, GlobeOps, bank  # noqa: E402
from ncore.chaos.wide import Far, Wide  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "chaos"))
import small_day  # noqa: E402

LEVEL = np.array([50, 200, 500, 850, 1000.0]) * 100.0
rows = lambda n: np.radians(-90.0 + 180.0 / n * (np.arange(n) + 0.5))  # noqa: E731


def weather(d: float, n: int) -> dict:
    """A made-up analysis on ``2 n x n`` places: jets, and waves of the zonal wavenumbers 5 and 14 that move east."""
    lat, lon = rows(n), 2.0 * np.pi * np.arange(2 * n) / (2 * n)
    band = np.exp(-(((np.abs(lat) - np.radians(45.0)) / np.radians(15.0)) ** 2))
    prof = np.sin(np.pi * np.clip((1.0e5 - LEVEL) / 9.5e4, 0.0, 1.0))[:, None, None]
    wave = (np.cos(5 * (lon[:, None] - 0.15 * d)) + 0.6 * np.cos(14 * (lon[:, None] - 0.1 * d) + 1.0)) * band
    T = np.maximum(288.0 * (LEVEL / 1.0e5) ** 0.19, 215.0)[:, None, None] - 25.0 * np.sin(lat) ** 2 * (LEVEL[:, None, None] / 1.0e5) + 2.0 * wave * prof
    u, v = 25.0 * np.sin(2.0 * lat) ** 2 * prof + 6.0 * wave * prof, 8.0 * wave * prof
    return {k: np.broadcast_to(x, (len(LEVEL), 2 * n, n)).astype(np.float32) for k, x in dict(u=u, v=v, T=T, w=0.0 * u).items()} | {"ps": np.full((2 * n, n), 1.0e5, np.float32)}


def test_two_grids_start_alike_and_part_at_the_small_waves():
    n = 64
    lon, lat = 2.0 * np.pi * np.arange(2 * n) / (2 * n), rows(n)
    mountain = 9.80665 * 1500.0 * np.exp(-((lon[:, None] - 1.6) ** 2 + (lat[None] - 0.7) ** 2) / 0.05)
    two = Finer(LEVEL, lat, mountain, layers=3, step_hours=6.0)
    x = two.begin({k: jnp.asarray(v) for k, v in weather(0.0, n).items()})
    y, now, after, coarse = (jax.tree.map(np.asarray, v) for v in two.day(x))
    low = two.low
    assert now.shape == after.shape == coarse.shape == low.weight.shape and all(np.isfinite(v).all() for v in (now, after, coarse))
    np.testing.assert_allclose(now, np.asarray(low.flat(two.seen(x))), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(low.oro), np.asarray(two.high.oro)[: two.M, : two.L] * np.asarray(two.keep[0]), rtol=1e-6)  # the same mountains
    wind = (low.part < 3) & (low.zonal != 0)
    by = lambda v, a, b: float(((v * low.weight) ** 2)[wind & (low.wavenumber >= a) & (low.wavenumber <= b)].sum())  # noqa: E731
    large, small = (by(after - coarse, *q) / by(after - now, *q) for q in ((1, 8), (16, 21)))
    assert 0.0 < large < 0.02 < small  # what the hidden waves do is seen at the edge of the grid first


def test_a_still_finer_day_starts_on_the_same_mountains_and_parts_at_the_small_waves():
    n = 64
    lon, lat = 2.0 * np.pi * np.arange(2 * n) / (2 * n), rows(n)
    wave = lambda k: np.cos(5 * 2.0 * np.pi * np.arange(k) / k)[:, None] * np.ones((1, 3))  # noqa: E731
    np.testing.assert_allclose(longitudes(wave(128), 240), wave(240), atol=1e-6)
    np.testing.assert_allclose(longitudes(wave(240), 128), wave(128), atol=1e-6)
    mountain = 9.80665 * 1500.0 * np.exp(-((lon[:, None] - 1.6) ** 2 + (lat[None] - 0.7) ** 2) / 0.05)
    low = Finer(LEVEL, lat, mountain, layers=3, step_hours=6.0).low
    higher, fields = Higher(low, LEVEL, lat, mountain, layers=3, step_hours=6.0), {k: v for k, v in weather(0.0, n).items() if k != "w"}
    (x, after), (x42, after42) = higher.days(fields)
    (alone,) = higher.days(fields, only_high=True)
    np.testing.assert_array_equal(alone[1], after)
    core, nodes = higher.cores[0]
    coarse_rows = rows(16)
    reading = bench.Reading(core, coarse_rows)
    reading.over, reading.back = cells(nodes, core.lat, 32, coarse_rows)
    small = higher.small(reading, days=1)(fields)
    none = higher.small(reading, top=63, days=1)(fields)  # beyond the last wave there is nothing but the rounding of z500 and msl, which are numbers of 1e5
    assert small.shape == (2, len(reading.raw), 32, 16) and np.isfinite(small).all() and np.abs(none).max() < 1.0 < 0.1 * np.abs(small[1]).max()
    size = lambda v: float(((v * low.weight) ** 2).sum())  # noqa: E731
    assert x.shape == low.weight.shape and np.isfinite(after).all() and size(after - after42) > 0.0
    assert size(x - x42) < 0.02 * size(after - x)  # with mountains of its own the surface pressure would differ from the start


def test_cells_are_means_and_small_waves_and_what_stays_are_told_apart():
    fine, coarse_rows = np.linspace(-89.0625, 89.0625, 96), np.linspace(-87.1875, 87.1875, 32)
    over, back = cells(192, fine, 64, coarse_rows)
    np.testing.assert_allclose(over @ np.ones((192, 96)) @ back, 1.0, rtol=1e-5)
    wave = np.cos(2.0 * np.pi * np.arange(192) / 192)[:, None] * np.ones(96)
    np.testing.assert_allclose(over @ wave @ back, (1.0 + 2.0 * np.cos(2.0 * np.pi / 192)) / 3.0 * np.cos(2.0 * np.pi * np.arange(64) / 64)[:, None] * np.ones(32), atol=1e-5)
    rng = np.random.default_rng(0)
    w, small, opened = np.cos(np.radians(coarse_rows)), rng.normal(size=(6, 2, 1, 64, 32)), rng.normal(size=(6, 2, 1, 64, 32))
    opened[:, 1] = 0.5 * small[:, 1] + 0.3 * opened[:, 0] + 0.1 * opened[:, 1]
    numbers, left = small_day.learn(small, opened, w)
    np.testing.assert_allclose(numbers[0, 0], (0.5, 0.3), atol=0.01)
    np.testing.assert_allclose(left[0, 0], 0.1 / np.sqrt(0.35), atol=0.01)
    np.testing.assert_allclose(small_day.foretell(numbers, small, opened[:, 0])[:, 0, 0], numbers[0, 0, 0] * small[:, 1, 0] + numbers[0, 0, 1] * opened[:, 0, 0])


def test_the_finer_days_take_the_place_of_the_banks(tmp_path):
    n = 32
    m = Earth(LEVEL, rows(n), np.zeros((2 * n, n)), layers=3, step_hours=6.0)
    fields = {k: np.stack([weather(d, n)[k] for d in range(24)]) for k in ("u", "v", "T", "w", "ps")}
    att, _ = bank(m, {**fields, "zs": np.zeros((2 * n, n))}, dt.date(2010, 1, 1), 4, ema_steps=4, gap=6, season=400, pairs=10)
    flat = np.asarray(jax.vmap(m.flat)(att.states))
    days, begun = np.array([4, 5, 9]), np.array([12, 17])
    paths = np.stack([flat[[b, b + 1, b + 2]] * (1.0 + 0.1 * np.arange(3))[:, None] for b in begun])
    hill = np.zeros(m.coords.horizontal.modal_shape, np.float32)
    hill[3, 4] = 300.0 * m.metre
    np.savez(tmp_path / "finer.npz", rows=days, now=1.5 * flat[days], after=2.0 * flat[days], starts=begun, paths=paths, mountains=hill)
    new, (where, after), starts = in_place(att, m, tmp_path / "finer.npz")
    np.testing.assert_allclose(np.asarray(m.primitive.orography), hill)  # and the coarse model stands on the fine one's mountains
    np.testing.assert_allclose(np.sqrt((m.h**2 * np.asarray(m.w_lat)).sum(-1).mean()), 300.0 / np.sqrt(4.0 * np.pi), rtol=1e-3)
    assert where.tolist() == days.tolist() and starts.tolist() == begun.tolist()
    got = np.asarray(jax.vmap(m.flat)(new.states))
    np.testing.assert_allclose(got[days], 1.5 * flat[days], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(got[begun], paths[:, 0], rtol=1e-5, atol=1e-8)
    others = np.setdiff1d(np.arange(len(flat)), np.r_[days, begun])
    np.testing.assert_allclose(got[others], flat[others] + 0.5 * flat[days].mean(0), rtol=1e-4, atol=1e-6)  # what the two copies differ by on every day
    np.testing.assert_allclose(np.asarray(jax.vmap(m.flat)(after)), 2.0 * flat[days], rtol=1e-5, atol=1e-8)
    path = np.asarray(new.track[begun[0] : begun[0] + 3]).reshape(3, -1)
    np.testing.assert_allclose(path[2], np.asarray(m.track(m.unflat(jnp.asarray(paths[0, 2])))).ravel(), atol=1e-5 * np.abs(path[2]).max())
    np.testing.assert_allclose(np.asarray(new.track[days]), np.asarray(att.track[days]))
    with pytest.raises(ValueError):
        np.savez(tmp_path / "close.npz", rows=days, now=flat[days], after=flat[days], starts=np.array([12, 14]), paths=paths, mountains=hill)
        in_place(att, m, tmp_path / "close.npz")


def test_the_memory_of_the_box_is_a_term_of_the_globe():
    """back.2 in the equation of the globe is the reply of the waves beyond the grid (``Sphere.reply``) in every variable."""
    from ncore.chaos import equation as Q
    n = 32
    m = Earth(LEVEL, rows(n), np.zeros((2 * n, n)), layers=3, step_hours=2.0)
    m.cut(0.0)
    x = m.from_data({k: jnp.asarray(v) for k, v in weather(0.0, n).items()})
    terms = [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name == "z:back.2"]
    eq = Q.WithEquation(m, GlobeOps(m, m.substeps), terms, 5 * m.day, m.substeps)
    c = jnp.asarray([0.3])
    d = eq.change(x, x, c)
    for k in ("vorticity", "divergence", "temperature_variation", "log_surface_pressure"):
        want = 0.3 * eq.h * np.asarray(getattr(m.reply(x, [(1.0, 2.0)]), k))
        np.testing.assert_allclose(np.asarray(getattr(d, k)), want, atol=1e-4 * np.abs(want).max() + 1e-12)
    assert np.abs(np.asarray(d.vorticity)).max() > 0.0 and "beyond k_c" in terms[0].text
    s = eq.step(Q.Pair(x, x), EarthParams(), c)
    assert all(bool(jnp.isfinite(v).all()) for v in jax.tree.leaves(s.x))


def test_the_waves_beyond_the_grid_can_be_followed():
    """``Earth.follow``: a step is what the finer grid makes of the waves of this one alone; what comes first of it is the memory of stage 1, F'(X) P_>F(X) t^2 / 2; and a run of the
    equation keeps the hidden waves from short step to short step, though its terms do not see them."""
    from ncore.chaos import equation as Q
    n, p = 32, EarthParams()
    lon, lat = 2.0 * np.pi * np.arange(2 * n) / (2 * n), rows(n)
    mountain = 9.80665 * 1500.0 * np.exp(-((lon[:, None] - 1.6) ** 2 + (lat[None] - 0.7) ** 2) / 0.1)
    plain, m = (Earth(LEVEL, lat, mountain, layers=3, step_hours=3.0, dt_minutes=5.0) for _ in range(2))
    for q in (plain, m):
        q.cut(1e-6)
    x = m.from_data({k: jnp.asarray(v) for k, v in weather(0.0, n).items()})
    assert m.lift(x) is x and m.resolved(x) is x  # nothing is followed yet
    m.follow("T31", drain=1e-6, dt_minutes=5.0)
    x = m.resolved(m.lift(x))
    M, L = m.coords.horizontal.modal_shape
    np.testing.assert_allclose(m.beyond.oro[:M, :L - 1], m.oro[:, :-1], rtol=1e-6)
    m.over(0.5 * m.oro), plain.over(m.oro)  # other mountains go under both grids
    np.testing.assert_allclose(m.beyond.oro[:M, :L - 1], m.oro[:, :-1], rtol=1e-6)
    y, big = m.step(x, p), m.beyond.step(m.lift(x), p)
    for k in ("vorticity", "divergence", "temperature_variation", "log_surface_pressure"):
        np.testing.assert_array_equal(np.asarray(getattr(y, k))[..., :-1], np.asarray(getattr(big, k))[..., :M, :L - 1])
    assert np.abs(np.asarray(big.vorticity)[..., L - 1:]).max() > 0.0 == np.abs(np.asarray(m.lift(x).vorticity)[..., L - 1:]).max()
    gain = [np.asarray(m.resolved(m.march(m.lift(x), p, None, k)).vorticity - plain.march(x, p, None, k).vorticity) for k in (1, 2)]
    strain = float(jnp.sqrt((x.vorticity**2).sum((-1, -2)).mean() / (4.0 * np.pi)))
    first = m.dt * np.asarray(plain_reply(plain, x, 0.5 * m.dt * strain))
    assert np.corrcoef(gain[0].ravel(), first.ravel())[0, 1] > 0.99 and np.linalg.norm(gain[0]) == pytest.approx(np.linalg.norm(first), rel=0.05)
    assert np.linalg.norm(gain[1]) == pytest.approx(4.0 * np.linalg.norm(gain[0]), rel=0.1)
    eq = Q.WithEquation(m, GlobeOps(m, 2), [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name == "z:die.8"], 5 * m.day, 2)
    run = lambda c: np.asarray(jax.jit(lambda u: eq.step(Q.Pair(u, u), p, jnp.asarray([c])).x.vorticity)(x))  # noqa: E731
    np.testing.assert_allclose(run(0.0), np.asarray(y.vorticity), atol=2e-6 * np.abs(np.asarray(y.vorticity)).max())
    assert (run(5.0) ** 2)[..., 15:].sum() < (run(0.0) ** 2)[..., 15:].sum()


def test_the_followed_waves_are_a_term_with_an_equation_of_its_own():
    """z:beyond is there or not; an equation with it runs on the core that follows the waves beyond its grid, and the errors of a step read it as that core's step less the bare one's."""
    from ncore.chaos import equation as Q
    n, p = 32, EarthParams()
    m = Earth(LEVEL, rows(n), np.zeros((2 * n, n)), layers=3, step_hours=3.0)
    m.cut(1e-6)
    eq = Q.WithEquation(m, GlobeOps(m, 3), [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in ("z:die.8", "z:beyond")], 5 * m.day, 3)
    i = eq.beyond
    assert eq.term_names[i] == "z:beyond" and "beyond k_c" in eq.terms[i].text
    assert eq.legal(np.array([[0.4, 0.4], [0.0, 0.0]]))[:, i].tolist() == [1.0, 0.0] and eq.legal(np.array([0.4, 0.4]))[1 - i] == 0.4
    far = eq.following("T31")
    assert m.beyond is None and far.model.beyond is not None and far.ops.m is far.model
    days = [m.from_data({k: jnp.asarray(v) for k, v in weather(d, n).items()}) for d in range(8)]
    x = jax.tree.map(lambda *v: jnp.stack(v), *days)
    s = Q.Pair(x, x)
    after = jax.jit(jax.vmap(lambda q: far.step(q, p, jnp.zeros(2)).x))(s)
    fit = Q.Fit(eq, s, after, p, jax.random.key(0), eps=0.02, batch=4, beyond="T31")
    c = fit.strengths([i])
    assert c[i] == pytest.approx(1.0, abs=2e-3) and np.asarray(fit.taken(c, [(1, 21)])).ravel()[0] > 0.999  # that core is the truth here, so nothing is left


def test_a_run_begins_with_waves_beyond_the_grid_and_keeps_them(tmp_path, monkeypatch):
    """beyond.kept: two steps of the equation are two steps of the finer grid from the waves that are seen and those that were drawn; without the term they are not there, and forgotten in between."""
    from ncore.chaos import equation as Q
    n, p = 32, EarthParams(context=jnp.array([0.0, 1.0]))
    m = Earth(LEVEL, rows(n), np.zeros((2 * n, n)), layers=3, step_hours=3.0)
    m.cut(1e-6)
    x = m.from_data({k: jnp.asarray(v) for k, v in weather(0.0, n).items()})
    m._between("T31")
    size, rng = float(jnp.abs(x.vorticity).max()), np.random.default_rng(0)
    outside = np.asarray(m._raise(jnp.ones_like(x.vorticity[:1]))) == 0.0
    outside[..., -1], outside[:, np.arange(outside.shape[1]) < 1] = False, False  # the last wavenumber stays empty
    l = np.arange(outside.shape[-1])
    waves = lambda v: np.where(outside & (l >= 24), 0.3 * size * rng.normal(size=(2,) + v.shape[:-2] + outside.shape[-2:]), 0.0).astype(np.float32)  # noqa: E731
    h = {k: waves(getattr(x, k)) * (1.0 if k == "vorticity" else 0.0) for k in ("vorticity", "divergence", "temperature_variation", "log_surface_pressure")}
    h = {k: v * _real(m, "T31") for k, v in h.items()}
    hill = (np.where(l == 25, 1e-4, 0.0) + np.where(l == 3, 1.0, 0.0)) * _real(m, "T31")  # of these only what is beyond the grid is taken
    np.savez(tmp_path / "unseen.npz", grid="T31", mountains=hill, context=np.array([[0.0, 1.0], [0.0, -1.0]]), **h)
    m.hold(tmp_path / "unseen.npz")
    m.near = 1  # that of the same time of the year
    eq = Q.WithEquation(m, GlobeOps(m, 3), [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in ("z:beyond", "z:beyond.kept")], 5 * m.day, 3)
    assert eq.term_names == ("z:beyond", "z:beyond.kept") and eq.beyond == 0 and eq.kept == 1 and eq.form.tolist() == [False, True]
    assert eq.legal(np.array([[0.3, 1.7]])).tolist() == [[1.0, 1.0]]
    assert eq.wake(jax.random.key(0), Q.Pair(x, x)).hidden is None  # the grid alone has no place for them
    far = eq.following("T31")
    np.testing.assert_allclose(np.asarray(far.model.beyond.oro), np.where(l == 25, hill, 0.0), atol=1e-12)
    start, run = far.wake(jax.random.key(0), Q.Pair(x, x)), jax.jit(far.step)
    one = run(start, p, jnp.array([1.0, 1.0]), jax.random.key(1))
    two = run(one, p, jnp.array([1.0, 1.0]), jax.random.key(2))
    whole = jax.jit(lambda u: far.model.march(u, p, None, far.model.substeps))
    X = jax.tree.map(jnp.add, far.model.lift(x), type(x)(**{k: jnp.asarray(v[0]) for k, v in h.items()}))
    Y = whole(X)
    Z = whole(Y)
    of = lambda v: np.asarray(m.flat(v)) * np.asarray(m.weight)  # noqa: E731
    step = np.abs(of(far.model.resolved(Z)) - of(x)).max()
    np.testing.assert_allclose(of(one.x), of(far.model.resolved(Y)), atol=2e-4 * step)
    np.testing.assert_allclose(of(two.x), of(far.model.resolved(Z)), atol=2e-4 * step)
    # who knows the days before knows them too: the seen waves are put back every day to what they were (here to where the run was anyhow), the hidden ones live on
    path = jnp.stack([m.flat(x), m.flat(far.model.resolved(Y))])
    after = jax.jit(lambda v: told(far.model, v, jnp.stack([p.context] * 2), type(x)(**{k: jnp.asarray(u[0]) for k, u in h.items()})))(path)
    np.testing.assert_allclose(np.asarray(after.vorticity), np.asarray(Z.vorticity - far.model.lift(far.model.resolved(Z)).vorticity), atol=2e-4 * size)
    np.testing.assert_allclose(season([dt.date(2011, 1, 1).toordinal(), dt.date(2012, 12, 31).toordinal()]), [[np.sin(2 * np.pi / 365), np.cos(2 * np.pi / 365)]] * 2, atol=1e-6)
    g = generate.Generator(far.model, 1.0)  # the flow matching model does it in the same way (here one that knows no errors)
    first = jax.jit(g.step)(g.wake(jax.random.key(0), x), p, None, jax.random.key(1))
    np.testing.assert_allclose(of(first.x), of(one.x), atol=2e-4 * step)
    np.testing.assert_allclose(of(jax.jit(g.step)(first, p, None, jax.random.key(2)).x), of(two.x), atol=2e-4 * step)
    # what a day's forecast of the hidden waves is known to lack is given to them at its end, by the equation and by the flow matching model: here so much that they are gone
    fine, knows = far.model.beyond, copy.copy(far)
    beyond, gone = np.ones(len(fine.weight), bool), copy.copy(far.model)
    beyond[np.asarray(m.flat(far.model.resolved(fine.unflat(jnp.arange(len(beyond), dtype=jnp.float32))))).round().astype(int)] = False
    zeros, units = np.zeros((3, len(beyond))), Wide(fine.zonal, fine.weight).at
    gone.given, gone.physics = SimpleNamespace(far=Far(fine.zonal, beyond, zeros, zeros, fine.weight, [(-np.eye(len(q))[:, beyond[q]], np.zeros((len(q), beyond[q].sum()))) for q, _ in units]), hourly=None), True
    left = gone.put_right(Y, jax.tree.map(jnp.subtract, Y, far.model.lift(far.model.resolved(Y))), p, gone.given)
    assert np.abs(np.asarray(fine.flat(left)) * np.asarray(fine.weight)).max() < 1e-5 * step
    assert gone.put_right(Y, left, p) is left
    monkeypatch.setattr(GlobeOps, "finish", lambda self, x, p, own=None, began=None: x)  # nothing for the waves of the grid
    knows.model = gone
    end = jax.jit(knows.step)(start, p, jnp.array([1.0, 1.0]), jax.random.key(1))
    np.testing.assert_allclose(of(end.x), of(one.x), atol=2e-4 * step)
    assert np.abs(np.asarray(fine.flat(end.hidden[1])) * np.asarray(fine.weight)).max() < 1e-5 * step < np.abs(np.asarray(fine.flat(one.hidden[1])) * np.asarray(fine.weight)).max()
    monkeypatch.undo()
    without = run(start, p, jnp.array([1.0, 0.0]), jax.random.key(1))
    np.testing.assert_allclose(of(without.x), of(far.model.step(x, p)), atol=2e-4 * step)
    # with beyond.kept below 1 a part of them dies and others of the attractor are born in its place, the mean and the energy stay
    (a, b), mean = (jax.tree.map(lambda v: v[i], m.unseen["h"]) for i in (0, 1)), m.unseen["mean"]
    of_v = lambda s: np.asarray(s.vorticity)  # noqa: E731
    np.testing.assert_allclose(of_v(m.renew(jax.random.key(3), b, 1.0, p)), of_v(b), atol=1e-6 * size)
    keep = 0.8 ** ((l / 21.0) ** 2.9)  # the smaller a wave, the sooner it is renewed
    np.testing.assert_allclose(of_v(m.renew(jax.random.key(3), b, 0.8, p)) - of_v(mean), keep * (of_v(b) - of_v(mean)) + np.sqrt(1.0 - keep**2) * (of_v(a) - of_v(mean)), atol=1e-6 * size)
    # a run begins with its own hidden waves where they are known: told by the number that its state has in the bank,
    states = jax.tree.map(lambda v: jnp.stack([v, v]), x)
    days = Q.Pair(states, states, hidden=jnp.array([1, -1]))
    known = copy.copy(far)
    known.model = copy.copy(far.model)
    known.model.begun = dict(m.unseen)  # the two days as those of the runs
    known.model.begun["context"] = jnp.array([[1.0, 0.0], [1.0, 0.0]])  # the time of the year does not tell them apart
    row = lambda i: jax.tree.map(lambda v: v[i], days)  # noqa: E731
    fifth = jax.tree.map(jnp.add, far.model.lift(x), type(x)(**{k: jnp.asarray(v[1]) for k, v in h.items()}))
    own = jax.jit(known.step)(known.wake(jax.random.key(0), row(0)), p, jnp.array([1.0, 1.0]), jax.random.key(1))
    np.testing.assert_allclose(of(own.x), of(far.model.resolved(whole(fifth))), atol=2e-4 * step)
    assert int(own.hidden[0]) == Q.GOES_ON and eq.wake(jax.random.key(0), row(0)).hidden is None
    g = generate.Generator(known.model, 1.0)
    np.testing.assert_allclose(of(jax.jit(g.step)(g.wake(jax.random.key(0), row(0)), p, None, jax.random.key(1)).x), of(own.x), atol=2e-4 * step)
    att = SimpleNamespace(states=days, context=jnp.stack([p.context] * 2))
    b = generate.births(g, p, att, [0, 1], 2, jax.random.key(5), lambda v: {"all": m.flat(v)}, given=m)
    assert b.begins.tolist() == [1, -1] and not isinstance(b.states, Q.Pair)
    added = (of(own.x) - np.asarray(m.flat(m.step(x, p))) * np.asarray(m.weight)) / np.asarray(m.weight)
    np.testing.assert_allclose(b.shape["all"][0, 0] * b.unit["all"] * np.asarray(m.weight), added * np.asarray(m.weight), atol=4e-4 * step)
    # or by the time of the year
    np.savez(tmp_path / "begun.npz", grid="T31", mountains=hill, context=np.array([[0.0, 1.0]]), **{k: v[1:] for k, v in h.items()})
    m.hold(tmp_path / "unseen.npz", tmp_path / "begun.npz")
    np.testing.assert_array_equal(of_v(m.first(jax.random.key(0), p)), h["vorticity"][1])
    np.testing.assert_array_equal(of_v(m.draw(jax.random.key(0), p)), h["vorticity"][0])
    m.unseen = None
    m.follow("T31")
    assert not np.asarray(m.beyond.oro).any()
    assert np.abs(of(without.x) - of(one.x)).max() > 2e-3 * step


def test_a_term_can_ask_for_the_finer_grid_while_a_step_is_compiled():
    """The memory term makes its grid ready when it is first read, which is inside of a compilation: the next one must find it whole."""
    n = 32
    m = Earth(LEVEL, rows(n), np.zeros((2 * n, n)), layers=3, step_hours=3.0)
    x, ops, ran = m.from_data({k: jnp.asarray(v) for k, v in weather(0.0, n).items()}), GlobeOps(m, 2), []
    for h in (1.0, 2.0):
        ran.append(np.asarray(jax.jit(lambda u: ops.back(u, [(0.3, 2.0)], h).vorticity)(x)))  # noqa: B023
    assert np.abs(ran[0]).max() > 0.0
    np.testing.assert_allclose(ran[1], 2.0 * ran[0], rtol=1e-4, atol=1e-6 * np.abs(ran[1]).max())


def _real(m, grid):
    """1 where a wave of the finer grid can be, 0 where its numbers mean nothing (a zonal wavenumber above the total one)."""
    c = m._between(grid).horizontal
    k, l = c.modal_axes
    return ((np.abs(k)[:, None] <= l[None]) & np.asarray(c.mask)).astype(np.float32)


def plain_reply(m, x, lives):
    """What the waves beyond the grid do to the vorticity, all of them alive for ``lives`` / S(t)."""
    m.see("T31")
    return m.reply(x, [(lives, 0.0)]).vorticity
