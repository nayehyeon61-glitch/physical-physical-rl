"""A world without missing physics (``ncore.chaos.finer``): the same equations on two grids, and the memory term of stage 1 as a term of the globe's equation. A few hours of the model, about a
minute on a CPU."""
import datetime as dt

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos.finer import Finer, in_place  # noqa: E402
from ncore.chaos.models.earth import Earth, EarthParams, GlobeOps, bank  # noqa: E402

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
