"""WeatherBench 2's scores, and the reading of the model's state as the weather. No network; half a minute on a CPU."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402
from test_chaos_sphere import LAT, LEVEL, ZS, day  # noqa: E402

from ncore.chaos import bench  # noqa: E402
from ncore.chaos.era5 import GRAVITY, R_DRY  # noqa: E402
from ncore.chaos.models.earth import Earth  # noqa: E402

RNG = np.random.default_rng(0)


def test_the_weights_are_the_shares_of_the_sphere():
    w = bench.area(LAT)
    assert np.isclose(w.mean(), 1.0) and np.allclose(w, w[::-1])
    assert np.isclose(w[0] / w.sum(), 0.5 * (1.0 - np.sin(np.radians(90.0 - 180.0 / 32))))  # the polar cap
    assert np.allclose(bench.area(LAT[::-1]), w[::-1])


def test_the_scores():
    w = bench.area(LAT)
    truth, climate = RNG.normal(size=(2, 64, 32)), np.zeros((2, 64, 32))
    f = 0.5 * truth + RNG.normal(size=(5, 2, 64, 32))
    m = bench.measures(f, truth, climate, w)
    area = lambda x: (x * w).mean((-2, -1))  # noqa: E731
    pairs = np.mean([np.abs(f[i] - f[j]) for i in range(5) for j in range(5) if i != j], 0)
    assert np.allclose(m["crps"], area(np.abs(f - truth).mean(0) - 0.5 * pairs))  # the fair one, member by member
    assert np.allclose(m["var"], area(f.var(0, ddof=1))) and np.allclose(m["mse"], area((f.mean(0) - truth) ** 2))
    right = bench.measures(truth[None], truth, climate, w)
    assert np.allclose(right["mse"], 0) and np.allclose(right["acc"], 1) and np.allclose(right["crps"], 0)
    # a perfect ensemble: the truth is one more draw of the same density; its spread is its error, and no other does better
    many = [(lambda q: {k: v for k, v in bench.measures(q[:-1], q[-1], climate[0], w).items()})(RNG.normal(size=(9, 64, 32))) for _ in range(40)]
    rec = {k: np.array([[[x[k]]] for x in many]) for k in many[0]}
    head = bench.headline(rec)
    assert abs(head["spread"][0, 0] - 1.0) < 0.02 and abs(head["crps"][0, 0] - 1.0 / np.sqrt(np.pi)) < 0.01
    assert abs(head["rmse"][0, 0] - np.sqrt(1.0 + 1.0 / 8)) < 0.01 and abs(head["rmse_many"][0, 0] - 1.0) < 0.01  # 8 members, and endlessly many
    d, se = bench.beside(rec, {k: 2.0 * v for k, v in rec.items()})
    assert np.isclose(d[0, 0], -50.0) and se[0, 0] < 1.0
    # the root is taken after the mean over the dates
    assert np.isclose(bench.headline(dict(rec, mse=np.array([[[1.0]], [[9.0]]])))["rmse"][0, 0], np.sqrt(5.0))


@pytest.fixture(scope="module")
def model():
    return Earth(LEVEL, LAT, ZS)


def test_the_height_of_500_hpa_and_the_sea_level_pressure_follow_from_the_state(model):
    """An atmosphere whose temperature falls with the height at a known rate over a mountain: its heights are known."""
    T0, G = 288.0, 0.0065
    p = lambda z: 1.0e5 * (1.0 - G * z / T0) ** (GRAVITY / (R_DRY * G))  # noqa: E731
    z_of = lambda q: T0 / G * (1.0 - (q / 1.0e5) ** (R_DRY * G / GRAVITY))  # noqa: E731
    T = np.broadcast_to((T0 - G * z_of(LEVEL))[:, None, None], (len(LEVEL), 64, 32))
    f = dict(u=0.0 * T, v=0.0 * T, T=T, ps=p(ZS / GRAVITY))
    read = bench.Reading(model, LAT)
    x = model.from_data({k: jnp.asarray(v, jnp.float32) for k, v in f.items()})
    y = dict(zip(read.RAW, np.asarray(jax.jit(read.physical)(x))))
    # at the summit the analysed surface pressure is moved to the model's lower mountain with the temperature of 1000 hPa: 27 m
    far = ZS < 100.0
    assert np.abs(y["z500"] - GRAVITY * z_of(5.0e4))[far].max() < 60.0 and np.abs(y["z500"] - GRAVITY * z_of(5.0e4)).max() < 300.0
    assert np.abs(y["msl"] - 1.0e5)[far].max() < 60.0 and np.abs(y["msl"] - 1.0e5).max() < 500.0
    assert np.abs(y["t850"] - (T0 - G * z_of(8.5e4))).max() < 0.5 and np.abs(y["u850"]).max() < 0.1


def test_what_the_state_does_not_say_is_learnt_with_the_season(model):
    """The reading takes off a difference that marches with the season and finds how the air at 2 m goes with the lowest layers."""
    read = bench.Reading(model, LAT)
    n = 60
    turn = 2.0 * np.pi * np.arange(n) / 30.0
    ctx = np.stack([np.sin(turn), np.cos(turn)], -1).astype(np.float32)
    f = [day(i, c=0.7) for i in range(n)]
    raw = np.asarray(jax.jit(lambda q: jax.lax.map(lambda v: read.physical(model.from_data(v)), q))({k: jnp.asarray(np.stack([v[k] for v in f])) for k in ("u", "v", "T", "ps")}))
    raw = raw + np.random.default_rng(1).normal(size=raw.shape).astype(np.float32)
    get = lambda k: raw[:, read.RAW.index(k)]  # noqa: E731
    season = 3.0 + 2.0 * ctx[:, 0, None, None]
    truth = np.stack([get(k) + season for k in ("z500", "t850", "u850", "v850")] + [0.8 * get("T8") + 0.1 * get("T7") + 30.0 + season, get("msl") - season,
                                                                                    0.6 * get("u8") - 0.2 * get("v8"), 0.6 * get("v8") + 0.2 * get("u8")], 1)
    y = np.asarray(jax.jit(jax.vmap(read.fit(raw, truth, ctx).dress))(jnp.asarray(raw), jnp.asarray(ctx)))
    err = np.sqrt(((y - truth) ** 2).mean((0, 2, 3)))
    assert (err < np.array([0.1, 0.02, 0.02, 0.02, 0.05, 0.2, 0.02, 0.02])).all(), err


def test_a_value_of_the_reanalysis_is_the_mean_over_its_cell(model):
    """A state analysed from cells of half the width: what the reading says of a cell is the mean over the middles of its halves, along both axes."""
    width = 2.0 * np.pi / 64
    read, at = bench.Reading(model, LAT, full=True, cell=np.degrees(width) / 2), bench.Reading(model, LAT, full=True)
    n = model.coords.horizontal.nodal_shape[0]
    own, cells = 2.0 * np.pi * np.arange(n) / n, width * np.arange(64)
    for m in (0, 1, 7, 21):
        assert np.allclose(read.over @ np.cos(m * own + 0.4), np.cos(m * width / 4) * np.cos(m * cells + 0.4), atol=2e-5), m
    f = np.sin(np.asarray(model.lat)) ** 3  # a smooth field
    mean = lambda q: 0.5 * sum(np.sin(q + s * width / 4) ** 3 * np.cos(q + s * width / 4) for s in (-1, 1)) / (np.cos(q) * np.cos(width / 4))  # noqa: E731
    assert np.abs(f @ read.back - mean(np.asarray(LAT)))[1:-1].max() < 1e-4
    assert at.over is None and np.abs(f @ at.back - np.sin(LAT) ** 3).max() < 0.02


def test_the_column_of_air_tells_more(model, tmp_path):
    """With ``full`` a variable goes with the whole column, and the model that follows the waves beyond its grid is read with them."""
    n = 80
    turn = 2.0 * np.pi * np.arange(n) / 40.0
    ctx = np.stack([np.sin(turn), np.cos(turn)], -1).astype(np.float32)
    raw_of = lambda read, m, f: np.asarray(jax.jit(lambda q: jax.lax.map(lambda v: read.physical(m(v)), q))({k: jnp.asarray(np.stack([v[k] for v in f])) for k in ("u", "v", "T", "ps")}))  # noqa: E731
    f = [day(i, c=0.7) for i in range(n)]
    wide, thin = bench.Reading(model, LAT, full=True), bench.Reading(model, LAT)
    raw = raw_of(wide, model.from_data, f)
    assert raw.shape == (n, len(wide.raw), 64, 32) and np.isfinite(raw).all()
    assert np.allclose(raw[:, :5], raw_of(thin, model.from_data, f)[:, :5], rtol=1e-5)  # what follows from the state by itself is the same
    raw = raw + np.random.default_rng(1).normal(size=raw.shape).astype(np.float32)
    get = lambda k: raw[:, wide.raw.index(k)]  # noqa: E731
    truth = np.stack([get("z500") + 2.0 * get("wet8"), get("t850") - 0.3 * get("T7") + 0.2 * get("T5") + 1.0, get("u850") + 0.1 * get("v7"), get("v850"), get("T8") + 0.5 * get("wet8"),
                      get("msl") - get("T6"), get("u8") - 0.2 * get("T7"), get("v8")], 1)
    late = np.arange(n) >= 60  # days that it has not seen
    y = np.asarray(jax.jit(jax.vmap(wide.fit(raw[~late], truth[~late], ctx[~late], 1e-6).dress))(jnp.asarray(raw[late]), jnp.asarray(ctx[late])))
    err = np.sqrt(((y - truth[late]) ** 2).mean((0, 2, 3)))
    assert err.max() < 0.1, err
    wide.save(tmp_path / "wide.npz")
    assert np.allclose(bench.Reading(model, LAT, full=True).load(tmp_path / "wide.npz").coef["t850"], wide.coef["t850"])
    with pytest.raises(AssertionError):
        thin.load(tmp_path / "wide.npz")
    import copy
    finer = copy.copy(model)
    finer.follow("T31")
    far = bench.Reading(finer.beyond, LAT, full=True)
    x = model.from_data({k: jnp.asarray(v) for k, v in f[0].items()})
    one, two = np.asarray(jax.jit(wide.physical)(x)), np.asarray(jax.jit(lambda x: far.physical(finer.lift(x)))(x))
    low = ZS < 100.0
    for k, most in (("t850", 0.5), ("u850", 0.5), ("v850", 0.5), ("T5", 0.2), ("u6", 0.5), ("turn7", 0.5)):  # the two grids end at different latitudes: next to the poles the winds differ most
        assert np.abs(one - two)[wide.raw.index(k)][low].max() < most, k


def test_the_numbers_of_the_regressors_are_heights_on_any_number_of_layers(model):
    f = {k: jnp.asarray(v) for k, v in day(3, c=0.7).items()}
    read = bench.Reading(model, LAT, full=True)
    x = model.from_data(f)
    out, T = np.asarray(read.physical(x)), np.asarray(model._nodal(x)[3])
    for k in (5, 7, 8):  # on eight layers they are the layers themselves
        assert np.array_equal(out[read.raw.index(f"T{k}")], np.asarray((jnp.asarray(T[k - 1]) / model.K) @ read.back)), k
    more = Earth(LEVEL, LAT, ZS, layers=16)
    fine = np.asarray(bench.Reading(more, LAT, full=True).physical(more.from_data(f)))
    low = ZS < 100.0
    for k, most in (("T4", 1.0), ("T5", 1.0), ("T7", 1.0), ("u6", 0.6), ("v7", 0.6), ("turn7", 0.6), ("wet7", 0.2)):
        assert np.abs(out - fine)[read.raw.index(k)][low].max() < most, k
    ground = np.asarray(more._nodal(more.from_data(f))[3])[-1] / more.K  # and the last is the air next to the ground
    assert np.allclose(fine[read.raw.index("T8")], ground @ read.back, atol=1e-3)
