"""What only the neighbours foretell of a step's error (``ncore.chaos.wide``)."""
import copy
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos.finer import FirstDay, goes_on
from ncore.chaos.residual import Corrected, Residual, harmonics
from ncore.chaos.wide import Far, Versions, Way, Wide, net_apply, net_init, net_told_more, net_widen

LON, LAT = 16, 8


class Belt:
    """One field on 16 longitudes and 8 latitudes: zonal wavenumbers up to 4 and four shapes in the latitude."""
    zonal = np.repeat([0, 1, -1, 2, -2, 3, -3, 4, -4], 4)
    wavenumber = np.abs(zonal) + np.tile(np.arange(4), 9)
    part = np.zeros(36, int)
    weight = np.tile([1.0, 0.5, 2.0, 1.0], 9)
    channel_weight, area = np.ones(1), np.full(LON * LAT, 1.0 / (LON * LAT))
    mirror_v = np.ones((1, LON * LAT), np.float32)
    ground = np.broadcast_to(np.linspace(-1.0, 1.0, LAT, dtype=np.float32), (1, LON, LAT))
    _lon = np.stack([np.sqrt((2 - (k == 0)) / LON) * (np.sin if k < 0 else np.cos)(2 * np.pi * abs(k) * np.arange(LON) / LON) for k in zonal])
    _lat = np.stack([np.sqrt((2 - (l == 0)) / LAT) * np.cos(np.pi * l * (np.arange(LAT) + 0.5) / LAT) for l in np.tile(np.arange(4), 9)])
    basis = (_lon[:, :, None] * _lat[:, None, :]).astype(np.float32)  # [D, lon, lat], orthonormal

    def on_map(self, v):
        return jnp.tensordot(v, self.basis, 1)[None]

    def to_grid(self, v):
        return self.on_map(v).reshape(1, -1)

    def from_grid(self, f):
        return self.basis.reshape(36, -1) @ f.reshape(-1)


def turn(v, cells: float):
    """The field moved eastward by so many cells."""
    out, angle = np.array(v), 2 * np.pi * np.abs(Belt.zonal) * cells / LON
    for k in range(1, 5):
        p, q = np.flatnonzero(Belt.zonal == k), np.flatnonzero(Belt.zonal == -k)
        c, s = np.cos(angle[p]), np.sin(angle[p])
        out[..., p], out[..., q] = v[..., p] * c - v[..., q] * s, v[..., q] * c + v[..., p] * s
    return out


def world(n=1200, curved=0.0, seed=0):
    """The model leaves every wave half a cell behind (the truth has moved on) and, with ``curved``, lacks what the slope of the field to the east does to it."""
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * rng.random(n)
    c = np.stack([np.sin(phase), np.cos(phase)], -1).astype(np.float32)
    waves = rng.normal(size=(n, 36)) * 3.0 / (1.0 + Belt.wavenumber)
    season = c[:, :1] * np.eye(36)[0]
    f = np.tensordot(waves, Belt.basis, 1)
    bent = (f * (np.roll(f, -1, 1) - np.roll(f, 1, 1))).reshape(n, -1) @ Belt.basis.reshape(36, -1).T
    r = turn(waves, 0.5) - waves + curved * bent + 2.0 * season + 0.02 * rng.normal(size=(n, 36))
    return (waves + 3.0 * season).astype(np.float32), r.astype(np.float32), c


def test_every_member_of_an_ensemble_has_a_physics_of_its_own(tmp_path):
    """Four parts of the years that leave the waves behind by different distances and bring the global mean back at different rates: the members' physics differ as much as the parts', and in
    the mean over the members nothing is added. In a run the members differ in all but how they bring the global mean back."""
    m, left = Belt(), (0.2, 0.4, 0.6, 0.8)
    missed = lambda v, d: turn(v, d) - v - d * v * (Belt.wavenumber == 0)  # noqa: E731
    rng = np.random.default_rng(3)
    waves = (rng.normal(size=(1500, 36)) * 3.0 / (1.0 + Belt.wavenumber)).astype(np.float32)
    r = np.concatenate([missed(v, d) for v, d in zip(np.split(waves, 5), left + (0.5,))]).astype(np.float32)
    own = Versions.learn(m, waves, r, None, np.split(np.arange(1200), 4), np.arange(1200, 1500))
    x = jnp.asarray(waves[1300])
    each = np.stack([np.asarray(of(x)) + np.asarray(season[0]) for of, season in zip(own.operators, own.seasons)])
    behind = np.stack([missed(waves[1300], d) for d in left])
    assert min(np.corrcoef(u, v)[0, 1] for u, v in zip(each, behind)) > 0.97
    g = jnp.asarray(rng.normal(size=(4000, 4)), jnp.float32)
    made = np.asarray(jax.vmap(lambda q: own(x, None, q))(g))
    assert own.count == 4 and np.abs(made.mean(0)).max() < 0.05
    np.testing.assert_allclose(np.cov(made.T), np.cov(each.T), atol=0.12 * np.cov(each.T).max())
    np.testing.assert_allclose(own(x, None, jnp.ones(4)), 0.0, atol=1e-6)  # what all of them say is in the physics that they share
    res = Residual(m, ((1, 3), (4, 7)))
    res.fit(waves[:300], r[:300], None, jax.random.key(0), None, patterns=8, state_patterns=10, flow_patterns=2, flow_state=2, steps=0)
    alone = res.increment(x, None, model=m)
    res.own = own
    usual = jnp.asarray(np.where(Belt.wavenumber == 0, np.asarray(res.clim)[0], waves[1300]), jnp.float32)  # they neither see the global mean nor change it: how it comes back is one for all of them
    departs = 0.5 * np.asarray(own(usual, None, g[0])) * (Belt.wavenumber > 0)
    np.testing.assert_allclose(res.increment(x, None, model=m, own=0.5 * g[0]), alone + departs, atol=1e-4)
    warm = x.at[0].add(5.0)
    assert np.abs(np.asarray(own(warm, None, g[0]) - own(x, None, g[0]))).max() > 0.05  # what the parts of the years say of it differs
    np.testing.assert_allclose(res.increment(warm, None, model=m, own=0.5 * g[0]) - res.increment(warm, None, model=m), departs, atol=1e-4)
    res.save(tmp_path / "errors.npz")
    np.testing.assert_allclose(Residual.load(tmp_path / "errors.npz").increment(x, None, model=m, own=0.5 * g[0]), alone + departs, atol=1e-4)


def test_the_operator_moves_the_waves_on():
    """Waves that travel too slowly: an error of a column with itself cannot tell it, one complex number for a wavenumber can."""
    m, (x, r, c) = Belt(), world()
    learnt, looked = np.arange(1000), np.arange(1000, 1200)
    wide = Wide(m.zonal, m.weight)
    told, report = wide.fit(m, x, r, c, learnt, looked, jax.random.key(0), steps=0)
    assert report["operator"][1] > 0.97 and abs(report["operator"][0] - report["operator"][1]) < 0.02  # a learnt row is foretold by the other folds
    some = np.random.default_rng(1).normal(size=36).astype(np.float32)
    np.testing.assert_allclose(turn(np.asarray(wide.operator(some)), 2.7), wide.operator(jnp.asarray(turn(some, 2.7), jnp.float32)), atol=2e-5)
    np.testing.assert_allclose(wide(jnp.asarray(x[1100]), jnp.asarray(c[1100]), m), told[1100], atol=1e-4)  # the same in use as in learning
    after = turn(x[1100] - 3.0 * c[1100, 0] * np.eye(36)[0], 0.5) - x[1100] + 3.0 * c[1100, 0] * np.eye(36)[0]
    assert np.abs((told[1100] - after) * m.weight).max() < 0.1  # the season is not a part of it


@pytest.fixture(scope="module")
def curved():
    m, (x, r, c) = Belt(), world(curved=0.5)
    wide = Wide(m.zonal, m.weight)
    told, report = wide.fit(m, x, r, c, np.arange(1000), np.arange(1000, 1200), jax.random.key(0), steps=300, check=100, width=16, blocks=1, lr=4e-3)
    return m, wide, told, report, (x, r, c)


def test_the_net_sees_the_slope_between_neighbours(curved):
    m, wide, told, report, (x, r, c) = curved
    assert report["operator"][1] < 0.85 and report["both"][1] > report["operator"][1] + 0.08 and report["net_step"] > 0


def test_a_learnt_net_made_wider_goes_on_from_what_it_knows(curved):
    m, wide, told, report, (x, r, c) = curved
    larger = net_widen(wide.net, jax.random.key(3), blocks=2)
    z = jax.random.normal(jax.random.key(4), (2, wide.net["first"][0].shape[2] - wide.net["places"].shape[0], LON, LAT))
    np.testing.assert_allclose(net_apply(larger, z), net_apply(wide.net, z), atol=2e-5)
    assert larger["first"][1].shape[0] == 2 * wide.net["first"][1].shape[0] and len(larger["blocks"]) == 2
    more = Wide(m.zonal, m.weight)
    _, after = more.fit(m, x, r, c, np.arange(1000), np.arange(1000, 1200), jax.random.key(0), begin=larger, rest=True, steps=100, check=50, lr=2e-3)
    assert after["both"][1] > report["both"][1] - 0.01  # it learns the rest that the operator leaves, and nothing is lost on the way
    np.testing.assert_allclose(more.net["last"][1].shape, wide.net["last"][1].shape)


def test_it_is_a_part_of_the_errors_that_are_learnt(curved, tmp_path):
    """The rest is learnt from what the neighbours leave, and saved and loaded it says the same."""
    m, wide, told, _, (x, r, c) = curved
    res = Residual(m, ((1, 3), (4, 7)))
    alone = Residual(m, ((1, 3), (4, 7)))
    kw = dict(patterns=8, state_patterns=10, flow_patterns=2, flow_state=2, steps=0, hold=200 / 1200 + 1e-6)
    with_it, without = res.fit(x, r, c, jax.random.key(0), m, wide=(wide, told), **kw), alone.fit(x, r, c, jax.random.key(0), m, **kw)
    assert min(with_it["taken_off_by_season_and_state"]) > max(without["taken_off_by_season_and_state"]) + 0.1
    season, mean, _, _ = res.parts(x[1100:1102], r[1100:1102], c[1100:1102], m)
    np.testing.assert_allclose(res.increment(jnp.asarray(x[1100]), jnp.asarray(c[1100]), model=m), season[0] + mean[0], atol=1e-4)
    res.save(tmp_path / "errors.npz")
    again = Residual.load(tmp_path / "errors.npz")
    np.testing.assert_allclose(again.increment(jnp.asarray(x[1100]), jnp.asarray(c[1100]), model=m), season[0] + mean[0], atol=1e-4)


def test_the_waves_beyond_the_grid_are_put_right_by_the_whole_state(tmp_path):
    """The smallest waves are left behind and lack what the large ones of the same zonal wavenumber should have given them: the operator tells both, and leaves the waves of the grid alone."""
    m, out = Belt(), Belt.wavenumber > 3
    x, r, c = world()
    for k in (2, -2):
        near, far = [np.flatnonzero((Belt.zonal == k) & (Belt.wavenumber == l))[0] for l in (3, 5)]
        r[:, far] += 0.5 * x[:, near]
    learnt, looked, new = np.split(np.arange(1200), [900, 1050])
    f = Far.learn(m, out, x[:1050], r[:1050], c[:1050], learnt, looked)
    made = np.asarray(jax.vmap(f)(jnp.asarray(x[new]), jnp.asarray(c[new])))
    assert (made[:, ~out] == 0.0).all()
    left = ((made - r[new])[:, out] ** 2).sum(0) / (r[new][:, out] ** 2).sum(0)
    assert left[r[new][:, out].std(0) > 0.1].max() < 0.05
    res = Residual(m, ((0, 3), (4, 7)))
    for k in res.ARRAYS:
        setattr(res, k, np.zeros(1))
    res.far = f
    res.save(tmp_path / "errors.npz")
    np.testing.assert_allclose(Residual.load(tmp_path / "errors.npz").far(jnp.asarray(x[-1]), jnp.asarray(c[-1])), made[-1], atol=1e-5)


def test_the_first_day_on_a_finer_grid_tells_what_the_coarse_one_lost():
    """The finer grid moves the waves on by a quarter of a cell and has a season of its own; the error left is twice its move, and noise."""
    m, rng, n = Belt(), np.random.default_rng(2), 900
    phase = 2 * np.pi * rng.random(n)
    c = np.stack([np.sin(phase), np.cos(phase)], -1).astype(np.float32)
    d = (rng.normal(size=(n, 36)) / (1.0 + m.wavenumber)).astype(np.float32)
    true = turn(d, 0.25)
    seen, left = d + 4.0 * c[:, :1], true + 0.05 * rng.normal(size=d.shape) + 3.0 * c[:, 1:]
    first = FirstDay(m.zonal, m.weight, m.wavenumber)
    learnt, looked = first.fit(seen[:800], left[:800].astype(np.float32), c[:800])
    assert learnt > 0.9 and looked > 0.9
    add = first(seen[800:], c[800:])  # the usual difference of the season is none of it: the learnt physics has it
    assert ((add - true[800:]) ** 2).mean() < 0.02 * (true[800:] ** 2).mean()
    none = FirstDay(m.zonal, m.weight, m.wavenumber)
    assert max(none.fit(np.roll(seen[:800], 37, 0), left[:800].astype(np.float32), c[:800])) < 0.03  # the days of others tell nothing


def test_what_goes_on_of_yesterdays_error_is_measured_for_every_kind_of_wave():
    m, rng, n = Belt(), np.random.default_rng(4), 4000
    true = np.where(m.wavenumber < 2, 0.6, 0.1).astype(np.float32)
    before = rng.normal(size=(n, 36)).astype(np.float32)
    now = true * before + 0.5 * rng.normal(size=before.shape).astype(np.float32)
    share = goes_on(before, now, m.weight, np.asarray(m.wavenumber))
    assert share.shape == (36,) and len(np.unique(share)) == len(np.unique(m.wavenumber))
    np.testing.assert_allclose(share, true, atol=0.03)


def test_the_way_of_a_day_foretells_what_its_end_does_not(tmp_path):
    """Two days that end alike have errors of their own if they came from elsewhere: a part of the error is the way of the day a cell further on."""
    x, r, c = world()
    began = x - 0.5 * world(seed=1)[0]
    left = (0.3 * turn(x - began, 1.0) + 0.01 * np.random.default_rng(2).normal(size=x.shape)).astype(np.float32)
    cut, last = 800, 1000
    res = Residual(Belt(), ((0, 1), (2, 8)))
    res.fit(x[:last], r[:last], c[:last], jax.random.key(0), None, patterns=8, state_patterns=10, flow_patterns=2, flow_state=2, steps=0)
    res.way = Way.learn(Belt(), x, began, left, c, np.arange(cut), np.arange(cut, last), lams=(0.001, 0.1))
    told = np.stack([np.asarray(res.way(x[i], began[i], c[i])) for i in range(last, last + 60)])
    way, of = Way.learn(Belt(), x, began, left, c, np.arange(cut), np.arange(cut, last), lams=(0.001, 0.1), folds=4)
    np.testing.assert_allclose(of[last:last + 60], told - np.asarray(jax.vmap(harmonics)(c[last:last + 60]) @ way.season), atol=1e-3)
    seen = np.stack([np.asarray(way(x[i], began[i], c[i]) - harmonics(c[i]) @ way.season) for i in range(50)])
    assert 1e-5 < np.abs(of[:50] - seen).max() < 0.1  # of a learnt day by operators that have not seen it
    w = Belt.weight
    assert ((left[last:last + 60] - told) * w).std() < 0.1 * (left[last:last + 60] * w).std()
    res.save(tmp_path / "errors.npz")
    again = Residual.load(tmp_path / "errors.npz")
    one = lambda q, **kw: np.asarray(q.increment(jnp.asarray(x[last]), jnp.asarray(c[last]), model=Belt(), **kw))  # noqa: E731
    np.testing.assert_allclose(one(res, began=jnp.asarray(began[last])) - one(res), told[0], atol=1e-4)
    np.testing.assert_allclose(one(again, began=jnp.asarray(began[last])), one(res, began=jnp.asarray(began[last])), atol=1e-4)
    judge = type("Judge", (Corrected, Belt), dict(residual=res, flat=lambda _, v: v, unflat=lambda _, v: v, turns=lambda _, v: jnp.ones(8)))()  # the flow matching model ends its day with the same parts
    ends = [np.asarray(judge.make_good(jnp.asarray(x[last]), jnp.asarray(c[last]), **kw)) for kw in ({}, dict(began=jnp.asarray(began[last])))]
    np.testing.assert_allclose(ends[1] - ends[0], told[0], atol=1e-4)
    start = np.where(np.arange(len(x))[:, None] == last + 1, np.nan, began)  # a day whose beginning is not known
    plain, more = (res.parts(x[last:last + 2], r[last:last + 2], c[last:last + 2], Belt(), *v)[1] for v in ((), (start[last:last + 2],)))
    np.testing.assert_allclose(more - plain, [told[0], np.zeros(36)], atol=1e-4)


def test_the_net_is_told_the_way_of_a_day_too():
    """What bends with the way of the day is learnt by a net that is told of it; the new maps change nothing before it learns, and a day whose beginning is not known is told as 0."""
    x, _, c = world()
    began = x - world(seed=1)[0]
    f = lambda v: np.tensordot(v, Belt.basis, 1)  # noqa: E731
    left = ((f(x) * f(x - began)).reshape(len(x), -1) @ Belt.basis.reshape(36, -1).T).astype(np.float32)
    left -= left.mean(0)
    began[::10] = np.nan
    learnt, looked = np.arange(1000), np.arange(1000, 1200)
    wide = Wide(Belt.zonal, Belt.weight)
    wide.clim = jnp.zeros((3, 36))
    small = jax.tree.map(lambda v: v + 0.1, net_init(jax.random.key(3), 7, 1, (LON, LAT), 8, 2))
    more = net_told_more(small, 1)
    z = jax.random.normal(jax.random.key(0), (2, small["first"][0].shape[2] - small["places"].shape[0] + 1, LON, LAT))
    np.testing.assert_allclose(net_apply(more, z), net_apply(small, z[:, :-1]), rtol=1e-5)
    off = []
    for b in (None, began):
        wide._fit_net(Belt(), x, left, c, learnt, looked, jax.random.key(1), None, lambda *_: None, width=16, blocks=2, steps=300, lr=5e-3, began=b)
        off.append(float((((left - wide._net_of(Belt(), x, c, b))[looked] * Belt.weight) ** 2).sum() / ((left[looked] * Belt.weight) ** 2).sum()))
    assert off[1] < 0.6 * off[0] and np.isfinite(off[1])


def test_two_physics_that_know_different_things_are_weighed(tmp_path):
    """One knows the long waves and the other the short ones: weighed by wavenumber on days that neither learnt from they leave less than either, also out of the file."""
    x, r, c = world()
    res = Residual(Belt(), ((0, 1), (2, 8)))
    res.fit(x[:800], r[:800], c[:800], jax.random.key(0), None, patterns=8, state_patterns=36, flow_patterns=2, flow_state=2, steps=0)
    long = np.asarray(res.wavenumber) < 3
    other = copy.copy(res)
    res.mean, other.mean = res.mean * long, res.mean * ~long
    other.season = other.season + 0.1
    tells = lambda q, i: np.stack([np.asarray(q.foretold(x[j], c[j], Belt())[0] + harmonics(c[j]) @ q.season) for j in i])  # noqa: E731
    looked, unseen = range(800, 1000), range(1000, 1060)
    res.mix(other, tells(res, looked), tells(other, looked), r[800:1000], res.wavenumber)
    _, a, b = res.beside
    told = np.asarray(a) * tells(res, unseen) + np.asarray(b) * tells(other, unseen)
    left = [(((r[1000:1060] - v) * Belt.weight) ** 2).sum() for v in (told, tells(res, unseen), tells(other, unseen))]
    assert left[0] < 0.99 * min(left[1:])
    res.save(tmp_path / "errors.npz")
    again = Residual.load(tmp_path / "errors.npz")
    for q in (res, again):
        np.testing.assert_allclose(np.stack([np.asarray(q.increment(jnp.asarray(x[j]), jnp.asarray(c[j]), model=Belt(), dies=False)) for j in unseen]), told, atol=1e-4)
    assert again.beside[0].own is None and again.beside[0].beside is None
