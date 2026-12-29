"""Stage 2: Dinosaur's core as a model with a correction, with Held & Suarez' truth and started from a reanalysis (a
synthetic one here: no network). A few model days at T21, about two minutes on a CPU."""
import datetime as dt

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("dinosaur")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos.env import CorrectionEnv, EnsembleEnv, EnvConfig  # noqa: E402
from ncore.chaos.models import sphere as S  # noqa: E402
from ncore.chaos.models.earth import Earth, bank  # noqa: E402

LEVEL = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0]) * 100.0
LAT = np.radians(-90.0 + 180.0 / 32 * (np.arange(32) + 0.5))
LON = 2.0 * np.pi * np.arange(64) / 64
ZS = 9.80665 * 2500.0 * np.exp(-((LON[:, None] - 1.6) ** 2 + (LAT[None, :] - 0.7) ** 2) / 0.08)  # one mountain


def day(d: float, m: int = 4, c: float = 0.15) -> dict:
    """A day of a made-up reanalysis: jets, a temperature that falls to the poles and with height, and a wave of zonal
    wavenumber ``m`` in middle latitudes that moves east by ``c`` radians a day."""
    lam = LON[:, None] - c * d
    env = np.exp(-(((np.abs(LAT) - np.radians(45.0)) / np.radians(15.0)) ** 2))
    prof = np.sin(np.pi * np.clip((1.0e5 - LEVEL) / 9.5e4, 0.0, 1.0))[:, None, None]
    T0 = np.maximum(288.0 * (LEVEL / 1.0e5) ** 0.19, 215.0)[:, None, None]
    T = T0 - 25.0 * np.sin(LAT) ** 2 * (LEVEL[:, None, None] / 1.0e5) + 3.0 * np.cos(m * lam + 0.5) * env * prof
    u = 25.0 * np.sin(2.0 * LAT) ** 2 * prof + 4.0 * np.cos(m * lam) * env * prof
    v = 6.0 * np.cos(m * lam) * env * prof
    w = -0.05 * np.cos(m * lam + 0.5) * env * prof
    ps = 1.0e5 * np.exp(-ZS / (287.0 * 280.0))
    return {k: x.astype(np.float32) for k, x in dict(u=u, v=v, T=T, w=w, ps=ps).items()}


def test_a_correction_repairs_the_wrong_sphere():
    """The twin experiment of stage 2: the correction terms act on the same processes as the wrong parameters, so the
    repaired model makes the truth's step; and the model has the reward's four vectors."""
    task = S.make_task(bank=8)
    m = task.model
    x = jax.jit(lambda x: jax.lax.scan(lambda u, _: (m.step(u, task.p_true, None), None), x, None, length=2)[0])(m.rest(jax.random.key(0), task.p_true))
    exact = jnp.asarray([task.exact.get(t, 0.0) for t in task.terms], jnp.float32)
    one = jax.jit(lambda x, p, a: m.step(x, p, a))
    truth, wrong, repaired = one(x, task.p_true, 0.0 * exact), one(x, task.p_model, 0.0 * exact), one(x, task.p_model, exact)
    err = lambda y: float(jnp.abs(m.track(y, None) - m.track(truth, None)).max())  # noqa: E731
    assert err(repaired) < 1e-3 * err(wrong) + 1e-6 and err(wrong) > 0
    b = jax.jit(lambda x: m.blocks(x, task.p_true, None))(truth)
    assert [int(b[k].shape[0]) for k in ("energy", "geometry", "wave", "entropy")] == [10, 13, 6, 3]
    assert all(bool(jnp.isfinite(v).all()) for v in b.values())
    # friction on the zonal mean alone does not touch the eddies' force
    _, (fu0, _, q0) = m.forcing(x, task.p_true, None)
    _, (fu1, _, q1) = m.forcing(x, task.p_true, jnp.asarray([0.0, 1.0, 0.0, 0.0, 0.0]))
    d = np.asarray(fu1 - fu0)
    assert np.abs(d - d.mean(-2, keepdims=True)).max() < 1e-6 * max(np.abs(d).max(), 1e-12) + 1e-12 and np.allclose(q0, q1)


@pytest.fixture(scope="module")
def earth():
    m = Earth(LEVEL, LAT, ZS)
    n = 48
    data = {k: np.stack([day(d)[k] for d in range(n)]) for k in ("u", "v", "T", "w", "ps")}
    att, rep = bank(m, data, dt.date(2001, 1, 1), horizon=6, ema_steps=4, gap=10, season=400, pairs=20)
    return m, att, rep


def test_the_reanalysis_and_the_model_are_read_alike(earth):
    """A day of the data made into the model's state and read back is the data on the reading grid (but for the
    vertical velocity, which the model takes from its own continuity equation), and a forecast without an error is on the
    attractor: the bank's numbers of a day are those of the model's state of that day."""
    m, att, rep = earth
    assert m.h.max() < ZS.max() / 9.80665 and m.h.max() > 300.0  # the mountain the truncation leaves
    f = {k: jnp.asarray(v) for k, v in day(3.0).items()}
    data, model = m.common(f), m.read(m.from_data(f))
    inner = slice(3, -3)  # the two rows next to the poles carry the truncation of u / cos(lat)
    assert float(jnp.abs(data["T"] - model["T"]).max()) < 0.05 and float(jnp.abs(data["ps"] - model["ps"]).max()) < 5.0
    for k in ("u", "v"):
        assert float(jnp.abs(data[k] - model[k])[..., inner].max()) < 0.5
    assert data["w"].shape == model["w"].shape == (8, 64, 32)
    x0, x1 = (jax.tree.map(lambda v: v[i], att.states) for i in (4, 5))
    for k, v in m.blocks(x1, prev=x0).items():
        assert np.allclose(v, rep["features"][k][5], rtol=2e-3, atol=2e-3 * float(np.abs(rep["features"][k]).max(0).max())), k
    # a column that takes in more air than it gives away does not lift the air below it: omega without the column's part
    aux = m._nodal(x1)[0]
    assert float(jnp.abs(((m.rising(aux) - m._omega(aux)) / m.sigma[:, None, None]).std(0)).max()) < 1e-5  # the two differ by a column's tendency times sigma
    # the bank: the model's states of the days, the data's features and maps
    n = 47
    kept = m.keep.size  # the track: the spherical-harmonic coefficients of the two maps that the truncation keeps
    assert att.track.shape == (n, 2 * kept) and att.context.shape == (n, 2) and att.states.vorticity.shape[0] == n
    # every number of the track belongs to one scale; the scales' sizes add up to the attractor's, and each has its tube
    assert att.band.shape == (3, 2 * kept) and bool((att.band.sum(0) == 1).all())
    assert float((att.e_inf_b**2).sum()) == pytest.approx(float(att.e_inf) ** 2, rel=1e-3) and att.growth_b.shape == (3, 7)
    assert bool((att.growth_b[:, 0] < att.growth_b[:, -1]).all()) and bool((att.growth_b[:, -1] <= 1.001 * att.e_inf_b).all())
    assert all(att.offset[b].shape == att.ema[b].shape for b in att.ema) and np.all(rep["track_sd"] > 0)
    x = jax.tree.map(lambda s: s[5], att.states)
    assert float(jnp.sqrt(((m.track(x) - att.track[5]) ** 2).mean())) < 0.05 * float(att.e_inf)  # a state of the bank is on its own track
    # the wave moves east by 0.15 radians a day: the data's phase speed of wavenumber 4
    assert float(np.median(rep["features"]["wave"][:, 3])) == pytest.approx(0.15, rel=0.1)
    y = m.perturb(jax.random.key(0), x, 0.3)
    assert float(jnp.sqrt(((m.track(y) - m.track(x)) ** 2).mean())) == pytest.approx(0.3, rel=1e-2)


def test_condensation_heats_only_rising_air(earth):
    m, att, _ = earth
    x = jax.tree.map(lambda s: s[5], att.states)
    p = S.SphereParams()
    a = jnp.zeros(m.n_terms).at[m.term_names.index("moist")].set(1.0)
    _, (_, _, q0) = m.forcing(x, p, None)
    _, (_, _, q1) = m.forcing(x, p, a)
    d = np.asarray(q1 - q0)
    rising = np.asarray(m._omega(m._nodal(x)[0])) < 0
    assert d.min() >= 0.0 and d.max() > 0 and np.all(d[~rising] == 0.0) and np.all(d[:2] == 0.0)  # and not above the troposphere


def test_an_episode_against_the_data(earth):
    m, att, _ = earth
    env = CorrectionEnv(m, S.SphereParams(), EnvConfig(horizon=3, clip=5.0, ema_steps=4), m.term_names)
    assert env.obs_dim(att) == 10 + 13 + (6 + 6) + 3 + 10 + 1 + 2  # the waves with their packets, and the part "scale"
    tr, info, ret = jax.jit(lambda k: env.rollout(lambda p, o: p, jnp.zeros(env.act_dim), k, att, 7))(jax.random.key(0))
    assert tr["obs"].shape == (3, env.obs_dim(att)) and bool(jnp.isfinite(tr["obs"]).all()) and bool(jnp.isfinite(tr["rew"]).all())
    assert info["err_b"].shape == (3, 3) and bool((info["err_b"] > 0).all()) and bool(jnp.isfinite(info["r_scale"]).all())
    assert 0.0 <= float(ret) <= 3.0 and bool(info["alive"].all())
    assert np.allclose(np.asarray(tr["obs"][:, -2:]), np.asarray(att.context[7:10]), atol=1e-6)  # the policy is told the time of the year


def test_the_noise_renews_the_eddies_and_makes_no_energy(earth):
    """The noise terms forget a part of every eddy of the cyclone waves and the smaller ones and put a random eddy of
    the same size in its place. Nothing else changes, and on average the eddies keep the energy they had."""
    m, att, _ = earth
    x = jax.tree.map(lambda s: s[5], att.states)
    a = jnp.zeros(m.n_terms).at[m.term_names.index("noise.small")].set(1.0).at[m.term_names.index("noise.cyclone")].set(1.0)
    y = m.kick(jax.random.key(0), x, a)
    d, l = np.asarray(y.vorticity - x.vorticity), np.asarray(m.l_axis)
    assert np.abs(d[:, 1:, l >= 5]).max() > 0.0
    assert np.all(d[:, 0] == 0.0) and np.all(d[:, :, l <= 4] == 0.0)  # the zonal flow and the planetary waves are left as they are
    assert np.all(np.asarray(y.divergence) == np.asarray(x.divergence)) and np.all(np.asarray(y.temperature_variation) == np.asarray(x.temperature_variation))
    for sign in (0.0, -1.0):  # no strength or a negative one: no noise
        assert np.all(np.asarray(m.kick(jax.random.key(0), x, a * sign).vorticity) == np.asarray(x.vorticity))
    eddies = np.asarray(m.eddies)
    enstrophy = lambda v: float(((np.asarray(v) * eddies) ** 2)[:, :, l >= 5].sum())  # noqa: E731
    kicked = np.asarray(jax.vmap(lambda k: m.kick(k, x, a).vorticity)(jax.random.split(jax.random.key(1), 128)))
    assert np.mean([enstrophy(v) for v in kicked]) == pytest.approx(enstrophy(x.vorticity), rel=0.05)
    # the turnover rates the noise goes by are those of the diagnosis: of the order of one a day in the cyclone waves
    per_day = np.asarray(m.turnover(x.vorticity)) * m.step_time
    assert per_day.shape == l.shape and 0.05 < per_day[(l >= 5) & (l <= 10)].max() < 5.0


def test_the_random_eddies_are_alike_in_layers_that_lie_close(earth):
    """With a depth D two layers get random numbers with the correlation exp(-|sigma - sigma'| / D), without one the same numbers."""
    from ncore.chaos.models.earth import GlobeOps
    m = earth[0] if isinstance(earth, tuple) else earth
    ops, shape = GlobeOps(m, m.substeps), (len(m.sigma), 40, 500)
    ops.depth = {"z": 0.3}
    xi, column = (np.asarray(ops.eddies(jax.random.key(3), q, shape)).reshape(shape[0], -1) for q in ("z", "T"))
    want = np.exp(-np.abs(np.asarray(m.sigma)[:, None] - np.asarray(m.sigma)[None]) / 0.3)
    assert np.allclose(np.corrcoef(xi), want, atol=0.03) and np.allclose(xi.std(1), 1.0, atol=0.02)
    assert (column == column[:1]).all() and abs(column.std() - 1.0) < 0.02
    near, new = (np.asarray(ops.noise(jax.random.key(3), q, (2,) + shape)) for q in ("z", "T"))  # a random stress has two components
    assert all(np.allclose(np.corrcoef(part.reshape(shape[0], -1)), want, atol=0.03) for part in near)
    assert abs(np.corrcoef(near[0].ravel(), near[1].ravel())[0, 1]) < 0.02 and np.allclose(np.corrcoef(new[0].reshape(shape[0], -1)), np.eye(shape[0]), atol=0.03)


def test_newborn_eddies_are_like_the_living_ones(earth):
    """A mixture has the energy of the living eddies in every layer and at every wavenumber and their likeness from layer to layer."""
    from ncore.chaos.models.earth import GlobeOps
    m, att, _ = earth
    ops, z = GlobeOps(m, m.substeps), np.asarray(jax.tree.map(lambda s: s[4], att.states).vorticity)
    ops.kin = True
    new = np.asarray(jax.lax.map(lambda k: ops.born(k, "z", jnp.asarray(z)), jax.random.split(jax.random.key(5), 400)))
    l, on = 9, m.eddies[:, 9] > 0
    was, now = z[:, on, l] @ z[:, on, l].T / on.sum(), np.einsum("nkm,njm->kj", new[:, :, on, l], new[:, :, on, l]) / new.shape[0] / on.sum()
    assert np.allclose(now, was, atol=0.05 * np.abs(was).max())
    assert abs(new[:, 0, on, l].mean()) < 0.1 * np.sqrt(was[0, 0])  # and no memory of where they were


def test_rephased_waves_keep_the_ep_flux(earth):
    """Waves with new phases carry heat and momentum as the living ones do and live at the same latitudes; an isotropic birth does neither."""
    from dinosaur import spherical_harmonic
    from ncore.chaos.models.earth import GlobeOps
    m, att, _ = earth
    ops, x, hz = GlobeOps(m, m.substeps), jax.tree.map(lambda s: s[4], att.states), m.coords.horizontal
    ops.waves = 60.0

    def means(s):
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, s.vorticity * m.eddies, s.divergence * m.eddies)
        T = hz.to_nodal(s.temperature_variation * m.eddies)
        return jnp.stack([(u * v).mean(-2), (v * T).mean(-2), (v * v).mean(-2)])

    was = np.asarray(means(x))
    now, iso = (np.asarray(jax.lax.map(lambda k: means(f(k)), jax.random.split(jax.random.key(6), 600), batch_size=50).mean(0))  # noqa: B023
                for f in (lambda k: ops.rephased(k, x), lambda k: ops._state(z=ops.born(k, "z", x.vorticity))))
    like = lambda a, b: (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())  # noqa: E731
    assert all(like(now[i], was[i]) > 0.9 and 0.7 < (now[i] * was[i]).sum() / (was[i] ** 2).sum() < 1.4 for i in range(3))
    assert np.abs(iso[1]).max() < 0.05 * np.abs(was[1]).max() and like(iso[2], was[2]) < like(now[2], was[2])


def test_what_stands_still_is_neither_born_nor_dies(earth):
    """The usual state of the season has nothing that dies or is born, and births without a death grow more slowly than what is alive."""
    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, m.substeps).births(waves=40.0, learnt=lambda: (att.states, context))
    today, k, terms = ops.at(EarthParams()._replace(context=context[4])), jax.random.key(0), [(0.8, 2.0)]
    usual, x = today.now, jax.tree.map(lambda s: s[4], att.states)

    def away(size):  # the usual state and the day's departure from it, ``size`` times
        return type(x)(**{q: getattr(usual, q) + size * (getattr(x, q) - getattr(usual, q)) for q in WAVE})

    held = today.made(hold=2.0 / 3.0)
    one, eight = held.bear(k, away(1.0), terms, 0.1), held.bear(k, away(8.0), terms, 0.1)
    for q in WAVE:
        assert float(jnp.abs(getattr(today.renew(k, away(0.0), {"z": terms}, 0.1), q)).max()) < 1e-3 * float(jnp.abs(getattr(one, q)).max())
        np.testing.assert_allclose(float((getattr(eight, q) ** 2).sum() / (getattr(one, q) ** 2).sum()), 64.0 ** (1.0 / 3.0), rtol=0.03)
    # a death of its own is the forgetting of a renewal, whose strength is told by its root
    dies, forgets = today.fade(away(1.0), [(0.64, 2.0)], 0.1), today.renew(k, away(1.0), {"z": terms}, 0.1, quiet=True)
    for q in WAVE:
        np.testing.assert_allclose(getattr(dies, q), getattr(forgets, q), rtol=0, atol=2e-3 * float(jnp.abs(getattr(forgets, q)).max()))  # exp(-r) - 1 in single precision
        assert float(jnp.abs(getattr(today.fade(away(0.0), [(0.64, 2.0)], 0.1), q)).max()) == 0.0
    # births of all scales alike have the rate of the fastest eddies where the others have that of their own wavenumber
    alike, own, R = today.bear(k, away(1.0), [(0.3, None)], 0.1), today.bear(k, away(1.0), [(0.3, 0.0)], 0.1), ops.usual[1]
    np.testing.assert_allclose(alike.vorticity * jnp.sqrt(R / R.max()), own.vorticity, rtol=0, atol=1e-4 * float(jnp.abs(own.vorticity).max()))


def test_births_that_remember_add_up_over_the_days(earth):
    """Births alike at all scales go on: as many in one step of the environment as without a memory, and more over several. The others stay new."""
    from ncore.chaos import equation as Q
    from ncore.chaos.models.earth import EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)

    def equation(*names):
        eq = Q.WithEquation(m, GlobeOps(m, 1), [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in names], 5 * m.day, 1)
        eq.ops.births(waves=40.0, learnt=lambda: (att.states, context))
        eq.ops.advance = eq.ops.finish = lambda x, p: x  # an air that does nothing by itself
        return eq
    white, red = equation("z:birth.all", "z:birth.0"), equation("z:birth.all", "z:birth.0", "z:born.memory")
    p, keys = EarthParams()._replace(context=context[4]), jax.random.split(jax.random.key(3), 400)
    s0 = jax.tree.map(lambda v: v[4], white.pairs(att.states, m.day))

    def born(eq, steps, c=(0.01, 0.0)):
        c = c + (2.0,) * (eq is red)  # steps

        def one(k):
            s = eq.wake(k, s0)
            first = s.born
            for i in range(steps):
                s = eq.step(s, p, jnp.asarray(c), jax.random.fold_in(k, i))
            return s.x.vorticity - s0.x.vorticity, first, s.born
        d, first, last = jax.lax.map(one, keys, batch_size=50)
        return float((d**2).sum((1, 2, 3)).mean()), first, last

    (w1, none, _), (w4, *_), (r1, first, last), (r4, *_) = born(white, 1), born(white, 4), born(red, 1), born(red, 4)
    assert none is None and abs(float((first * last).mean()) - np.exp(-0.5)) < 0.02 and abs(float((last**2).mean()) - 1.0) < 0.02
    n = white.n_eq
    total = lambda k: np.exp(-0.5 / n * np.abs(np.subtract.outer(np.arange(k), np.arange(k)))).sum()  # noqa: E731
    np.testing.assert_allclose([r1 / w1, w4 / w1, r4 / w4], [1.0, 4.0, total(4 * n) / (4 * total(n))], rtol=0.12)
    np.testing.assert_allclose(born(red, 4, (0.0, 0.01))[0], born(white, 4, (0.0, 0.01))[0], rtol=0.12)


def test_births_are_put_where_the_living_eddies_are_strong(earth):
    """Along a circle of latitude the energy born at a place grows with the living eddies' energy there, with about the power asked for; its mean
    along the circle stays, and no divergence comes out of it."""
    from dinosaur import primitive_equations, spherical_harmonic

    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, 1)
    ops.births(waves=40.0, learnt=lambda: (att.states, context))
    ops, hz = ops.at(EarthParams()._replace(context=context[5])), m.coords.horizontal
    x = jax.tree.map(lambda v: v[5], att.states)
    wind = lambda z, d: sum(q**2 for q in spherical_harmonic.vor_div_to_uv_nodal(hz, z, d))  # noqa: E731
    alive = primitive_equations.State(**{k: getattr(x, k) - getattr(ops.now, k) for k in WAVE})
    near = jnp.exp(-0.5 * jnp.asarray(m.l_axis * (m.l_axis + 1.0) * ops.near**2))
    e = hz.to_nodal(hz.to_modal(jnp.tensordot(m.dsig, wind(alive.vorticity, alive.divergence), 1)) * near)
    log = lambda v: jnp.log(v) - jnp.log(v).mean(0)  # noqa: E731

    def born(place):
        put = ops.able({"place"}).made(place=place)

        def one(k):
            b = put.bear(k, x, [(0.1, None)], m.day)
            return jnp.tensordot(m.dsig, wind(b.vorticity, b.divergence), 1), (b.divergence**2).sum()
        got, div = jax.lax.map(one, jax.random.split(jax.random.key(4), 600), batch_size=50)
        return got.mean(0), float(div.mean())

    (even, d0), (put, d1) = born(0.0), born(0.5)
    w, a = jnp.asarray(m.w_lat), log(jnp.maximum(e, 0.02 * e.mean()))
    slope = lambda v: float((log(v) * a * w).sum() / (a**2 * w).sum())  # noqa: E731
    assert abs(slope(even)) < 0.06 and 0.3 < slope(put) < 0.6, (slope(even), slope(put))  # less than 0.5 for waves as long as the factor laid on them
    np.testing.assert_allclose((put * w).sum(), (even * w).sum(), rtol=0.05)
    assert d1 < 1.5 * d0


def test_births_over_a_depth_are_as_strong(earth):
    """Births that differ from layer to layer have in every layer the wind and the temperature that they have through the whole column; the winds of two
    layers are as much less alike as ``thin`` says, and they carry the more heat the less of the temperature is its own (``loose``)."""
    from dinosaur import spherical_harmonic

    from ncore.chaos.models.earth import EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, 1).births(waves=40.0, learnt=lambda: (att.states, context)).at(EarthParams()._replace(context=context[5]))
    x = jax.tree.map(lambda v: v[5], att.states)
    K = len(m.sigma)

    def born(**how):
        put, hz = ops.able(how).made(**how), m.coords.horizontal

        def one(k):
            b = put.bear(k, x, [(0.1, None)], m.day)
            v, T = spherical_harmonic.vor_div_to_uv_nodal(hz, b.vorticity, b.divergence)[1], hz.to_nodal(b.temperature_variation)
            return b.vorticity.reshape(K, -1) @ b.vorticity.reshape(K, -1).T, (b.temperature_variation**2).sum((-2, -1)), (v * T).mean(-2)
        zz, tt, heat = jax.lax.map(one, jax.random.split(jax.random.key(4), 600), batch_size=50)
        zz = np.asarray(zz.mean(0), np.float64)
        return np.diag(zz), zz / np.sqrt(np.outer(np.diag(zz), np.diag(zz))), np.asarray(tt.mean(0)), np.asarray(heat.mean(0))

    (whole, c0, t0, h0), (layers, c1, t1, h1), (_, _, t2, h2) = born(), born(thin=2.0, loose=0.36), born(thin=2.0, loose=1.0)
    ln = np.log(np.asarray(m.sigma, np.float64))
    np.testing.assert_allclose(layers, whole, rtol=0.15)
    np.testing.assert_allclose(t1, t0, rtol=0.15)
    np.testing.assert_allclose(t2, t0, rtol=0.15)
    np.testing.assert_allclose(c1, c0 * np.exp(-2.0 * np.abs(ln[:, None] - ln)), atol=0.12)
    slope = lambda h: float((h * h0).sum() / (h0**2).sum())  # noqa: E731
    assert abs(slope(h1) - 0.8) < 0.1 and abs(slope(h2)) < 0.1, (slope(h1), slope(h2))


def test_a_mirrored_wave_takes_momentum_out_of_the_jets(earth):
    """The energy at every total wavenumber stays, and the flux of momentum turns around; births of which the share q leans the other way carry 1 - 2 q
    of the living waves' momentum."""
    from dinosaur import spherical_harmonic

    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    ops, hz = GlobeOps(m, 1), m.coords.horizontal
    waves = lambda s: s.replace(**{k: getattr(s, k) * m.eddies for k in WAVE})  # noqa: E731
    x = waves(jax.tree.map(lambda v: v[5], att.states))
    y = ops.mirror(x)
    by_l = lambda v: (v**2).sum((0, 1))  # noqa: E731
    np.testing.assert_allclose(by_l(y.vorticity), by_l(x.vorticity), rtol=1e-3)
    assert float(jnp.abs(jnp.where(m.eddies > 0, 0.0, y.vorticity)).max()) == 0.0

    def momentum(s):
        u, v = spherical_harmonic.vor_div_to_uv_nodal(hz, s.vorticity, jnp.zeros_like(s.vorticity))
        return (u * v).mean(-2)
    M, w = momentum(x), jnp.asarray(m.globe.w_lat * m.globe.cos**2)
    slope = lambda F: float((w * M * F).sum() / (w * M * M).sum())  # noqa: E731
    assert slope(momentum(y)) < -0.7

    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = ops.births(waves=40.0, learnt=lambda: (att.states, context)).at(EarthParams()._replace(context=context[5]))
    ops.now = jax.tree.map(jnp.zeros_like, ops.now)

    def born(lean):
        put = ops.able({"lean"}).made(lean=lean)
        return slope(jax.lax.map(lambda k: momentum(put.rephased(k, x)), jax.random.split(jax.random.key(2), 400), batch_size=50).mean(0))
    a, b = born(0.0), born(1.0)
    assert a > 0.4 and b < -0.4 and abs(born(0.5) - 0.5 * (a + b)) < 0.35


def test_an_eddy_takes_its_temperature_and_pressure_along(earth):
    """The pressure force of a balanced eddy holds its Coriolis force: little divergence comes out of it, and out of wind alone much.
    The zonal mean is left as it is."""
    from ncore.chaos.models.earth import GlobeOps
    m = earth[0]
    ops, l = GlobeOps(m, m.substeps), m.l_axis
    ops.depth = {"z": 0.35}
    z = 1e-3 * ops.eddies(jax.random.key(1), "z", (len(m.sigma),) + m.eddies.shape) * m.eddies * ((l >= 5) & (l <= 15))
    wind, rest = ops._state(z=z), ops._state()
    whole = ops.carry(wind)
    grow = lambda x: (m.primitive.explicit_terms(x).divergence + m.primitive.implicit_terms(x).divergence) * (l < l[-1])  # noqa: E731
    force = [float(jnp.sqrt(((grow(x) - grow(rest)) ** 2).mean())) for x in (wind, whole)]
    assert force[1] < 0.35 * force[0]
    assert np.allclose(whole.vorticity, wind.vorticity) and float(jnp.abs(whole.temperature_variation * (1.0 - m.eddies)).max()) == 0.0
    assert float(jnp.abs(whole.log_surface_pressure).max()) > 0.0


def test_a_step_with_noise_has_a_derivative(earth):
    """In every direction, also where a wavenumber has no eddies and a strength is zero."""
    m, att, _ = earth
    x, dx = (jax.tree.map(lambda s: s[i], att.states) for i in (5, 6))
    f = lambda q: m.step(jax.tree.map(lambda u, v: u + q[0] * v, x, dx), S.SphereParams(), jnp.zeros(m.n_terms).at[-1].set(q[1]), jax.random.key(0))  # noqa: E731
    for d in jnp.eye(2):
        assert all(bool(jnp.isfinite(v).all()) for v in jax.tree.leaves(jax.jvp(f, (jnp.zeros(2),), (d,))[1]))


def test_an_ensemble_with_noise_against_the_data(earth):
    """Two runs from states an analysis apart: with the noise on they part faster in the scales that are renewed."""
    m, att, _ = earth
    env = EnsembleEnv(m, S.SphereParams(), EnvConfig(horizon=2, clip=5.0, ema_steps=4), m.term_names, members=2)
    loud = jnp.zeros(env.act_dim).at[m.term_names.index("noise.small")].set(1.0).at[m.term_names.index("noise.cyclone")].set(1.0)
    run = jax.jit(lambda a, k: env.rollout(lambda p, o: p, a, k, att, 7))
    (tr, info, ret), (_, quiet, ret0) = run(loud, jax.random.key(0)), run(jnp.zeros(env.act_dim), jax.random.key(0))
    assert tr["obs"].shape == (2, 2, env.obs_dim(att)) and tr["act"].shape == (2, 2, env.act_dim) and bool(jnp.isfinite(tr["obs"]).all())
    assert info["spread_b"].shape == info["score_b"].shape == info["mean_err_b"].shape == (2, 3) and bool(quiet["alive"].all())
    assert bool((info["spread_b"][:, 1:] > 1.5 * quiet["spread_b"][:, 1:]).all())  # the cyclone waves and the smaller ones
    assert 0.0 <= float(ret) <= 2.0 and 0.0 < float(ret0) <= 2.0
