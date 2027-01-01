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


def test_the_core_can_be_cut_at_the_edge_of_the_grid_alone():
    """Without its filter the core keeps the waves up to the last one of the grid; they lose at the rate drain S (n / n_c)^8, S the rms vorticity, and nothing else is taken."""
    core = S.Sphere("T21", layers=3, step_hours=1.0)
    hz, p = core.coords.horizontal, S.SphereParams()
    m, n = (np.asarray(v) for v in hz.modal_axes)
    x = core.rest(jax.random.key(0), p)
    waves = hz.to_modal(jax.random.normal(jax.random.key(1), (3,) + hz.nodal_shape)) * 0.02
    x = x.replace(vorticity=waves) if hasattr(x, "replace") else type(x)(waves, x.divergence, x.temperature_variation, x.log_surface_pressure)
    filtered = np.asarray(core.step(x, p).vorticity)
    core.cut(0.7)
    y = np.asarray(core.filters[0](None, x).vorticity)
    w = np.asarray(hz.quadrature_weights)
    strain = float(np.sqrt((np.asarray(hz.to_nodal(waves)) ** 2 * w).sum((-1, -2)).mean() / (w.sum() * (hz.nodal_shape[0] if w.shape[0] == 1 else 1))))
    top, some = int(n[-1]) - 1, np.abs(np.asarray(waves)) > 1e-4
    keep = np.broadcast_to(np.where((np.abs(m)[:, None] <= top) & (n[None] <= top), np.exp(-0.7 * strain * core.dt * (n / top) ** 8), 0.0), waves.shape)
    np.testing.assert_allclose((y / np.where(some, waves, 1.0))[some], keep[some], rtol=2e-3)
    cut = np.asarray(core.step(x, p).vorticity)
    last = lambda v: float((v[..., (n >= 20) & (n <= top)] ** 2).sum())  # noqa: E731
    assert last(filtered) < 1e-3 * last(np.asarray(waves)) < 0.5 * last(cut)  # the filter leaves nothing there, the cut leaves nearly all


def test_the_waves_beyond_the_grid_live_on_and_act_back():
    """The memory of the core (``Sphere.reply``): waves of the grid alone, in proportion to the life of the hidden ones, the same on a finer grid still, and taking from the smallest waves."""
    core = S.Sphere("T21", layers=3, step_hours=2.0)
    hz, p = core.coords.horizontal, S.SphereParams()
    n = np.asarray(hz.modal_axes[1])
    x = core.rest(jax.random.key(0), p)
    x = type(x)(hz.to_modal(jax.random.normal(jax.random.key(1), (3,) + hz.nodal_shape)) * (n < 22) * 0.02, x.divergence, x.temperature_variation, x.log_surface_pressure)
    replies = []
    for lives, beyond in ((0.13, "T31"), (0.26, "T31"), (0.13, "T42")):
        core.cut(0.5, lives, beyond=beyond)
        replies.append(np.asarray(core.reply(x).vorticity))
    one, twice, finer = replies
    np.testing.assert_allclose(twice, 2.0 * one, atol=1e-5 * np.abs(one).max())
    assert np.abs(one[..., n > 21]).max() == 0.0 and np.sqrt(((one - finer) ** 2).sum() / (finer**2).sum()) < 0.1
    assert float((np.asarray(x.vorticity) * one)[..., n > 10].sum()) < 0.0
    core.cut(0.5, 0.13)
    with_it = core.step(x, p)
    core.cut(0.5)
    without = core.step(x, p)
    push = np.asarray(with_it.vorticity - without.vorticity) / (4 * core.dt)  # over two hours nearly the reply at their beginning
    assert np.corrcoef(push.ravel(), one.ravel())[0, 1] > 0.9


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


def test_births_have_the_usual_size_at_the_pace_of_the_day(earth):
    """With hold = 1 what is born does not know how strong the waves of the day are, in no variable and at no scale. With pace = 1 all of it is as
    large as the day is fast: the rates at which its waves turn and at which they rise and sink, beside a usual day's."""
    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, m.substeps).births(waves=40.0, learnt=lambda: (att.states, context))
    today, key, l = ops.at(EarthParams()._replace(context=context[4])), jax.random.key(1), m.l_axis
    usual, x = today.now, jax.tree.map(lambda s: s[4], att.states)

    def away(**size):  # the usual state and the day's departure from it, ``size`` times in the variables named
        return type(x)(**{q: getattr(usual, q) + size.get(q, 1.0) * (getattr(x, q) - getattr(usual, q)) for q in WAVE})

    def like(a, b, times):
        for q in WAVE:
            np.testing.assert_allclose(getattr(a, q), times * getattr(b, q), rtol=0, atol=0.02 * float(jnp.abs(getattr(b, q)).max()))

    born = lambda state, **of: today.made(**of).bear(key, state, [(0.8, 2.0)], 0.1)  # noqa: E731
    other = {q: jnp.exp(0.5 * jnp.sin(3.0 * l + i)) for i, q in enumerate(WAVE)}  # another day's strength of every scale in every variable
    held = born(away(), hold=1.0)
    like(born(away(**other), hold=1.0), held, 1.0)
    assert float(jnp.abs(born(away(**other)).vorticity - born(away()).vorticity).max()) > 0.2 * float(jnp.abs(born(away()).vorticity).max())
    _, _, rate = ops.usual
    epsilon = float(ops.pace_of(ops.alive(jax.tree.map(jnp.subtract, x, usual))) / rate)
    like(born(away(), hold=1.0, pace=1.0), held, np.sqrt(epsilon))
    # four times the winds: four times the energy born, in the temperature as well; warmer waves: nothing
    like(born(away(vorticity=4.0, divergence=4.0), hold=1.0, pace=1.0), held, 2.0 * np.sqrt(epsilon))
    like(born(away(temperature_variation=3.0), hold=1.0, pace=1.0), held, np.sqrt(epsilon))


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
        eq.ops.advance = eq.ops.finish = lambda x, p, part=0, began=None: x  # an air that does nothing by itself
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


def test_new_waves_push_the_zonal_mean(earth):
    """What new waves do beside the living ones to the zonal mean: nothing but the convergence of their fluxes of vorticity and heat, with a sign
    of chance, as large as c steps of it in a step, and nothing that the births of the waves themselves would tell."""
    from dinosaur import spherical_harmonic
    from ncore.chaos import equation as Q
    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    ops, hz, x, key = GlobeOps(m, 1), m.coords.horizontal, jax.tree.map(lambda s: s[4], att.states), jax.random.key(8)
    ops.waves, lat = 40.0, np.arcsin(np.asarray(m.sin_lat, np.float64))
    push = ops.on_the_mean(key, x)
    for q in WAVE:
        v = np.asarray(getattr(push, q))
        assert (np.abs(v[:, ops.mode > 0]).max() == 0.0) and (np.abs(v).max() > 0.0) == (q in ("vorticity", "temperature_variation"))
    # by hand: - d(cos F) / (cos d lat) of the flux F between the living waves and these new ones
    y = ops.rephased(key, x)
    air = lambda s, q: (np.asarray(hz.to_nodal(getattr(s, q) * m.eddies), np.float64), np.asarray(spherical_harmonic.vor_div_to_uv_nodal(hz, s.vorticity * m.eddies, s.divergence * m.eddies)[1], np.float64))  # noqa: E731
    for q in ("vorticity", "temperature_variation"):
        (a, va), (b, vb) = air(x, q), air(y, q)
        F = (va * b + vb * a).mean(-2)
        hand, now = -np.gradient(np.cos(lat) * F, lat, axis=-1) / np.cos(lat), np.asarray(hz.to_nodal(getattr(push, q)), np.float64).mean(-2)
        w = np.cos(lat)
        assert (w * hand * now).sum() / np.sqrt((w * hand**2).sum() * (w * now**2).sum()) > 0.97 and 0.85 < (w * hand * now).sum() / (w * hand**2).sum() < 1.35  # differences over 5.6 degrees see less than all of it
    # in the equation: c days a day, and nothing in common with the push that the new waves of the other births give
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    eq = Q.WithEquation(m, GlobeOps(m, 1), [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in ("z:birth.all", "z:birth.mean")], 5 * m.day, 1)
    eq.ops.births(waves=40.0, learnt=lambda: (att.states, context))
    eq.ops.advance = eq.ops.finish = lambda s, p, part=0, began=None: s  # an air that does nothing by itself
    p, s0, keys = EarthParams()._replace(context=context[4]), jax.tree.map(lambda v: v[4], eq.pairs(att.states, m.day)), jax.random.split(jax.random.key(9), 300)
    today = eq.ops.at(p)
    away = type(s0.x)(**{q: (getattr(s0.x, q) - getattr(today.now, q)) * m.eddies for q in WAVE})

    def one(k):
        both = eq.step(s0, p, jnp.asarray((0.01, 0.3)), k).x
        waves = eq.step(s0, p, jnp.asarray((0.01, 0.0)), k).x
        born = jax.tree.map(jnp.subtract, waves, s0.x)
        own = -hz.div_cos_lat((jnp.zeros_like(born.vorticity), hz.to_modal(eq.ops.sec * (
            spherical_harmonic.vor_div_to_uv_nodal(hz, away.vorticity, away.divergence)[1] * hz.to_nodal(born.vorticity)
            + spherical_harmonic.vor_div_to_uv_nodal(hz, born.vorticity, born.divergence)[1] * hz.to_nodal(away.vorticity))))) * eq.ops.means
        return both.vorticity - waves.vorticity, own, m.day * eq.ops.on_the_mean(jax.random.fold_in(k, 3), away).vorticity
    d, own, day = (np.asarray(v, np.float64) for v in jax.lax.map(one, keys, batch_size=50))
    size = lambda v: np.sqrt((v**2).sum((1, 2, 3)).mean())  # noqa: E731
    assert np.abs(d[:, :, eq.ops.mode > 0]).max() == 0.0 and np.abs(d.mean(0)).max() < 0.3 * d.std(0).max()
    np.testing.assert_allclose(size(d) / size(day), 0.3, rtol=0.15)
    assert abs((d * own).sum((1, 2, 3)).mean()) < 0.15 * size(d) * size(own)


def test_the_hidden_heat_makes_the_air_rise(earth):
    """birth.heat changes the temperature alone, more where more rain is expected, c days' worth in a day; the given equations make rising air of it, and without
    the law of the rain it says what is missing."""
    import copy

    from ncore.chaos import equation as Q
    from ncore.chaos import rain
    from ncore.chaos.models.earth import EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    terms = [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in ("T:birth.heat", "z:born.memory")]
    with pytest.raises(ValueError, match="rain"):
        Q.WithEquation(m, GlobeOps(m, 4), terms, 5 * m.day, 4)
    hz, l, lat = m.coords.horizontal, np.asarray(m.l_axis), np.asarray(m.lat)
    wet = np.ones((64, 1)) * (0.2 + 8.0 * np.exp(-((lat / 0.3) ** 2)))  # mm a day: a belt of rain
    colour = np.where((l > 0) & (l < l.max()), 1.0, 0.0)
    colour = colour / np.sqrt((colour**2 * np.minimum(2 * l + 1, hz.modal_shape[0])).sum() / (4 * np.pi))
    f32 = lambda v: jnp.asarray(v, jnp.float32)  # noqa: E731
    try:
        m.rain = rain.Rain(f32(np.stack([wet, 0 * wet, 0 * wet])), f32(np.ones(32)), f32(np.zeros(32)), f32(np.ones(32)), f32(colour), f32(rain.profile(m.sigma, m.dsig)))
        eq = Q.WithEquation(m, GlobeOps(m, 4), terms, 5 * m.day, 4)
        eq.ops.births(waves=40.0, learnt=lambda: (att.states, context))
        assert eq.term_names == ("z:born.memory", "T:birth.heat")
        p, s0, key = EarthParams()._replace(context=context[4]), jax.tree.map(lambda v: v[4], eq.pairs(att.states, m.day)), jax.random.key(3)
        still = copy.copy(eq)
        still.ops = copy.copy(eq.ops)
        still.ops.advance = still.ops.finish = lambda s, p, part=0, began=None: s  # an air that does nothing by itself: what is left is the heat that was put in
        day = lambda e, k, c: e.step(e.wake(k, s0), p, jnp.asarray((1.0, c)), k).x  # noqa: E731
        near, h = np.abs(lat) < 0.15, np.asarray(rain.profile(m.sigma, m.dsig))
        put = jax.vmap(lambda k: day(still, k, 1.0))(jax.random.split(key, 200))
        for q in ("vorticity", "divergence", "log_surface_pressure"):
            assert float(jnp.abs(getattr(put, q) - getattr(s0.x, q)).max()) == 0.0
        heat = np.asarray(jax.vmap(hz.to_nodal)(put.temperature_variation - s0.x.temperature_variation), np.float64) / m.K  # K in the day
        sd = np.sqrt((heat**2).mean((0, 2)))
        np.testing.assert_allclose(sd[:, near].mean(1), h * rain.K_PER_MM * np.sqrt(8.2**1.6), rtol=0.2)  # what the truncation leaves of it
        assert sd[3, np.abs(lat) > 1.0].max() < 0.2 * sd[3, near].mean()

        keys = jax.random.split(key, 12)
        dry, one, two = (jax.vmap(lambda k: day(eq, k, c))(keys) for c in (0.0, 0.5, 1.0))  # noqa: B023
        a, b = (jax.tree.map(jnp.subtract, v, dry) for v in (one, two))
        np.testing.assert_allclose(float(jnp.std(b.temperature_variation) / jnp.std(a.temperature_variation)), 2.0, rtol=0.1)
        w = np.asarray(jax.vmap(lambda u, v: (m.read(u)["w"] - m.read(v)["w"])[3])(two, dry), np.float64)[..., near]  # omega in the middle of the column
        parts = np.asarray(jax.vmap(hz.to_nodal)(b.divergence), np.float64)[..., near]
        assert np.corrcoef(parts[:, 1].ravel(), parts[:, 6].ravel())[0, 1] < -0.2  # what parts above converges below
        assert np.corrcoef(heat[:12, 3][..., near].ravel(), w.ravel())[0, 1] < -0.4  # where it was heated the air rises
    finally:
        m.rain = None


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


def test_births_can_be_spread_over_the_heights_and_the_latitudes(earth):
    """With ``even`` the energy born at a height and a latitude goes with a lower power of the energy that lives there, for the wind and for the
    temperature alike, with ``free`` more is born where the earth's rotation is weak; and in the whole atmosphere as much is born as without them."""
    from dinosaur import primitive_equations, spherical_harmonic

    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, 1)
    ops.births(waves=40.0, learnt=lambda: (att.states, context))
    ops, hz = ops.at(EarthParams()._replace(context=context[5])), m.coords.horizontal
    x = jax.tree.map(lambda v: v[5], att.states)
    rng, high = np.random.default_rng(0), np.linspace(2.0, 0.5, len(m.dsig))[:, None, None]  # eddies of many shapes, the stronger the higher: the made-up days have but one wave
    x = x.replace(**{k: getattr(x, k) + (jnp.std(getattr(x, k)) * jnp.asarray((high if k != "log_surface_pressure" else 1.0) * rng.standard_normal(getattr(x, k).shape), jnp.float32) * m.eddies)
                     for k in WAVE})
    both = lambda b: jnp.stack([sum(q**2 for q in spherical_harmonic.vor_div_to_uv_nodal(hz, b.vorticity, b.divergence)).mean(-2), (hz.to_nodal(b.temperature_variation) ** 2).mean(-2)])  # noqa: E731
    lives = both(primitive_equations.State(**{k: (getattr(x, k) - getattr(ops.now, k)) * m.eddies for k in WAVE}))
    w = jnp.asarray(np.asarray(m.dsig)[:, None] * np.asarray(m.w_lat), jnp.float32)

    def born(even, free=0.0):
        put = ops.able({"even", "free"}).made(even=even, free=free)
        return jax.lax.map(lambda k: both(put.bear(k, x, [(0.1, None)], m.day)), jax.random.split(jax.random.key(4), 400), batch_size=50).mean(0)

    plain, spread_out = born(0.0), born(0.5)
    slope = lambda got, i: float(np.polyfit(np.log(lives[i]).ravel(), np.log(got[i]).ravel(), 1, w=np.sqrt(np.asarray(w)).ravel())[0])  # noqa: E731
    for i in range(2):
        assert 0.85 < slope(plain, i) < 1.1 and slope(spread_out, i) < slope(plain, i) - 0.25, (i, slope(plain, i), slope(spread_out, i))
        np.testing.assert_allclose((spread_out[i] * w).sum(), (plain[i] * w).sum(), rtol=0.08)
    free, held = born(0.0, 1.0), np.log(np.abs(np.asarray(m.sin_lat)) + 0.5)
    for i in range(2):
        np.testing.assert_allclose((free[i] * w).sum(), (plain[i] * w).sum(), rtol=0.08)
        share = np.log(np.asarray((free[i] * w).sum(0) / (plain[i] * w).sum(0)))
        assert -1.15 < np.polyfit(held, share, 1)[0] < (-0.5, -0.85)[i], np.polyfit(held, share, 1)  # the factor is laid on the vorticity: the wind around it reaches further


def test_births_lift_the_air(earth):
    """With born.rise a step ends as without it but for the divergence, which has ``rise`` times that of the births alike at all scales on top; what is born in the step
    before the given equations move it (``newborn``) has it too."""
    from ncore.chaos import equation as Q
    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    p, x, key = EarthParams()._replace(context=context[5]), jax.tree.map(lambda v: v[5], att.states), jax.random.key(3)
    terms = tuple(t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in ("z:birth.all", "z:birth.4", "z:born.memory", "z:born.rise"))
    eq = Q.WithEquation(m, GlobeOps(m, m.substeps), terms, 5.0 * m.day, m.substeps)
    eq.ops.births(waves=40.0, learnt=lambda: (att.states, context))
    a = {"z:birth.all": 0.1, "z:birth.4": 0.2, "z:born.memory": 1.0}
    with_ = lambda rise, **more: np.array([{**a, "z:born.rise": rise, **more}[t.name] for t in terms], np.float32)  # noqa: E731
    s = eq.wake(key, Q.Pair(x, x))
    for made in (jax.jit(lambda c: eq.step(s, p, c, key).x), jax.jit(lambda c: eq.newborn(s, p, c, key))):
        plain, once, twice = (made(with_(r)) for r in (0.0, 1.0, 2.0))
        for k in WAVE:
            d1, d2 = (np.asarray(getattr(v, k) - getattr(plain, k)) for v in (once, twice))
            if k != "divergence":
                assert np.all(d1 == 0.0)
            else:
                assert np.abs(d1).max() > 0.0
                np.testing.assert_allclose(d2, 2.0 * d1, atol=1e-3 * np.abs(d2).max())
    only = jax.jit(lambda c: eq.newborn(s, p, c, key))
    more, less = (np.asarray(only(with_(r, **{"z:birth.4": 0.0})).divergence) for r in (1.0, 0.0))
    np.testing.assert_allclose(more, 2.0 * less, atol=1e-3 * np.abs(more).max())  # one time as much on top


def test_births_can_come_in_at_the_end_of_a_step(earth):
    """With born.late = 1 a step is the step without births and then the births of the whole step, with 0 it is as without the term; the rain's heat, which the given
    equations have to make air rise with, does not wait."""
    from ncore.chaos import equation as Q
    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    p, x, key = EarthParams()._replace(context=context[5]), jax.tree.map(lambda v: v[5], att.states), jax.random.key(3)

    def equation(names):
        terms = tuple(t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in names)
        eq = Q.WithEquation(m, GlobeOps(m, m.substeps), terms, 5.0 * m.day, m.substeps)
        eq.ops.births(waves=40.0, learnt=lambda: (att.states, context))
        run = jax.jit(lambda c: eq.step(eq.wake(key, Q.Pair(x, x)), p, c, key).x)
        return lambda **law: run(np.array([law.get(t.name[2:].replace(".", "_"), 0.0) for t in terms], np.float32))

    plain, able = equation(("z:birth.4", "z:die.8", "z:born.memory")), equation(("z:birth.4", "z:die.8", "z:born.memory", "z:born.late"))
    law = dict(birth_4=0.3, die_8=1.0, born_memory=1.0)
    same = lambda a, b, tol: [np.testing.assert_allclose(np.asarray(getattr(a, k)), np.asarray(getattr(b, k)), atol=tol * float(jnp.abs(getattr(b, k)).max())) for k in WAVE]  # noqa: E731
    same(able(**law), plain(**law), 1e-6)
    quiet, late, half = able(**{**law, "birth_4": 0.0}), able(**law, born_late=1.0), able(**law, born_late=0.25)
    d, d4 = (np.asarray(v.vorticity - quiet.vorticity) for v in (late, able(**{**law, "birth_4": 0.6}, born_late=1.0)))
    assert np.abs(d).max() > 0.0
    np.testing.assert_allclose(d4, 2.0 * d, atol=1e-3 * np.abs(d4).max())  # nothing has moved them: twice the strength is twice the wave
    assert np.abs(np.asarray(half.vorticity - quiet.vorticity)).max() > 0.0


def test_newborn_waves_can_have_the_temperature_of_their_wind(earth):
    """born.bound ties the newborn temperature to the wind by thermal wind balance, to the correlation asked for; how much there is of it in every layer and at every total
    wavenumber stays, and so does the wind."""
    from ncore.chaos.models.earth import WAVE, EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, 1)
    ops.births(waves=40.0, learnt=lambda: (att.states, context))
    ops, x = ops.at(EarthParams()._replace(context=context[5])), jax.tree.map(lambda v: v[5], att.states)
    by = lambda a, b: np.asarray((a * b * m.eddies).sum(-2))  # noqa: E731
    loose = ops.rephased(jax.random.key(2), x)
    its = ops.carry(type(loose)(**{k: loose.vorticity if k == "vorticity" else jnp.zeros_like(getattr(loose, k)) for k in WAVE})).temperature_variation
    held = by(loose.temperature_variation, loose.temperature_variation) > 1e-12
    for c in (0.0, 1.0):
        tied = ops.able({"bound"}).made(bound=c).balance(loose)
        for k in WAVE:
            if k != "temperature_variation":
                np.testing.assert_array_equal(getattr(tied, k), getattr(loose, k))
        T = tied.temperature_variation
        np.testing.assert_allclose(by(T, T)[held], by(loose.temperature_variation, loose.temperature_variation)[held], rtol=1e-3)
        r = by(T, its) / np.sqrt(by(T, T) * by(its, its) + 1e-30)
        r0 = by(loose.temperature_variation, its) / np.sqrt(by(loose.temperature_variation, loose.temperature_variation) * by(its, its) + 1e-30)
        np.testing.assert_allclose(r[held], 1.0 if c else r0[held], atol=1e-3)


def test_births_can_go_where_the_flow_strains_itself(earth):
    """born.steep on the globe: the energy that is born in a layer grows along the circle of latitude with the strain there, and its mean along the circle stays."""
    from dinosaur import spherical_harmonic

    from ncore.chaos.models.earth import EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    ops = GlobeOps(m, 1)
    ops.births(waves=40.0, learnt=lambda: (att.states, context))
    ops, x = ops.at(EarthParams()._replace(context=context[5])), jax.tree.map(lambda v: v[5], att.states)
    L, w = ops.look(x), jnp.asarray(m.w_lat)
    S = jnp.sqrt((L["ux"] - L["vy"]) ** 2 + (L["uy"] + L["vx"]) ** 2)

    def born(c):
        put = ops.able({"steep"}).made(steep=c)

        def one(k):
            b = put.bear(k, x, [(0.1, None)], m.day)
            return sum(q**2 for q in spherical_harmonic.vor_div_to_uv_nodal(m.coords.horizontal, b.vorticity, b.divergence))
        return jax.lax.map(one, jax.random.split(jax.random.key(4), 400), batch_size=50).mean(0)
    even, put = born(0.0), born(1.0)
    a = jnp.log(S + 1e-3 * S.mean()) - jnp.log(S + 1e-3 * S.mean()).mean(-2, keepdims=True)
    slope = lambda v: float(((jnp.log(v) - jnp.log(v).mean(-2, keepdims=True)) * a * w).sum() / (a**2 * w).sum())  # noqa: E731
    assert abs(slope(even)) < 0.06 and slope(put) > 0.3, (slope(even), slope(put))
    np.testing.assert_allclose((put * w).sum(), (even * w).sum(), rtol=0.08)


def test_newborn_waves_can_stand_where_the_flow_draws_them_out(earth):
    """born.drawn on the globe: the gradient of the newborn vorticity turns to the axis on which the layer stretches, and as much is born as without it."""
    from ncore.chaos.models.earth import GlobeOps
    m, att, _ = earth
    ops, x, hz = GlobeOps(m, 1), jax.tree.map(lambda v: v[5], att.states), m.coords.horizontal
    s1, s2 = ops.strain(x.vorticity, x.divergence)
    L = ops.look(x)
    np.testing.assert_allclose(s1, L["ux"] - L["vy"], atol=1e-4 * float(jnp.abs(s1).max()))
    np.testing.assert_allclose(s2, L["uy"] + L["vx"], atol=1e-4 * float(jnp.abs(s2).max()))
    S, w, small = jnp.sqrt(s1**2 + s2**2), jnp.asarray(m.w_lat), np.asarray(m.l_axis) >= 10

    def shape(c):
        def one(k):
            z = jax.random.normal(k, x.vorticity.shape) * m.eddies * small
            none = jnp.zeros_like
            new = ops.able({"drawn"}).made(drawn=c).stretched(type(x)(vorticity=z, divergence=none(z), temperature_variation=none(z), log_surface_pressure=none(x.log_surface_pressure)), x).vorticity
            gx, gy = (hz.to_nodal(q) * ops.sec for q in hz.cos_lat_grad(new))
            along = ((gx**2 - gy**2) * s1 + 2 * gx * gy * s2) / S
            return jnp.stack([((gx**2 + gy**2) * w).sum(), (along * w).sum(), (new**2).sum()])
        return np.asarray(jax.lax.map(one, jax.random.split(jax.random.key(1), 60), batch_size=20).mean(0))
    even, drawn = shape(0.0), shape(1.0)
    ratio = lambda q: (q[0] - q[1]) / (q[0] + q[1])  # noqa: E731
    assert abs(ratio(even) - 1.0) < 0.05 and ratio(drawn) < 0.45, (ratio(even), ratio(drawn))  # 0.2 for waves much shorter than those of the flow
    np.testing.assert_allclose(drawn[2], even[2], rtol=0.1)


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


def test_the_maps_of_the_neighbours(earth):
    """``on_map`` and ``to_grid`` are the same winds and temperatures, once out of the mirror; and ``zonal`` tells the cosine from the sine of a wave: moved by a cell
    to the east with it, all the maps move by a cell."""
    m = earth[0]
    K, v = len(m.sigma), jnp.asarray(np.random.default_rng(3).normal(size=len(m.wavenumber)) / m.weight, jnp.float32)
    maps = np.asarray(m.on_map(v))
    assert m.ground.shape == (3,) + maps.shape[1:] and maps.shape[0] == 5 * K + 1
    np.testing.assert_allclose(maps[np.r_[:3 * K, 5 * K]].reshape(3 * K + 1, -1) * m.mirror_v, m.to_grid(v), rtol=1e-4, atol=1e-4)
    moved, angle = np.array(v), 2 * np.pi / maps.shape[1]
    for k in range(1, int(m.zonal.max()) + 1):
        p, q = np.flatnonzero(m.zonal == k), np.flatnonzero(m.zonal == -k)
        assert (m.wavenumber[p] == m.wavenumber[q]).all() and (m.part[p] == m.part[q]).all()
        moved[p], moved[q] = v[p] * np.cos(k * angle) - v[q] * np.sin(k * angle), v[q] * np.cos(k * angle) + v[p] * np.sin(k * angle)
    far = np.asarray(m.on_map(jnp.asarray(moved)))
    np.testing.assert_allclose(far, np.roll(maps, 1, 1), atol=2e-3 * np.abs(maps).max((1, 2), keepdims=True).max())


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


def test_the_shape_of_what_is_born_tells_what_distances_do_not(earth):
    """``shape`` is quadratic and holds the fluxes: waves whose temperature is turned round carry the heat the other way with the same energies. Births of the same
    law are alike in it, births that lean the other way or are too strong are not, though a leaning wave is as far from everything as one that does not lean."""
    from ncore.chaos import equation as Q
    from ncore.chaos import generate
    from ncore.chaos.env import energy_score
    from ncore.chaos.models.earth import EarthParams, GlobeOps
    m, att, _ = earth
    turn = jnp.linspace(0.0, 6.0, len(att.track))
    context = jnp.stack([jnp.sin(turn), jnp.cos(turn)], -1)
    terms = [t for t in Q.vocabulary(("z", "T"), second=False, births=True) if t.name in ("z:birth.all", "z:renew.0", "z:born.lean")]
    eq = Q.WithEquation(m, GlobeOps(m, 1), terms, 5 * m.day, 1)
    eq.ops.births(waves=40.0, learnt=lambda: (att.states, context))
    pairs, rows = eq.pairs(att.states, m.day), jnp.arange(3, 9)
    at = lambda i: jax.tree.map(lambda v: v[i], pairs)  # noqa: E731
    p, x = EarthParams()._replace(context=context[4]), at(4)
    law = lambda b=0.0, r=0.0, lean=0.0: jnp.asarray([{"z:birth.all": b, "z:renew.0": r, "z:born.lean": lean}[n] for n in eq.term_names])  # noqa: E731
    d = eq.newborn(x, p, law(b=0.05), jax.random.key(1))
    want = eq.at(p).ops.bear(jax.random.fold_in(jax.random.key(1), 10**6 + 1), x.x, [(0.05, None)], m.day)
    np.testing.assert_allclose(d.vorticity, want.vorticity, rtol=0, atol=1e-5 * float(jnp.abs(want.vorticity).max()))
    s, twice = eq.ops.shape(d), eq.ops.shape(jax.tree.map(lambda v: 2.0 * v, d))
    cold = eq.ops.shape(d.replace(temperature_variation=-d.temperature_variation))
    for k in s:
        np.testing.assert_allclose(twice[k], 4.0 * s[k], rtol=1e-3, atol=1e-5 * float(jnp.abs(s[k]).max()))
        np.testing.assert_allclose(cold[k], (-1.0 if k == "heat" else 1.0) * s[k], rtol=1e-3, atol=1e-5 * float(jnp.abs(s[k]).max()))
    assert float(jnp.abs(s["heat"]).max()) > 0 and float(s["wind"].min()) >= 0
    # what a renewal forgets is no birth: its births have no mean
    many = jax.lax.map(lambda k: eq.newborn(x, p, law(r=0.6), k).vorticity, jax.random.split(jax.random.key(2), 200), batch_size=50)
    assert float((many.mean(0) ** 2).sum() / (many**2).sum((1, 2, 3)).mean()) < 0.02

    @jax.jit
    def look(c, key):
        def one(q):
            i, k = q
            new = lambda kk: eq.newborn(at(i), p._replace(context=context[i]), c, kk)  # noqa: E731
            made = jax.lax.map(new, jax.random.split(k, 16))
            return jax.vmap(eq.ops.shape)(made), jax.vmap(m.flat)(made)
        return jax.lax.map(one, (rows, jax.random.split(key, len(rows))))

    ref, there = look(law(b=0.05), jax.random.key(3))
    unit = {k: np.asarray(v).std((0, 1)) + 1e-30 for k, v in ref.items()}
    ref = {k: np.asarray(v, np.float64) / unit[k] for k, v in ref.items()}
    b = generate.Births(None, rows, ref, unit, {k: 0.5 * float(generate._apart(v, v).mean()) * 16 / 15 for k, v in ref.items()})
    same, far = look(law(b=0.05), jax.random.key(4))
    lean, off = look(law(b=0.05, lean=1.0), jax.random.key(4))
    r0, r1, r2 = (generate.born_alike(b, v, whole=True) for v in (same, lean, look(law(b=0.1), jax.random.key(4))[0]))
    assert min(u for u, _ in r0.values()) > 0.85 and min(v for _, v in r0.values()) > 0.6, r0  # state by state, and in the mean
    assert max(r1["momentum"]) < 0.7 and max(max(r2[k]) for k in ("wind", "warmth")) < 0.6, (r1, r2)
    assert generate.born_alike(b, same)["heat"] == pytest.approx(0.5 * sum(r0["heat"]))
    e = [np.mean([float(energy_score(u[i] * m.weight, v * m.weight)[0][0]) for i in range(len(rows)) for v in there[i]]) for u in (far, off)]
    assert abs(e[1] / e[0] - 1.0) < 0.12, e  # the energy score of the state itself hardly sees it
