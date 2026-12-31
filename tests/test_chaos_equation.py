"""The equation of the chaos effect: the vocabulary, the runner, the fit of the strengths and the generated attractor."""
import copy
import json
import tempfile
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos import attractor as A
from ncore.chaos import equation as Q
from ncore.chaos import generate, population
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig, credits, energy_score, on_attractor
from ncore.chaos.models.kolmogorov import BoxOps, KolmoParams, Kolmogorov, local_bank
from ncore.chaos.residual import Residual
from ncore.chaos.structure import search

P = KolmoParams()


@pytest.fixture(scope="module")
def box():
    m = Kolmogorov(n=32, Re=300.0, dt=0.25 / 12, substeps=12)
    eq = Q.WithEquation(m, BoxOps(m, 3), Q.vocabulary(("z",)), tau=2.0, every=3)
    x = m.rest(jax.random.key(0), P)
    step = jax.jit(lambda u, n: jax.lax.scan(lambda v, _: (lambda w: (w, w))(m.step(v, P)), u, None, length=n), static_argnums=1)
    states = step(step(x, 300)[0], 260)[1]
    return m, eq, states


def law(eq, **c):
    v = np.zeros(eq.n_terms, np.float32)
    for k, x in c.items():
        v[eq.term_names.index("z:" + k.replace("_", "."))] = x
    return jnp.asarray(v)


def test_without_terms_the_equation_is_the_given_one(box):
    m, eq, states = box
    s = Q.Pair(states[10], states[5])
    assert np.allclose(eq.step(s, P).x, m.step(states[10], P))
    assert np.allclose(eq.step(s, P, jnp.zeros(eq.n_terms), jax.random.key(1)).x, m.step(states[10], P))


def test_the_fields_the_terms_read(box):
    m, eq, states = box
    L, g = eq.ops.look(states[3]), m.grid
    assert np.allclose(L["vx"] - L["uy"], g.ifft(states[3]), atol=1e-3)  # the vorticity
    assert np.allclose(L["ux"] + L["vy"], 0.0, atol=1e-4)
    assert np.allclose(g.ifft(g.dy(g.fft(L["ux"]))), L["uxy"], atol=2e-2 * float(jnp.abs(L["uxy"]).max()))


def test_a_renewal_keeps_the_energy_and_a_viscosity_takes_it(box):
    m, eq, states = box
    n = 128
    x = Q.Pair(jnp.broadcast_to(states[7], (n,) + states[7].shape), jnp.broadcast_to(states[7], (n,) + states[7].shape))
    keys = jax.random.split(jax.random.key(2), n)
    e = lambda y: (np.asarray(jax.vmap(m.flat)(y)) ** 2 * m.weight**2).sum(1).mean()  # noqa: E731
    change = lambda c: jax.vmap(lambda q, k: q.x + eq.change(q.x, q.slow, c, k))(x, keys)  # noqa: E731
    before = e(x.x)
    assert abs(e(change(law(eq, renew_0=1.0))) / before - 1.0) < 0.02
    assert e(change(law(eq, visc_strain=0.05))) < 0.999 * before


def test_a_front_is_smoothed_only_across_the_line_that_the_flow_draws_together(box):
    m, eq, states = box
    rng = np.random.default_rng(0)
    a, g = {k: rng.normal(size=500) for k in ("ux", "uy", "vx", "vy")}, rng.normal(size=(2, 500))  # any flow, also one that spreads or gathers the air
    S = np.moveaxis(np.array([[a["ux"], (a["uy"] + a["vx"]) / 2], [(a["uy"] + a["vx"]) / 2, a["vy"]]]), 2, 0)
    rate, line = np.linalg.eigh(S)
    want = np.einsum("nik,nk,njk,jn->in", line, np.minimum(rate, 0.0), line, g)
    assert np.allclose(eq.closing(a, g), want, atol=1e-4)
    x = states[7]
    L = eq.ops.look(x)
    assert float((L["z"][:2] * eq.closing(L, L["z"][:2])).sum(0).max()) < 1e-3  # nowhere does it make a gradient steeper
    z = lambda y: float((m.grid.ifft(y) ** 2).mean())  # noqa: E731
    d = eq.change(x, x, law(eq, front=0.1))
    assert z(x + d) < z(x)
    assert np.allclose(z(x + d) - z(x), 2 * 0.1 * eq.h * eq.ops.delta**2 / 12 * float((L["z"][:2] * eq.closing(L, L["z"][:2])).sum(0).mean()), rtol=0.05)


def test_new_eddies_come_where_the_flow_strains_itself(box):
    """born.steep: the energy that is born at a place grows as this power of the strain there, and over the whole box as much is born as before."""
    m, eq, states = box
    x = states[3]
    S = eq.ops.there(x)[0]
    ops = eq.ops.able({"steep"})
    born = lambda c: jax.vmap(lambda k: m.grid.ifft(ops.made(steep=c).renew(k, x, {"z": [(0.4, 8)]}, m.step_time) - ops.renew(k, x, {"z": [(0.4, 8)]}, m.step_time, quiet=True)) ** 2)(  # noqa: E731
        jax.random.split(jax.random.key(1), 3000)).mean(0)
    even, put = born(0.0), born(2.0)
    calm, wild = S < jnp.quantile(S, 0.2), S > jnp.quantile(S, 0.8)
    ratio = lambda e: float(e[wild].mean() / e[calm].mean())  # noqa: E731
    assert abs(ratio(even) - 1.0) < 0.1 and ratio(put) > 2.0, (ratio(even), ratio(put))
    np.testing.assert_allclose(put.mean(), even.mean(), rtol=0.05)
    assert "z:born.steep" in eq.term_names


def test_new_eddies_stand_where_the_flow_draws_them_out(box):
    """born.drawn: the gradient of what is born lies along the axis on which the flow stretches (its waves will grow longer), and as much is born as without it."""
    m, eq, states = box
    x, g = states[3], m.grid
    a = eq.ops.look(x)
    s1, s2 = a["ux"] - a["vy"], a["uy"] + a["vx"]
    S, noise = jnp.sqrt(s1**2 + s2**2), jax.random.normal(jax.random.key(1), (400, g.nx, g.ny))

    def shape(c):
        def one(xi):
            f = g.fft(eq.ops.able({"drawn"}).made(drawn=c).laid(xi, x)) * eq.ops.eddies
            gx, gy = g.ifft(g.dx(f)), g.ifft(g.dy(f))
            along = ((gx**2 - gy**2) * s1 + 2 * gx * gy * s2) / S  # the energy along the axis of stretching without that along the axis of compression
            return jnp.stack([(gx**2 + gy**2).mean(), along.mean(), (g.ifft(f) ** 2).mean()])
        return np.asarray(jax.vmap(one)(noise).mean(0))
    even, drawn, wrong = shape(0.0), shape(1.0), shape(-1.0)
    ratio = lambda q: (q[0] - q[1]) / (q[0] + q[1])  # noqa: E731  for waves much shorter than those of the flow 0.2 and 5
    assert abs(ratio(even) - 1.0) < 0.05 and ratio(drawn) < 0.5 and ratio(wrong) > 2.0, (ratio(even), ratio(drawn), ratio(wrong))
    np.testing.assert_allclose(drawn[2], even[2], rtol=0.05)


def test_new_eddies_join_the_small_waves_that_are_there(box):
    """born.rife and born.along: more is born where small waves are rife, and what is born has the axis of the small waves of its neighbourhood, whatever the axis of the strain. As much is born as without it."""
    m, eq, states = box
    x, g = states[3], m.grid
    S, axis, n, own = eq.ops.there(x)
    assert float((own**2).sum(0).max()) <= 1.0 + 1e-4 and float(jnp.abs((axis**2).sum(0) - 1.0).max()) < 1e-3
    noise = jax.random.normal(jax.random.key(1), (400, g.nx, g.ny))
    few, many = n < jnp.quantile(n, 0.2), n > jnp.quantile(n, 0.8)

    def shape(**how):
        def one(xi):
            f = g.fft(eq.ops.able({"rife", "along"}).made(**how).laid(xi, x)) * (eq.ops.shell >= eq.ops.small)
            gx, gy = g.ifft(g.dx(f)), g.ifft(g.dy(f))
            e = gx**2 + gy**2
            return jnp.stack([e.mean(), ((gx**2 - gy**2) * own[0] + 2 * gx * gy * own[1]).mean(), e[few].mean(), e[many].mean()])
        return np.asarray(jax.vmap(lambda xi: one(xi))(noise).mean(0))
    few, many = jnp.nonzero(few.reshape(-1))[0], jnp.nonzero(many.reshape(-1))[0]
    few, many = (jnp.stack(jnp.unravel_index(i, n.shape)) for i in (few, many))
    few, many = tuple(few), tuple(many)
    even, rife, along = shape(rife=0.0, along=0.0), shape(rife=1.0, along=0.0), shape(rife=0.0, along=1.0)
    assert abs(even[1]) < 0.05 * even[0] < 0.25 * along[1] and rife[3] / rife[2] > 2.0 * even[3] / even[2]
    np.testing.assert_allclose([rife[0], along[0]], even[0], rtol=0.1)
    text = {t.name: t.text.format(c=1.0) for t in eq.terms}  # every form can be written down
    assert all(text[f"z:born.{f}"].startswith("| births") for f in ("steep", "drawn", "rife", "along"))


def test_what_the_flow_sends_beyond_the_grid_comes_back_as_a_drain(box):
    """back.p: the first term of the memory. It is what the given product does with the eddies -tau J that it has sent beyond the grid itself, and it takes enstrophy and energy from the
    resolved flow at the rates tau (k_c/k)^p |J_k|^2 and tau (k_c/k)^p |J_k|^2 / k^2, whatever the state: never the other way round."""
    m, eq, states = box
    x, ops, h = states[3], eq.ops, 0.05
    G, n = ops.fine, m.grid.nx
    z = np.zeros((2 * n, n + 1), np.complex128)
    z[ops.rows, : n // 2 + 1] = 4.0 * np.asarray(x) * m.grid.mask
    away = lambda w: G.fft((lambda psi: -G.ifft(G.dy(psi)) * G.ifft(G.dx(w)) + G.ifft(G.dx(psi)) * G.ifft(G.dy(w)))(G.inv_lap(w)))  # noqa: E731  u.grad w
    k2, twice = np.where(G.K2 > 0, G.K2, 1.0), np.where((np.arange(n + 1) == 0) | (np.arange(n + 1) == n), 1.0, 2.0)
    energy = lambda a, b: float((np.asarray(m.flat(jnp.asarray(a))) * np.asarray(m.flat(jnp.asarray(b))) * m.weight**2).sum())  # noqa: E731  of the wind, <a, a> / 2 = its half square
    K2 = np.where(m.grid.K2 > 0, m.grid.K2, 1.0)
    for p in (0.0, 2.0):
        share = np.where(ops.beyond > 0, ops.beyond, 1.0) ** p * (ops.beyond > 0)
        J0 = np.asarray(away(jnp.asarray(z)))
        out, hidden = np.asarray(ops.back(x, [(1.0, p)], h)) * m.grid.mask, 1e-2 * h  # the same effect as a difference of the product with and without the hidden eddies
        apart = (np.asarray(away(jnp.asarray(z - hidden * share * J0))) - np.asarray(away(jnp.asarray(z + hidden * share * J0)))) / 2e-2 * -1.0
        np.testing.assert_allclose(out, apart[ops.rows, : n // 2 + 1] * m.grid.mask / 4.0, atol=5e-3 * np.abs(out).max())
        sent = h * share * np.abs(J0) ** 2 * twice / (2 * n) ** 4  # the enstrophy that goes, wave by wave: twice the drain of half the mean square of the vorticity
        np.testing.assert_allclose([2 * energy(x, out), 2 * energy(x * K2, out)], [-(sent / k2).sum(), -sent.sum()], rtol=0.02)
    given, left = (np.asarray(eq.step(Q.Pair(x, x), P, law(eq, back_2=c)).x) for c in (0.0, 0.3))  # as a term of the equation: less enstrophy after a step
    assert energy(left * K2, left) < 0.99 * energy(given * K2, given)
    some = eq.without("back")  # for equations that have none of these terms: the rest is the same, and they are not worked out
    np.testing.assert_array_equal(np.asarray(some.step(Q.Pair(x, x), P, law(eq, back_2=0.3)).x), given)
    one, other = (np.asarray(q.step(Q.Pair(x, x), P, law(eq, visc_strain=0.1)).x) for q in (eq, some))
    np.testing.assert_allclose(one, other, atol=1e-6 * np.abs(one).max())


def test_the_judge_is_told_of_the_hidden_eddies_and_makes_good_half_a_step_at_a_time(box):
    """column(sent=True): the flow matching nets see the same products that back.p is made of. parts = 2: errors that were learnt for half a step are added in the middle of a step and at its end."""
    m, eq, states = box
    x, ops, g = states[7], eq.ops, m.grid
    told = np.asarray(m.column(x, sent=True)).T
    np.testing.assert_allclose(told[:-6], np.asarray(m.column(x)).T, atol=1e-4)
    S = float(jnp.sqrt((g.ifft(x) ** 2).mean()))
    for i, power in ((0, 0.0), (2, 2.0)):
        back = np.asarray(g.ifft(ops.back(x, [(1.0, power)], 1.0 / S))).ravel()
        np.testing.assert_allclose(told[-6 + i] + told[-5 + i], back, atol=2e-3 * np.abs(back).max())

    class Same:  # errors of half a step that are always the same
        relative = jnp.ones(m.shell.max() + 1)

        def increment(self, y, context, season, mean, noise, key, model, **_):
            return jnp.where(jnp.arange(y.size) == 5, 0.01, 0.0)

    judge = Kolmogorov(n=32, Re=300.0, dt=0.25 / 12, substeps=12)
    half = Kolmogorov(n=32, Re=300.0, dt=0.25 / 12, substeps=6)
    judge.residual, judge.parts = Same(), 2
    once = jax.tree.map(jnp.add, half.step(x, P), half.unflat(Same().increment(half.flat(x), *[None] * 6)))
    twice = jax.tree.map(jnp.add, half.step(once, P), half.unflat(Same().increment(half.flat(x), *[None] * 6)))
    np.testing.assert_allclose(np.asarray(judge.step(x, P)), np.asarray(twice), atol=2e-3)


def test_what_a_step_adds_is_scored_at_every_place(box):
    """A judge that draws from one equation gives its best score to that equation, and less to one that lays the same births out without the small waves that are there."""
    m, eq, states = box
    right, plain = law(eq, renew_8=1.0, born_steep=2.0, born_along=1.0), law(eq, renew_8=1.0)

    class Judge:
        def step(self, x, p, a=None, key=None):
            return eq.step(Q.Pair(x, x), p, right, key).x
    rows = np.arange(4, 260, 16)
    b = generate.births(Judge(), P, SimpleNamespace(states=states, context=None), rows, 6, jax.random.key(1), eq.ops.shape, batch=16, given=m)
    assert b.each and b.shape["vorticity"].shape == (16, 6, 32 * 32) and np.allclose(b.states, states[rows])

    @jax.jit
    def made(c, seed):
        one = lambda x, k: eq.ops.shape(eq.step(Q.Pair(x, x), P, c, k).x - m.step(x, P))  # noqa: E731
        return jax.vmap(lambda x, ks: jax.vmap(lambda k: one(x, k))(ks))(b.states, jax.random.split(jax.random.key(seed), (16, 6)))
    good, bad = generate.born_alike(b, made(right, 2)), generate.born_alike(b, made(plain, 2))
    assert all(abs(v - 1.0) < 0.05 for v in good.values()) and all(bad[k] < good[k] - 0.01 for k in good)
    by_state = [generate.in_place(b, made(c, 2)) for c in (right, plain)]  # the same state by state, for the error of a difference
    assert by_state[0].shape == (16,) and abs(by_state[0].mean() - 1.0) < 0.05 and by_state[1].mean() < by_state[0].mean() - 0.01


def test_a_column_can_be_told_of_the_cells_around_it(box):
    """What an eddy viscosity does at a point, which the point's own numbers do not tell, is foretold by nets that see the vorticity of the neighbouring cells."""
    m, eq, states = box
    alone, more = m.column(states[0]), m.column(states[0], reach=1)
    z = np.asarray(alone[:, 5]).reshape(32, 32)
    assert more.shape == (1024, 9 + 8) and np.allclose(more[:, :9], alone) and np.allclose(more[:, 9], np.roll(z, (-1, -1), (0, 1)).ravel(), atol=1e-4)
    c = law(eq, hyper_one=0.05)
    x, y = (np.asarray(jax.jit(jax.vmap(lambda s: m.flat(f(s))))(states)) for f in (lambda s: m.step(s, P), lambda s: eq.step(Q.Pair(s, s), P, c).x))
    found = {}
    for reach in (0, 2):
        res = Residual(m, ((0, 4), (5, 100)))
        report = res.fit(x, y - x, None, jax.random.key(0), m, patterns=32, state_patterns=8, columns=dict(steps=400, check=200, batch=1024, hidden=(48,), lr=3e-3), reach=reach)
        found[reach] = report["column_mean"]["looked_at"] / report["column_mean"]["without"]
    assert found[2] < 0.6 * found[0] and found[0] > 0.3, found
    with tempfile.TemporaryDirectory() as d:
        res.save(f"{d}/errors.npz")
        again = Residual.load(f"{d}/errors.npz")
    v = jnp.asarray(x[5])
    same = [r.increment(v, None, 1.0, jnp.ones(m.wavenumber.max() + 1), None, None, m) for r in (res, again)]
    assert again.reach == 2 and np.allclose(same[0], same[1])


def test_the_slow_part_is_a_running_mean(box):
    m, eq, states = box
    pairs = eq.pairs(states, m.step_time)
    assert float(jnp.abs(pairs.slow[200] - states[200]).mean()) > 0
    later = eq.step(jax.tree.map(lambda v: v[200], pairs), P).slow  # the model carries it on as the bank has it
    assert float(jnp.abs(later - pairs.slow[201]).max()) < 0.1 * float(jnp.abs(pairs.slow[201]).max())


def test_the_fit_finds_the_strengths_that_made_the_pairs(box):
    m, eq, states = box
    true = law(eq, hyper_one=0.02, grad2=0.8, renew_4=0.3)
    pairs = jax.tree.map(lambda v: v[20::4], eq.pairs(states, m.step_time))
    n = pairs.x.shape[0]
    nxt = jax.jit(jax.vmap(lambda s, k: eq.step(s, P, true, k).x))(pairs, jax.random.split(jax.random.key(3), n))
    small = Q.WithEquation(m, eq.ops, [t for t in eq.terms if t.name in ("z:grad2", "z:hyper.one", "z:visc.one", "z:renew.4", "z:renew.0")], eq.tau, eq.every)
    fit = Q.Fit(small, pairs, nxt, P, jax.random.key(4))
    name = lambda c: dict(zip(small.term_names, c))  # noqa: E731
    c = name(fit.strengths([small.term_names.index(k) for k in ("z:grad2", "z:hyper.one", "z:renew.4")]))
    assert abs(c["z:hyper.one"] - 0.02) < 0.004 and abs(c["z:grad2"] - 0.8) < 0.3 and abs(c["z:renew.4"] - 0.3) < 0.06
    right = fit.score(fit.strengths([small.term_names.index(k) for k in ("z:grad2", "z:hyper.one", "z:renew.4")]))
    wrong = fit.score(fit.strengths([small.term_names.index(k) for k in ("z:visc.one", "z:renew.0")]))
    assert right > wrong and right > 0


def test_a_term_that_holds_itself_back_is_read_where_it_does_its_best(box):
    m, eq, states = box
    one = Q.WithEquation(m, eq.ops, [t for t in eq.terms if t.name == "z:back.2"], eq.tau, eq.every)
    pairs = jax.tree.map(lambda v: v[20::12], eq.pairs(states, m.step_time))
    nxt = jax.jit(jax.vmap(lambda s: one.step(s, P, jnp.asarray([0.3])).x))(pairs)
    read = lambda again: float(Q.Fit(one, pairs, nxt, P, jax.random.key(4), again=again).strengths([0])[0])  # noqa: E731
    assert read(0) < 0.26 and abs(read(2) - 0.3) < 0.02


def test_the_generated_density_rewards_its_own_kind(box):
    m, eq, states = box
    apart = np.tile(np.exp(0.2 * np.arange(41))[:, None] * 1e-3, (1, m.shell.max() + 1))
    att = A.sized(local_bank(m, np.asarray(states), apart, 1, 6))
    assert set(att.ema) == {"energy", "geometry", "wave", "entropy", "scale"}
    att = att._replace(states=eq.pairs(states, m.step_time))
    noisy = law(eq, renew_0=0.4, hyper_one=0.01)
    dens = generate.density(eq, P, att, [20, 60, 100, 140], 12, 6, jax.random.key(5), a=noisy)
    assert dens.track.shape[:3] == (4, 7, 12) and (np.diff(np.asarray(dens.half).mean((0, 2))) > 0).all()  # it widens with time
    env = EnsembleEnv(eq, P, EnvConfig(horizon=6, clip=5.0, **DENSITY), None, 6)
    gen = generate.generated(att, dens)
    run = jax.jit(jax.vmap(lambda c, i: env.rollout(lambda q, o: q, c, jax.random.key(6), gen, i)[1]["r_track"].mean(), (None, 0)))
    own, none = (float(run(c, jnp.asarray([20, 60, 100, 140])).mean()) for c in (noisy, jnp.zeros(eq.n_terms)))
    assert own > 0.85 and own > none + 0.1


def test_a_renewal_with_another_power_follows_from_the_one_that_was_read(box):
    m, eq, states = box
    pairs = jax.tree.map(lambda v: v[20::8], eq.pairs(states, m.step_time))
    nxt = states[21::8][: pairs.x.shape[0]]
    pairs = jax.tree.map(lambda v: v[: nxt.shape[0]], pairs)
    part = lambda *names: Q.WithEquation(m, eq.ops, [t for t in eq.terms if t.name in names], eq.tau, eq.every)  # noqa: E731
    both, one = part("z:hyper.one", "z:renew.2", "z:renew.4"), part("z:hyper.one", "z:renew.2")
    direct = Q.Fit(both, pairs, nxt, P, jax.random.key(7))
    follow = Q.Fit(one, pairs, nxt, P, jax.random.key(7)).with_power(both, np.arange(direct.G), eq.ops.k_c)
    assert follow.eq is both and list(follow.order) == list(direct.order)
    high = np.arange(direct.G) >= 5
    assert np.allclose(follow.V[1][high] / direct.V[1][high], 1.0, atol=0.35)


def test_the_forms_of_the_births_are_terms_that_no_spectrum_tells(box):
    """They get what is known of them, leave the fit of the other terms alone and stay within what they can mean. A record from before they were
    terms is read as the same law."""
    m, eq, states = box
    ops = copy.copy(eq.ops)
    ops.able, ops.measured = lambda forms: ops, {"thin": 1.8, "lean": 0.6, "mean": 0.27}
    pairs = jax.tree.map(lambda v: v[20::16], eq.pairs(states, m.step_time))
    nxt = states[21::16][: pairs.x.shape[0]]
    plain = [t for t in Q.vocabulary(("z",)) if t.name in ("z:hyper.one", "z:renew.2")]
    one = Q.WithEquation(m, ops, plain, eq.tau, eq.every)
    both = Q.WithEquation(m, ops, plain + [t for t in Q.vocabulary(("z",), births=True) if t.name in ("z:born.thin", "z:born.lean", "z:birth.mean")], eq.tau, eq.every)
    fit = Q.Fit(one, jax.tree.map(lambda v: v[: nxt.shape[0]], pairs), nxt, P, jax.random.key(7))
    more = fit.with_power(both, np.arange(fit.G), eq.ops.k_c)
    c = more.strengths([0, 1, 2, 3, 4])
    np.testing.assert_allclose(c, np.r_[fit.strengths([0, 1]), 1.8, 0.6, 0.27], rtol=1e-6)  # nor do births on the zonal mean, which is no eddy
    np.testing.assert_allclose(more.score(c), fit.score(c[:2]), rtol=1e-6)
    np.testing.assert_allclose(both.legal(np.array([-1.0, 2.0, 3.0, 4.0, 5.0])), [-1.0, 2.0, 3.0, 1.0, 5.0])

    old = dict(terms=["z:birth.all", "z:die.8", "z:grad2"], strengths=[0.2, 1.4, 0.0], args=dict(thin=0.5, lean=0.6, memory=1.0))
    law = Q.recorded(old)
    assert law == {"z:birth.all": 0.2, "z:die.8": 1.4, "z:born.hold": 2.0 / 3.0, "z:born.memory": 1.0, "z:born.lean": 0.6, "z:born.thin": 2.0, "z:born.loose": 1.0}
    assert Q.recorded(dict(terms=list(law), strengths=list(law.values()), args=old["args"])) == law


def test_the_reward_of_an_interval_asks_for_the_rate_of_dying_and_being_born(box):
    m, eq, states = box
    apart = np.tile(np.exp(0.2 * np.arange(41))[:, None] * 1e-3, (1, m.shell.max() + 1))
    att = A.sized(local_bank(m, np.asarray(states), apart, 1, 6))._replace(states=eq.pairs(states, m.step_time))
    noisy = law(eq, renew_0=0.4, hyper_one=0.01)
    starts = jnp.asarray([20, 60, 100, 140])
    gen = generate.generated(att, generate.density(eq, P, att, starts, 12, 6, jax.random.key(5), a=noisy))
    env = EnsembleEnv(eq, P, EnvConfig(horizon=6, clip=5.0, marks=(0, 3), **DENSITY), None, 6)
    assert env._begins().tolist() == [0, 0, 0, 0, 3, 3, 3]
    at = lambda c, o: c[(jnp.round(o[-1] * (gen.growth.shape[0] - 1)) >= 3).astype(int)]  # noqa: E731  the strengths of two intervals
    run = jax.jit(jax.vmap(lambda c, i: env.rollout(at, c, jax.random.key(6), gen, i)[1], (None, 0)))
    zero = jnp.zeros(eq.n_terms)
    own, none, late = (run(jnp.stack(c), starts) for c in ((noisy, noisy), (zero, zero), (zero, noisy)))
    assert np.allclose(own["reward"], (own["r_given"] + own["r_inside"] + own["r_change"]) / 3, atol=1e-5)
    change = lambda i: np.asarray(i["r_change"]).mean(0)  # noqa: E731
    assert change(own)[:3].mean() > change(none)[:3].mean() + 0.1
    # what changes in the second interval alone is seen in the second interval alone
    assert np.allclose(change(late)[:3], change(none)[:3], atol=1e-5) and not np.allclose(change(late)[3:], change(none)[3:], atol=1e-3)


def test_the_strength_of_the_chaos_term_sways_about_its_constant(box):
    m, eq, states = box
    sway, n = Q.WithEquation(m, BoxOps(m, 3), eq.terms, tau=2.0, every=3, sway=(0.4, 1.0)), 512
    s0, c, k0, k1 = Q.Pair(states[7], states[7]), law(eq, kick_one=0.5), *(jax.random.split(jax.random.key(i), n) for i in (3, 4))
    first = jax.vmap(lambda k: sway.perturb(k, s0, 0.0))(k0)
    after = jax.vmap(lambda s, k: sway.step(s, P, c, k))(first, k1)
    a, b = np.asarray(first.sway)[:, 0], np.asarray(after.sway)[:, 0]
    assert abs(b.std() - 1.0) < 0.1 and abs(np.corrcoef(a, b)[0, 1] - np.exp(-0.25)) < 0.06  # its spread and its memory
    y, const = (np.asarray(jax.vmap(m.flat)(v)) * m.weight for v in (after.x, jax.vmap(lambda k: eq.step(s0, P, c, k).x)(k1)))
    off, same = (((v - v.mean(0)) ** 2).sum(1) for v in (y, const))
    assert abs(off.mean() / same.mean() - 1.0) < 0.15  # as much energy as before in the mean
    assert off.std() > 2.0 * same.std()  # and now more, now less


def test_free_runs_tell_who_stays_on_the_attractor(box):
    m, eq, states = box
    apart = np.tile(np.exp(0.2 * np.arange(41))[:, None] * 1e-3, (1, m.shell.max() + 1))
    att = A.sized(local_bank(m, np.asarray(states), apart, 1, 6))
    att = att._replace(states=eq.pairs(states, m.step_time))
    go, starts = generate.wanderer(eq, P, att), np.array([20, 90, 20, 90, 20, 90])
    none, dull, wild = law(eq), law(eq, visc_one=0.3), law(eq, grad2=-40.0)  # the box's own equation, a thick fluid, one that breaks
    feats, track = go(starts, 40, jax.random.key(3), np.repeat(np.stack([none, dull, wild]), 2, 0))
    r = np.asarray(on_attractor(generate.stays(att, feats, starts, skip=10))).reshape(3, 2).mean(1)
    assert track.shape[:2] == (6, 40) and r[0] > 0.8
    assert r[1] < r[0] - 0.1 and r[2] < 0.05


def test_a_second_look_changes_what_the_search_finds():
    """The first score likes term 0 best; the second look takes it away again from every structure that has it."""
    first = lambda masks, key: (np.asarray(masks) @ np.array([3.0, 1.0, 0.0]), np.asarray(masks).sum(1), np.zeros((len(masks), 3)), np.asarray(masks))  # noqa: E731
    seen = {}

    def again(archive):
        new = [s for s in sorted(archive, key=lambda s: -archive[s].score)[:3] if s not in seen]
        seen.update({s: archive[s].score for s in new})
        return {s: archive[s]._replace(score=archive[s].score - 5.0 * (0 in s)) for s in new}

    look = dict(rounds=2, children=4, train_steps=2, max_len=2, log=None, begin=[(0,), (1,)])
    best = lambda archive: max(archive, key=lambda s: archive[s].score)  # noqa: E731
    assert 0 in best(search(first, 3, jax.random.key(0), **look)[0])
    archive = search(first, 3, jax.random.key(0), **look, again=again)[0]
    assert best(archive) in seen and 1 in best(archive) and 0 not in best(archive)


def test_the_critic_finds_two_terms_that_help_only_together():
    """Seven terms; one helps alone, two only together (each alone costs), under the noise of a reward. The critic reads both from the scored
    structures, puts the two in at once, and the search that it teaches ends with all three."""
    from ncore.chaos.structure import Critic, Scored, value
    K, rng = 7, np.random.default_rng(0)
    worth = lambda s: 1.0 * (1 in s) + 1.2 * (3 in s and 5 in s) - 0.2 * (3 in s) - 0.2 * (5 in s) - 0.03 * len(s)  # noqa: E731
    seen = {tuple(np.nonzero(rng.random(K) < 0.4)[0].tolist()): None for _ in range(60)}
    archive = {s: Scored(worth(s) + 0.1 * rng.standard_normal(), 0.0, np.zeros(3), np.zeros(K)) for s in seen}
    critic = Critic(archive, K)
    a, b, c = critic.weights()
    assert b[1] > 0.7 and b[3] < 0.1 and c[3, 5] > 0.6 and np.abs(c[0]).max() < 0.4 and np.allclose(c, c.T)
    s, q = critic.masks([(1, 3, 5)])[0], critic.of[0]  # the weights give what the covariance of the scores gives
    i = int(np.argmax(q.belief))
    one, two, _ = q.priors[i]
    k = 9.0 + one**2 * q.S @ s + two**2 * (q.S @ s) * (q.S @ s - 1.0) / 2.0
    assert value(q._weights(i, q.y), s) == pytest.approx(k @ q.known[i] @ q.y)
    assert critic.climb((1,), (a, b, c), 5) == (1, 3, 5) and critic.climb((1,), (a, b, c), 1) == (1,)
    draws = np.array([value(critic.draw(rng), s) for _ in range(400)])  # they scatter about what is expected
    assert abs(draws.mean() - value((a, b, c), s)) < 0.1 * q.size + 0.05
    alone = Critic({(j,): Scored(worth((j,)), 0.0, np.zeros(3), np.zeros(K)) for j in range(K)}, K)
    pairs = np.array([alone.draw(rng)[2][3, 5] for _ in range(200)]) / alone.of[0].size
    assert pairs.std() > 0.3  # nothing is known about pairs yet: the draws try them
    # a second look at the best takes a little from all of them: to have been looked at twice is no merit
    best = sorted(archive, key=lambda s: -archive[s].score)[:8]
    twice = Critic({s: v._replace(score=v.score + 5.0, extra=5.0) if s in best else v for s, v in archive.items()}, K)
    np.testing.assert_allclose(twice.weights()[1], b, atol=0.05)
    noise = np.random.default_rng(1)

    def score(masks, key):
        r = np.array([worth(tuple(np.nonzero(m)[0])) for m in np.asarray(masks)]) + 0.1 * noise.standard_normal(len(masks))
        return r, r, np.zeros((len(r), 3)), np.zeros((len(r), K))

    archive, flow, history = search(score, K, jax.random.key(0), rounds=4, children=8, max_len=5, train_steps=100, log=None, begin=[(i,) for i in range(K)], critic=True)
    assert set((1, 3, 5)) <= set(max(archive, key=lambda s: archive[s].score))


def test_every_term_is_tried_once_and_a_search_goes_on():
    """Twenty terms, of which one that nothing points to is worth most: a short search leaves it out, and with ``every`` it cannot. A search that goes on scores nothing twice."""
    K, asked = 20, []

    def score(masks, key):
        asked.extend(tuple(np.nonzero(m)[0].tolist()) for m in np.asarray(masks))
        r = np.asarray(masks) @ np.where(np.arange(K) == 17, 5.0, np.where(np.arange(K) == 2, 1.0, -0.1))
        return r, r, np.zeros((len(r), 3)), np.asarray(masks)

    how = dict(children=4, train_steps=2, max_len=4, log=None)
    known, _, _ = search(score, K, jax.random.key(1), rounds=1, begin=[(2,)], **how)
    assert not any(17 in s for s in known)
    del asked[:]
    archive, _, history = search(score, K, jax.random.key(2), rounds=1, known=known, every=True, **how)
    assert {i for s in archive for i in s} == set(range(K)) and 17 in max(archive, key=lambda s: archive[s].score) and len(history) == 1
    assert set(known) <= set(archive) and not (set(asked) - {()}) & set(known)


def test_a_term_at_the_strength_nothing_gives_up_its_place():
    """Terms 0 and 1 are worth something, and the fit puts 2 and 3 at nothing: {0, 2, 3} at the limit of three terms is {0} with the same return and room for 1, at no run's cost."""
    from ncore.chaos.structure import Scored, _cut, _random_edit, bare
    K, price, asked = 6, 0.1, []

    def score(masks, key):
        m = np.asarray(masks)
        asked.extend(tuple(np.nonzero(q)[0].tolist()) for q in m)
        c = m * np.array([1.0, 1.0, 0.0, 0.0, -1.0, -1.0])
        ret = c.sum(1)
        return ret - price * m.sum(1), ret, np.zeros((len(m), 3)), c

    c = np.array([1.0, 0, 0, 0, 0, 0])
    short = bare({(0, 2, 3): Scored(1.0 - 3 * price, 1.0, np.zeros(3), c), (0, 2): Scored(0.9 - 2 * price, 0.9, np.zeros(3), 0.9 * c), (0, 1): Scored(0.0, 0.2, np.zeros(3), c + np.eye(K)[1])}, price)
    assert list(short) == [(0,)] and short[(0,)].ret == 1.0 and np.isclose(short[(0,)].score, 1.0 - price)  # the better of the two that are the same without them
    archive, _, _ = search(score, K, jax.random.key(3), rounds=2, children=6, max_len=3, train_steps=5, log=None, begin=[(0, 2, 3)], price=price)
    assert (0,) in archive and max(archive, key=lambda s: archive[s].score) == (0, 1)
    rng = np.random.default_rng(0)  # what is too long loses any term but the new one, not always the last of the vocabulary
    kept = [_cut(rng, (0, 1, 2, 5), 3, keep=(1,)) for _ in range(60)]
    assert all(len(s) == 3 and 1 in s for s in kept) and {5 in s for s in kept} == {True, False} and {0 in s for s in kept} == {True, False}
    assert all(len(_random_edit(rng, (0, 1, 5), K, 3)) <= 3 for _ in range(60))


def test_a_member_has_an_epsilon_of_its_own(box):
    """One factor of the mean 1 on the rate of all that dies and is born, kept for the whole run; what is no part of the chaos stays as it is."""
    m, _, states = box
    eq = Q.WithEquation(m, BoxOps(m, 3), Q.vocabulary(("z",)) + (Q.Term("die", "8", "e"), Q.Term("own", "chaos", "a")), tau=2.0, every=3)
    n, s = 512, Q.Pair(states[7], states[7])
    c = law(eq, renew_8=0.8, die_8=0.3, visc_strain=0.02, own_chaos=0.4)
    woken = jax.vmap(lambda k: eq.wake(k, s))(jax.random.split(jax.random.key(5), n))
    mine = np.asarray(jax.vmap(lambda o: eq.mine(c, o))(woken.own))
    at = {k: eq.term_names.index("z:" + k) for k in ("renew.8", "die.8", "visc.strain")}
    rate = mine[:, at["die.8"]] / 0.3
    assert abs(rate.mean() - 1.0) < 0.06 and abs(np.log(rate).std() - 0.4) < 0.04
    np.testing.assert_allclose(mine[:, at["renew.8"]] ** 2 / 0.64, rate, rtol=1e-4)  # the strength of a noise is the root of its rate
    np.testing.assert_allclose(mine[:, at["visc.strain"]], 0.02, rtol=1e-6)
    eq = Q.WithEquation(m, BoxOps(m, 3), Q.vocabulary(("z",)) + (Q.Term("own", "chaos", "a"),), tau=2.0, every=3)  # the box has no deaths by themselves
    one, c = jax.tree.map(lambda v: v[0], woken), law(eq, renew_8=0.8, visc_strain=0.02, own_chaos=0.4)
    mine = np.asarray(eq.mine(c, one.own))[None]
    after = eq.step(one, P, c, jax.random.key(6))
    np.testing.assert_allclose(after.own, one.own)
    same = eq.step(one, P, jnp.asarray(mine[0]).at[eq.owns["chaos"]].set(0.0), jax.random.key(6))
    np.testing.assert_allclose(after.x, same.x)
    assert "own" not in {t.kind for t in Q.vocabulary(("z",))} and "own" in {t.kind for t in Q.vocabulary(("z",), births=True)}


def test_the_eddies_beyond_the_boxs_grid_can_be_followed(box):
    """``Kolmogorov.follow``, the term ``beyond`` of the globe in stage 1: an equation that begins with the hidden eddies of a truth on that finer grid is this truth, and who only knows its seen
    eddies of the steps before finds the hidden ones."""
    m, _, states = box
    terms = Q.vocabulary(("z",)) + (Q.Term("beyond", "", "a"), Q.Term("beyond", "kept", "a"))
    eq = Q.WithEquation(m, BoxOps(m, 3), terms, tau=2.0, every=3)
    far = eq.following(48)
    low, fine = far.model, far.model.beyond
    x = states[0]
    assert m.beyond is None and m.lift(x) is x and fine.grid.nx == 48 and far.ops.m is fine
    X, Y = np.meshgrid(*(2.0 * np.pi * np.arange(n) / n for n in (32, 32)), indexing="ij")
    X2, Y2 = np.meshgrid(*(2.0 * np.pi * np.arange(n) / n for n in (48, 48)), indexing="ij")
    wave = lambda a, b: 1.5 * np.cos(3 * a - 2 * b) + 0.5 * np.sin(5 * b)  # noqa: E731
    np.testing.assert_allclose(low.lift(m.grid.fft(jnp.asarray(wave(X, Y), jnp.float32))), fine.grid.fft(jnp.asarray(wave(X2, Y2), jnp.float32)), atol=1e-2)
    np.testing.assert_allclose(low.resolved(low.lift(states[3])), states[3] * m.grid.mask, atol=1e-3)
    walk = jax.jit(lambda u, n: jax.lax.scan(lambda v, _: (lambda w: (w, w))(fine.step(v, P)), u, None, length=n), static_argnums=1)
    truth = walk(walk(low.lift(states[-1]), 24)[0], 60)[1]  # a run on the finer grid
    seen = jax.vmap(low.resolved)(truth)
    hidden = truth - jax.vmap(low.lift)(seen)
    assert float(jnp.abs(low.resolved(hidden[0])).max()) < 1e-3 * float(jnp.abs(seen[0]).max())
    low.unseen, low.begun = hidden[::6], hidden[40:42]
    c = law(eq, beyond=1.0, beyond_kept=1.0)
    s = far.open(Q.Pair(seen[41], seen[41], hidden=Q.begins(1)))  # its own hidden eddies are the second of ``begun``
    of = lambda v: np.asarray(m.flat(v)) * m.weight  # noqa: E731
    size = np.linalg.norm(of(seen[43]) - of(seen[41]))
    for t in (42, 43):
        s = far.step(s, P, c, jax.random.key(t))
        assert np.linalg.norm(of(s.x) - of(seen[t])) < 1e-3 * size
    bare = far.step(Q.Pair(seen[41], seen[41]), P, law(eq, beyond=1.0))  # without them the run begins with nothing there
    np.testing.assert_allclose(of(bare.x), of(low.resolved(fine.step(low.lift(seen[41]), P))), atol=1e-3 * size)
    assert np.linalg.norm(of(bare.x) - of(seen[42])) > 20.0 * np.linalg.norm(of(far.step(far.open(Q.Pair(seen[41], seen[41], hidden=Q.begins(1))), P, c).x) - of(seen[42]))
    e = lambda d: float(((np.asarray(fine.flat(d)) * fine.weight) ** 2).sum())  # noqa: E731
    found = low.told(seen[:13], m.step_time)
    assert float(jnp.abs(found[0]).max()) == 0.0 and e(found[12] - hidden[12]) < 0.05 * e(hidden[12] - hidden[40])  # three units of time tell nearly all of them
    np.testing.assert_allclose(low.step_with(seen[11], found[11], P)[1], found[12], atol=1e-3 * float(jnp.abs(found[12]).max()))
    g = generate.Generator(low, 1.0)  # the flow matching model does it in the same way (here one that knows no errors)
    one = g.step(g.wake(jax.random.key(0), Q.Pair(seen[41], seen[41], hidden=Q.begins(1))), P, None, jax.random.key(1))
    assert np.linalg.norm(of(one.x) - of(seen[42])) < 1e-3 * size
    mine = copy.copy(m)  # the errors of one step read the term beside the hidden eddies that the pairs know
    mine.unseen, mine.begun = low.unseen, hidden[20:36]
    few = Q.WithEquation(mine, BoxOps(mine, 3), [t for t in terms if t.name in ("z:hyper.one", "z:beyond", "z:beyond.kept")], tau=2.0, every=3)
    known, blind = (Q.Fit(few, Q.Pair(seen[20:36], seen[20:36], hidden=h), seen[21:37], P, jax.random.key(0), batch=16, beyond=48) for h in (jnp.arange(16), None))
    left = [1.0 - np.asarray(f.taken(f.strengths([few.beyond]), [(1, 99)])).ravel()[0] for f in (known, blind)]
    assert known.strengths([few.beyond])[few.beyond] == 1.0 and left[0] < 1e-3 < 0.1 * left[1]
    alone, beside = known.strengths([0]), known.strengths([0, few.beyond])  # a damping makes up for what the grid cuts off; beside the followed eddies, read where these end, there is nothing left for it
    assert few.term_names[0] == "z:hyper.one" and alone[0] > 2e-3 and abs(beside[0]) < 0.1 * alone[0] and known.score(beside) > known.score(alone) + 1.0
    others = jax.vmap(lambda k: low.renew(k, hidden[40], 0.5))(jax.random.split(jax.random.key(0), 200))
    np.testing.assert_allclose(low.renew(jax.random.key(0), hidden[40], 1.0), hidden[40], atol=1e-3)
    k = np.asarray(jnp.round(jnp.sqrt(fine.grid.K2)))
    mean, at = np.asarray(low.unseen.mean(0)), (k == 11) & (np.abs(np.asarray(hidden[40])) > 0)  # the first shell with waves of the finer grid alone
    goes = 0.5 ** ((np.sqrt(np.asarray(fine.grid.K2)) / low.grid.KX[low.grid.mask > 0].max()) ** A.RENEWED)
    np.testing.assert_allclose(np.asarray(others.mean(0))[at], (mean + goes * (np.asarray(hidden[40]) - mean))[at], atol=0.25 * np.abs(np.asarray(hidden)).max(0)[at].max())


def test_a_run_that_has_been_opened_can_be_opened_again():
    """Judges and equations open the same start one after the other: what a run holds beyond the grid by then does not hide which first waves are its own."""
    assert int(Q.begins()) == -1 and int(Q.begins(Q.begins(7))) == 7
    assert int(Q.begins((Q.begins(3), jnp.zeros((2, 4))))) == 3


def test_the_other_terms_stand_where_the_followed_grid_ends(box, tmp_path):
    """``WithEquation.whole``: what dies and is born at the end of a grid does so at the end of the finer one if that is where the equation ends, by the same law of k / k_c."""
    m, _, states = box
    terms = [t for t in Q.vocabulary(("z",)) if t.name in ("z:renew.8", "z:hyper.one")] + [Q.Term("beyond", "", "a")]
    eq = Q.WithEquation(m, BoxOps(m, 3), terms, tau=2.0, every=3)
    far, c = eq.following(48), law(eq, renew_8=0.8, beyond=1.0)
    fine = far.model.beyond
    X = jax.lax.scan(lambda v, _: (fine.step(v, P), None), far.model.lift(states[5]), None, length=12)[0]
    x = far.model.resolved(X)
    draws = lambda e, v: np.asarray(jax.vmap(lambda k: e.change(v, v, c, k))(jax.random.split(jax.random.key(0), 300)))  # noqa: E731
    share = []  # what a renewal at the end of a grid makes new of every wavenumber, beside what is there
    for e, v, g, n in ((eq, x, m, 32), (far, X, fine, 48)):
        d = draws(e, v)
        shell, on = np.round(np.sqrt(np.asarray(g.grid.K2))).astype(int), np.asarray(e.ops.eddies)
        by = lambda q: np.bincount(shell[on], np.asarray(q)[on], minlength=40)  # noqa: E731
        share.append((by((np.abs(d) ** 2).mean(0)) / np.maximum(by(np.abs(np.asarray(v)) ** 2), 1e-30)) / (2.0 * 0.64 * e.h * np.r_[np.asarray(e.ops.turn(v)), np.zeros(40)][:40]))
    assert share[0][10] == pytest.approx(1.0, rel=0.15) and share[1][16] == pytest.approx(1.0, rel=0.15)
    assert share[1][10] == pytest.approx((10 / 16) ** 8, rel=0.15) and share[1][8] < 0.03 * share[0][8]
    still = far.step(Q.Pair(x, x), P, 0.0 * c)  # a step ends on the seen grid, with the slow part of the flow there
    np.testing.assert_allclose(still.x, far.model.resolved(fine.step(far.model.lift(x), P)), atol=1e-3 * float(jnp.abs(x).max()))
    assert still.slow.shape == x.shape and 0.0 < float(jnp.abs(still.slow - x).max()) < float(jnp.abs(still.x - x).max())
    fit = Q.Fit(eq, Q.Pair(states[:12], states[:12]), states[1:13], P, jax.random.key(0), batch=12, beyond=48)
    fit.save(tmp_path / "fit.npz")
    same = Q.Fit.load(tmp_path / "fit.npz", eq)
    for structure in ((0, 1), (0, 1, eq.beyond)):
        a = fit.strengths(structure)
        np.testing.assert_allclose(same.strengths(structure), a, rtol=1e-6)
        assert same.score(a) == pytest.approx(fit.score(a), rel=1e-6)


def test_an_actor_is_worth_what_it_brings_to_its_ensemble(box):
    m, _, _ = box
    rng = np.random.default_rng(0)
    x, y, band = jnp.asarray(rng.normal(size=(5, 12)), jnp.float32), jnp.asarray(rng.normal(size=12), jnp.float32), jnp.asarray(np.repeat(np.eye(2), 6, 1), jnp.float32)
    c, s = credits(x, y, band), energy_score(x, y, band)[0]
    assert c.shape == (5, 2)
    moved = x.at[2].add(0.3 * jnp.asarray(rng.normal(size=12), jnp.float32))
    np.testing.assert_allclose((credits(moved, y, band) - c)[2] / 5, energy_score(moved, y, band)[0] - s, atol=1e-6)  # its own change is that of the ensemble
    twin = x.at[1].set(x[0])
    assert (credits(twin, y, band)[0] > c[0]).all()  # where another one is already it brings less (the smaller the better)


def test_actors_that_are_alike_are_an_ensemble_of_one_equation(box):
    m, eq, states = box
    apart = np.tile(np.exp(0.2 * np.arange(41))[:, None] * 1e-3, (1, m.shell.max() + 1))
    att = A.sized(local_bank(m, np.asarray(states), apart, 1, 6))._replace(states=eq.pairs(states, m.step_time))
    noisy, starts, keys = law(eq, renew_0=0.4, hyper_one=0.01), np.array([20, 60, 100, 140]), jax.random.split(jax.random.key(6), 4)
    gen = generate.generated(att, generate.density(eq, P, att, starts, 12, 6, jax.random.key(5), a=noisy))
    run = population.runner(eq, P, gen, 4, 6, (0, 3))
    loud, damped = law(eq, renew_0=1.6, hyper_one=0.01), law(eq, renew_0=0.4, hyper_one=0.3)
    arms = np.stack([np.tile(c, (4, 4, 1)) for c in (noisy, np.zeros(eq.n_terms), loud, damped, damped)])
    arms[4, :, 0] = noisy
    worth, ret, team = run(arms, keys, starts)
    env = EnsembleEnv(eq, P, EnvConfig(horizon=6, clip=5.0, marks=(0, 3), **DENSITY), None, 4)
    same = jax.jit(jax.vmap(lambda k, i: env.rollout(lambda q, o: q, noisy, k, gen, i)[2]))(keys, jnp.asarray(starts))
    np.testing.assert_allclose(ret[0], same, rtol=1e-4)
    assert worth.shape == (5, 4, 4, 3) and worth[0, ..., 1].mean() > worth[1, ..., 1].mean() + 0.1  # members that make no noise are all in one place
    assert team[0].mean() > team[1:3].mean(1).max() + 0.1  # the ensemble that is like the attractor's has the best score, one with less or more noise a lower one
    # among members that damp their eddies too much the one that does not is the better one by its balances, by the density and by what changes in it
    assert ((worth[4] - worth[3])[:, 0].mean(0) > 0.0).all()
    np.testing.assert_allclose(worth[4][:, 1:, 0], worth[3][:, 1:, 0], atol=1e-5)  # the balances of the others are their own


def script():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("find_equation", pathlib.Path(__file__).parents[1] / "scripts/chaos/find_equation.py")
    search = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    return search


def test_a_found_equation_stands_beside_others_with_its_strengths_by_interval(tmp_path):
    search, index = script(), {"renew.2": 0, "z:beyond": 1, "z:birth.4": 2}
    found = dict(terms=["renew.2", "z:beyond", "z:birth.4"], strengths=[0.5, 1.0, 0.0], args={},
                 epsilon={"by interval": dict(marks=[0, 1, 2], factor={"renew.2": [2.0, 1.0, 0.5]})})
    file = tmp_path / "equation.json"
    file.write_text(json.dumps(found))
    fixed, moving = (search.law_of(f"{file}{q}", index, None) for q in ("", "#epsilon"))
    np.testing.assert_allclose(fixed, [0.5, 1.0, 0.0])
    np.testing.assert_allclose(moving, [[1.0, 1.0, 0.0], [0.5, 1.0, 0.0], [0.25, 1.0, 0.0]])
    both = search.together([fixed, moving])
    assert both.shape == (2, 3, 3) and (both[0] == fixed).all() and search.together([fixed, fixed]).shape == (2, 3)


def test_a_search_keeps_what_it_is_told_to_give(monkeypatch):
    """The search of turn 46 on ERA5 ran without the learnt physics, because --finer silently put another value in the place of --given."""
    import sys
    search = script()

    def given(*more):
        monkeypatch.setattr(sys, "argv", ["find_equation.py", "globe", "--errors", "e.npz", "--out", "o", *more])
        return search.parsed(search.options()).given
    assert [given(), given("--finer", "f.npz"), given("--finer", "f.npz", "--given", "physics")] == ["season", "nothing", "physics"]
