"""The equation of the chaos effect: the vocabulary, the runner, the fit of the strengths and the generated attractor."""
import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos import attractor as A
from ncore.chaos import equation as Q
from ncore.chaos import generate, population
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig, credits, energy_score, on_attractor
from ncore.chaos.models.kolmogorov import BoxOps, KolmoParams, Kolmogorov, local_bank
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
    a = eq.ops.look(x)
    S = jnp.sqrt((a["ux"] - a["vy"]) ** 2 + (a["uy"] + a["vx"]) ** 2)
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
    assert "own" not in {t.kind for t in Q.vocabulary(("z",))} and Q.vocabulary(("z",), births=True)[-3].kind == "own"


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
