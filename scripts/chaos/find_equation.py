"""Find the equation of the chaos effect with reinforcement learning, on the attractor that flow matching generates.

    python scripts/chaos/find_equation.py box --truth FILE --errors FILE --out runs/chaos/equation_box

One turn of the loop, for the box of turbulence (stage 1: HydroGym's Kolmogorov flow on a grid too coarse for it) and for the
globe (stage 2: the primitive equations against ERA5):

    given       the equations P of the model, and its errors in one step, learnt from the truth by flow matching (``residual``)
    attractor   the model with the learnt errors generates it (``generate``): from every start a density that widens with time,
                and in the long run the region of the energy cycle, the waves' geometry, the scales and the entropy
    state       the equation as it stands (a set of terms, ``equation.vocabulary``) and which part of the reward it misses
    action      an edit: put a term in, take one out, change one for another. The policy is an Edit Flow (``editflow``)
    reward      ensembles run with the equation are judged by the attractor (``env.EnsembleEnv``), less a price per term. With
                ``--long`` the structures that seem to be the best also run free for weeks, and what they get there on the
                attractor counts as much as the forecast: a few days do not show that an equation leaves it later
    test        starts that nothing was learnt from, against the truth itself

The strengths of a structure's terms come from its fit to the errors of one step (``equation.Fit``) and are then tuned by the
cross-entropy method on the reward for the structures that are kept.
"""
import argparse
import copy
import datetime as dt
import itertools
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import equation as Q  # noqa: E402
from ncore.chaos import generate  # noqa: E402
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig, on_attractor  # noqa: E402
from ncore.chaos.spread import parts, spread  # noqa: E402
from ncore.chaos.structure import Critic, Scored, search  # noqa: E402

PARTS = ("r_given", "r_inside", "r_change")  # the balances of the given equations, inside the attractor, structures that die and are born
READ = ("r_track", "r_energy", "r_cycle", "r_scale", "r_geometry", "r_wave", "r_entropy")


class Problem:
    """The given equations with the vocabulary under them, the attractor that rewards and the one that tests."""
    book = {}  # closures with the constants of the literature, for the test: {name: {term: strength}}
    given = None  # box: the given equations, whose step is taken off before the shape of what is new is looked at (``shaped``)
    judge = None  # the flow matching model as it is run, if that is not simply ``generate.Generator(gen)``

    def __init__(self, eq, p, att, learn, test, fit, bands, a):
        self.eq, self.p, self.att, self.learn, self.test, self.fit, self.bands, self.a = eq, p, att, learn, test, fit, bands, a

    def runner(self, att, members, horizon, batch, judge=True):
        """``judge``: with the reward in intervals of time (against the generated attractor); without: the return of the test,
        in which the truth's own path is the judge (``EnvConfig.centred``)."""
        marks = tuple(m for m in self.a.marks if m < horizon) or (0,)
        cfg = EnvConfig(horizon=horizon, clip=5.0, marks=marks if judge else (), centred=not judge and self.a.around == "analysis", **DENSITY)
        J, T, ctx = len(marks), att.growth.shape[0] - 1, 0 if att.context is None else att.context.shape[-1]
        which = jnp.asarray(np.searchsorted(marks, np.arange(T + 1), side="right") - 1)

        def const(c, o):  # the strengths of the interval in which the next step lies; the last ones go on in a longer test
            return c[jnp.minimum(which[jnp.round(o[-1 - ctx] * T).astype(jnp.int32)], c.shape[0] - 1)]

        each = max(1, batch // parts())

        def flown(eq):
            env = EnsembleEnv(eq, self.p, cfg, None, members)

            def one(q):
                c, k, i = q
                _, info, ret = env.rollout(const, c, k, att, i)
                return ret, info

            return spread(lambda c, k, i: jax.lax.map(one, (c, k, i), batch_size=each))

        f, beyond, some = self.either(flown), self.eq.beyond, 2

        def run(coeffs, keys, starts):
            """``coeffs [B, K]``, or ``[B, J, K]`` for strengths that change from interval to interval; ``starts [E]``: the returns
            ``[B, E]`` and the per-step numbers ``{name: [B, E, H, ..]}``."""
            coeffs = np.asarray(coeffs)
            if coeffs.ndim == 2:
                coeffs = np.repeat(coeffs[:, None], J, 1)
            B, E = len(coeffs), len(starts)
            shape = lambda v: np.asarray(v).reshape((-1, E) + v.shape[1:])  # noqa: E731

            def go(side, rows):
                c, again = jnp.repeat(jnp.asarray(coeffs[rows], jnp.float32), E, 0), jnp.tile(jnp.arange(E), len(rows))
                ret, info = f(side)(c, keys[again], jnp.asarray(starts, jnp.int32)[again])
                return shape(ret), {k: shape(v) for k, v in info.items()}

            if beyond is None:
                return go(self.kind(coeffs), np.arange(B))
            out, kinds = [None] * B, [self.kind(c) for c in coeffs]  # several models, each always for ``some`` equations at once, so that it is compiled once
            for side in sorted(set(kinds)):
                rows = np.flatnonzero([k == side for k in kinds])
                for b in range(0, len(rows), some):
                    mine = rows[b:b + some]
                    ret, info = go(side, np.resize(mine, some))
                    for j, row in enumerate(mine):
                        out[row] = (ret[j], {k: v[j] for k, v in info.items()})
            return np.stack([v for v, _ in out]), {k: np.stack([v[k] for _, v in out]) for k in out[0][1]}

        return run

    def kind(self, c):
        """What a model must work out for the strengths ``c``: the waves beyond the grid (the term ``beyond`` has a core of its own), and the terms ``back.p``, for which every step reads the
        equations on the finer grid. Only with ``beyond`` in the vocabulary: else one model does for all."""
        if self.eq.beyond is None:
            return False, True
        some = lambda on: bool(np.any(np.asarray(c)[..., on]))  # noqa: E731
        return some(self.eq.beyond), some([i for i, t in enumerate(self.eq.terms) if t.kind == "back"])

    def either(self, make):
        """``make(eq)`` for the equations of one ``kind``, made when it is first asked for."""
        made = {}

        def f(kind):
            if kind not in made:
                eq = self.eq.following(self.a.beyond) if kind[0] else self.eq
                made[kind] = make(eq if kind[1] else eq.without("back"))
            return made[kind]

        return f


def path(fit, n_terms, max_len, least=1e-3):
    """The equations that the errors of one step ask for, term by term: always the term that makes the next steps of the truth
    most likely (``Fit.score``). It costs no run of the model, so the search begins at these and not from chance: what a
    policy with a few dozen trials among 2^26 structures does not happen to try, it cannot find."""
    out, s, best = [], (), -np.inf
    while len(s) < max_len:
        new = {k: tuple(sorted(s + (k,))) for k in range(n_terms) if k not in s}
        like = {k: fit.score(fit.strengths(v)) for k, v in new.items()}
        like = {k: v for k, v in like.items() if np.isfinite(v)}
        k = max(like, key=like.get)
        if s and like[k] < best + least:
            break
        s, best = new[k], like[k]
        out.append((s, best))
    return out


def far_starts(learn, cut, a):
    """Where the free runs of ``lasting`` begin."""
    return np.linspace(int(np.min(learn)), cut - a.long - 2, a.long_starts).astype(int)


def lasting(pb, a):
    """``f(coeffs [B, K])``: the reward per step ``[B]`` that free runs of ``a.long`` steps get from the attractor's regions after the
    first ``a.long_skip``, and the share ``[B]`` of the runs that have not been lost at the end. Two equations at a time."""
    go = generate.wanderer(pb.eq, pb.p, pb.att)
    far = far_starts(pb.learn, int(a.share * pb.att.track.shape[0]), a)
    size = 5.0 * np.sqrt((np.asarray(pb.att.track) ** 2).mean())

    def f(coeffs, seed=0, some=2):
        out = []
        for b in range(0, len(coeffs), some):
            c = np.zeros((some, pb.eq.n_terms), np.float32)  # always the same shape, so that it is compiled once
            c[: len(coeffs[b:b + some])] = coeffs[b:b + some]
            i = np.tile(far, some)
            feats, track = go(i, a.long, jax.random.key(100 + seed + b), np.repeat(c, len(far), 0))
            left = np.sqrt((np.where(np.isfinite(track[:, -1]), track[:, -1], 1e9) ** 2).mean(-1)) < size
            out.append(np.stack([on_attractor(generate.stays(pb.att, feats, i, a.long_skip)), left]).reshape(2, some, -1).mean(-1))
        return np.concatenate(out, 1)[:, : len(coeffs)]

    return f


def tune(run, fit_c, learn, rng, a, seed, say=None):
    """The cross-entropy method over the strengths of one structure, begun at its fit: every strength times exp(x)."""
    on = np.nonzero(fit_c)[0]
    mu, sd = np.zeros(len(on)), np.full(len(on), a.sigma)
    for g in range(a.tune):
        x = mu + sd * rng.normal(size=(a.population, len(on)))
        x[0] = mu
        c = np.tile(fit_c, (a.population, 1))
        c[:, on] *= np.exp(np.clip(x, -2.5, 2.5))
        starts = rng.choice(learn, a.episodes, replace=False)
        fit = run(c, jax.random.split(jax.random.key(1000 * seed + g), a.episodes), starts)[0].mean(1)
        order = np.argsort(-fit)[: a.population // 3]
        w = np.log(len(order) + 0.5) - np.log(np.arange(1, len(order) + 1))
        w /= w.sum()
        old, mu = mu, w @ x[order]
        sd = np.sqrt(w @ (x[order] - old) ** 2 + (0.1 * a.sigma) ** 2)
        if say is not None:
            say(f"  tune {g}: at the mean {fit[0]:.3f} best {fit.max():.3f} factors {np.exp(mu).round(2)}")
    c = fit_c.copy()
    c[on] *= np.exp(np.clip(mu, -2.5, 2.5))
    return c


def march(run, coeff, chaos, learn, rng, a, seed, split=True, say=None):
    """epsilon(t): a factor for every interval of time and every one of the chaos terms (the mask ``chaos [K]``), so that the
    equation may change with time not in its strength alone but also in which term carries it. ``[J, K]`` strengths out.

    The cross-entropy method over the factors. With ``split`` every factor is judged by the reward of its own interval and
    of the later ones, each half as heavy as the one before it: what an interval did cannot be seen in the reward of the
    intervals before it, which is noise to it. Without: all of them by the return of the whole episode."""
    marks = [m for m in a.marks if m < a.horizon]
    J, ic = len(marks), np.nonzero(chaos)[0]
    mu, sd = np.zeros((J, len(ic))), np.full((J, len(ic)), a.sigma)
    part = np.searchsorted(marks, np.arange(a.horizon), side="right") - 1
    heavy = np.array([[0.5 ** (i - j) if i >= j else 0.0 for i in range(J)] for j in range(J)]) if split else np.ones((J, J))
    path = []
    for g in range(a.march):
        x = mu + sd * rng.normal(size=(a.population,) + mu.shape)
        x[0] = mu
        c = np.repeat(np.tile(coeff, (a.population, 1))[:, None], J, 1)
        c[..., ic] *= np.exp(np.clip(x, -2.5, 2.5))
        starts = rng.choice(learn, a.episodes, replace=False)
        ret, info = run(c, jax.random.split(jax.random.key(5000 * seed + g), a.episodes), starts)
        by = np.stack([info["reward"][:, :, part == j].sum(2).mean(1) for j in range(J)], 1)  # [P, J]
        credit = by @ heavy.T
        n = a.population // 3
        w = np.log(n + 0.5) - np.log(np.arange(1, n + 1))
        w /= w.sum()
        for j in range(J):
            best = x[np.argsort(-credit[:, j])[:n], j]
            old, mu[j] = mu[j].copy(), w @ best
            sd[j] = np.sqrt(w @ (best - old) ** 2 + (0.1 * a.sigma) ** 2)
        path.append(mu.copy())
        if say is not None:
            say(f"  epsilon(t) {'by interval' if split else 'by the whole return'} {g}: return {ret.mean(1)[0]:.3f} best {ret.mean(1).max():.3f} factors {np.exp(mu).round(2).T.tolist()}")
    c = np.repeat(coeff[None], J, 0)
    c[:, ic] *= np.exp(np.clip(mu, -2.5, 2.5))
    return c, np.array(path)


def summary(ret, info, first, marks, members):
    """What is written down of one equation's runs on the starts of the test: ``ret [E]``, ``info {name: [E, H, ..]}`` and the
    returns ``first [E]`` of the given equations alone on the same starts with the same noise."""
    ret, info = np.asarray(ret), {k: np.asarray(v) for k, v in info.items()}
    H, d = info["w"].shape[1], ret - np.asarray(first)
    spread, err = (np.sqrt((info[k] ** 2).mean(0)) for k in ("spread_b", "mean_err_b"))
    return dict(ret=float(ret.mean()), gain=float(d.mean()), gain_se=float(d.std(ddof=1) / np.sqrt(len(d))), alive=float(info["alive"][:, -1].mean()),
                score=info["score_b"].mean((0, 1)).round(4).tolist(), score_end=info["score_b"][:, -1].mean(0).round(4).tolist(),
                spread_over_error=(spread * np.sqrt(1 + 1 / members) / np.maximum(err, 1e-9))[[0, H // 2, H - 1]].round(2).tolist(),
                dying=rates(info["spread_b"], marks, H), by_step=info["score_b"].mean(0).round(4).tolist(),
                each=ret.round(3).tolist(), score_each=info["score_b"].mean(1).round(5).tolist(), late_each=info["score_b"][:, H // 2:].mean(1).round(5).tolist(),
                **{k: round(float(info[k].mean()), 3) for k in READ if k in info})


def shaped(pb, a, run):
    """``run`` with a reward whose third part, the structures that die and are born, is half how much of them there is (``r_change``, which the
    forecast shows) and half what they look like when they are born (``generate.born_alike``)."""
    eq, b = pb.eq, pb.births
    now = jax.vmap(lambda i: generate._params(pb.p, pb.att, i))(jnp.asarray(b.rows))
    starts = jax.vmap(lambda x, i: Q.Pair(x, x, hidden=i))(b.states, jnp.broadcast_to(Q.begins(b.begins), (len(b.rows),)))
    keys = jax.random.split(jax.random.key(17), (len(b.rows), a.born_draws))

    def looking(eq):
        def made(s, p, c, k):  # the globe: what is born beside a state; the box: all that the equation adds to the given ones in a step
            if pb.given is None:
                return eq.ops.shape(eq.newborn(s, p, c, k))
            plain = pb.given.step(s.x, p)
            return eq.ops.shape(jax.tree.map(jnp.subtract, eq.step(eq.open(s), p, c, k).x, plain))

        return jax.jit(lambda c: jax.lax.map(lambda q: jax.vmap(lambda k: made(q[0], q[1], c, k))(q[2]), (starts, now, keys), batch_size=8))

    either = pb.either(looking)
    look = lambda c: either(pb.kind(c))(c)  # noqa: E731

    def f(c, keys, starts):
        ret, info = run(c, keys, starts)
        c = np.asarray(c)
        some = lambda q: np.any(q[eq.random]) or pb.given is not None  # noqa: E731
        kinds = [generate.born_alike(b, look(jnp.asarray(q, jnp.float32))) if some(q) else dict.fromkeys(b.shape, 0.0) for q in (c if c.ndim == 2 else c.mean(1))]
        r = np.array([np.mean(list(q.values())) for q in kinds])[:, None, None]
        half = 0.5 * (r - info["r_change"]) * info["alive"]  # [B, E, H]
        return ret + half.sum(-1) / 3.0, {**info, "r_change": info["r_change"] + half, "reward": info["reward"] + half / 3.0, "kinds": kinds}

    return f


def voted(pb, a, run, begin, say, least: float = 1e-3):
    """``run`` with the parts of the reward weighed by how sure they are. What a term does to the shape of the births is seen at once in what a step adds at every place, and hardly in the forecasts
    of a few starts, whose chance is ten times as large; in the plain sum of the parts the chance of the forecasts decides. So every part has a vote in units of its own error: the
    standard error, over the starts (over the states), of its difference between nearly equal equations, those of ``begin`` with strengths some per cent apart. A part that hardly has an error
    (the balances of the box) would outvote the others with differences that mean nothing, so none is taken to be surer than ``least``, a thousandth of its range. The return is the sum of the
    votes over the square root of their number: 1 is about one standard error of the whole."""
    eq, b = pb.eq, pb.births
    shape = getattr(eq.ops, "everywhere", eq.ops.shape)
    now = jax.vmap(lambda i: generate._params(pb.p, pb.att, i))(jnp.asarray(b.rows))
    keys_b = jax.random.split(jax.random.key(17), (len(b.rows), a.born_draws))
    each = max(1, 8 // parts())
    plain = spread(lambda x, p: jax.lax.map(lambda q: pb.given.step(*q), (x, p), batch_size=each))(b.states, now)
    less = lambda u, v: jax.tree.map(jnp.subtract, u, v)  # noqa: E731
    opened = lambda eq, x, i: eq.open(Q.Pair(x, x, hidden=i))  # noqa: E731
    steps = pb.either(lambda eq: spread(lambda x, y, p, ks, c, i: jax.lax.map(lambda q: jax.vmap(lambda k: shape(less(eq.step(opened(eq, q[0], q[5]), q[2], q[4], k).x, q[1])))(q[3]), (x, y, p, ks, c, i), batch_size=each)))
    which = jnp.broadcast_to(Q.begins(b.begins), (len(b.rows),))
    look = lambda c: steps(pb.kind(c))(b.states, plain, now, keys_b, jnp.tile(c, (len(b.rows), 1)), which)  # noqa: E731

    def seen(c, keys, starts):
        ret, info = run(c, keys, starts)
        c = np.asarray(c)
        by = np.stack([np.nan_to_num(info[k]).mean(-1) for k in PARTS])  # [3, B, E]
        place = np.stack([generate.in_place(b, look(jnp.asarray(q, jnp.float32))) for q in (c if c.ndim == 2 else c.mean(1))])  # [B, n]
        return by, place, info

    if a.units:
        se = np.array(a.units)
    else:
        say("the units of the votes are measured beside", {n: round(float(v), 3) for n, v in zip(eq.term_names, begin) if v})
        rng = np.random.default_rng(5)
        near = np.tile(begin, (9, 1))
        near[1:] *= np.where(eq.form, 1.0, np.exp(0.07 * rng.normal(size=(8, eq.n_terms))))
        starts = np.sort(rng.choice(pb.learn, a.episodes, replace=False))
        by, place, _ = seen(near.astype(np.float32), jax.random.split(jax.random.key(23), len(starts)), starts)
        error = lambda v: float(np.sqrt(np.mean([(q - v[0]).var(ddof=1) for q in v[1:]]) / v.shape[1]))  # noqa: E731
        se = np.array([error(v) for v in by] + [error(place)])
    if not se.max() > 0:
        raise ValueError(f"the equation that sets the votes' units runs away: {dict(zip(eq.term_names, np.round(begin, 3).tolist()))}")
    w = 1.0 / np.hypot(se, least) / np.sqrt(len(se))
    say("the error of a difference between nearly equal equations, part by part:", dict(zip(PARTS + ("in place",), se.round(5).tolist())))

    def f(c, keys, starts):
        by, place, info = seen(c, keys, starts)
        ret = np.einsum("k,kbe->be", w[:3], by) + w[3] * place.mean(1)[:, None]
        return ret, {**info, "place": place.mean(1), "votes": np.concatenate([by.mean(-1), place.mean(1)[None]]) * w[:, None]}

    return f


def table(run, laws, starts, a, members, seed=7, first=None):
    """Every equation on the same starts with the same noise: return, its gain over the first (or over the returns ``first``), scores by
    scale, parts."""
    names = list(laws)
    ret, info = run(together(laws.values()), jax.random.split(jax.random.key(seed), len(starts)), starts)
    return {n: summary(ret[i], {k: v[i] for k, v in info.items()}, ret[0] if first is None else np.asarray(first), a.marks, members) for i, n in enumerate(names)}


def together(laws):
    """``[B, K]``, or ``[B, J, K]`` if the strengths of one of them change from interval to interval."""
    laws = [np.asarray(v) for v in laws]
    J = max([len(v) for v in laws if v.ndim == 2], default=0)
    return np.stack([np.repeat(v[None], J, 0) if J and v.ndim == 1 else v for v in laws])


def versus(res, one, other):
    """The energy score of ``one`` beside that of ``other`` by scale, start by start, in per cent of the other's (less is better),
    with the standard error: the yardstick that says whether a change is kept."""
    u, v = np.array(res[one]["score_each"]), np.array(res[other]["score_each"])
    d, m = u - v, v.mean(0)
    return (100 * d.mean(0) / m).round(1).tolist(), (100 * d.std(0, ddof=1) / np.sqrt(len(d)) / m).round(1).tolist()


def rates(spread_b, marks, horizon):
    """How fast structures die and are born, from interval to interval: the rate a of Lorenz's law dE/dt = a E (1 - E) per step
    and scale, with E the distance of two members in units of two unrelated states. ``spread_b [starts, H, B]``. The first
    interval begins at the first step: what comes before it is the size of the start's perturbation."""
    E = np.clip(np.sqrt(2.0 * (np.asarray(spread_b, np.float64) ** 2).mean(0)), 1e-4, 0.97)
    L, edge = np.log(E / (1.0 - E)), [1] + [m for m in marks if 1 < m < horizon] + [horizon]
    return dict(edges=edge, rate=[((L[v - 1] - L[u - 1]) / (v - u)).round(3).tolist() for u, v in zip(edge, edge[1:])], distance=E.round(3).tolist())


def weakest(res: dict, w=(0.35, 0.30, 0.35)) -> list:
    """The first step of the loop: where an equation loses its reward, the largest loss first (per step, of 1)."""
    parts = {"energy cycle": w[0] / 2 * (1 - res["r_cycle"]), "cascade through the scales": w[0] / 2 * (1 - res["r_scale"]), "geometry": w[1] * (1 - res["r_geometry"]),
             "short-term attractor": w[2] / 2 * (1 - res["r_track"]), "waves": w[2] / 4 * (1 - res["r_wave"]), "entropy": w[2] / 4 * (1 - res["r_entropy"])}
    return sorted(((k, round(float(v), 4)) for k, v in parts.items()), key=lambda q: -q[1])


def box(a, say):
    """Stage 1: HydroGym's Kolmogorov flow; the truth on a fine grid, the given equations on a coarse one."""
    from ncore.chaos.models.kolmogorov import LOCAL_BANDS, BoxOps, KolmoParams, Kolmogorov, local_bank
    from ncore.chaos.residual import Residual
    unit = 0.25
    f = np.load(a.truth)
    S, apart = f["states"], f["apart"]
    core, gen = (Kolmogorov(n=32, Re=300.0, dt=unit / 12, substeps=12 * a.stride) for _ in range(2))
    gen.residual, gen.parts, p = Residual.load(a.errors), a.parts, KolmoParams()
    truth = A.sized(local_bank(core, S, apart, a.stride, a.horizon))
    gen.band = core.band
    eq = Q.WithEquation(core, BoxOps(core, a.every), Q.vocabulary(("z",)) + ((Q.Term("beyond", "", "a"), Q.Term("beyond", "kept", "a")) if a.beyond else ()), a.tau, a.every)
    pairs = eq.pairs(jnp.asarray(S), unit)
    n, cut = len(truth.track), int(a.share * len(truth.track))
    judge, begun = generate.Generator(gen), truth
    if a.beyond:  # what every state has beyond the grid is not read from the finer truth: the seen eddies of the steps before it tell
        low = copy.copy(core)
        low.follow(a.beyond)
        core.begun = gen.begun = jax.jit(lambda s: low.told(s, unit, p))(S)
        core.unseen = gen.unseen = core.begun[np.linspace(16, int(a.share * len(S)) - 1, 256).astype(int)]
        pairs = pairs._replace(hidden=jnp.arange(len(S), dtype=jnp.int32))
        say(f"the eddies beyond the grid of {len(S)} states, as the steps before them tell")
        if a.judge_keeps:
            gen.follow(a.beyond)
            judge, begun = generate.Generator(gen, a.judge_keeps), truth._replace(states=jax.tree.map(lambda v: v[::a.stride], pairs))
    idx = np.arange(8, int(a.share * len(S)) - a.stride, a.pair_every)
    kept = pathlib.Path(a.out) / "fit.npz"
    if kept.exists():
        fit = Q.Fit.load(kept, eq)
    else:
        fit = Q.Fit(eq, jax.tree.map(lambda v: v[idx], pairs), jnp.asarray(S[idx + a.stride]), p, jax.random.key(1), beyond=a.beyond)
        fit.save(kept)
    say("errors of one step read by every term")
    starts = np.unique(np.linspace(2, cut - a.horizon - 2, a.starts).astype(int))
    far = np.linspace(2, cut - a.wander - 2, a.wanderers).astype(int)
    made = pathlib.Path(a.out) / f"attractor_{a.starts}x{a.draws}x{a.horizon}_{a.wanderers}x{a.wander}.npz"
    if made.exists():  # generated once, read afterwards
        d = np.load(made)
        dens = generate.Density(*(jnp.asarray(d[k]) for k in generate.Density._fields))
        feats = {k[2:]: d[k] for k in d.files if k.startswith("f_")}
    else:
        dens = generate.density(judge, p, begun, starts, a.draws, a.horizon, jax.random.key(2))
        feats, _ = generate.wander(judge, p, begun, far, a.wander, jax.random.key(3))
        np.savez(made, **{k: np.asarray(v) for k, v in dens._asdict().items()}, **{"f_" + k: np.asarray(v) for k, v in feats.items()})
    say(f"the density of {len(starts)} starts, {a.draws} members, {a.horizon} steps; {a.wanderers} free runs of {a.wander} steps")
    states = jax.tree.map(lambda v: v[::a.stride], pairs)
    truth = truth._replace(states=states)
    att = generate.generated(truth, dens, feats, far, skip=20)
    mean = {b: (np.nanmean(v[:, 20:].reshape(-1, v.shape[-1]), 0) - np.asarray(truth.obs_mu[b])) / np.asarray(truth.obs_sd[b]) for b, v in feats.items()}
    say("the generated attractor beside the truth's: offset of the means in spreads", {b: v.round(2).tolist() for b, v in mean.items()})
    known = {"nothing": [], "Smagorinsky": ["visc.strain"], "gradient stress": ["grad2"], "gradient stress 4": ["grad2", "grad4"], "hyperviscosity": ["hyper.one"]}
    pb = Problem(eq, p, att, starts, np.linspace(cut + 2, n - a.horizon - 2, a.test_starts).astype(int), fit, LOCAL_BANDS, a)
    if a.born:
        rows = np.linspace(14, cut - 4, a.born).astype(int)
        pb.given, pb.births = core, generate.births(judge if a.judge_keeps else gen, p, begun if a.judge_keeps else truth._replace(states=states.x), rows, a.born_of, jax.random.key(4), eq.ops.shape,
                                                    batch=32, given=core)
        if a.beyond:
            pb.births = pb.births._replace(begins=np.asarray(states.hidden)[rows])
        say(f"what the attractor adds to the given equations in a step at {a.born} states, {a.born_of} draws")
    pb.book = {"Smagorinsky, 0.17": {"visc.strain": 0.17**2}, "gradient stress, 1/12": {"grad2": 1 / 12}}
    return pb, truth, known, gen


# the globe's vocabulary: what a run of a day per term and pair can pay for
GLOBE = ("grad2", "visc.strain", "visc.fast[s]", "hyper.one", "adv[ff]", "adv[fs]", "adv[sf]", "fric[m]", "fric[e]", "fric[f]", "renew.0", "renew.2", "renew.4", "kick.strain")
FOLLOW = ("renew.8", "birth.all", "birth.0", "birth.2", "birth.4", "birth.8", "die.0", "die.2", "die.4", "die.8",
          "born.memory", "born.thin", "born.loose", "born.lean", "born.hold", "born.pace", "born.even", "born.free", "born.rise", "born.late", "born.bound", "born.steep", "born.drawn", "own.physics", "own.chaos", "birth.mean")  # read from the renewal with the same or the next lower power (``Fit.with_power``)


def globe(a, say):
    """Stage 2: the primitive equations over the real mountains; the truth is ERA5. What the equations miss in the same way every
    year (the season's part of the learnt errors) is given; the equation that is looked for is of the rest."""
    from ncore.chaos import tasks
    from ncore.chaos.models.earth import TRACK_BANDS, GlobeOps
    t = tasks.make("earth", data=a.data, residual=a.errors)
    gen, p, truth = t.model, t.p_model, A.sized(t.attractor)
    n = len(truth.track)
    cut = int(a.share * n)
    say(f"ERA5: {n} days, {cut} of them to learn from")
    if a.finer:  # a world without missing physics: the same equations on a finer grid are the truth, and all that they do beyond the coarse one is looked for
        from ncore.chaos.finer import in_place
        truth, (rows, after), begun = in_place(truth, gen, a.finer)
        say(f"from {len(rows)} of these days the finer grid's next day, from {len(begun)} of the unseen ones its path")
    core = copy.copy(gen)
    core.residual, core.given, core.physics = None, None if a.given == "nothing" else gen.residual, a.given == "physics"
    say("beside the primitive equations stands", {"nothing": "nothing", "season": "the error that comes back every year", "physics": "the learnt physics N(x)"}[a.given])
    if a.finer:  # the judge may stand on another core than the equation; beside the learnt physics it is theirs
        core.cut(0.0 if a.given == "nothing" else gen.residual.drain)
        core.beyond = None
    known_days = a.unseen and len(a.unseen) > 1 and pathlib.Path(a.unseen[1]).is_dir()  # the hidden waves of every day of ERA5: each run begins with its own
    if a.unseen:
        core.hold(*(a.unseen[:1] if known_days else a.unseen))
    judge = generate.Generator(gen)
    if a.judge_keeps:  # its errors were learnt from days that began with their own hidden waves: it keeps them too
        gen.hold(a.unseen[0])
        gen.follow(gen.residual.follow, gen.residual.drain)
        judge = generate.Generator(gen, a.judge_keeps)
    truth = truth._replace(eps=a.start_error * truth.eps)
    learnt = lambda: (jax.tree.map(lambda v: v[:cut], truth.states), truth.context[:cut])  # noqa: E731
    pick = lambda names: tuple(v for v in Q.vocabulary(("z", "T"), second=False, births=True) if v.name[2:] in names and v.name[2:] not in a.without and v.name != "T:fric[m]")  # noqa: E731
    GLOBE_ = GLOBE + (("back.2",) if a.finer else ()) + (("beyond",) if a.beyond else ()) + (("beyond.kept",) if a.unseen else ())
    terms = pick(GLOBE_)
    eq = Q.WithEquation(core, GlobeOps(core, a.every), terms, a.tau * core.day, a.every)
    eq.ops.births(a.depth, a.balanced, a.kin, a.waves, learnt)
    pairs = eq.pairs(truth.states, core.day)
    # the numbers of a state by variable and total wavenumber; divergence and surface pressure follow the other two
    L, K = int(core.wavenumber.max()) + 1, len(core.sigma)
    kind = np.select([core.part < K, (core.part >= 2 * K) & (core.part < 3 * K)], [0, 1], 2)
    group = np.where(kind < 2, kind * L + core.wavenumber, 2 * L)
    bands = [(k * L + max(lo, 1), k * L + min(hi, L - 1)) for k in (0, 1) for lo, hi in TRACK_BANDS]
    idx = np.unique(np.linspace(12, cut - 3, a.pairs).astype(int))  # the days whose error every term reads
    later = jax.tree.map(lambda v: v[jnp.minimum(idx + 1, n - 1)], truth.states)
    starts = np.unique(np.linspace(12, cut - a.horizon - 2, a.starts).astype(int))
    H = a.test_horizon or a.horizon
    first, last = a.test_span or (cut + 2, n - H - 2)
    test = np.linspace(first, last, a.test_starts).astype(int)
    beside = np.linspace(14, cut - 4, a.born).astype(int)  # the states at which the reward looks at a single step
    if a.finer:
        row = np.unique(np.linspace(0, np.searchsorted(rows, cut) - 1, a.pairs).astype(int))
        idx, later = rows[row], jax.tree.map(lambda v: v[row], after)
        starts, test = rows[np.unique(np.linspace(0, np.searchsorted(rows, cut - a.horizon - 2) - 1, a.starts).astype(int))], begun[: a.test_starts]
        beside = rows[np.linspace(0, np.searchsorted(rows, cut) - 1, a.born).astype(int)]
    begun = truth
    if known_days:
        from ncore.chaos.finer import held
        own = np.unique(np.concatenate([idx, starts, test, beside]))
        low = copy.copy(core)
        low.follow(a.beyond)
        core.begun = gen.begun = held(low, a.unseen[1], own + dt.date.fromisoformat(a.bank).toordinal())
        pairs = pairs._replace(hidden=jnp.full(n, -1, jnp.int32).at[own].set(jnp.arange(len(own))))
        begun = truth._replace(states=pairs)
        say(f"the waves beyond the grid of the {len(own)} days with which runs begin")
    kept = pathlib.Path(a.out) / "fit.npz"
    if kept.exists():
        fit = Q.Fit.load(kept, eq)
    else:
        fit = Q.Fit(eq, jax.tree.map(lambda v: v[idx], pairs), later, p, jax.random.key(1), eps=0.02, batch=8, group=group,
                    context=truth.context[idx], log=say, noise_pairs=24, skip=(0, L, 2 * L), share=a.share_fit, beyond=a.beyond)
        fit.save(kept)
    say("errors of one step read by every term")
    if a.stop_after_fit:
        sys.exit()
    terms = pick(GLOBE_ + FOLLOW + (("birth.heat",) if core.rain is not None else ()))  # the heat of the rain needs its law (scripts/chaos/rain.py)
    eq = Q.WithEquation(core, GlobeOps(core, a.every), terms, a.tau * core.day, a.every)
    eq.ops.births(a.depth, a.balanced, a.kin, a.waves, learnt)
    fit = fit.with_power(eq, np.r_[np.arange(L), np.arange(L), 0], float(L - 1), None if eq.ops.usual is None else np.r_[np.tile(np.asarray(eq.ops.usual[1])[:L], 2), 1.0])
    if a.yesterday:  # known at every start: what the day before it has brought that nothing had foretold
        rows = np.unique(np.concatenate([starts, test, np.linspace(12, cut - a.wander - 2, a.wanderers).astype(int), far_starts(starts, cut, a)]))
        pairs = pairs._replace(last=jnp.zeros((n, core.weight.size), jnp.float32).at[rows].set(gen.residual.yesterday(core, p, truth.states, truth.context, rows)))
        eq.lasts, begun = gen.residual.memory, truth._replace(states=pairs)
        say(f"what the day before {len(rows)} starts has brought")
    f = pathlib.Path(a.out) / "density.npz"
    if f.exists():
        d = np.load(f)
        starts = d["starts"]
        dens = generate.Density(jnp.asarray(d["track"]), jnp.asarray(d["half"]), jnp.full(n, -1, jnp.int32).at[starts].set(jnp.arange(len(starts))), jnp.asarray(starts))
    else:
        dens = generate.density(judge, p, begun, starts, a.draws, a.horizon, jax.random.key(2), batch=2)
        np.savez(f, track=np.asarray(dens.track), half=np.asarray(dens.half), starts=starts)
    say(f"the density of {len(starts)} starts, {dens.track.shape[2]} members, {a.horizon} days")
    runs = pathlib.Path(a.wandered or pathlib.Path(a.out) / "free_runs.npz")
    if not runs.exists() and not a.finer:  # the climate of the flow matching model: long runs from days of the learning years
        first = np.linspace(12, cut - a.wander - 2, a.wanderers).astype(int)
        feats, _ = generate.wander(judge, p, begun, first, a.wander, jax.random.key(3))
        np.savez(runs, starts=first, **{f"f_{k}": np.swapaxes(v, 0, 1).astype(np.float32) for k, v in feats.items()})
        say(f"{a.wanderers} free runs of {a.wander} days")
    feats = first = None  # of the finer grid's world only the days after ERA5's are looked at, which are still where ERA5 is
    if not a.finer:
        w = np.load(runs)  # features without the season's march, as ``generate.wander`` gives them
        feats, first = {k[2:]: np.swapaxes(w[k], 0, 1) for k in w.files if k.startswith("f_")}, w["starts"]
    made = None
    if a.born:
        f = pathlib.Path(a.births or pathlib.Path(a.out) / "births.npz")
        shape = eq.ops.everywhere if a.finer else eq.ops.shape
        if not f.exists():
            made = generate.births(judge if a.judge_keeps else gen, p, begun if a.judge_keeps else truth, beside, a.born_of, jax.random.key(4), shape,
                                   given=core if a.finer else None)
            np.savez(f, rows=made.rows, **{f"s_{k}": v for k, v in made.shape.items()}, **{f"u_{k}": v for k, v in made.unit.items()}, **{f"h_{k}": v for k, v in made.half.items()},
                     **{f"x_{i}": np.asarray(v) for i, v in enumerate(jax.tree.leaves(made.states))})
        w = np.load(f)
        of = lambda q: {k[2:]: w[k] for k in w.files if k.startswith(q)}  # noqa: E731
        x = jax.tree.unflatten(jax.tree.structure(jax.tree.map(lambda v: v[0], truth.states)), [jnp.asarray(w[f"x_{i}"]) for i in range(len(of("x_")))])
        made = generate.Births(x, w["rows"], of("s_"), of("u_"), {k: float(v) for k, v in of("h_").items()}, bool(a.finer), np.asarray(pairs.hidden)[w["rows"]] if known_days else None)
        say(f"what the attractor gives birth to at {len(made.rows)} states, {a.born_of} draws")
    truth = truth._replace(states=pairs)
    att = generate.generated(truth, dens, feats, first, skip=30)
    known, book = {"nothing": []}, {}
    if a.stage1:  # what the box has found, for both fields of the globe: its terms with strengths read here, and as it stands
        found = json.load(open(a.stage1))
        names = {v.name for v in terms}
        c1 = dict(zip([q.split(":", 1)[1] for q in found["terms"]], found["strengths"]))
        known["the box's terms"] = [f"{q}:{x}" for q in ("z", "T") for x in found["structure"] if f"{q}:{x}" in names]
        book["the box's equation as it is"] = {x: c1[x.split(":", 1)[1]] for x in known["the box's terms"]}
        say("the box's equation on the globe:", book)
    known["hyperviscosity"] = ["z:hyper.one", "T:hyper.one"]
    pb = Problem(eq, p, att, starts, test, fit, bands, a)
    pb.book, pb.births, pb.given, pb.judge = book, made, core if a.finer else None, judge
    return pb, truth, known, gen


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("where", choices=("box", "globe"))
    ap.add_argument("--truth", help="box: the truth's run (scripts/chaos/law.py --truth)")
    ap.add_argument("--errors", help="the errors of a step as flow matching has learnt them")
    ap.add_argument("--parts", type=int, default=1, help="box: in how many parts of a step the flow matching model makes good its errors: 2 if --errors were learnt for half a step (law.py --strides 1)")
    ap.add_argument("--out", default="runs/chaos/equation")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--share", type=float, default=0.8)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--test-horizon", type=int, default=0, help="0: as --horizon")
    ap.add_argument("--pair-every", type=int, default=5)
    ap.add_argument("--starts", type=int, default=48)
    ap.add_argument("--draws", type=int, default=12, help="members of the generated density")
    ap.add_argument("--wanderers", type=int, default=16)
    ap.add_argument("--wander", type=int, default=150)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--children", type=int, default=16)
    ap.add_argument("--penalty", type=float, default=0.03, help="the price of a term, in units of the return")
    ap.add_argument("--max-terms", type=int, default=6)
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--tune", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.4)
    ap.add_argument("--every-term", action="store_true", help="before the last round the best equation is given, one at a time, each term of the vocabulary that no equation has had so far")
    ap.add_argument("--go-on", metavar="FILE", help="equation.json of an earlier search with the same settings: its scored equations are the beginning of this one (give its --units too, so that scores can be compared)")
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--prune", action="store_true", help="a scored equation with terms at the strength nothing also counts as the one without them, which leaves room for others below --max-terms")
    ap.add_argument("--long", type=int, default=0, help="the best structures of every round also run free for so many steps, and their reward on the attractor counts as much as the forecast's")
    ap.add_argument("--long-skip", type=int, default=20, help="the first steps of the free runs, which do not count")
    ap.add_argument("--long-starts", type=int, default=4)
    ap.add_argument("--long-top", type=int, default=4, help="how many of the best structures must have run free before the search goes on")
    ap.add_argument("--marks", type=int, nargs="*", default=None, help="the steps at which the intervals of time begin (box: 0 3 6 9, globe: 0 1 2 4 7)")
    ap.add_argument("--march", type=int, default=4, help="generations for epsilon(t), the factor of the chaos terms in every interval")
    ap.add_argument("--structure", nargs="*", help="no search: these equations are the finalists (terms joined by +)")
    ap.add_argument("--begin", nargs="*", default=[], help="equations that are scored before the search, beside the known ones")
    ap.add_argument("--born", type=int, default=0, help="at so many states the reward also looks at the shape of what is born (generate.born_alike): fluxes, energies, layers; box: of all that is added to the given equations in a step")
    ap.add_argument("--born-of", type=int, default=6, help="draws of the flow matching model at every one of these states")
    ap.add_argument("--born-draws", type=int, default=4, help="draws of an equation at every one of these states")
    ap.add_argument("--votes", action="store_true", help="box, and globe with --finer, with --born: the parts of the reward are weighed by how sure they are, measured beside the first equation of --begin; --penalty is then in standard errors")
    ap.add_argument("--births", help="globe: what the attractor gives birth to (births.npz in --out if not given; made if it is not there)")
    ap.add_argument("--critic", action="store_true", help="the policy learns from a critic of all the scored equations that knows pairs of terms (structure.Critic)")
    ap.add_argument("--any-of", nargs="*", default=[], help="begin with the equations of --begin and every combination of these terms added to them, and with none of the known ones "
                    "(--rounds 0: a complete table of what each of the terms is worth, alone and with the others)")
    ap.add_argument("--held", nargs="*", default=[], help="term=strength: terms whose strengths are known from an earlier search and are not asked of the fit")
    ap.add_argument("--tries", nargs="*", default=["1:1"], help="the strengths at which every structure is judged, as factors on those of the fit: deterministic:random. The best counts")
    ap.add_argument("--path", action="store_true", help="begin the search also at the equations that the errors of one step ask for, term by term")
    ap.add_argument("--compare", action="store_true", help="learn epsilon(t) also by the return of the whole episode, to see what the intervals are worth")
    ap.add_argument("--test-starts", type=int, default=48)
    ap.add_argument("--around", choices=("analysis", "truth"), default="analysis", help="the test: what the members of an ensemble are scattered about at the start (EnvConfig.centred)")
    ap.add_argument("--start-error", type=float, help="globe: how far the members of an ensemble are scattered at the start, beside the error of an analysis (1; with --finer 0.1, because the finer "
                    "grid begins with the same waves and nothing but the hidden ones sets it apart)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="globe: ERA5 (scripts/chaos/era5_fetch.py)")
    ap.add_argument("--wandered", help="globe: the free runs of the flow matching model (free_runs.npz in --out if not given; made if it is not there)")
    ap.add_argument("--stage1", help="globe: equation.json of the box, where the search begins")
    ap.add_argument("--finer", metavar="FILE", help="globe: the truth is not ERA5 but the same primitive equations on a finer grid, begun from ERA5's days (scripts/chaos/finer.py): a world without missing "
                    "physics, in which the effect of the chaos stands alone. The --errors are then those of the finer grid's days, and --given is nothing if it is not named")
    ap.add_argument("--beyond", metavar="GRID", default="", help="puts a term into the vocabulary that has an equation of its own, the waves beyond the grid followed on this finer one (z:beyond; globe: T31, "
                    "Earth.follow; box: 48, Kolmogorov.follow, with beyond.kept: what a run begins with there is told by the steps before it)")
    ap.add_argument("--unseen", nargs="+", metavar="FILE", help="globe, with --beyond: what days of ERA5 hold on the waves beyond the grid (scripts/chaos/finer.py hidden); the term beyond.kept is then among the "
                    "options: a run begins with such waves and keeps them from step to step. Then, where they are known, what the days themselves held with which the runs begin: a file of the same kind, or the "
                    "directory of scripts/chaos/finer.py states")
    ap.add_argument("--judge-keeps", type=float, help="globe, with --unseen: the --errors were learnt from days that began with their own waves beyond the grid (finer.py forecasts), so the flow matching model "
                    "has them too, and keeps this share of those at the edge of the grid from day to day (.77 is ERA5's, Earth.renew). Box, with --beyond: the same of errors of law.py --follow")
    ap.add_argument("--bank", default="2010-01-02", help="globe, with --unseen: the day of the bank's first state")
    ap.add_argument("--given", choices=("season", "physics", "nothing"), help="globe: what stands beside the primitive equations: the errors that come back every year, or also "
                    "the part of the errors that the state of the air foretells (P + N, as in NeuralGCM)")
    ap.add_argument("--depth", type=float, nargs=2, default=(0.0, 0.0), metavar=("z", "T"), help="globe: over which depth, in sigma, the random eddies of the vorticity and "
                    "of the temperature stay alike (GlobeOps.eddies); 0: one eddy for the whole column")
    ap.add_argument("--balanced", action="store_true", help="globe: eddies that die or are born take the temperature and the surface pressure with them that belong to "
                    "their wind (GlobeOps.carry)")
    ap.add_argument("--kin", action="store_true", help="globe: newborn eddies are random mixtures of the living ones of the same wavenumber (GlobeOps.born)")
    ap.add_argument("--waves", type=float, help="globe: newborn eddies are the living waves with new phases, alike at latitudes closer than this many degrees (GlobeOps.rephased)")
    ap.add_argument("--yesterday", action="store_true", help="globe: every run begins with the error that the day before its start has brought, as far as the errors remember "
                    "(Residual.yesterday; the errors must have a memory: learn_errors.py --remember)")
    ap.add_argument("--pairs", type=int, default=112, help="globe: days whose error is read by every term")
    ap.add_argument("--without", nargs="*", default=[], help="globe: births and their forms that the search does without (names without the field): every term of the vocabulary costs time in every run")
    ap.add_argument("--stop-after-fit", action="store_true")
    ap.add_argument("--share-fit", metavar="DIR", help="globe: a new directory, with which several processes with the same options and --stop-after-fit read the errors of one step together")
    ap.add_argument("--only-test", nargs="*", help="no search: test the known equations and these (terms joined by +; hyper.one=0.015+renew.8=0.5 for strengths other than those of the fit; equation.json for what a search has found, equation.json#epsilon with its strengths by interval)")
    ap.add_argument("--test-span", type=int, nargs=2, metavar=("FIRST", "LAST"), help="globe: days between which the test begins (the last fifth, which nothing was "
                    "learnt from, if not given); for a choice that must not see the test, days of the pairs that ``learn_errors.py`` only looked at")
    ap.add_argument("--units", type=float, nargs=4, metavar="SE", help="with --votes: the standard errors of the parts as an earlier search has measured them; with --only-test: score the "
                    "equations as that search does")
    ap.add_argument("--brief", action="store_true", help="test only the given equations and what was found; with --only-test: only on the days that nothing was learnt from")
    ap.add_argument("--no-flow", action="store_true", help="do not test the flow matching model once more")
    ap.add_argument("--known", nargs="*", help="with --only-test: which of the known equations beside the given one alone (all if not given)")
    return ap


def episodes(pb, a):
    """The noise and the starts of the search, a fixed set, large enough not to be learnt by heart; and the generator that has chosen them."""
    rng = np.random.default_rng(a.seed)
    return rng, jax.random.split(jax.random.key(a.seed + 5), a.episodes), np.sort(rng.choice(pb.learn, a.episodes, replace=False))


def parsed(ap):
    a = ap.parse_args()
    a.marks = tuple(a.marks if a.marks is not None else {"box": (0, 3, 6, 9), "globe": (0, 1, 2, 4, 7)}[a.where])
    a.given = a.given or ("nothing" if a.finer else "season")  # what the command line says of it always holds
    if a.start_error is None:
        a.start_error = 0.1 if a.finer else 1.0
    return a


def main():
    a = parsed(options())
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    pb, truth, known, gen = {"box": box, "globe": globe}[a.where](a, say)
    eq, names = pb.eq, pb.eq.term_names
    short = [n.split(":", 1)[1] if len(eq.fields) == 1 else n for n in names]
    index = {n: i for i, n in enumerate(short)}
    if a.only_test is not None:  # the equations of the literature and a few of ours, without a search
        laws = {k: (pb.fit.strengths([index[x] for x in v]) if v else np.zeros(eq.n_terms)) for k, v in known.items() if a.known is None or k in ("nothing", *a.known)}
        for q in a.only_test:
            laws[q] = law_of(q.split("@")[0], index, pb.fit)
        for k, c in ((k, c if c.ndim == 1 else c.mean(0)) for k, c in laws.items()):
            say(f"{k:28s} {({short[i]: round(float(c[i]), 4) for i in np.nonzero(c)[0]})}  one step: takes off {np.round(pb.fit.taken(c, pb.bands), 3)}  likelihood {pb.fit.score(c):.3f}")
        if a.votes and a.units:  # as a search with these options scores them: the same starts, noise and units
            ret, info = voted(pb, a, pb.runner(pb.att, a.members, a.horizon, a.batch), None, say)(together(laws.values()), *episodes(pb, a)[1:])
            least = min(len(laws) - 1, len(laws) - len(a.only_test))  # the first of those that were asked for
            for i, (k, c) in enumerate(laws.items()):
                d = ret[i] - ret[least]
                say(f"{k:28s} score {ret[i].mean() - a.penalty * np.count_nonzero(c.any(0) if c.ndim == 2 else c):.2f} (return {ret[i].mean():.2f}, beside {list(laws)[least]} "
                    f"{d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f}); its votes {np.round(info['votes'][:, i], 1).tolist()}")
        res = judge_all(pb, truth, gen, laws, a, say)
        json.dump(dict(args=vars(a), laws={k: v.tolist() for k, v in laws.items()}, terms=names, test=res), open(out / "known.json", "w"), indent=1)
        if a.brief:
            return
        run = pb.runner(pb.att, a.members, a.horizon, a.batch)
        starts = np.asarray(pb.learn)[:: max(1, len(pb.learn) // 24)][:24]
        laws = {k: v for k, v in laws.items() if "@" not in k}
        ret, info = run(together(laws.values()), jax.random.split(jax.random.key(11), len(starts)), starts)
        for i, k in enumerate(laws):
            d = ret[i] - ret[0]
            say(f"on the generated attractor  {k:28s} return {ret[i].mean():.3f}  gain {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  track {info['r_track'][i].mean():.3f}")
        return
    run = pb.runner(pb.att, a.members, a.horizon, a.batch)
    if a.votes:
        run = voted(pb, a, run, pb.fit.strengths([index[x] for x in a.begin[0].split("+")]), say)
    elif a.born:
        run = shaped(pb, a, run)
    rng, keys, look = episodes(pb, a)

    smooth = np.array([v.kind in ("hyper", "die") for v in eq.terms])
    held = {index[k]: float(v) for k, v in (q.split("=") for q in a.held)} | ({} if eq.beyond is None else {eq.beyond: 1.0})

    def fitted(s):  # a negative strength for the smallest scales' damping, which the regression may ask for, has no solution
        c = pb.fit.strengths(s) if s else np.zeros(eq.n_terms)
        for i in set(s) & set(held):
            c[i] = held[i]
        return np.where(smooth, np.maximum(c, 0.0), c)

    tries = np.array([[float(v) for v in q.split(":")] for q in a.tries])
    tries = np.where(eq.random[None], tries[:, 1:], tries[:, :1])  # [F, K] the factors on the strengths of the fit; forms, and strengths that are held, stay as they are
    tries[:, list(held)] = 1.0
    if a.votes:
        tries[:, eq.form] = 1.0

    def score(masks, key):
        """A structure is worth what it is worth at the best of a few strengths. The strengths of the fit are right for one
        step; a noise that grows with the gradients it makes is then too strong for many, and a structure judged by them
        alone is thrown away for its strength and not for its terms."""
        structs = [tuple(np.nonzero(m)[0]) for m in np.asarray(masks)]
        c = (tries[:, None] * np.stack([fitted(s) for s in structs])[None]).astype(np.float32)  # [F, B, K]
        ret, info = run(c.reshape(-1, eq.n_terms), keys, look)
        ret = np.where(np.isfinite(ret), ret, 0.0).mean(1).reshape(c.shape[:2])
        best, row = ret.argmax(0), np.arange(len(structs))
        parts = 1.0 - np.stack([np.nan_to_num(info[k]).mean((1, 2)).reshape(c.shape[:2])[best, row] for k in PARTS], 1)
        return ret[best, row] - a.penalty * np.array([len(s) for s in structs]), ret[best, row], parts, c[best, row]

    free, stay = lasting(pb, a) if a.long else None, {}

    def again(archive):
        """The structures that seem to be the best run free, until all of the best have done it. What such a run is worth beside that of the
        given equations alone is added to the score, at the weight of a whole forecast."""
        out = {}
        while True:
            now = {**archive, **out}
            new = [s for s in [()] + sorted(now, key=lambda s: -now[s].score)[: a.long_top] if s not in stay]
            if not new:
                return out
            new = list(dict.fromkeys(new))
            for s, v, e in zip(new, *free(np.stack([archive[s].strengths for s in new]))):
                stay[s] = (float(v), float(e))
                more = a.horizon * (stay[s][0] - stay[()][0])
                out[s] = archive[s]._replace(score=archive[s].score + more, extra=more)
                say(f"  free runs: on the attractor {v:.3f}, not lost {e:.2f}; score {archive[s].score:.3f} -> {out[s].score:.3f}  {[short[i] for i in s]}")

    asked = [q.split("+") + [x for x, on in zip(a.any_of, some) if on] for q in a.begin for some in itertools.product((False, True), repeat=len(a.any_of))]
    begin = [tuple(sorted(index[x] for x in v)) for v in ([] if a.any_of else list(known.values())) + asked if v]
    if a.path:
        steps = path(pb.fit, eq.n_terms, a.max_terms)
        say("asked for by the errors of one step:", *[f"\n        {[short[i] for i in s]} likelihood {v:.3f}" for s, v in steps])
        begin += [s for s, _ in steps if s not in begin]
    if a.structure:
        asked = [tuple(sorted(index[x] for x in q.split("+"))) for q in a.structure]
        begin = sorted(set(begin + asked))
    noise = 1.0 if a.votes else 0.1  # the standard error of a score
    before = None
    if a.go_on:
        r = json.load(open(a.go_on))
        before = {tuple(sorted(index[x] for x in v["structure"])): Scored(v["score"], v["ret"], np.array(v.get("parts") or [0.0] * len(PARTS)),
                                                                         np.array([v["strengths"].get(x, 0.0) for x in short])) for v in r["archive"]}
        say(f"goes on from the {len(before)} structures of {a.go_on}")
    archive, flow, history = search(score, eq.n_terms, jax.random.key(a.seed), rounds=0 if a.structure else a.rounds, children=a.children, max_len=a.max_terms, names=short, log=say,
                                    begin=begin, again=again if a.long else None, critic=a.critic, noise=noise, known=before, every=a.every_term, price=a.penalty if a.prune else None)
    if a.critic:  # what it has learnt about the terms of the best equations, and about their pairs
        judge = Critic(archive, eq.n_terms, noise)
        _, one, two = judge.weights()
        seen = np.array([sum(i in s for s in archive) for i in range(eq.n_terms)])
        order = [i for i in np.argsort(-one) if seen[i] > 1]
        say("the critic, terms:", {short[i]: (round(float(one[i]), 3), int(seen[i])) for i in order})
        i, j = np.unravel_index(np.argsort(-np.abs(np.triu(two, 1)), axis=None)[:12], two.shape)
        say("the critic, pairs:", {f"{short[u]} & {short[v]}": round(float(two[u, v]), 3) for u, v in zip(i, j)})
    if a.structure:
        top = asked
    elif a.critic:  # the best of those that have run free, between their own noisy scores and what the critic foretells of them
        worth = judge.worth()
        top = sorted((s for s in archive if s in stay or not a.long), key=lambda s: -worth[s])[: a.finalists]
        say(f"the critic (trusted {judge.trust:.2f}) chooses:", *[f"\n        {worth[s]:.3f} (scored {archive[s].score:.3f})  {[short[i] for i in s]}" for s in top])
    else:
        top = sorted(archive, key=lambda s: -archive[s].score)[: a.finalists]
    say("best structures:", *[f"\n        {archive[s].score:.3f} (return {archive[s].ret:.3f})  {[short[i] for i in s]}" for s in sorted(archive, key=lambda s: -archive[s].score)[:8]])
    found = {}
    for j, s in enumerate(top):
        c = tune(run, archive[s].strengths, pb.learn, rng, a, j + 1, say)
        found[s] = c
    judge = np.sort(rng.choice(pb.learn, min(24, len(pb.learn)), replace=False))
    both = eq.legal(np.stack([v for s in top for v in (archive[s].strengths, found[s])]))
    ret = run(both, jax.random.split(jax.random.key(99), len(judge)), judge)[0].mean(1) - a.penalty * np.repeat([len(s) for s in top], 2)
    if a.long:
        r, end = free(both, 1000)
        for i in range(len(both)):
            say(f"  {'tuned' if i % 2 else 'as fitted'} {[short[j] for j in top[i // 2]]}: forecast {ret[i]:.3f}, free runs {r[i]:.3f}, not lost {end[i]:.2f}")
        ret = ret + a.horizon * r
    b = int(np.argmax(ret))
    best, coeff = top[b // 2], both[b]
    say("the equation:", {short[i]: round(float(coeff[i]), 4) for i in best})
    text = "dx/dt = P(x) " + " ".join(eq.terms[i].text.format(c=f"{coeff[i]:.3g}") for i in best)
    say(text)
    # ---- epsilon(t): the strength of the terms that let structures die and be born, interval by interval
    chaos, in_time, paths = eq.random & (coeff != 0), {}, {}
    if chaos.any() and len(a.marks) > 1 and a.march:
        for split in ((True, False) if a.compare else (True,)):
            in_time[split], paths[split] = march(run, coeff, chaos, pb.learn, np.random.default_rng(a.seed + 1), a, 77, split, say)
    # ---- the test: starts that nothing was learnt from, against the truth itself
    laws = {k: (pb.fit.strengths([index[x] for x in v]) if v else np.zeros(eq.n_terms)) for k, v in known.items()}
    offline = max(archive, key=lambda s: pb.fit.score(fitted(s)) if s else -1e9)
    laws["best fit of one step"] = fitted(offline)
    laws["found, strengths of the fit"] = fitted(best)
    laws["found"] = coeff
    quiet = coeff.copy()
    quiet[eq.random] = 0.0
    laws["found, without its noise"] = quiet
    for split, c in in_time.items():
        laws["found, epsilon(t) by interval" if split else "found, epsilon(t) by the return"] = c
    for k, v in pb.book.items():
        laws[k] = np.zeros(eq.n_terms)
        laws[k][[index[x if x in index else x.split(":", 1)[-1]] for x in v]] = list(v.values())
    if a.brief:
        laws = {k: laws[k] for k in ("nothing", "found")}
    res = judge_all(pb, truth, gen, laws, a, say)
    json.dump(dict(args=vars(a), terms=names, structure=[short[i] for i in best], strengths=coeff.tolist(), text=text, test=res, offline=[short[i] for i in offline],
                   epsilon={("by interval" if k else "by the return"): dict(marks=[m for m in a.marks if m < a.horizon], factor={short[i]: (v[:, i] / coeff[i]).tolist() for i in np.nonzero(chaos)[0]},
                                                                            path=np.exp(paths[k]).tolist()) for k, v in in_time.items()},
                   one_step=dict(found=pb.fit.taken(coeff, pb.bands), score=pb.fit.score(coeff)), history=history,
                   free=[dict(structure=[short[i] for i in s], on_attractor=v, not_lost=e) for s, (v, e) in stay.items()],
                   archive=[dict(structure=[short[i] for i in s], score=v.score, ret=v.ret, parts=np.asarray(v.parts).tolist(), strengths={short[i]: float(v.strengths[i]) for i in s}, one_step=pb.fit.score(fitted(s)) if s else None)
                            for s, v in archive.items()]), open(out / "equation.json", "w"), indent=1)


def variant(eq, options, states):
    """``eq`` as the options after an equation of --only-test say (``z:renew.2=1.2@kin@balanced``): "constant": epsilon held at its mean
    over ``states``; "kin", "balanced", "depth=0.35", "waves=40": how eddies are born on the globe (``GlobeOps``); "grow=0.33": random stresses that the attractor
    holds back (``WithEquation.settled``). How the births are made is told by terms (born.memory=1)."""
    eq = copy.copy(eq)
    eq.ops = copy.copy(eq.ops)
    for q in options:
        if q == "constant":
            eq.ops.held = jax.lax.map(eq.ops.turn, states.x, batch_size=32).mean(0)
        elif q in ("kin", "balanced") and hasattr(eq.ops, q):
            setattr(eq.ops, q, True)
        elif q.startswith("depth=") and hasattr(eq.ops, "depth"):
            eq.ops.depth = dict.fromkeys(eq.fields, float(q[6:]))
        elif q.startswith("waves=") and hasattr(eq.ops, "waves"):
            eq.ops.waves = float(q[6:])
        elif q.startswith("grow="):
            eq = eq.settled(states.x, float(q[5:]))
        else:
            raise ValueError(f"no option @{q}")
    return eq


def law_of(text, index, fit):
    """``hyper.one=0.015+renew.8=0.5``: the strengths of an equation written out; a term without a number has that of the fit of one step.
    ``equation.json``: the equation that a search has found; ``equation.json#epsilon``: with its strengths by interval, ``[J, K]``."""
    if ".json" in text:
        path, _, moving = text.partition("#")
        r = json.load(open(path))
        c = np.zeros(len(index))
        for x, v in Q.recorded(r).items():
            c[index[x.split(":", 1)[1] if x not in index else x]] = v
        if not moving:
            return c
        e = r["epsilon"]["by interval"]
        c = np.repeat(c[None], len(e["marks"]), 0)
        for x, v in e["factor"].items():
            c[:, index[x]] *= v
        return c
    parts = [q.partition("=") for q in text.split("+")]
    c = np.array(fit.strengths([index[x] for x, _, _ in parts]), np.float64)
    for x, _, v in parts:
        c[index[x]] = float(v) if v else c[index[x]]
    return c


def judge_all(pb, truth, gen, laws, a, say):
    """The equations and the flow matching model itself on the starts of the test: against the truth's own path (the energy
    score by scale) and against the truth's attractor."""
    final = pb.runner(truth, a.members, a.test_horizon or a.horizon, a.batch, judge=False)
    H, ways = a.test_horizon or a.horizon, {}
    for k, v in laws.items():
        ways.setdefault(tuple(k.split("@")[1:]), {})[k] = v
    res = table(final, ways.pop(()), pb.test, a, a.members)
    some = np.linspace(1, int(a.share * len(truth.track)) - 1, 192).astype(int)  # of the part that is learnt from
    follows = pb.eq
    for options, those in ways.items():
        pb.eq = variant(follows, options, jax.tree.map(lambda v: v[some], truth.states))
        res.update(table(pb.runner(truth, a.members, H, a.batch, judge=False), those, pb.test, a, a.members, first=next(iter(res.values()))["each"]))
    pb.eq = follows
    first = next(iter(laws))
    if not a.no_flow:
        env = EnsembleEnv(pb.judge or generate.Generator(gen), pb.p, EnvConfig(horizon=H, clip=5.0, centred=a.around == "analysis", **DENSITY), None, a.members)
        each = max(1, a.batch // parts())
        f = spread(lambda k, i: jax.lax.map(lambda q: (lambda tr, info, ret: (ret, info))(*env.rollout(lambda c, o: c, jnp.zeros(gen.n_terms), q[0], truth, q[1])), (k, i), batch_size=each))
        ret, info = f(jax.random.split(jax.random.key(7), len(pb.test)), jnp.asarray(pb.test, jnp.int32))
        res["flow matching model"] = summary(ret, info, res[first]["each"], a.marks, a.members)
    for k, v in res.items():
        say(f"{k:32s} return {v['ret']:.3f}  gain {v['gain']:+.3f} +- {v['gain_se']:.3f}  score {np.round(v['score'], 3).tolist()}  spread/error {np.round(v['spread_over_error'], 2).tolist()}  weakest {weakest(v)[:2]}")
        say(f"{'':32s} structures die and are born at the rate {v['dying']['rate']} per step between the leads {v['dying']['edges']}")
    for k in res:
        if k != first:
            say(f"{k:32s} score beside the given equations alone, per cent by scale {versus(res, k, first)}" + (f"  beside what was found {versus(res, k, 'found')}" if "found" in res and k != "found" else ""))
    return res


if __name__ == "__main__":
    main()
