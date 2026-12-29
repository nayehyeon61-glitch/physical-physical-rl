"""Find the equation of the chaos effect with reinforcement learning, on the attractor that flow matching generates.

    python scripts/chaos/find_equation.py box --truth FILE --errors FILE --out runs/chaos/equation_box

One turn of the loop, for the box of turbulence (stage 1: HydroGym's Kolmogorov flow on a grid too coarse for it) and for the
globe (stage 2: the primitive equations against ERA5):

    given       the equations P of the model, and its errors in one step, learnt from the truth by flow matching (``residual``)
    attractor   the model with the learnt errors generates it (``generate``): from every start a density that widens with time,
                and in the long run the region of the energy cycle, the waves' geometry, the scales and the entropy
    state       the equation as it stands (a set of terms, ``equation.vocabulary``) and which part of the reward it misses
    action      an edit: put a term in, take one out, change one for another. The policy is an Edit Flow (``editflow``)
    reward      ensembles run with the equation are judged by the attractor (``env.EnsembleEnv``), less a price per term
    test        starts that nothing was learnt from, against the truth itself

The strengths of a structure's terms come from its fit to the errors of one step (``equation.Fit``) and are then tuned by the
cross-entropy method on the reward for the structures that are kept.
"""
import argparse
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
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig  # noqa: E402
from ncore.chaos.structure import Scored, search  # noqa: E402

PARTS = ("r_energy", "r_geometry", "r_time")
READ = ("r_track", "r_energy", "r_cycle", "r_scale", "r_geometry", "r_wave", "r_entropy")


class Problem:
    """The given equations with the vocabulary under them, the attractor that rewards and the one that tests."""
    book = {}  # closures with the constants of the literature, for the test: {name: {term: strength}}

    def __init__(self, eq, p, att, learn, test, fit, bands, a):
        self.eq, self.p, self.att, self.learn, self.test, self.fit, self.bands, self.a = eq, p, att, learn, test, fit, bands, a

    def runner(self, att, members, horizon, batch):
        cfg = EnvConfig(horizon=horizon, clip=5.0, **DENSITY)
        env = EnsembleEnv(self.eq, self.p, cfg, None, members)
        const = lambda c, o: c  # noqa: E731

        def one(q):
            c, k, i = q
            _, info, ret = env.rollout(const, c, k, att, i)
            return ret, info

        f = jax.jit(lambda c, k, i: jax.lax.map(one, (c, k, i), batch_size=batch))

        def run(coeffs, keys, starts):
            """``coeffs [B, K]``, ``starts [E]``: the returns ``[B, E]`` and the per-step numbers ``{name: [B, E, H, ..]}``."""
            B, E = len(coeffs), len(starts)
            c = jnp.repeat(jnp.asarray(coeffs, jnp.float32), E, 0)
            again = jnp.tile(jnp.arange(E), B)
            ret, info = f(c, keys[again], jnp.asarray(starts, jnp.int32)[again])
            shape = lambda v: np.asarray(v).reshape((B, E) + v.shape[1:])  # noqa: E731
            return shape(ret), {k: shape(v) for k, v in info.items()}

        return run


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


def table(run, laws, starts, a, members, seed=7):
    """Every equation on the same starts with the same noise: return, its gain over the first, scores by scale, parts."""
    names = list(laws)
    ret, info = run(np.stack([laws[n] for n in names]), jax.random.split(jax.random.key(seed), len(starts)), starts)
    out = {}
    for i, n in enumerate(names):
        d = ret[i] - ret[0]
        spread, err = (np.sqrt((info[k][i] ** 2).mean(0)) for k in ("spread_b", "mean_err_b"))
        H = ret.shape and info["w"].shape[2]
        out[n] = dict(ret=float(ret[i].mean()), gain=float(d.mean()), gain_se=float(d.std(ddof=1) / np.sqrt(len(d))), alive=float(info["alive"][i][:, -1].mean()),
                      score=info["score_b"][i].mean((0, 1)).round(4).tolist(), score_end=info["score_b"][i][:, -1].mean(0).round(4).tolist(),
                      spread_over_error=(spread * np.sqrt(1 + 1 / members) / np.maximum(err, 1e-9))[[0, H // 2, H - 1]].round(2).tolist(),
                      each=ret[i].round(3).tolist(), **{k: round(float(info[k][i].mean()), 3) for k in READ if k in info})
    return out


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
    gen.residual, p = Residual.load(a.errors), KolmoParams()
    truth = A.sized(local_bank(core, S, apart, a.stride, a.horizon))
    gen.band = core.band
    eq = Q.WithEquation(core, BoxOps(core, a.every), Q.vocabulary(("z",)), a.tau, a.every)
    pairs = eq.pairs(jnp.asarray(S), unit)
    n, cut = len(truth.track), int(a.share * len(truth.track))
    idx = np.arange(8, int(a.share * len(S)) - a.stride, a.pair_every)
    kept = pathlib.Path(a.out) / "fit.npz"
    if kept.exists():
        fit = Q.Fit.load(kept, eq)
    else:
        fit = Q.Fit(eq, jax.tree.map(lambda v: v[idx], pairs), jnp.asarray(S[idx + a.stride]), p, jax.random.key(1))
        fit.save(kept)
    say("errors of one step read by every term")
    starts = np.unique(np.linspace(2, cut - a.horizon - 2, a.starts).astype(int))
    dens = generate.density(gen, p, truth, starts, a.draws, a.horizon, jax.random.key(2))
    say(f"the density of {len(starts)} starts, {a.draws} members, {a.horizon} steps")
    far = np.linspace(2, cut - a.wander - 2, a.wanderers).astype(int)
    feats, tracks = generate.wander(gen, p, truth, far, a.wander, jax.random.key(3))
    say(f"{a.wanderers} free runs of {a.wander} steps")
    states = jax.tree.map(lambda v: v[::a.stride], pairs)
    truth = truth._replace(states=states)
    att = generate.generated(truth, dens, feats, far, skip=20)
    mean = {b: (np.nanmean(v[:, 20:].reshape(-1, v.shape[-1]), 0) - np.asarray(truth.obs_mu[b])) / np.asarray(truth.obs_sd[b]) for b, v in feats.items()}
    say("the generated attractor beside the truth's: offset of the means in spreads", {b: v.round(2).tolist() for b, v in mean.items()})
    known = {"nothing": [], "Smagorinsky": ["visc.strain"], "gradient stress": ["grad2"], "gradient stress 4": ["grad2", "grad4"], "hyperviscosity": ["hyper.one"]}
    pb = Problem(eq, p, att, starts, np.linspace(cut + 2, n - a.horizon - 2, a.test_starts).astype(int), fit, LOCAL_BANDS, a)
    pb.book = {"Smagorinsky, 0.17": {"visc.strain": 0.17**2}, "gradient stress, 1/12": {"grad2": 1 / 12}}
    return pb, truth, known, gen


# the globe's vocabulary: what a run of a day per term and pair can pay for
GLOBE = ("grad2", "visc.strain", "visc.fast[s]", "hyper.one", "adv[ff]", "adv[fs]", "adv[sf]", "fric[m]", "fric[e]", "fric[f]", "renew.0", "renew.2", "renew.4", "kick.strain")


def globe(a, say):
    """Stage 2: the primitive equations over the real mountains; the truth is ERA5. What the equations miss in the same way every
    year (the season's part of the learnt errors) is given; the equation that is looked for is of the rest."""
    from ncore.chaos import tasks
    from ncore.chaos.models.earth import TRACK_BANDS, GlobeOps
    from ncore.chaos.residual import Residual
    t = tasks.make("earth", data=a.data, residual=a.errors)
    gen, p, truth = t.model, t.p_model, A.sized(t.attractor)
    import copy
    core = copy.copy(gen)
    core.residual, core.given = None, gen.residual
    n = len(truth.track)
    cut = int(a.share * n)
    say(f"ERA5: {n} days, {cut} of them to learn from")
    terms = tuple(v for v in Q.vocabulary(("z", "T"), second=False) if v.name[2:] in GLOBE and v.name != "T:fric[m]")
    eq = Q.WithEquation(core, GlobeOps(core, a.every), terms, a.tau * core.day, a.every)
    pairs = eq.pairs(truth.states, core.day)
    # the numbers of a state by variable and total wavenumber; divergence and surface pressure follow the other two
    L, K = int(core.wavenumber.max()) + 1, len(core.sigma)
    kind = np.select([core.part < K, (core.part >= 2 * K) & (core.part < 3 * K)], [0, 1], 2)
    group = np.where(kind < 2, kind * L + core.wavenumber, 2 * L)
    bands = [(k * L + max(lo, 1), k * L + min(hi, L - 1)) for k in (0, 1) for lo, hi in TRACK_BANDS]
    kept = pathlib.Path(a.out) / "fit.npz"
    if kept.exists():
        fit = Q.Fit.load(kept, eq)
    else:
        idx = np.unique(np.linspace(12, cut - 3, a.pairs).astype(int))
        fit = Q.Fit(eq, jax.tree.map(lambda v: v[idx], pairs), jax.tree.map(lambda v: v[idx + 1], truth.states), p, jax.random.key(1), eps=0.02, batch=8, group=group,
                    context=truth.context[idx], log=say, noise_pairs=24, skip=(0, L, 2 * L))
        fit.save(kept)
    say("errors of one step read by every term")
    if a.stop_after_fit:
        sys.exit()
    starts = np.unique(np.linspace(12, cut - a.horizon - 2, a.starts).astype(int))
    f = pathlib.Path(a.out) / "density.npz"
    if f.exists():
        d = np.load(f)
        starts = d["starts"]
        dens = generate.Density(jnp.asarray(d["track"]), jnp.asarray(d["half"]), jnp.full(n, -1, jnp.int32).at[starts].set(jnp.arange(len(starts))), jnp.asarray(starts))
    else:
        dens = generate.density(gen, p, truth, starts, a.draws, a.horizon, jax.random.key(2), batch=2)
        np.savez(f, track=np.asarray(dens.track), half=np.asarray(dens.half), starts=starts)
    say(f"the density of {len(starts)} starts, {dens.track.shape[2]} members, {a.horizon} days")
    w = np.load(a.wandered)  # the free runs: features without the season's march, as ``generate.wander`` gives them
    feats = {k[2:]: np.swapaxes(w[k], 0, 1) for k in w.files if k.startswith("f_")}
    truth = truth._replace(states=pairs)
    att = generate.generated(truth, dens, feats, w["starts"], skip=30)
    known = {"nothing": []}
    if a.stage1:  # what the box has found, for both fields of the globe
        found = json.load(open(a.stage1))
        names = {v.name for v in terms}
        both = [f"{q}:{x}" for q in ("z", "T") for x in found["structure"]]
        known["the box's equation"] = [x for x in both if x in names]
        say("the box's equation on the globe:", known["the box's equation"])
    for k in ("hyper.one", "renew.2"):
        known[k] = [f"z:{k}", f"T:{k}"]
    return Problem(eq, p, att, starts, np.linspace(cut + 2, n - a.horizon - 2, a.test_starts).astype(int), fit, bands, a), truth, known, gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("where", choices=("box", "globe"))
    ap.add_argument("--truth", help="box: the truth's run (scripts/chaos/law.py --truth)")
    ap.add_argument("--errors", help="the errors of a step as flow matching has learnt them")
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
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--test-starts", type=int, default=48)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="globe: ERA5 (scripts/chaos/era5_fetch.py)")
    ap.add_argument("--wandered", help="globe: the free runs of the flow matching model")
    ap.add_argument("--stage1", help="globe: equation.json of the box, where the search begins")
    ap.add_argument("--pairs", type=int, default=112, help="globe: days whose error is read by every term")
    ap.add_argument("--stop-after-fit", action="store_true")
    ap.add_argument("--only-test", nargs="*", help="no search: test the known equations and these (terms joined by +)")
    a = ap.parse_args()
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    pb, truth, known, gen = {"box": box, "globe": globe}[a.where](a, say)
    eq, names = pb.eq, pb.eq.term_names
    short = [n.split(":", 1)[1] if len(eq.fields) == 1 else n for n in names]
    index = {n: i for i, n in enumerate(short)}
    if a.only_test:  # the equations of the literature and a few of ours, without a search
        laws = {k: (pb.fit.strengths([index[x] for x in v]) if v else np.zeros(eq.n_terms)) for k, v in known.items()}
        for q in a.only_test:
            laws[q] = pb.fit.strengths([index[x] for x in q.split("+")])
        for k, c in laws.items():
            say(f"{k:28s} {({short[i]: round(float(c[i]), 4) for i in np.nonzero(c)[0]})}  one step: takes off {np.round(pb.fit.taken(c, pb.bands), 3)}  likelihood {pb.fit.score(c):.3f}")
        res = judge_all(pb, truth, gen, laws, a, say)
        json.dump(dict(args=vars(a), laws={k: v.tolist() for k, v in laws.items()}, terms=names, test=res), open(out / "known.json", "w"), indent=1)
        run = pb.runner(pb.att, a.members, a.horizon, a.batch)
        starts = np.asarray(pb.learn)[:: max(1, len(pb.learn) // 24)][:24]
        ret, info = run(np.stack(list(laws.values())), jax.random.split(jax.random.key(11), len(starts)), starts)
        for i, k in enumerate(laws):
            d = ret[i] - ret[0]
            say(f"on the generated attractor  {k:28s} return {ret[i].mean():.3f}  gain {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  track {info['r_track'][i].mean():.3f}")
        return
    run = pb.runner(pb.att, a.members, a.horizon, a.batch)
    rng = np.random.default_rng(a.seed)
    # the same episodes for every structure of a round would be learnt by heart: a fixed set for the search, large enough
    look = np.sort(rng.choice(pb.learn, a.episodes, replace=False))
    keys = jax.random.split(jax.random.key(a.seed + 5), a.episodes)

    def score(masks, key):
        structs = [tuple(np.nonzero(m)[0]) for m in np.asarray(masks)]
        c = np.stack([pb.fit.strengths(s) if s else np.zeros(eq.n_terms) for s in structs])
        ret, info = run(c, keys, look)
        parts = 1.0 - np.stack([info[k].mean((1, 2)) for k in PARTS], 1)
        ret = np.where(np.isfinite(ret), ret, 0.0).mean(1)
        return ret - a.penalty * np.array([len(s) for s in structs]), ret, parts, c

    archive, flow, history = search(score, eq.n_terms, jax.random.key(a.seed), rounds=a.rounds, children=a.children, max_len=a.max_terms, names=short, log=say,
                                    begin=[tuple(sorted(index[x] for x in v)) for v in known.values() if v])
    top = sorted(archive, key=lambda s: -archive[s].score)[: a.finalists]
    say("best structures:", *[f"\n        {archive[s].score:.3f} (return {archive[s].ret:.3f})  {[short[i] for i in s]}" for s in sorted(archive, key=lambda s: -archive[s].score)[:8]])
    found = {}
    for j, s in enumerate(top):
        c = tune(run, archive[s].strengths, pb.learn, rng, a, j + 1, say)
        found[s] = c
    judge = np.sort(rng.choice(pb.learn, min(24, len(pb.learn)), replace=False))
    both = np.stack([v for s in top for v in (archive[s].strengths, found[s])])
    ret = run(both, jax.random.split(jax.random.key(99), len(judge)), judge)[0].mean(1) - a.penalty * np.repeat([len(s) for s in top], 2)
    b = int(np.argmax(ret))
    best, coeff = top[b // 2], both[b]
    say("the equation:", {short[i]: round(float(coeff[i]), 4) for i in best})
    text = "dx/dt = P(x) " + " ".join(eq.terms[i].text.format(c=f"{coeff[i]:.3g}") for i in best)
    say(text)
    # ---- the test: starts that nothing was learnt from, against the truth itself
    laws = {k: (pb.fit.strengths([index[x] for x in v]) if v else np.zeros(eq.n_terms)) for k, v in known.items()}
    offline = max(archive, key=lambda s: pb.fit.score(archive[s].strengths) if s else -1e9)
    laws["best fit of one step"] = archive[offline].strengths
    laws["found, strengths of the fit"] = archive[best].strengths
    laws["found"] = coeff
    quiet = coeff.copy()
    quiet[eq.random] = 0.0
    laws["found, without its noise"] = quiet
    for k, v in pb.book.items():
        laws[k] = np.zeros(eq.n_terms)
        laws[k][[index[x] for x in v]] = list(v.values())
    res = judge_all(pb, truth, gen, laws, a, say)
    json.dump(dict(args=vars(a), terms=names, structure=[short[i] for i in best], strengths=coeff.tolist(), text=text, test=res, offline=[short[i] for i in offline],
                   one_step=dict(found=pb.fit.taken(coeff, pb.bands), score=pb.fit.score(coeff)), history=history,
                   archive=[dict(structure=[short[i] for i in s], score=v.score, ret=v.ret, strengths={short[i]: float(v.strengths[i]) for i in s}, one_step=pb.fit.score(v.strengths) if s else None)
                            for s, v in archive.items()]), open(out / "equation.json", "w"), indent=1)


def judge_all(pb, truth, gen, laws, a, say):
    """The equations and the flow matching model itself on the starts of the test: against the truth's own path (the energy
    score by scale) and against the truth's attractor."""
    eq = pb.eq
    final = pb.runner(truth, a.members, a.test_horizon or a.horizon, a.batch)
    res = table(final, laws, pb.test, a, a.members)
    H = a.test_horizon or a.horizon
    env = EnsembleEnv(Wrapped(gen), pb.p, EnvConfig(horizon=H, clip=5.0, **DENSITY), None, a.members)
    f = jax.jit(lambda k, i: jax.lax.map(lambda q: (lambda tr, info, ret: (ret, info))(*env.rollout(lambda c, o: c, jnp.zeros(gen.n_terms), q[0], truth, q[1])), (k, i), batch_size=a.batch))
    ret, info = f(jax.random.split(jax.random.key(7), len(pb.test)), jnp.asarray(pb.test, jnp.int32))
    first = next(iter(laws))
    d = np.asarray(ret) - np.asarray(res[first]["each"])
    spread, err = (np.sqrt((np.asarray(info[k]) ** 2).mean(0)) for k in ("spread_b", "mean_err_b"))
    res["flow matching model"] = dict(ret=float(ret.mean()), gain=float(d.mean()), gain_se=float(d.std(ddof=1) / np.sqrt(len(d))), alive=float(np.asarray(info["alive"])[:, -1].mean()),
                                      score=np.asarray(info["score_b"]).mean((0, 1)).round(4).tolist(), score_end=np.asarray(info["score_b"])[:, -1].mean(0).round(4).tolist(),
                                      spread_over_error=(spread * np.sqrt(1 + 1 / a.members) / np.maximum(err, 1e-9))[[0, H // 2, H - 1]].round(2).tolist(), each=np.asarray(ret).round(3).tolist(),
                                      **{k: round(float(np.asarray(info[k]).mean()), 3) for k in READ if k in info})
    for k, v in res.items():
        say(f"{k:28s} return {v['ret']:.3f}  gain {v['gain']:+.3f} +- {v['gain_se']:.3f}  score {v['score']}  spread/error {v['spread_over_error']}  weakest {weakest(v)[:2]}")
    return res


class Wrapped:
    """The flow matching model on the bank of the equation's pairs: it reads the state and carries the slow part along."""
    stochastic = True

    def __init__(self, model):
        self.m, self.needs_prev = model, getattr(model, "needs_prev", False)
        self.term_names, self.n_terms, self.term_scale = model.term_names, model.n_terms, model.term_scale

    def step(self, s, p, a=None, key=None):
        return s._replace(x=self.m.step(s.x, p, a, key))

    def blocks(self, s, p, a=None, prev=None):
        return self.m.blocks(s.x, p, None, prev.x) if self.needs_prev else self.m.blocks(s.x, p, None)

    def track(self, s, p):
        return self.m.track(s.x, p)

    def perturb(self, key, s, size):
        return s._replace(x=self.m.perturb(key, s.x, size))


if __name__ == "__main__":
    main()
