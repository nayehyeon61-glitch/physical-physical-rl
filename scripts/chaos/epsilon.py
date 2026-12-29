"""Is the strength of the chaos term a constant?  epsilon(t) read along the truth's own path.

    dx/dt = P(x) + R(x) + epsilon(t) C(x)

    python scripts/chaos/epsilon.py box   --truth FILE --terms hyper.one=0.0151 renew.8=0.5017 --out runs/chaos/epsilon_box
    python scripts/chaos/epsilon.py globe --data data/era5 --errors FILE --terms z:kick.strain=3.7 T:renew.0=0.54 --out runs/chaos/epsilon_globe

At every time t of the record the equation says what the error of its next step should be: a density with the mean zero and, in
every wavenumber, the variance of its noise terms (which already follows the flow: their rates are the turnover rates of the
eddies at that time). What the truth did instead is one draw. The strength that would have been right at that time is

    epsilon_b(t) = epsilon sqrt( mean over the numbers of the scale b of (error)^2 / (variance that the equation gives) )

If a constant is right, epsilon_b(t) scatters only as the sample of one step makes it (told by draws of the equation itself in the
place of the truth). What is left above that is the change of epsilon with time; its autocorrelation says how long it lasts, and
a regression on the features of the flow (learnt on the first part of the record, judged on the last) what it follows.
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


def box(a):
    from ncore.chaos.models.kolmogorov import LOCAL_BANDS, BoxOps, KolmoParams, Kolmogorov, local_bank
    unit, stride = 0.25, 2
    f = np.load(a.truth)
    S = f["states"]
    m, p = Kolmogorov(n=32, Re=300.0, dt=unit / 12, substeps=12 * stride), KolmoParams()
    truth = A.sized(local_bank(m, S, f["apart"], stride, 12))
    eq = Q.WithEquation(m, BoxOps(m, 2), Q.vocabulary(("z",)), 2.0, 2)
    pairs = eq.pairs(jnp.asarray(S), unit)
    idx = np.arange(8, len(S) - stride - 1, a.every)
    if a.count:
        idx = idx[int(a.first * len(idx)):][: a.count]
    look = {b: np.asarray(jax.jit(lambda s: jax.lax.map(lambda u: m.blocks(u, p)[b], s, batch_size=64))(jnp.asarray(S[idx]))) for b in ("energy", "scale", "geometry")}
    return eq, p, jax.tree.map(lambda v: v[idx], pairs), jnp.asarray(S[idx + stride]), None, np.asarray(m.wavenumber), [(lo, min(hi, int(m.wavenumber.max()))) for lo, hi in LOCAL_BANDS], idx * unit, look


def globe(a):
    import copy

    from ncore.chaos import tasks
    from ncore.chaos.models.earth import TRACK_BANDS, GlobeOps
    t = tasks.make("earth", data=a.data, residual=a.errors)
    core = copy.copy(t.model)
    core.residual, core.given = None, t.model.residual
    truth = A.sized(t.attractor)
    terms = tuple(v for v in Q.vocabulary(("z", "T"), second=False) if v.name in {q.split("=")[0] for q in a.terms})
    eq = Q.WithEquation(core, GlobeOps(core, 4), terms, 5.0 * core.day, 4)
    pairs = eq.pairs(truth.states, core.day)
    idx = np.arange(12, len(truth.track) - 2, a.every)
    if a.count:
        idx = idx[int(a.first * len(idx)):][: a.count]
    L, K = int(core.wavenumber.max()) + 1, len(core.sigma)
    kind = np.select([core.part < K, (core.part >= 2 * K) & (core.part < 3 * K)], [0, 1], 2)
    group = np.where(kind < 2, kind * L + core.wavenumber, 2 * L)
    bands = [(k * L + max(lo, 1), k * L + min(hi, 18)) for k in (0, 1) for lo, hi in TRACK_BANDS]  # the core's filter clears l > 18
    look = {b: np.asarray(truth.ema[b])[idx] for b in truth.ema}
    return eq, t.p_model, jax.tree.map(lambda v: v[idx], pairs), jax.tree.map(lambda v: v[idx + 1], truth.states), truth.context[idx], group, bands, idx.astype(float), look


def corr(x, lag):
    u, v = x[:-lag] - x.mean(0), x[lag:] - x.mean(0)
    return (u * v).mean(0) / x.var(0)


def season(y, when, year=365.2425):
    """The share of the variance of ``y [n, B]`` that is the same every year (two harmonics), and that part itself."""
    q = 2 * np.pi * when / year
    X = np.stack([np.ones_like(q), np.cos(q), np.sin(q), np.cos(2 * q), np.sin(2 * q)], 1)
    fit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1.0 - (y - fit).var(0) / y.var(0), fit


def follows(y, X, cut, lam=(1.0, 10.0, 100.0, 1000.0)):
    """The share of the variance of ``y [n]`` that a ridge regression on ``X [n, d]`` foretells after ``cut``."""
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
    X = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
    inner, best = int(0.8 * cut), None
    for q in lam:
        w = np.linalg.solve(X[:inner].T @ X[:inner] + q * np.eye(X.shape[1]), X[:inner].T @ y[:inner])
        e = ((X[inner:cut] @ w - y[inner:cut]) ** 2).mean()
        best = min(best or (np.inf, 0), (e, q))
    w = np.linalg.solve(X[:cut].T @ X[:cut] + best[1] * np.eye(X.shape[1]), X[:cut].T @ y[:cut])
    e = y[cut:] - X[cut:] @ w
    return float(1.0 - (e**2).mean() / y[cut:].var()), w[:-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("where", choices=("box", "globe"))
    ap.add_argument("--truth")
    ap.add_argument("--data")
    ap.add_argument("--errors")
    ap.add_argument("--terms", nargs="+", required=True, help="the equation: name=strength")
    ap.add_argument("--every", type=int, default=2, help="one state in so many of the record")
    ap.add_argument("--first", type=float, default=0.0, help="with --count: where in the record the steps begin")
    ap.add_argument("--count", type=int, default=0, help="so many steps in a row (0: the whole record)")
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--share", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *v: print(f"{time.time() - t0:5.0f}s", *v, flush=True)  # noqa: E731
    eq, p, pairs, following, context, group, bands, when, look = {"box": box, "globe": globe}[a.where](a)
    c = np.zeros(eq.n_terms, np.float32)
    for q in a.terms:
        k, v = q.split("=")
        c[eq.term_names.index(k if ":" in k else f"z:{k}")] = float(v)
    n = len(when)
    w = jnp.asarray(eq.model.weight, jnp.float32)
    of = (lambda i: p) if context is None else (lambda i: p._replace(context=context[i]))
    G = int(group.max()) + 1
    by = lambda v: jnp.zeros(G).at[jnp.asarray(group)].add(v)  # noqa: E731

    def one(i, k):
        s = jax.tree.map(lambda v: v[i], pairs)
        runs = jax.vmap(lambda kk: eq.flat(eq.step(s, of(i), jnp.asarray(c), kk)) * w)(jax.random.split(k, a.draws))
        y = eq.model.flat(jax.tree.map(lambda v: v[i], following)) * w
        mean = runs.mean(0)
        var = by(((runs - mean) ** 2).sum(0) / (a.draws - 1))
        away = by((y - mean) ** 2) / (1.0 + 1.0 / a.draws)
        own = by((runs[0] - runs[1:].mean(0)) ** 2) / (1.0 + 1.0 / (a.draws - 1))  # a draw of the equation in the place of the truth
        rest = by(((runs[1:] - runs[1:].mean(0)) ** 2).sum(0) / (a.draws - 2))
        return away, var, own, rest

    away, var, own, rest = (np.asarray(v, np.float64) for v in jax.jit(lambda k: jax.lax.map(lambda q: one(*q), (jnp.arange(n), jax.random.split(k, n)), batch_size=a.batch))(jax.random.key(0)))
    say(f"{n} steps of the record, {a.draws} draws of the equation at each")
    count = np.bincount(group, minlength=G).astype(float)

    def strength(e, v):  # [n, B]: sqrt of the mean over the numbers of a scale of error^2 / variance, every number alike
        r = e / np.maximum(v, 1e-30)
        return np.stack([np.sqrt((r[:, lo:hi + 1] * count[lo:hi + 1]).sum(1) / count[lo:hi + 1].sum()) for lo, hi in bands], 1)

    # the variance at a time is a sample of few draws: smooth it over time by its ratio to the energy of the flow would hide the
    # flow's own changes, so the same few draws are used for the equation's own scatter and the two are compared
    eps, null = strength(away, var), strength(own, rest)
    ok = np.isfinite(eps).all(1) & np.isfinite(null).all(1)
    eps, null, when = eps[ok], null[ok], when[ok]
    y, z = np.log(eps), np.log(null)
    step = float(np.median(np.diff(when)))
    lags = [k for k in (1, 2, 4, 8, 16, 32) if k < len(y) // 4]
    X = np.concatenate([v[ok].reshape(ok.sum(), -1) for v in look.values()], 1)
    names = [f"{b}{i}" for b, v in look.items() for i in range(v.reshape(len(v), -1).shape[1])]
    good = np.isfinite(X).all(0) & (X.std(0) > 0)
    X, names = X[:, good], [q for q, g in zip(names, good) if g]
    cut = int(a.share * len(y))
    fol = [follows(y[:, b], X, cut) for b in range(y.shape[1])]
    real = np.sqrt(np.maximum(y.var(0) - z.var(0), 0.0))
    of = lambda v, change: [None if c <= 0 else round(float(q / c), 3) for q, c in zip(v, change)]  # noqa: E731  no share of a change that is not there
    rec = {"args": vars(a), "steps": int(len(y)), "time_step": step, "bands": bands,
           "epsilon_over_constant": {"median": np.median(eps, 0).round(3).tolist(), "10%": np.quantile(eps, 0.1, 0).round(3).tolist(), "90%": np.quantile(eps, 0.9, 0).round(3).tolist()},
           "if_constant": {"median": np.median(null, 0).round(3).tolist(), "10%": np.quantile(null, 0.1, 0).round(3).tolist(), "90%": np.quantile(null, 0.9, 0).round(3).tolist()},
           "sd_of_log": y.std(0).round(3).tolist(), "sd_of_log_if_constant": z.std(0).round(3).tolist(), "sd_of_the_change": real.round(3).tolist(),
           # the draws of two steps are independent, so what the two have in common is no scatter of the sample: the change that lasts a step
           "sd_of_the_change_that_lasts_a_step": np.sqrt(np.maximum(corr(y, 1) * y.var(0), 0.0)).round(3).tolist(),
           "autocorrelation": {str(round(k * step, 3)): of(corr(y, k) * y.var(0), real**2) for k in lags},
           "foretold_by_the_flow": [round(f[0], 3) for f in fol], "leading_features": [[names[i] for i in np.argsort(-np.abs(f[1]))[:4]] for f in fol]}
    if a.where == "globe":  # the part that comes back every year, and how much of the real change it is
        share, wave = season(y, when)
        rec["season"] = {"share_of_the_variance": share.round(3).tolist(), "share_of_the_change": of(share * y.var(0), real**2),
                         "largest_over_smallest": np.exp(wave.max(0) - wave.min(0)).round(3).tolist(), "day_of_the_largest": (when[wave.argmax(0)] % 365.2425).round(0).tolist()}
        rest = y - wave
        rec["autocorrelation_without_the_season"] = {str(round(k * step, 3)): of(corr(rest, k) * rest.var(0), rest.var(0) - z.var(0)) for k in lags}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(out / "epsilon.json", "w"), indent=1)
    np.savez_compressed(out / "epsilon.npz", when=when, epsilon=eps.astype(np.float32), if_constant=null.astype(np.float32))
    for k in ("epsilon_over_constant", "if_constant", "sd_of_log", "sd_of_log_if_constant", "sd_of_the_change", "sd_of_the_change_that_lasts_a_step", "autocorrelation", "foretold_by_the_flow", "leading_features", "season", "autocorrelation_without_the_season"):
        if k in rec:
            say(k, rec[k])


if __name__ == "__main__":
    main()
