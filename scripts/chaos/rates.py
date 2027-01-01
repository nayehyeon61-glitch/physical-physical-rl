"""What dies and what is born in one step, read from the data: do both follow one rate?

    python scripts/chaos/rates.py globe --data data/era5 --errors runs/chaos/earth_errors/errors.npz --out runs/chaos/births
    python scripts/chaos/rates.py box --truth data/kolmo_truth.npz --out runs/chaos/births

F is the forecast of the given equations over a step and Y the state that came. At every wavenumber Y = (1 - d) F + e: d is the share of the
forecast's eddies that the truth turns out not to have (they have died), and |e|^2 / |Y|^2 is the share of the truth's eddies that the forecast
did not know of (they were born). Nothing is set by hand. A renewal has the same rate for both. ``rates_<where>.json`` holds, for every step or
given equation and by wavenumber,

    dies    -log(1 - d) / h, the rate of death        turn    R_k, how fast the eddies turn over
    born    |e|^2 / |Y|^2                             kept    |F|^2 / |X|^2, what the given equations do to the energy
    law     [c, p] of the fit  dies / R_k = c (k / k_c)^p  over the wavenumbers ``fitted``
"""
import argparse
import copy
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np


def read(X, F, Y, turn, k_c, h, group, weight, fitted):
    """``X, F, Y [N, D]`` real numbers, ``group [D]`` their wavenumbers, ``weight [D]`` (0: left out)."""
    by = lambda a, b: np.bincount(group, (a * b).mean(0) * weight, minlength=len(turn))[: len(turn)]  # noqa: E731
    XX, YY, FF, YF = by(X, X), by(Y, Y), by(F, F), by(Y, F)
    some = np.maximum(YY * FF, 1e-30)
    dies = -np.log(np.clip(YF / np.maximum(FF, 1e-30), 1e-3, None)) / h
    k = np.arange(len(turn))
    ok = (k >= fitted[0]) & (k <= fitted[1]) & (dies > 0)
    p, c = np.polyfit(np.log(k[ok] / k_c), np.log(dies[ok] / turn[ok]), 1)
    out = dict(step=h, k_c=k_c, turn=turn, dies=dies, born=1.0 - YF**2 / some, kept=FF / np.maximum(XX, 1e-30), law=[np.exp(c), p], fitted=list(fitted))
    return {q: np.round(np.asarray(v, float), 5).tolist() for q, v in out.items()}


def box(a):
    from ncore.chaos.models.kolmogorov import BoxOps, KolmoParams, Kolmogorov
    unit, S = 0.25, np.load(a.truth)["states"]
    core, p = Kolmogorov(n=32, Re=300.0, dt=unit / 12, substeps=12), KolmoParams()
    ops = BoxOps(core, 12)
    quarter, turns = jax.jit(jax.vmap(lambda x: ops.advance(x, p))), jax.jit(jax.vmap(ops.turn))
    n, wide = S.shape[-1], lambda s: np.concatenate([np.asarray(s).real, np.asarray(s).imag], -1).reshape(len(s), -1)  # noqa: E731
    twice = np.where((np.arange(n) == 0) | (np.arange(n) == n - 1), 1.0, 2.0) * ops.eddies  # one of every pair k, -k is kept
    group, weight = (np.concatenate([v, v], -1).reshape(-1) for v in (ops.shell, twice))
    idx, out = np.arange(8, int(a.share * len(S)) - max(a.strides), a.apart), {}
    turn = np.asarray(turns(jnp.asarray(S[idx]))).mean(0)
    F = jnp.asarray(S[idx])
    for i in range(1, max(a.strides) + 1):
        F = quarter(F)
        if i in a.strides:
            out[f"a step of {unit * i}"] = read(wide(S[idx]), wide(F), wide(S[idx + i]), turn, ops.k_c, unit * i, group, weight, (3, int(ops.k_c)))
    return out


def globe(a):
    from ncore.chaos import attractor as A
    from ncore.chaos import equation as Q
    from ncore.chaos import tasks
    from ncore.chaos.models.earth import GlobeOps
    from ncore.chaos.residual import harmonics
    t = tasks.make("earth", data=a.data, residual=a.errors)
    gen, p, att = t.model, t.p_model, A.sized(t.attractor)
    cut, K = int(a.share * len(att.track)), len(gen.sigma)
    learnt = jax.tree.map(lambda v: v[:cut], att.states)
    idx = np.unique(np.linspace(12, cut - 3, a.days).astype(int))
    H = np.asarray(harmonics(att.context), np.float64)
    every = np.asarray(jax.jit(lambda s: jax.lax.map(gen.flat, s, batch_size=64))(learnt), np.float64)
    still = np.linalg.solve(H[:cut].T @ H[:cut], H[:cut].T) @ every  # the mean state of every time of the year is not eddies that live
    X, Y = every[idx] - H[idx] @ still, every[idx + 1] - H[idx + 1] @ still
    l, m, out = gen.wavenumber, np.tile(gen.mode_of, 3 * K + 1), {}
    for given in ("season", "physics"):
        core = copy.copy(gen)
        core.residual, core.given, core.physics = None, gen.residual, given == "physics"
        eq = Q.WithEquation(core, GlobeOps(core, a.every), Q.vocabulary(("z",), second=False)[:1], core.day, a.every)
        pairs = eq.pairs(att.states, core.day)
        one = lambda i: eq.flat(eq.step(jax.tree.map(lambda v: v[i], pairs), p._replace(context=att.context[i])))  # noqa: B023, E731
        F = np.asarray(jax.jit(lambda i: jax.lax.map(one, i, batch_size=8))(jnp.asarray(idx)), np.float64) - H[idx + 1] @ still  # noqa: B023
        ops = GlobeOps(core, a.every).births(learnt=lambda: (learnt, att.context[:cut]))
        turn = np.asarray(ops.usual[1], np.float64) * core.day
        for name, q in (("vorticity", 0), ("divergence", 1), ("temperature", 2), ("surface pressure", 3)):
            w = np.asarray(gen.weight, np.float64) ** 2 * (np.minimum(gen.part // K, 3) == q) * (m != 0)
            out[f"{'P + N(x)' if given == 'physics' else 'P'}, {name}"] = read(X, F, Y, turn, ops.k_c, 1.0, l, w, (10, 17))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("where", choices=("box", "globe"))
    ap.add_argument("--truth", help="box: the fine flow as the coarse grid sees it (scripts/chaos/find_equation.py)")
    ap.add_argument("--strides", type=int, nargs="+", default=(1, 2, 4, 6), help="box: steps in quarters of a time unit")
    ap.add_argument("--apart", type=int, default=7)
    ap.add_argument("--data")
    ap.add_argument("--errors")
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--share", type=float, default=0.8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"box": box, "globe": globe}[a.where](a)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"rates_{a.where}.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k}: dies / R_k = {v['law'][0]:.2f} (k/k_c)^{v['law'][1]:.1f}")
        for q in ("dies", "born", "kept"):
            print(f"   {q}  ", *[f"{x:6.2f}" for x in v[q][1:]])


if __name__ == "__main__":
    main()
