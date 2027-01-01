"""Stage 1 for the statistics of the small scales: learn, in a box of turbulence, how strongly the errors a model makes
in one step must act in a forecast of many steps, as a law of the scale that has no units (``ncore.chaos.residual.law``).

    python scripts/chaos/law.py --out runs/chaos/law

The truth is HydroGym's Kolmogorov flow on a fine grid, the model the same equation on a coarse one
(``models.kolmogorov``: ``truth_run``, ``local_bank``). For steps of several lengths (``--strides``) the errors of a step are
learnt from pairs of the truth's states (the state's part and the density of the rest by flow matching), and
ensembles of the corrected model are rewarded as in stage 2: the energy score by scale and the truth's attractor. The
action is the law itself, the same for all steps and scales. It is searched with the cross-entropy method on the first
part of the truth's run and tested on the last. A step's length changes how often every eddy turns over in it and how
large the error is, the two numbers the law reads, and so tells their exponents apart. ``law.json`` holds the law that
stage 2 starts from (``scripts/chaos/train.py --law``), the test of every step length, and what a law learnt without a
step length does there.
"""
import argparse
import copy
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig  # noqa: E402
from ncore.chaos.models.kolmogorov import LOCAL_BANDS, KolmoParams, Kolmogorov, local_bank, truth_run  # noqa: E402
from ncore.chaos.residual import LAW, Residual  # noqa: E402

UNIT = 0.25  # time units of the shortest step
NAMES = tuple(n for n, _ in LAW if n != "err.season")  # the box has no seasons
OFF = -30.0


def problem(a, states, apart, stride, key):
    """The environment for steps of ``stride`` units, with the errors of such a step learnt from the first ``--share``."""
    m = Kolmogorov(n=a.n, Re=a.Re, dt=UNIT / a.substeps, substeps=a.substeps * stride)
    att = A.sized(local_bank(m, states, apart, stride, a.horizon))
    cut = int(a.share * len(states)) - stride
    x, y = jnp.asarray(states[: cut]), states[stride: cut + stride]
    kept = pathlib.Path(a.out) / f"errors_{stride}.npz"
    if a.reuse and kept.exists():
        res, report = Residual.load(kept), json.loads(kept.with_suffix(".json").read_text())
    else:
        one, begun = m, x
        if a.follow:  # the forecasts begin with the eddies beyond the grid that the steps before them tell (find_equation.py box --beyond --judge-keeps)
            one = copy.copy(m)
            one.follow(a.follow)
            begun = (x, jax.jit(lambda s: one.told(s, UNIT))(x))
        ahead = lambda v: one.step_with(*v, KolmoParams())[0] if a.follow else one.step(v, KolmoParams())  # noqa: E731
        f = jax.jit(lambda u: jax.lax.map(lambda v: m.flat(ahead(v)), u, batch_size=128))(begun)
        r = np.asarray(jax.vmap(m.flat)(jnp.asarray(y))) - np.asarray(f)
        res = Residual(m, LOCAL_BANDS)
        report = res.fit(np.asarray(f), r, None, key, m if a.columns else None, patterns=min(256, r.shape[1]), state_patterns=128, flow_patterns=32,
                         steps=a.flow_steps, columns=dict(steps=a.flow_steps, hidden=tuple(a.hidden)), lays=a.lays, reach=a.reach, sent=a.sent)
        res.save(kept)
        kept.with_suffix(".json").write_text(json.dumps(report))
    m.residual = res
    report["relative"] = np.asarray(res.relative).round(3).tolist()
    report["turns"] = np.asarray(jax.vmap(m.turns)(x[::50]).mean(0)).round(3).tolist()
    env = EnsembleEnv(m, KolmoParams(), EnvConfig(horizon=a.horizon, clip=5.0, **DENSITY), NAMES, a.members)
    policy = lambda law, o: law  # noqa: E731  the action is the law
    run = jax.jit(lambda laws, keys, starts: jax.vmap(lambda law: jax.vmap(lambda k, i: (lambda tr, info, ret: (ret, info))(*env.rollout(policy, law, k, att, i)))(keys, starts))(laws))
    n = att.track.shape[0]
    return dict(run=run, learn=(1, int(a.share * n) - a.horizon - 1), test=(int(a.share * n) + 1, n - a.horizon - 1), report=report)


def episodes(rng, lo_hi, count, key):
    return jax.random.split(key, count), jnp.asarray(rng.integers(*lo_hi, count), jnp.int32)


def search(problems, a, seed=0):
    """The cross-entropy method over the law's numbers: the mean of the returns over the problems, on common episodes."""
    rng, d = np.random.default_rng(seed), len(NAMES)
    mu, sd, log = np.zeros(d), np.full(d, a.sigma), []
    for g in range(a.generations):
        laws = np.clip(mu + sd * rng.normal(size=(a.population, d)), -2.0, 2.0)
        laws[0] = mu
        fit = np.zeros(a.population)
        for j, q in enumerate(problems):
            keys, starts = episodes(rng, q["learn"], a.episodes, jax.random.key(1000 * seed + 10 * g + j))
            fit += np.asarray(q["run"](jnp.asarray(laws, jnp.float32), keys, starts)[0]).mean(1) / len(problems)
        order = np.argsort(-fit)[: a.population // 2]
        w = np.log(len(order) + 0.5) - np.log(np.arange(1, len(order) + 1))
        w /= w.sum()
        old = mu
        mu = w @ laws[order]
        sd = np.sqrt(w @ (laws[order] - old) ** 2 + (0.05 + 0.15 * 0.8**g) ** 2 * a.sigma)
        log.append(dict(gen=g, at_mean=float(fit[0]), best=float(fit.max()), law=mu.round(3).tolist(), sd=sd.round(3).tolist()))
        print(f"gen {g:2d}  at the mean {fit[0]:.3f}  best {fit.max():.3f}  law {mu.round(2)}  sd {sd.round(2)}", flush=True)
    return mu, log


def test(q, laws: dict, a, seed=7):
    rng = np.random.default_rng(seed)
    keys, starts = episodes(rng, q["test"], a.test_episodes, jax.random.key(seed))
    ret, info = q["run"](jnp.asarray(np.stack(list(laws.values())), jnp.float32), keys, starts)
    out = {}
    for i, name in enumerate(laws):
        spread, err = (np.sqrt((np.asarray(info[k][i]) ** 2).mean(0)) for k in ("spread_b", "mean_err_b"))
        d = np.asarray(ret[i] - ret[0])
        out[name] = dict(ret=float(ret[i].mean()), gain=float(d.mean()), gain_se=float(d.std() / np.sqrt(len(d))),
                         score=np.asarray(info["score_b"][i]).mean((0, 1)).round(4).tolist(),
                         spread_over_error=(spread * np.sqrt(1 + 1 / a.members) / np.maximum(err, 1e-9))[[0, a.horizon // 2, -1]].round(2).tolist(),
                         **{k: round(float(np.asarray(info[k][i]).mean()), 3) for k in ("r_track", "r_energy", "r_geometry", "r_wave", "r_entropy")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32, help="points of the model's grid")
    ap.add_argument("--truth-n", type=int, default=64)
    ap.add_argument("--Re", type=float, default=300.0)
    ap.add_argument("--substeps", type=int, default=12, help="of the model in the shortest step")
    ap.add_argument("--states", type=int, default=4032)
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--share", type=float, default=0.8)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--population", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--test-episodes", type=int, default=48)
    ap.add_argument("--flow-steps", type=int, default=3000)
    ap.add_argument("--columns", action="store_true", help="learn the errors point by point (``ncore.chaos.local``), not in patterns of the box")
    ap.add_argument("--lays", action="store_true", help="with --columns: the flow starts from noise that the strain of the flow has laid out (``Residual.begun``)")
    ap.add_argument("--truth", default="", help="a file for the truth's run: read if it is there, written if not")
    ap.add_argument("--reach", type=int, default=0, help="with --columns: how many cells around a point its nets are told of (``Residual.seen``)")
    ap.add_argument("--sent", action="store_true", help="with --columns: its nets are told what the flow sends beyond the grid does to it from there (``BoxOps.replies``)")
    ap.add_argument("--follow", type=int, default=0, help="the errors of a model that follows the eddies beyond its grid on this finer one (``Kolmogorov.follow``)")
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 128], help="with --columns: the layers of the nets")
    ap.add_argument("--reuse", action="store_true", help="take the errors of the steps that an earlier run has left in --out")
    ap.add_argument("--stop-after-fit", action="store_true")
    ap.add_argument("--out", default="runs/chaos/law")
    a = ap.parse_args()
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    if a.truth and pathlib.Path(a.truth).exists():
        f = np.load(a.truth)
        states, apart = f["states"], f["apart"]
    else:
        fine, coarse = Kolmogorov(n=a.truth_n, Re=a.Re, dt=UNIT / 50, substeps=50), Kolmogorov(n=a.n, Re=a.Re, dt=UNIT / a.substeps, substeps=a.substeps)
        states, apart = truth_run(fine, coarse, jax.random.key(0), a.states, leads=max(a.strides) * a.horizon)
        if a.truth:
            np.savez(a.truth, states=states, apart=apart)
    say(len(states), "states of the truth")
    result = dict(names=NAMES, bands=[list(b) for b in LOCAL_BANDS], Re=a.Re, truth_n=a.truth_n, n=a.n, strides=a.strides, unit=UNIT, problems={})
    problems = {}
    for s in a.strides:
        problems[s] = problem(a, states, apart, s, jax.random.key(s))
        result["problems"][s] = problems[s]["report"]
        r = problems[s]["report"]
        say(f"step {s * UNIT}: patterns hold {r['share_in_patterns_looked_at']}, the forecast foretells {r['taken_off_by_season_and_state']}, "
            f"flow {r.get('column_flow') or {k: r[k] for k in ('loss_looked_at', 'loss_looked_at_gaussian', 'kept_step')}}, column mean {r.get('column_mean')}\n"
            f"        turns {r['turns']}\n        relative {r['relative']}")
        json.dump(result, open(out / "law.json", "w"), indent=1)
    if a.stop_after_fit:
        return
    zero, none = np.zeros(len(NAMES)), np.zeros(len(NAMES))
    none[NAMES.index("err.noise")] = OFF
    law, log = search(list(problems.values()), a)
    say("law", dict(zip(NAMES, law.round(3))))
    result.update(law=law.tolist(), log=log)
    laws = {"one": zero, "no_noise": none, "law": law}
    result["test"] = {s: test(problems[s], laws, a) for s in a.strides}
    for s in a.strides:
        for k, v in result["test"][s].items():
            say(f"step {s * UNIT} {k:9s} return {v['ret']:.3f}  gain {v['gain']:+.3f} +- {v['gain_se']:.3f}  score {v['score']}  spread/error {v['spread_over_error']}")
    json.dump(result, open(out / "law.json", "w"), indent=1)


if __name__ == "__main__":
    main()
