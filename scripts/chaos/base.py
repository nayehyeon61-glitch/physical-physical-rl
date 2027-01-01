"""What the errors learnt from the reanalysis are worth before any reinforcement learning: ensembles of the task
``earth`` on the test's days, with one part of the learnt errors after the other made good.

    python scripts/chaos/base.py --data DIR --errors runs/chaos/earth_errors/errors.npz --out runs/chaos/earth_base

    none      the dry core as it is
    renewal   the same with the noise of ``Earth.kick`` at the strengths that did best (``scripts/chaos/noise.py``)
    season    the season's part of the errors of a day is made good
    state     and the part that the state foretells
    drawS     and every member draws from the density of the rest (flow matching), with S times its strength
    gauss     the same as draw1 with the global Gaussian that the column's flow starts from
    law       draw1 with the strengths by scale that stage 1 has learnt (``--law``, ``scripts/chaos/law.py``)

``--only`` picks some of them, so that they can run side by side. Writes ``base_<names>.json``.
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
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import tasks  # noqa: E402
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
from train import evaluate, runner  # noqa: E402

OFF = -30.0  # an exponent: the part is not there


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--errors", required=True)
    ap.add_argument("--law", default="")
    ap.add_argument("--only", nargs="+", default=["none", "season", "state", "gauss", "draw1"])
    ap.add_argument("--starts", type=int, default=24)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--first", type=float, default=0.8)
    ap.add_argument("--old-reward", action="store_true", help="the reward of the runs before the learnt errors (``scripts/chaos/train.py``)")
    ap.add_argument("--out", default="runs/chaos/earth_base")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    task = tasks.make("earth", data=a.data, alike=not a.old_reward)
    m, att = task.model, task.attractor if a.old_reward else A.sized(task.attractor)
    names, scale = m.term_names, m.term_scale
    keys, const = jax.random.split(jax.random.key(10_000 + a.seed), a.starts), lambda p, o: p  # noqa: E731
    learnt, runs, result = Residual.load(a.errors), {}, dict(starts=a.starts, members=a.members, days=a.days, old_reward=a.old_reward)
    gauss = copy.copy(learnt)
    if learnt.local is not None:
        gauss.local = copy.copy(learnt.local)
        gauss.local.flow_net = None
    stage1 = dict(zip(*(json.load(open(a.law))[k] for k in ("names", "law")))) if a.law else {}

    def action(**terms):
        v = np.zeros(len(names), np.float32)
        for k, x in terms.items():
            v[names.index(k.replace("__", "."))] = x / scale[names.index(k.replace("__", "."))]
        return jnp.asarray(v)

    for name in a.only:
        t0 = time.time()
        kind = "none" if name in ("none", "renewal") else "gauss" if name == "gauss" else "learnt"
        m.residual = {"none": None, "gauss": gauss, "learnt": learnt}[kind]
        if kind not in runs:  # one compiled program each
            env = EnsembleEnv(m, task.p_model, EnvConfig(horizon=a.days, first=a.first, last=1.0, **(task.env or {}), **({} if a.old_reward else DENSITY)), names, a.members)
            runs[kind] = env, runner(env, att, const)
        act = {"none": action(), "gauss": action(), "renewal": action(noise__cyclone=0.25, noise__small=0.5), "season": action(err__mean=OFF, err__noise=OFF),
               "state": action(err__noise=OFF), "law": jnp.asarray([stage1.get(n, 0.0) for n in names], jnp.float32)}.get(name)
        if act is None:
            act = action(err__noise=float(np.log(float(name[4:]))))
        r = result[name] = evaluate(runs[kind][0], att, const, act, keys, runs[kind][1])
        r["seconds"] = time.time() - t0
        (out / f"base_{'_'.join(a.only)}.json").write_text(json.dumps(result, indent=1))
        print(f"{name}: return {r['return']:.3f} +- {r['stderr']:.3f}  cycle {r['r_cycle']:.3f} scale {r['r_scale']:.3f} geometry {r['r_geometry']:.3f} "
              f"track {r['r_track']:.3f} wave {r['r_wave']:.3f} entropy {r['r_entropy']:.3f} alive {r['alive']:.2f}  ({r['seconds']:.0f}s)")
        for t in [t for t in (1, 3, 5, 8, a.days) if t <= a.days]:
            print(f"   lead {t:2d}  spread {np.round(r['spread_by_scale'][t - 1], 2)}  error of the mean {np.round(r['error_of_mean_by_scale'][t - 1], 2)}  "
                  f"spread/error {np.round(r['spread_over_error'][t - 1], 2)}  score {np.round(r['score_by_scale'][t - 1], 2)}", flush=True)


if __name__ == "__main__":
    main()
