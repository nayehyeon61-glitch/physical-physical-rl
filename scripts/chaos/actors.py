"""Stage 1 for the actor at every point: does the reward of a whole episode make a better correction than the pairs of
single steps it began with? In the box of turbulence, where it can be tried in minutes before the globe.

    python scripts/chaos/law.py --out runs/chaos/law                       # learns the errors of a step from pairs
    python scripts/chaos/actors.py --errors runs/chaos/law --out runs/chaos/actors

The environment is the one of ``scripts/chaos/law.py`` for one length of the step (``--stride``). Three agents learn on
the first part of the truth's run by the gradient through the model (``ncore.chaos.apg``) and are tested on the last:

    strengths   a policy that sets the law's strengths from the state of the whole box, step by step
    columns     the net that corrects every point goes on learning (its strengths stay at one)
    both

Writes ``actors.json``: the return, its parts and the score by scale and lead, against the correction as the pairs made it.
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
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos.apg import APG, APGConfig  # noqa: E402
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig  # noqa: E402
from ncore.chaos.models.kolmogorov import KolmoParams, Kolmogorov, local_bank  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
from law import NAMES, UNIT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", default="runs/chaos/law")
    ap.add_argument("--truth", required=True, help="the truth's run that scripts/chaos/law.py has written (its --truth)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--Re", type=float, default=300.0)
    ap.add_argument("--substeps", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--columns", type=float, default=3e-4)
    ap.add_argument("--share", type=float, default=0.8)
    ap.add_argument("--test-episodes", type=int, default=64)
    ap.add_argument("--only", nargs="+", default=["strengths", "columns", "both"])
    ap.add_argument("--out", default="runs/chaos/actors")
    a = ap.parse_args()
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    f = np.load(a.truth)
    m = Kolmogorov(n=a.n, Re=a.Re, dt=UNIT / a.substeps, substeps=a.substeps * a.stride)
    att = A.sized(local_bank(m, f["states"], f["apart"], a.stride, a.horizon))
    m.residual = Residual.load(pathlib.Path(a.errors) / f"errors_{a.stride}.npz")
    make = lambda first, last: EnsembleEnv(m, KolmoParams(), EnvConfig(horizon=a.horizon, first=first, last=last, clip=5.0, **DENSITY), NAMES, a.members)  # noqa: E731
    keys = jax.random.split(jax.random.key(7), a.test_episodes)

    def test(agent, mu):
        env = make(a.share, 1.0)
        env.of_model = agent.env.of_model
        ret, info = jax.jit(lambda p: jax.lax.map(lambda k: (lambda tr, info, ret: (ret, info))(*env.rollout(agent.policy, p, k, att)), keys, batch_size=8))(mu)
        return np.asarray(ret), {k: np.asarray(v) for k, v in info.items()}

    result = dict(stride=a.stride, step=UNIT * a.stride, horizon=a.horizon, window=a.window, members=a.members, steps=a.steps, episodes=a.episodes)
    start = None
    for name in a.only:
        agent = APG(make(0.0, a.share), att, APGConfig(window=a.window, episodes=a.episodes, side_by_side=a.episodes, lr=a.lr, steps=a.steps,
                                                       columns=0.0 if name == "strengths" else a.columns), jax.random.key(1))
        if name == "columns":
            agent.rate = agent.rate * (agent.rate != 1.0)  # the policy of the strengths stays at nothing
        if start is None:
            start = test(agent, agent.state.mu)
        agent.run(a.steps, every=max(1, a.steps // 5))
        ret, info = test(agent, agent.state.mu)
        for which, (r, i) in (("pairs", start), (name, (ret, info))):
            d = r - start[0]
            result[which] = dict(ret=float(r.mean()), gain=float(d.mean()), gain_se=float(d.std() / np.sqrt(len(d))), better_in=float((d > 0).mean()),
                                 **{k: round(float(i[k].mean()), 4) for k in ("r_track", "r_energy", "r_geometry", "r_wave", "r_entropy")},
                                 score=i["score_b"].mean(0).round(4).tolist(), error_of_mean=np.sqrt((i["mean_err_b"] ** 2).mean(0)).round(4).tolist(),
                                 spread=np.sqrt((i["spread_b"] ** 2).mean(0)).round(4).tolist())
        r = result[name]
        s0, s1 = (np.array(result[k]["score"]) for k in ("pairs", name))
        print(f"{time.time() - t0:5.0f}s {name}: return {result['pairs']['ret']:.3f} -> {r['ret']:.3f}  gain {r['gain']:.3f} +- {r['gain_se']:.3f} (better in {r['better_in']:.0%})  "
              f"score at the last step / before, by scale {(s1[-1] / s0[-1]).round(3)}, mean over the steps {(s1.mean(0) / s0.mean(0)).round(3)}", flush=True)
        agent.save(out / f"{name}.npz")
        (out / "actors.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
