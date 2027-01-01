"""What the noise terms do, before any learning: ensembles of the model (task earth) with the noise at fixed strengths.

    python scripts/chaos/noise.py --data DIR --strengths 0,0 0,0.5 0,1 0.5,0.5 0.5,1 --out runs/chaos/earth_noise

Each pair is the action for the noise in the cyclone waves and in the smaller waves (1 is the term's scale, see
``models.earth``); the other correction terms are off. For ``--starts`` days of the last part of the years
``--members`` runs are made from states an analysis apart. Writes ``noise.json``: for every pair the ensemble's return
and its parts, and by scale and lead the members' spread, the error of their mean, spread over error (1 for an
ensemble whose density holds the truth) and the energy score.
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
from ncore.chaos import tasks  # noqa: E402
from ncore.chaos.env import EnsembleEnv, EnvConfig  # noqa: E402
from train import evaluate, runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--strengths", nargs="+", default=["0,0", "0,0.5", "0,1", "0.5,0.5", "0.5,1"])
    ap.add_argument("--starts", type=int, default=12)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--first", type=float, default=0.8, help="the starts are taken from this share of the days on")
    ap.add_argument("--out", default="runs/chaos/earth_noise")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    task = tasks.make("earth", data=a.data)
    att, noise = task.attractor, tuple(task.model.noise_terms)
    env = EnsembleEnv(task.model, task.p_model, EnvConfig(horizon=a.days, first=a.first, last=1.0, **(task.env or {})), noise, a.members)
    const = lambda p, o: p  # noqa: E731
    run, keys = runner(env, att, const), jax.random.split(jax.random.key(10_000 + a.seed), a.starts)
    result = {"terms": list(noise), "starts": a.starts, "members": a.members, "days": a.days, "scales": ["planetary", "cyclone", "small"], "strengths": {}}
    for pair in a.strengths:
        t0 = time.time()
        action = jnp.asarray([float(v) for v in pair.split(",")], jnp.float32)
        r = evaluate(env, att, const, action, keys, run)
        r["seconds"] = time.time() - t0
        result["strengths"][pair] = r
        (out / "noise.json").write_text(json.dumps(result, indent=1))
        lead = [t for t in (1, 3, 5, 8, a.days) if t <= a.days]
        print(f"noise {pair}: return {r['return']:.3f} +- {r['stderr']:.3f}  cycle {r.get('r_cycle', float('nan')):.3f} scale {r.get('r_scale', float('nan')):.3f} "
              f"geometry {r['r_geometry']:.3f} track {r['r_track']:.3f} wave {r['r_wave']:.3f} entropy {r['r_entropy']:.3f} alive {r['alive']:.2f}  ({r['seconds']:.0f}s)")
        for t in lead:
            print(f"   lead {t:2d}  spread {np.round(r['spread_by_scale'][t - 1], 2)}  error {np.round(r['error_of_mean_by_scale'][t - 1], 2)}  "
                  f"spread/error {np.round(r['spread_over_error'][t - 1], 2)}  score {np.round(r['score_by_scale'][t - 1], 2)}", flush=True)


if __name__ == "__main__":
    main()
