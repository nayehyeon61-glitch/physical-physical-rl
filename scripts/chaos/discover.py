"""Search the structure of the correction with Edit Flow (no language model): which terms does the equation need?

    python scripts/chaos/discover.py --task lorenz --rounds 8 --out runs/chaos/lorenz_structure
"""
import argparse
import json
import pathlib
import sys

import jax
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import structure, tasks  # noqa: E402
from ncore.chaos.env import CorrectionEnv, EnvConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lorenz")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--children", type=int, default=32)
    ap.add_argument("--penalty", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    task = tasks.make(a.task)
    att = A.build(task.model, task.p_true, jax.random.key(a.seed), horizon=task.horizon, **task.bank)
    names = tuple(t for t in task.model.term_names if not t.startswith("err."))  # the strengths of learnt errors do nothing here
    env = CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=task.horizon), names)
    score = structure.constant_scorer(env, att, penalty=a.penalty)
    archive, flow, history = structure.search(score, len(names), jax.random.key(a.seed + 1), rounds=a.rounds, children=a.children, names=names)
    top = sorted(archive, key=lambda s: -archive[s].score)[:8]
    table = [dict(terms=[names[i] for i in s], score=archive[s].score, ret=archive[s].ret,
                  strengths={names[i]: round(float(archive[s].strengths[i]), 3) for i in s}) for s in top]
    for row in table:
        print(f"{row['score']:7.2f}  return {row['ret']:6.2f}  {row['strengths']}")
    print("exact repair of the twin experiment:", task.exact)
    if a.out:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "structure.json").write_text(json.dumps(dict(task=a.task, exact=task.exact, history=history, top=table), indent=1))


if __name__ == "__main__":
    main()
