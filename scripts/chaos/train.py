"""Train a correction policy with CEM-RL on one task of the curriculum, with the truth's attractor as the reward.

    python scripts/chaos/train.py --task lorenz --generations 60 --out runs/chaos/lorenz
    python scripts/chaos/train.py --task kolmogorov --generations 40 --out runs/chaos/kolmogorov     (needs hydrogym[jax])
    python scripts/chaos/train.py --task qg --generations 40 --out runs/chaos/qg

Writes ``log.jsonl`` (one line per generation), ``policy.npz`` and ``result.json``: the return on the same held-out
episodes of the model without a correction, with the exact repair (known in a twin experiment) and with the policy.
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
from ncore.chaos import tasks  # noqa: E402
from ncore.chaos.cemrl import CEMRL, CEMRLConfig  # noqa: E402
from ncore.chaos.env import CorrectionEnv, EnvConfig  # noqa: E402

PARTS = ("r_energy", "r_geometry", "r_time", "r_track", "r_wave", "r_entropy", "gate", "alive")


def evaluate(env, att, policy, params, keys):
    tr, info, ret = jax.jit(lambda p: jax.vmap(lambda k: env.rollout(policy, p, k, att))(keys))(params)
    out = {"return": float(ret.mean()), "stderr": float(ret.std() / np.sqrt(len(keys))), "err_end": float(info["err"][:, -1].mean())}
    out.update({k: float(info[k].mean()) for k in PARTS})
    out["action"] = np.round(np.asarray(tr["act"].mean((0, 1))), 3).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lorenz")
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--actor-steps", type=int, default=256)
    ap.add_argument("--cem-only", action="store_true")
    ap.add_argument("--eval-episodes", type=int, default=32)
    ap.add_argument("--grid", type=int, default=0)
    ap.add_argument("--tolerance", type=float, default=1.0, help="widen the reward's regions and tube by this factor at first")
    ap.add_argument("--tolerance-gens", type=int, default=0, help="generations over which the tolerance falls to 1")
    a = ap.parse_args()
    out = pathlib.Path(a.out or f"runs/chaos/{a.task}")
    out.mkdir(parents=True, exist_ok=True)
    task = tasks.make(a.task, **({"n": a.grid} if a.grid else {}))
    t0 = time.time()
    att = A.build(task.model, task.p_true, jax.random.key(a.seed), horizon=task.horizon, **task.bank)
    print(f"attractor of the truth: {att.track.shape[0]} states in {time.time() - t0:.0f}s; predictable share at the last lead {float(A.weight(att)[-1]):.2f}", flush=True)
    env = CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=task.horizon), task.terms)
    keys = jax.random.split(jax.random.key(10_000 + a.seed), a.eval_episodes)
    const = lambda p, o: p  # noqa: E731
    exact = jnp.asarray([task.exact.get(t, 0.0) for t in task.terms], jnp.float32)
    result = {"task": a.task, "terms": list(task.terms), "exact_action": np.asarray(exact).tolist(), "horizon": task.horizon,
              "no_correction": evaluate(env, att, const, 0.0 * exact, keys), "exact_repair": evaluate(env, att, const, exact, keys)}
    print("no correction", result["no_correction"]["return"], " exact repair", result["exact_repair"]["return"], flush=True)
    agent = CEMRL(env, att, CEMRLConfig(episodes=a.episodes, actor_steps=a.actor_steps, use_grad=not a.cem_only), jax.random.key(a.seed))
    log = open(out / "log.jsonl", "w")
    t0 = time.time()
    tol = (lambda g: max(1.0, a.tolerance ** (1.0 - g / max(1, a.tolerance_gens)))) if a.tolerance > 1.0 else None
    for g in range(a.generations):
        h = agent.run(1, every=max(1, a.generations // 20), tolerance=tol)[-1]
        log.write(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h.items()}) + "\n")
        log.flush()
    result["policy"] = evaluate(env, att, agent.policy, agent.state.mu, keys)
    result["seconds"] = time.time() - t0
    result["env_steps"] = agent.steps_per_gen * a.generations
    agent.save(out / "policy.npz")
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: (v["return"], v["action"]) for k, v in result.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
