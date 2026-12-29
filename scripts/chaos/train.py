"""Train a correction policy with CEM-RL on one task of the curriculum, with the truth's attractor as the reward.

    python scripts/chaos/train.py --task lorenz --generations 60 --out runs/chaos/lorenz
    python scripts/chaos/train.py --task kolmogorov --generations 40 --out runs/chaos/kolmogorov     (needs hydrogym[jax])
    python scripts/chaos/train.py --task qg --generations 40 --out runs/chaos/qg
    python scripts/chaos/train.py --task earth --data DIR --generations 30 --out runs/chaos/earth    (needs dinosaur and the
                                                 reanalysis written by scripts/chaos/era5_fetch.py into DIR)

Writes ``log.jsonl`` (one line per generation), ``policy.npz`` and ``result.json``: the return on the same held-out
episodes of the model without a correction, with the exact repair (known in a twin experiment) and with the policy.
Where the truth is the reanalysis there is no exact repair; the policy is trained on episodes that start in the first
part of the years and tested on the last part (``--holdout``), and its mean action is given for the two halves of the
year. ``--generated 2048`` trains with a generated attractor as the reward's region and also reports the result
judged with the truth's own cloud.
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
    out = {"return": float(ret.mean()), "stderr": float(ret.std() / np.sqrt(len(keys))), "err_end": float(info["err"][:, -1].mean()),
           "returns": np.round(np.asarray(ret), 3).tolist()}
    out.update({k: float(info[k].mean()) for k in PARTS})
    out["action"] = np.round(np.asarray(tr["act"].mean((0, 1))), 3).tolist()
    if att.context is not None:  # the last number the policy reads is the cosine of the time of the year: > 0 around January
        act, january = np.asarray(tr["act"].mean(1)), np.asarray(tr["obs"][:, 0, -1]) > 0
        for name, sel in (("action_oct_mar", january), ("action_apr_sep", ~january)):
            out[name] = np.round(act[sel].mean(0), 3).tolist() if sel.any() else None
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
    ap.add_argument("--data", default="", help="the directory of the reanalysis (task earth)")
    ap.add_argument("--holdout", type=float, default=0.2, help="with a reanalysis: the last share of the days, kept for the test")
    ap.add_argument("--generated", type=int, default=0, help="> 0: the reward's region is this many samples of a generative model "
                    "(flow matching) of the attractor in place of the truth's own cloud")
    a = ap.parse_args()
    out = pathlib.Path(a.out or f"runs/chaos/{a.task}")
    out.mkdir(parents=True, exist_ok=True)
    task = tasks.make(a.task, **({"n": a.grid} if a.grid else {}), **({"data": a.data} if a.data else {}))
    t0 = time.time()
    att = task.attractor if task.attractor is not None else A.build(task.model, task.p_true, jax.random.key(a.seed), horizon=task.horizon, **task.bank)
    print(f"attractor of the truth: {att.track.shape[0]} states in {time.time() - t0:.0f}s; predictable share at the last lead {float(A.weight(att)[-1]):.2f}", flush=True)
    truth = att
    if a.generated:
        from ncore.chaos import flow
        att, _, report = flow.generated_attractor(att, jax.random.key(a.seed + 1), n=a.generated)
        print("generated attractor:", {k: round(float(v), 4) for k, v in report.items() if np.ndim(v) == 0}, flush=True)
    split = (1.0 - a.holdout) if task.attractor is not None else None  # data: learn on the first years, test on the last
    cfg = EnvConfig(horizon=task.horizon, **(task.env or {}))
    env = CorrectionEnv(task.model, task.p_model, cfg if split is None else cfg._replace(last=split), task.terms)
    test = env if split is None else CorrectionEnv(task.model, task.p_model, cfg._replace(first=split), task.terms)
    keys = jax.random.split(jax.random.key(10_000 + a.seed), a.eval_episodes)
    const = lambda p, o: p  # noqa: E731
    exact = jnp.asarray([task.exact.get(t, 0.0) for t in task.terms], jnp.float32)
    result = {"task": a.task, "terms": list(task.terms), "exact_action": np.asarray(exact).tolist() if task.exact else None, "horizon": task.horizon,
              "no_correction": evaluate(test, att, const, 0.0 * exact, keys)}
    if task.exact:
        result["exact_repair"] = evaluate(test, att, const, exact, keys)
    print("no correction", result["no_correction"]["return"], " exact repair", result.get("exact_repair", {}).get("return"), flush=True)
    agent = CEMRL(env, att, CEMRLConfig(episodes=a.episodes, actor_steps=a.actor_steps, use_grad=not a.cem_only), jax.random.key(a.seed))
    log = open(out / "log.jsonl", "w")
    t0 = time.time()
    tol = (lambda g: max(1.0, a.tolerance ** (1.0 - g / max(1, a.tolerance_gens)))) if a.tolerance > 1.0 else None
    for g in range(a.generations):
        h = agent.run(1, every=max(1, a.generations // 20), tolerance=tol)[-1]
        log.write(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h.items()}) + "\n")
        log.flush()
    result["policy"] = evaluate(test, att, agent.policy, agent.state.mu, keys)
    if a.generated:  # the same episodes judged with the truth's own cloud
        result["no_correction_truth_cloud"] = evaluate(test, truth, const, 0.0 * exact, keys)
        result["policy_truth_cloud"] = evaluate(test, truth, agent.policy, agent.state.mu, keys)
    result["seconds"] = time.time() - t0
    result["env_steps"] = agent.steps_per_gen * a.generations
    agent.save(out / "policy.npz")
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: (v["return"], v["stderr"], v["action"]) for k, v in result.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
