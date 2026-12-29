"""Train a correction policy with CEM-RL on one task of the curriculum, with the truth's attractor as the reward.

    python scripts/chaos/train.py --task lorenz --generations 60 --out runs/chaos/lorenz
    python scripts/chaos/train.py --task kolmogorov --generations 40 --out runs/chaos/kolmogorov     (needs hydrogym[jax])
    python scripts/chaos/train.py --task qg --generations 40 --out runs/chaos/qg
    python scripts/chaos/train.py --task earth --data DIR --generations 30 --out runs/chaos/earth    (needs dinosaur and the
                                                 reanalysis written by scripts/chaos/era5_fetch.py into DIR)
    python scripts/chaos/train.py --task earth --data DIR --roadmap --generations 20 --out runs/chaos/earth_roadmap

Writes ``log.jsonl`` (one line per generation), ``policy.npz`` and ``result.json``: the return on the same held-out
episodes of the model without a correction, with the exact repair (known in a twin experiment) and with the policy.
Where the truth is the reanalysis there is no exact repair; the policy is trained on episodes that start in the first
part of the years and tested on the last part (``--holdout``), and its mean action is given for the two halves of the
year. ``--generated 2048`` trains with a generated attractor as the reward's region and also reports the result
judged with the truth's own cloud.

``--roadmap`` learns in the stages that the truth's own loss of predictability sets (``ncore.chaos.roadmap``): the
horizon grows from the lead at which the smallest scale is lost to the whole episode, with the same number of model
days in every generation (more episodes while they are short). After every stage the gate is read on days that are
neither learnt on nor in the test (``--validate``). ``--plain`` (task earth) is the reading of the first runs, without
the scales.

``--ensemble M`` learns with the forecast as a density (``env.EnsembleEnv``): M runs from states an analysis apart, the
short-term attractor judged by the energy score of the members. ``--noise`` gives the agent the model's noise terms as
well (task earth: the strength with which the cyclone waves and the smaller waves are renewed at random), and the test
is then also made with the same policy and its noise switched off. The result has the members' spread, the error of
their mean and the score for every scale and lead. ``--horizon`` shortens the episodes.

    python scripts/chaos/train.py --task earth --data DIR --ensemble 3 --noise --horizon 10 --generations 14 --out runs/chaos/earth_ensemble_rl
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
from ncore.chaos.env import CorrectionEnv, EnsembleEnv, EnvConfig  # noqa: E402

from ncore.chaos import roadmap  # noqa: E402

PARTS = ("r_energy", "r_cycle", "r_scale", "r_geometry", "r_time", "r_track", "r_wave", "r_entropy", "gate", "alive")


def evaluate(env, att, policy, params, keys, run=None):
    """The episodes ``keys`` with ``policy(params, obs)``. ``run``: an already compiled ``runner`` of this policy."""
    tr, info, ret = (run or runner(env, att, policy))(params, keys)
    out = {"return": float(ret.mean()), "stderr": float(ret.std() / np.sqrt(len(keys))), "err_end": float(info["err"][:, -1].mean()),
           "returns": np.round(np.asarray(ret), 3).tolist()}
    out.update({k: float(info[k].mean()) for k in PARTS if k in info})
    flat = lambda v: np.asarray(v).reshape(len(keys), -1, v.shape[-1])  # noqa: E731  [episodes, steps (x members), ..]
    out["action"] = np.round(flat(tr["act"]).mean((0, 1)), 3).tolist()
    if "err_b" in info:  # the error of every scale at every lead, in units of that scale's size on the attractor
        out["err_by_scale"] = np.round(np.asarray(info["err_b"].mean(0)), 3).tolist()
    if "spread_b" in info:  # an ensemble: by lead and scale, in the same units, over the episodes that were alive
        live = np.asarray(info["alive"], np.float32)[..., None]
        mean = lambda k: (np.asarray(info[k]) * live).sum(0) / np.maximum(live.sum(0), 1.0)  # noqa: E731
        rms = lambda k: np.sqrt((np.asarray(info[k]) ** 2 * live).sum(0) / np.maximum(live.sum(0), 1.0))  # noqa: E731
        spread, err = rms("spread_b"), rms("mean_err_b")
        members = tr["act"].shape[-2]
        out.update(members=int(members), score_by_scale=np.round(mean("score_b"), 3).tolist(), spread_by_scale=np.round(spread, 3).tolist(),
                   error_of_mean_by_scale=np.round(err, 3).tolist(),
                   # the mean of M members of a reliable ensemble errs by the spread times sqrt(1 + 1/M)
                   spread_over_error=np.round(spread * np.sqrt(1.0 + 1.0 / members) / np.maximum(err, 1e-9), 3).tolist())
    if att.context is not None:  # the last number the policy reads is the cosine of the time of the year: > 0 around January
        act, january = flat(tr["act"]).mean(1), flat(tr["obs"])[:, 0, -1] > 0
        for name, sel in (("action_oct_mar", january), ("action_apr_sep", ~january)):
            out[name] = np.round(act[sel].mean(0), 3).tolist() if sel.any() else None
    return out


def runner(env, att, policy):
    return jax.jit(lambda p, keys: jax.vmap(lambda k: env.rollout(policy, p, k, att))(keys))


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
    ap.add_argument("--validate", type=float, default=None, help="with a reanalysis: the share of the days before the test that is "
                    "not learnt on and on which the roadmap's gates are read (0.1 with --roadmap, else 0)")
    ap.add_argument("--generated", type=int, default=0, help="> 0: the reward's region is this many samples of a generative model "
                    "(flow matching) of the attractor in place of the truth's own cloud")
    ap.add_argument("--roadmap", action="store_true", help="learn in stages of growing horizon, set by when each scale stops being predictable")
    ap.add_argument("--plain", action="store_true", help="task earth: the reading of the first runs (no scales, one tube)")
    ap.add_argument("--ensemble", type=int, default=0, help="> 0: learn with this many runs side by side, judged as a density")
    ap.add_argument("--eval-members", type=int, default=0, help="the members of the test's ensembles (those of --ensemble by default)")
    ap.add_argument("--noise", action="store_true", help="with --ensemble: the agent also sets the model's noise terms")
    ap.add_argument("--horizon", type=int, default=0, help="the length of an episode, if shorter than the task's")
    a = ap.parse_args()
    out = pathlib.Path(a.out or f"runs/chaos/{a.task}")
    out.mkdir(parents=True, exist_ok=True)
    task = tasks.make(a.task, **({"n": a.grid} if a.grid else {}), **({"data": a.data} if a.data else {}), **({"by_scale": False} if a.plain else {}))
    t0 = time.time()
    att = task.attractor if task.attractor is not None else A.build(task.model, task.p_true, jax.random.key(a.seed), horizon=task.horizon, **task.bank)
    print(f"attractor of the truth: {att.track.shape[0]} states in {time.time() - t0:.0f}s; predictable share at the last lead {float(A.weight(att)[-1]):.2f}", flush=True)
    truth = att
    if a.generated:
        from ncore.chaos import flow
        att, _, report = flow.generated_attractor(att, jax.random.key(a.seed + 1), n=a.generated)
        generated = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in report.items() if np.ndim(v) == 0}
        print("generated attractor:", generated, flush=True)
    # data: learn on the first years, read the gates on the next part, test on the last
    data = task.attractor is not None
    test_from = (1.0 - a.holdout) if data else 0.0
    learn_to = test_from - ((0.1 if a.roadmap else 0.0) if a.validate is None else a.validate) if data else 1.0
    cfg = EnvConfig(horizon=task.horizon, **(task.env or {}))
    horizon = min(a.horizon, task.horizon) if a.horizon else task.horizon
    noise = tuple(getattr(task.model, "noise_terms", ())) if a.noise else ()
    if a.noise and not (a.ensemble and noise):
        raise SystemExit("--noise needs --ensemble and a model with noise terms")
    task = task._replace(terms=tuple(task.terms) + noise)

    def make_env(h, first, last, members=a.ensemble):
        c = cfg._replace(horizon=h, first=first, last=last)
        return EnsembleEnv(task.model, task.p_model, c, task.terms, members) if members else CorrectionEnv(task.model, task.p_model, c, task.terms)

    test = make_env(horizon, test_from, 1.0, a.eval_members or a.ensemble)
    keys = jax.random.split(jax.random.key(10_000 + a.seed), a.eval_episodes)
    const = lambda p, o: p  # noqa: E731
    exact = jnp.asarray([task.exact.get(t, 0.0) for t in task.terms], jnp.float32)
    result = {"task": a.task, "terms": list(task.terms), "exact_action": np.asarray(exact).tolist() if task.exact else None, "horizon": horizon,
              "learnt_on": [0.0, learn_to], "tested_on": [test_from, 1.0], **({"members": a.ensemble} if a.ensemble else {})}
    stages = [h for h in roadmap.stages(att) if h < horizon] + [horizon] if a.roadmap else [horizon]
    if att.band is not None:
        result["conditions"] = roadmap.conditions(att, task.report)
        print("roadmap:", [(c["scale"], round(c["rate_per_day"], 2), round(c["lead_half"], 1)) for c in result["conditions"]["scales"]], "stages", stages, flush=True)
    log = open(out / "log.jsonl", "w")
    t0, agent, steps, gates = time.time(), None, 0, []
    tol = (lambda g: max(1.0, a.tolerance ** (1.0 - g / max(1, a.tolerance_gens)))) if a.tolerance > 1.0 else None
    per = max(1, a.generations // len(stages))
    for s, h in enumerate(stages):
        gens = per if s < len(stages) - 1 else a.generations - per * (len(stages) - 1)
        episodes = max(a.episodes, int(round(a.episodes * horizon / h)))  # the same model days in every generation
        new = CEMRL(make_env(h, 0.0, learn_to), att, CEMRLConfig(episodes=episodes, actor_steps=a.actor_steps, use_grad=not a.cem_only), jax.random.key(a.seed + s))
        if agent is not None:  # the next stage starts from the policies of the last one; its critic learns the longer horizon anew
            new.state = new.state._replace(mu=agent.state.mu, var=agent.state.var, eps=agent.state.eps)
        agent = new
        zero = jnp.zeros_like(agent.state.mu)  # an actor with no weights is the model without a correction
        if s == 0:
            run_test = runner(test, att, agent.policy)
            result["no_correction"] = evaluate(test, att, agent.policy, zero, keys, run_test)
            if task.exact:
                result["exact_repair"] = evaluate(test, att, const, exact, keys)
            print("no correction", result["no_correction"]["return"], " exact repair", result.get("exact_repair", {}).get("return"), flush=True)
        for g in range(gens):
            row = agent.run(1, every=max(1, a.generations // 20), tolerance=tol)[-1]
            log.write(json.dumps({"stage": s, "horizon": h, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in row.items()}}) + "\n")
            log.flush()
        steps += agent.steps_per_gen * gens
        if a.roadmap and data and learn_to < test_from:  # the gate of this stage, on days between the learning and the test
            gate_env = make_env(h, learn_to, test_from)
            run_gate, gate_keys = runner(gate_env, att, agent.policy), jax.random.split(jax.random.key(20_000 + a.seed + s), max(8, a.eval_episodes // 2))
            ret = [np.asarray(run_gate(p, gate_keys)[2]) for p in (agent.state.mu, zero)]
            gates.append({"stage": s, "horizon": h, "generations": gens, "episodes": episodes, "policy": float(ret[0].mean()), "no_correction": float(ret[1].mean()),
                          **roadmap.gate(ret[0], ret[1])})
            print("gate", gates[-1], flush=True)
    result["policy"] = evaluate(test, att, agent.policy, agent.state.mu, keys, run_test)
    if noise:  # the same policy with its noise switched off: what the noise itself is worth
        quiet = jnp.asarray([0.0 if t in noise else 1.0 for t in task.terms])
        result["policy_without_noise"] = evaluate(test, att, lambda p, o: agent.policy(p, o) * quiet, agent.state.mu, keys)
    if gates:
        result["gates"] = gates
    if a.generated:  # the same episodes judged with the truth's own cloud
        result["generated"] = generated
        run_truth = runner(test, truth, agent.policy)
        result["no_correction_truth_cloud"] = evaluate(test, truth, agent.policy, zero, keys, run_truth)
        result["policy_truth_cloud"] = evaluate(test, truth, agent.policy, agent.state.mu, keys, run_truth)
    d = np.asarray(result["policy"]["returns"]) - np.asarray(result["no_correction"]["returns"])
    result["paired_gain"] = {"gain": float(d.mean()), "stderr": float(d.std() / np.sqrt(len(d))), "better_in": int((d > 0).sum()), "of": int(len(d))}
    result["seconds"] = time.time() - t0
    result["env_steps"] = steps
    agent.save(out / "policy.npz")
    if data:  # the experience of the last stage, for a world model
        np.savez_compressed(out / "transitions.npz", **agent.transitions())
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: (v["return"], v["stderr"], v["action"]) for k, v in result.items() if isinstance(v, dict) and "return" in v}, indent=1))
    print("paired gain", result["paired_gain"])


if __name__ == "__main__":
    main()
