"""The search for the structure of the correction: Edit Flow proposes which terms the equation has, the reinforcement
learning's reward (the attractor) judges, and the flow learns from what was better.

    round:  parents = the best structures so far
            children = the flow's edits of the parents (and a share of random edits, the exploration)
            score(child) = the return its best strengths reach - penalty * number of terms
            the flow is trained on (parent -> child) where the child is better and on (any -> the best)

The flow is told what is wrong with the parent: the shares of the three parts of the reward (energy, geometry, time)
that the parent misses. ``constant_scorer`` finds the strengths of a structure with the cross-entropy method over
constant strengths; a scorer that trains a policy for every structure (``ncore.chaos.cemrl``) fits the same search.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos.editflow import EditFlow


class Scored(NamedTuple):
    score: float
    ret: float
    parts: np.ndarray  # [3] the missing shares of energy, geometry, time
    strengths: np.ndarray


def constant_scorer(env, att, pop: int = 16, gens: int = 12, episodes: int = 4, sigma0: float = 0.5, penalty: float = 0.5):
    """``score(masks [B, K], key)`` for an environment over all K terms: per structure the best constant strengths."""
    K, H = env.act_dim, env.cfg.horizon
    const = lambda p, o: p  # noqa: E731

    def one(mask, key):
        def gen(carry, k):
            mu, sd = carry
            k0, k1 = jax.random.split(k)
            a = jnp.clip(mu + sd * jax.random.normal(k0, (pop, K)), -1.0, 1.0) * mask
            fit = jax.vmap(lambda ai: jax.vmap(lambda kk: env.rollout(const, ai, kk, att)[2])(jax.random.split(k1, episodes)).mean())(a)
            best = a[jnp.argsort(-fit)[: pop // 2]]
            return (best.mean(0), best.std(0) + 0.02), None

        k0, k1 = jax.random.split(key)
        (mu, _), _ = jax.lax.scan(gen, (jnp.zeros(K), sigma0 * jnp.ones(K)), jax.random.split(k0, gens))
        _, info, ret = jax.vmap(lambda kk: env.rollout(const, mu * mask, kk, att))(jax.random.split(k1, 4 * episodes))
        parts = 1.0 - jnp.stack([info["r_energy"].mean(), info["r_geometry"].mean(), info["r_time"].mean()])
        return ret.mean() - penalty * mask.sum(), ret.mean(), parts, mu * mask

    return jax.jit(lambda masks, key: jax.vmap(one)(masks, jax.random.split(key, masks.shape[0])))


def _random_edit(rng, s, n_terms, max_len):
    s = list(s)
    move = rng.choice(["ins", "del", "sub"]) if s else "ins"
    if move == "ins" or not s:
        s.append(int(rng.integers(n_terms)))
    elif move == "del":
        s.pop(int(rng.integers(len(s))))
    else:
        s[int(rng.integers(len(s)))] = int(rng.integers(n_terms))
    return tuple(sorted(set(s)))[:max_len]


def search(score_fn, n_terms: int, key, rounds: int = 8, children: int = 32, parents: int = 6, explore: float = 0.3, train_steps: int = 150,
           max_len: int = 6, names=None, log=print, begin=(), again=None):
    """Returns the archive {structure (sorted tuple of term indices): Scored}, the flow and one line of numbers per round.
    ``begin``: structures that are scored first (the closures that are already known, or what an earlier stage has found).
    ``again(archive)``: new scores for some of the structures, asked for whenever the archive has grown and before the policy learns
    from it: a second look, too dear for every structure, at those that seem to be the best."""
    flow = EditFlow(n_terms, max_len, key=key)
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    name = lambda s: "{" + ", ".join(names[i] if names else str(i) for i in s) + "}"  # noqa: E731

    def evaluate(structs, k):
        masks = np.zeros((len(structs), n_terms), np.float32)
        for i, s in enumerate(structs):
            masks[i, list(s)] = 1.0
        out = [np.asarray(v) for v in score_fn(jnp.asarray(masks), k)]
        return {s: Scored(float(out[0][i]), float(out[1][i]), out[2][i], out[3][i]) for i, s in enumerate(structs)}

    key, k = jax.random.split(key)
    first = [()] + [tuple(sorted(set(b))) for b in begin]
    archive = {}
    for i in range(0, len(first), children):
        some = first[i:i + children]
        archive.update({s: v for s, v in evaluate(some + [()] * (children - len(some)), k).items() if s in first})
    if again is not None:
        archive.update(again(archive))
    history = []
    for r in range(rounds):
        key, k0, k1, k2 = jax.random.split(key, 4)
        top = sorted(archive, key=lambda s: -archive[s].score)[:parents]
        ps = [top[i % len(top)] for i in range(children)]
        kids = [tuple(sorted(set(c)))[:max_len] for c in flow.propose([list(p) for p in ps], k0, ctx=[archive[p].parts for p in ps])]
        random = rng.random(children) < (1.0 if r == 0 else explore)
        kids = [_random_edit(rng, p, n_terms, max_len) if rnd else c for p, c, rnd in zip(ps, kids, random)]
        new = sorted(set(kids) - set(archive))
        for _ in range(20 * children):  # the batch is paid for in any case: what the policy leaves empty goes to random edits of the best
            if len(new) == children:
                break
            c = _random_edit(rng, top[int(rng.integers(len(top)))], n_terms, max_len)
            if c not in archive and c not in new:
                new.append(c)
        if new:
            pad = new + [()] * (children - len(new))  # a fixed batch, so that the scorer is compiled once
            archive.update({s: v for s, v in evaluate(pad, k1).items() if s in new})
            if again is not None:
                archive.update(again(archive))
        better = [archive[c].score > archive[p].score for p, c in zip(ps, kids)]
        for p, c, b in zip(ps, kids, better):
            if b:
                flow.add(list(p), list(c), archive[p].parts)
        best = max(archive, key=lambda s: archive[s].score)
        for s in list(archive):
            if s != best:
                flow.add(list(s), list(best), archive[s].parts)
        flow.train(train_steps, k2)
        flow_better = float(np.mean([b for b, rnd in zip(better, random) if not rnd])) if (~random).any() else float("nan")
        rand_better = float(np.mean([b for b, rnd in zip(better, random) if rnd])) if random.any() else float("nan")
        history.append(dict(round=r + 1, best=name(best), score=archive[best].score, ret=archive[best].ret, evaluated=len(archive),
                            flow_better=flow_better, random_better=rand_better))
        if log is not None:
            log(f"round {r + 1}: best {name(best)} score {archive[best].score:.2f} (return {archive[best].ret:.2f}); {len(archive)} structures scored; "
                f"children better than their parent: flow {flow_better:.2f}, random edits {rand_better:.2f}")
    return archive, flow, history
