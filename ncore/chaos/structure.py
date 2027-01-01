"""The search for the structure of the correction: Edit Flow proposes which terms the equation has, the reinforcement
learning's reward (the attractor) judges, and the flow learns from what was better.

    round:  parents = the best structures so far
            children = the flow's edits of the parents (and a share of random edits, the exploration)
            score(child) = the return its best strengths reach - penalty * number of terms
            the flow is trained on (parent -> child) where the child is better and on (any -> the best)

With ``critic`` the policy does not learn from single comparisons, which the noise of the reward often turns round, but from a
model of the score that is read from all the scored structures and knows pairs of terms (``Critic``): the flow is trained on
(structure -> where a draw of the critic would take it), and a part of the children are such draws themselves.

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
    extra: float | None = None  # what a second look has added to the score (``search``'s again), None without one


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
    return _cut(rng, s, max_len, keep=s[-1:] if move == "ins" else ())


def _cut(rng, s, max_len, keep=()):
    """At most ``max_len`` terms: what is too many goes by lot, not by its place in the vocabulary (the last terms of it would go from every full structure into which one is put), and never ``keep``."""
    s = set(s)
    while len(s) > max_len:
        s.remove(int(rng.choice(sorted(s - set(keep)))))
    return tuple(sorted(s))


def bare(archive, price: float):
    """A term at the strength nothing says nothing: the equation without it is the same one and has the same return, and it is cheaper by the ``price`` of the term. Those of
    these shorter equations that ``archive`` does not hold, with their scores, which need no run. They have room for terms where the longer ones stood at the limit."""
    out = {}
    for s, v in archive.items():
        c = tuple(i for i in s if v.strengths[i] != 0)
        w = v._replace(score=v.score + price * (len(s) - len(c)))
        if len(c) < len(s) and c not in archive and (c not in out or w.score > out[c].score):
            out[c] = w
    return out


class Quadratic:
    """A linear model of the terms of a structure and of the pairs of its terms, read from some scores,

        y(s) = a + sum_i b_i s_i + sum_(i<j) c_ij s_i s_j + noise,

    with Gaussian priors on the weights (BOCS, Baptista and Poloczek 2018, arXiv:1806.08838, there with a horseshoe prior). How large the weights
    of the terms, those of the pairs and the noise are is not known either: a grid of sizes, each believed as much as it makes the scores
    likely. Weights are ``(a, b [K], c [K, K])`` in units of the score, the last one symmetric with an empty diagonal.
    ``nothing``: the score of the structure without terms. How far below it a structure falls tells nothing about the good ones, and one
    that blows up falls a hundred times farther than a good one rises: all that is lost by more than twice what can be won counts as just that."""

    least = 0.1  # what can be won, where nothing has been won yet

    def __init__(self, S, y, nothing=-np.inf):
        y = np.asarray(y, float)
        mid = max(np.median(y), nothing)
        y = np.maximum(y, mid - 2.0 * max(y.max() - mid, self.least))
        self.S, self.K, self.n, self.mid, self.size = S, S.shape[1], S @ S.T, float(y.mean()), float(y.std()) + 1e-6
        self.y, sizes = (y - self.mid) / self.size, (0.1, 0.2, 0.4, 0.8, 1.6)
        self.priors = [(a, b, c) for a in sizes for b in (0.0,) + sizes for c in (0.05, 0.1, 0.2, 0.4, 0.8)]
        self.known = {}  # the prior's number: the inverse of the covariance of the scores
        ev = []
        for q in self.priors:
            L = np.linalg.cholesky(self._covariance(q))
            ev.append(-0.5 * (np.linalg.solve(L, self.y) ** 2).sum() - np.log(np.diag(L)).sum())
        self.belief = np.exp(np.array(ev) - max(ev))
        self.belief /= self.belief.sum()

    def _covariance(self, q):
        return 9.0 + q[0] ** 2 * self.n + q[1] ** 2 * self.n * (self.n - 1.0) / 2.0 + q[2] ** 2 * np.eye(len(self.y))

    def _weights(self, i, r):
        """The most likely weights for the residuals ``r`` of the scores under the prior ``i`` (all of it standardised)."""
        if i not in self.known:
            self.known[i] = np.linalg.inv(self._covariance(self.priors[i]))
        v, (one, two, _) = self.known[i] @ r, self.priors[i]
        return 9.0 * v.sum(), one**2 * v @ self.S, two**2 * (self.S * v[:, None]).T @ self.S * (1.0 - np.eye(self.K))

    def _units(self, w):
        return self.mid + self.size * w[0], self.size * w[1], self.size * w[2]

    def weights(self):
        """What is to be expected."""
        some = np.argsort(-self.belief)[:20]
        return self._units([sum(self.belief[i] * w for i, w in zip(some, ws)) / self.belief[some].sum() for ws in zip(*(self._weights(i, self.y) for i in some))])

    def unseen(self):
        """What the other scores foretell of each score, ``[n]``, and the scores themselves (as they count here)."""
        some, out = np.argsort(-self.belief)[:20], 0.0
        for i in some:
            self._weights(i, self.y)
            out = out + self.belief[i] / self.belief[some].sum() * (self.y - self.known[i] @ self.y / np.diag(self.known[i]))
        return self.mid + self.size * out, self.mid + self.size * self.y

    def draw(self, rng):
        """One of the functions that the scores leave possible: a draw of the prior, moved by what it misses the scores by."""
        i = int(rng.choice(len(self.priors), p=self.belief))
        one, two, noise = self.priors[i]
        c = np.triu(two * rng.standard_normal((self.K, self.K)), 1)
        w = 3.0 * rng.standard_normal(), one * rng.standard_normal(self.K), c + c.T
        return self._units([u + v for u, v in zip(w, self._weights(i, self.y - value(w, self.S) - noise * rng.standard_normal(len(self.y))))])


def value(w, S):
    """The function with the weights ``w`` at the structures ``S [.., K]`` (0 and 1)."""
    return w[0] + S @ w[1] + 0.5 * ((S @ w[2]) * S).sum(-1)


class Critic:
    """What a structure is worth, as far as the scored ones tell (``Quadratic``). Every one of them tells about each of its terms, so the noise of
    the reward is averaged over all that share it, and terms that help only together have a weight of their own. ``draw`` takes one function
    out of what is still possible (Thompson sampling): where little is known, as about the pairs that no structure has had yet, the draws
    differ, and the search looks there. What a second look has added to some of the scores is a function of its own, read from those alone:
    in one with the rest, to have been looked at twice would seem to be a merit of the terms.

    Structures need not be worth the sum of their terms and pairs, so the critic's word counts for as much as it has been right about scores that
    it had not seen: ``trust``, the share of their variance that the other scores foretell. ``noise``: the standard error of a score."""

    reach = 2  # so many edits at most from a parent: farther away the function is a guess, and where most terms do harm a bad one (trust region)

    def __init__(self, archive, n_terms: int, noise: float = 0.1):
        self.K, self.noise, structs = n_terms, noise, list(archive)
        twice = [s for s in structs if archive[s].extra is not None]
        first, second = {s: archive[s].score - (archive[s].extra or 0.0) for s in structs}, {s: archive[s].extra for s in twice}
        self.seen = [some for some in (first, second) if some is first or len(some) > 1]
        self.of = [Quadratic(self.masks(some), list(some.values()), some.get((), -np.inf)) for some in self.seen]
        guess, y = self.of[0].unseen()
        self.trust = float(np.clip(1.0 - ((y - guess) ** 2).mean() / max(y.var(), 1e-12), 0.0, 1.0))

    def masks(self, structs):
        out = np.zeros((len(structs), self.K))
        for i, s in enumerate(structs):
            out[i, list(s)] = 1.0
        return out

    def weights(self):
        return tuple(sum(w) for w in zip(*(q.weights() for q in self.of)))

    def draw(self, rng):
        return tuple(sum(w) for w in zip(*(q.draw(rng) for q in self.of)))

    def worth(self):
        """{structure: what it is worth} for the scored ones: between its own score, which has the noise of the reward, and what the others foretell of it,
        which has the errors of the quadratic function, each the heavier the smaller its error. The largest of many noisy scores is above all a lucky one."""
        out = {}
        for q, some in zip(self.of, self.seen):
            guess, y = q.unseen()
            misses = max(float(((y - guess) ** 2).mean()) - self.noise**2, 0.0)
            own = misses / (misses + self.noise**2)
            for s, u, v in zip(some, guess, y):
                out[s] = out.get(s, 0.0) + own * v + (1.0 - own) * u
        return out

    def climb(self, start, w, max_len: int):
        """From ``start`` always the best edit of one or of two terms (put in, taken out, exchanged), until none makes the function ``w`` larger or
        ``reach`` edits have been made."""
        s = self.masks([start])[0]
        for _ in range(self.reach):
            turn = 1.0 - 2.0 * s
            g = turn * (w[1] + w[2] @ s)
            G = g[:, None] + g[None] + turn[:, None] * turn[None] * w[2]
            n = s.sum() + turn[:, None] + turn[None]
            G[np.diag_indices(self.K)], n[np.diag_indices(self.K)] = g, s.sum() + turn
            G = np.where(n <= max_len, G, -np.inf)
            i, j = np.unravel_index(int(G.argmax()), G.shape)
            if G[i, j] <= 1e-9:
                break
            s[list({i, j})] = 1.0 - s[list({i, j})]
        return tuple(int(v) for v in np.nonzero(s)[0])


def search(score_fn, n_terms: int, key, rounds: int = 8, children: int = 32, parents: int = 6, explore: float = 0.3, train_steps: int = 150,
           max_len: int = 6, names=None, log=print, begin=(), again=None, critic: bool = False, wishes: int = 256, noise: float = 0.1, known=None, every: bool = False, price: float | None = None):
    """Returns the archive {structure (sorted tuple of term indices): Scored}, the flow and one line of numbers per round.
    ``begin``: structures that are scored first (the closures that are already known, or what an earlier stage has found).
    ``again(archive)``: new scores for some of the structures, asked for whenever the archive has grown and before the policy learns
    from it: a second look, too dear for every structure, at those that seem to be the best.
    ``critic``: as far as a ``Critic`` of all that has been scored can be trusted, the flow is taught by it (``wishes`` pairs per round at the most, beside the
    edits that have made a structure better), and what would be random edits are its draws. ``noise``: the standard error of a score, for the critic.
    ``known``: the archive of an earlier search, to go on from in the place of ``begin``. ``every``: before the last round the best structure is given, one at a time, every term that no
    structure has had so far. Edits drawn from what has done well leave terms out for good: of 49 terms a search of 48 structures had never tried nine, and one of them was worth most of
    what the equation it found lacked (docs/chaos_loop.md, turn 62; early commitment, Landajuela et al. 2021, arXiv 2107.09158).
    ``price``: what a term costs in the score. If it is told, a scored structure with terms at the strength nothing also stands in the archive without them (``bare``)."""
    flow = EditFlow(n_terms, max_len, key=key)
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    name = lambda s: "{" + ", ".join(names[i] if names else str(i) for i in s) + "}"  # noqa: E731

    def evaluate(structs, k):
        masks = np.zeros((len(structs), n_terms), np.float32)
        for i, s in enumerate(structs):
            masks[i, list(s)] = 1.0
        out = [np.asarray(v) for v in score_fn(jnp.asarray(masks), k)]
        return {s: Scored(float(out[0][i]), float(out[1][i]), out[2][i], out[3][i]) for i, s in enumerate(structs)}

    def untried():
        """The best structure with room, and each term that has never been tried."""
        rest = [i for i in range(n_terms) if not any(i in s for s in archive)]
        room = sorted((s for s in archive if len(s) < max_len), key=lambda s: -archive[s].score)
        return [tuple(sorted((*room[0], i))) for i in rest] if room else []

    key, k = jax.random.split(key)
    first = [] if known else [()] + [tuple(sorted(set(b))) for b in begin]
    archive = dict(known or {})
    for i in range(0, len(first), children):
        some = first[i:i + children]
        for _ in range(20 * children):  # what the first batch leaves empty goes to random edits of them
            if len(some) == children:
                break
            c = _random_edit(rng, first[int(rng.integers(len(first)))], n_terms, max_len)
            if c not in first and c not in some:
                some.append(c)
        archive.update({s: v for s, v in evaluate(some + [()] * (children - len(some)), k).items() if s in some})
    if again is not None:
        archive.update(again(archive))
    if price is not None:
        short = bare(archive, price)
        archive.update(short)
        if short and log is not None:
            best = max(short, key=lambda s: short[s].score)
            log(f"{len(short)} structures without their terms at the strength nothing; the best of them {short[best].score:.2f}  {name(best)}")
    history = []
    for r in range(rounds):
        if every and r == rounds - 1:
            rest, before = untried(), max(v.score for v in archive.values())
            for i in range(0, len(rest), children):
                key, k = jax.random.split(key)
                archive.update({s: v for s, v in evaluate(rest[i:i + children] + [()] * (children - len(rest[i:i + children])), k).items() if s in rest})
            if rest and again is not None:
                archive.update(again(archive))
            if price is not None:
                archive.update(bare(archive, price))
            if rest and log is not None:
                log(f"{len(rest)} terms that had never been tried, each with the best structure (score {before:.2f}):", *[f"\n        {archive[s].score:.2f}  {name(s)}" for s in sorted(rest, key=lambda s: -archive[s].score)])
        key, k0, k1, k2 = jax.random.split(key, 4)
        top = sorted(archive, key=lambda s: -archive[s].score)[:parents]
        ps = [top[i % len(top)] for i in range(children)]
        kids = [_cut(rng, c, max_len) for c in flow.propose([list(p) for p in ps], k0, ctx=[archive[p].parts for p in ps])]
        random = rng.random(children) < (1.0 if r == 0 else explore)
        judge = Critic(archive, n_terms, noise) if critic else None
        other = lambda p: judge.climb(p, judge.draw(rng), max_len) if critic and rng.random() < judge.trust else _random_edit(rng, p, n_terms, max_len)  # noqa: B023, E731
        kids = [other(p) if rnd else c for p, c, rnd in zip(ps, kids, random)]
        new = sorted(set(kids) - set(archive))
        for _ in range(20 * children):  # the batch is paid for in any case: what the policy leaves empty goes to random edits of the best
            if len(new) == children:
                break
            c = other(top[int(rng.integers(len(top)))])
            if c not in archive and c not in new:
                new.append(c)
        if new:
            pad = new + [()] * (children - len(new))  # a fixed batch, so that the scorer is compiled once
            archive.update({s: v for s, v in evaluate(pad, k1).items() if s in new})
            if again is not None:
                archive.update(again(archive))
            if price is not None:
                archive.update(bare(archive, price))
        better = [archive[c].score > archive[p].score for p, c in zip(ps, kids)]
        best = max(archive, key=lambda s: archive[s].score)
        for p, c, b in zip(ps, kids, better):
            if b:
                flow.add(list(p), list(c), archive[p].parts)
        for s in list(archive):
            if s != best:
                flow.add(list(s), list(best), archive[s].parts)
        lived = list(flow.pairs)
        if critic:
            judge, some = Critic(archive, n_terms, noise), sorted(archive, key=lambda s: -archive[s].score)[: 4 * parents]
            for i in range(round(wishes * judge.trust)):
                p = some[i % len(some)]
                flow.add(list(p), list(judge.climb(p, judge.draw(rng), max_len)), archive[p].parts)
        flow.train(train_steps, k2)
        flow.pairs = lived  # what this critic wished for is out of date in the next round
        flow_better = float(np.mean([b for b, rnd in zip(better, random) if not rnd])) if (~random).any() else float("nan")
        rand_better = float(np.mean([b for b, rnd in zip(better, random) if rnd])) if random.any() else float("nan")
        history.append(dict(round=r + 1, best=name(best), score=archive[best].score, ret=archive[best].ret, evaluated=len(archive),
                            flow_better=flow_better, random_better=rand_better))
        if log is not None:
            log(f"round {r + 1}: best {name(best)} score {archive[best].score:.2f} (return {archive[best].ret:.2f}); {len(archive)} structures scored; "
                f"children better than their parent: flow {flow_better:.2f}, random edits {rand_better:.2f}")
    return archive, flow, history
