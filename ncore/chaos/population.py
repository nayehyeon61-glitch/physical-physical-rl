"""A population of actors that is one ensemble, and the attractor as its guide.

CEM-RL (Pourchot & Sigaud 2019) keeps a density of actors, lets the gradient of a critic better half of them, tries them all and moves the density to those
that did best. Here an actor is a member of an ensemble forecast: the given equations with strengths of the chaos terms, a learnt physics N_i(x) and an
epsilon_i of its own (own.* in ``equation.OWN``). Three things are other than in the paper:

    answer   there it is the mean actor, and the spread of the actors is there to explore. Of a chaotic system the density is the answer: how wide the members'
             physics and epsilons are spread (own.*) is learnt with the other strengths, and what is there only to explore is small and shrinks;
    reward   an ensemble is right or wrong as a whole. An actor gets what it brings to the score of its ensemble (``env.credits``): much if it is near to what
             came and the others are not there already. It has three parts, those of the environment's reward, and every part has a vote of its own
             (``runner``): the balances of the given equations, being inside the attractor, and what dies and is born in every interval;
    critic   the attractor that flow matching has learnt from the truth, as in DeepMimic (Peng et al. 2018) the motion that is to be imitated. ``Guide`` begins
             anywhere on the attractor's own paths, asks for one day only and knows the direction in which the strengths are wrong. The reward then
             decides whether an actor that has followed it is a better one.

The reward itself is DeepMimic's sum of an imitation (the attractor's density at every lead) and a task (the path that the truth took).
"""
from __future__ import annotations

import copy
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import generate
from ncore.chaos.attractor import root
from ncore.chaos.env import DENSITY, EnsembleEnv, EnvConfig
from ncore.chaos.equation import Pair
from ncore.chaos.spread import parts, spread


# ---- the guide
class Day(NamedTuple):
    """What one day does at ``n`` states of the attractor, as inner products by groups of numbers: ``gram [n, Q, B, B]``. The basis: what a unit of
    every deterministic term changes, of every random term ``J`` draws of it, the versions of the members' physics, and ``F`` draws of the attractor's own model."""
    gram: Any
    terms: Any  # [B] the term that an element belongs to (-1: a draw of the attractor's model, -2: a version of the physics)
    draw: Any  # [B] its number among those of the same term


def paths(model, p, att, starts, days, key):
    """States on the free paths of the generating ``model`` from the days ``starts`` of the bank: ``(states [n, ..], rows [n])`` after each of ``days``."""
    starts, days = jnp.asarray(starts, jnp.int32), np.asarray(days)

    def one(q):
        i, k = q
        x = jax.tree.map(lambda v: v[i], att.states)

        def f(x, t):
            x = model.step(x, generate._params(p, att, i + t), None, jax.random.fold_in(k, t))
            return x, x.x

        return jax.tree.map(lambda v: v[days - 1], jax.lax.scan(f, model.wake(jax.random.fold_in(k, 10**7), x), jnp.arange(int(days.max())))[1])

    x = spread(lambda i, k: jax.lax.map(one, (i, k), batch_size=max(1, 8 // parts())))(starts, jax.random.split(key, len(starts)))
    return jax.tree.map(lambda v: v.reshape((-1,) + v.shape[2:]), x), np.asarray(starts[:, None] + days).ravel()


def one_day(eq, gen, p, att, states, rows, on, forms, key, groups, draws: int = 4, of: int = 8, unit: float = 0.3, batch: int = 4) -> Day:
    """``on``: the terms (their numbers) whose strengths are asked for; ``forms [K]``: the coefficients of the forms of the births; ``groups [D]``: the
    group of every number of a state (-1: in none). What a term does in a day is taken for linear in its strength; the given equations move it on meanwhile."""
    m, K, Q = eq.model, eq.n_terms, int(np.max(groups)) + 1
    det, ran = [k for k in on if not eq.random[k] and not eq.form[k]], [k for k in on if eq.random[k]]
    ops = copy.copy(eq.ops)
    ops.m = copy.copy(m)
    ops.m.given = None
    bare = copy.copy(eq)
    bare.ops = ops
    V = getattr(eq.ops, "versions", 0)
    order = np.argsort(np.where(groups < 0, Q, groups), kind="stable")
    count = np.bincount(np.where(groups < 0, Q, groups), minlength=Q + 1)
    edges = np.concatenate([[0], np.cumsum(count)])
    w, forms = jnp.asarray(m.weight, jnp.float32), jnp.asarray(forms, jnp.float32)
    of_unit = lambda k: forms + unit * jnp.asarray(np.eye(K)[k], jnp.float32)  # noqa: E731

    def one(q):
        x, i, k = q
        now, s = generate._params(p, att, i), Pair(x, x)
        keys = jax.random.split(k, draws)
        come = bare.step(s, now, forms, None).x  # the forecast of the primitive equations, to which everything learnt is added
        plain = m.flat(eq.ops.finish(come, now, began=x))
        out = [(m.flat(eq.step(s, now, of_unit(j), None).x) - plain) / unit for j in det]
        for j in ran:
            out += [(m.flat(eq.step(eq.wake(kk, s), now, of_unit(j), kk).x) - plain) / unit for kk in keys]
        if V:
            y = m.flat(come)
            out += [m.given.own.version(v, y, now.context) for v in range(V)]
        out += [m.flat(gen.make_good(come, now.context, None, kk, began=x)) - plain for kk in jax.random.split(jax.random.fold_in(k, 1), of)]
        a = (jnp.stack(out) * w)[:, order]
        return jnp.stack([a[:, u:v] @ a[:, u:v].T for u, v in zip(edges[:-2], edges[1:-1])])

    gram = spread(lambda x, i, k: jax.lax.map(one, (x, i, k), batch_size=max(1, batch // parts())))(states, jnp.asarray(rows, jnp.int32), jax.random.split(key, len(rows)))
    terms = det + [k for k in ran for _ in range(draws)] + [-2] * V + [-1] * of
    draw = [0] * len(det) + list(range(draws)) * len(ran) + list(range(V)) + list(range(of))
    return Day(np.asarray(gram), np.array(terms), np.array(draw))


class Guide:
    """How far a day of the equation is from a day of the attractor's own model, and the way to it. For an ensemble of as many members as there are draws of a
    term, every member with its own numbers for what is its own: the energy score of its changes against the draws of the model, by groups of numbers (a
    variable at a range of scales, or its zonal mean), in units of the score of the model's own draws. No equation has to be run for it once ``Day`` is known."""

    def __init__(self, day: Day, on, names, again: int = 8, seed: int = 0):
        """``names``: the terms' names; ``again``: how many ensembles are put together from the same draws."""
        self.on = list(on)
        short = [names[k].split(":", 1)[1] for k in self.on]
        at = {k: i for i, k in enumerate(self.on)}
        J, V, rng = max([int(d) + 1 for t, d in zip(day.terms, day.draw) if t >= 0]), int((day.terms == -2).sum()), np.random.default_rng(seed)
        B = len(day.terms)
        pick, dies, born = np.zeros((again, J, B), np.float32), np.zeros(B, bool), np.zeros(B, bool)  # which elements a member is made of
        self.of = np.zeros(B, int)  # the strength that goes with an element
        for k in dict.fromkeys(day.terms[day.terms >= 0]):
            e = np.flatnonzero(day.terms == k)
            self.of[e] = at[k]
            (born if len(e) > 1 else dies)[e] = True
            for r in range(again):
                pick[r, np.arange(J), rng.permutation(e) if len(e) > 1 else e[0]] = 1.0
        g = rng.normal(size=(again, J, V))
        self.eta = jnp.asarray(rng.normal(size=(again, J)), jnp.float32)
        self.spread = short.index("own.chaos") if "own.chaos" in short else None
        if V and "own.physics" in short:
            e = np.flatnonzero(day.terms == -2)
            self.of[e] = short.index("own.physics")
            pick[..., e] = (g - g.mean(-1, keepdims=True)) / np.sqrt(V - 1.0)
        self.pick, self.dies, self.born = jnp.asarray(pick), jnp.asarray(dies), jnp.asarray(born)
        self.gram, self.model = jnp.asarray(day.gram, jnp.float32), np.flatnonzero(day.terms == -1)
        F, n = len(self.model), day.gram.shape[0]
        f = day.gram[:, :, self.model][..., self.model]
        d = np.sqrt(np.maximum(np.einsum("nqii->nqi", f)[..., None] + np.einsum("nqii->nqi", f)[..., None, :] - 2.0 * f, 0.0))
        self.half = jnp.asarray(0.5 * d.sum((0, 2, 3)) / (n * F * (F - 1)), jnp.float32)  # [Q]
        self._both = jax.jit(jax.value_and_grad(lambda v: self.excess(v).mean()))

    def excess(self, v):
        """``[Q]`` the score of the strengths ``exp(v)`` in units of that of the model's own draws, less 1."""
        c = jnp.exp(jnp.asarray(v))
        size = c[self.of]
        eps = jnp.ones_like(self.eta) if self.spread is None else jnp.exp(c[self.spread] * self.eta - 0.5 * c[self.spread] ** 2)
        a = self.pick * size * jnp.where(self.dies, eps[..., None], jnp.where(self.born, root(eps)[..., None], 1.0))  # [R, J, B] every member in the basis
        G, F = self.gram, self.model
        own = jnp.einsum("rjb,nqbc,rjc->nqrj", a, G, a)
        cross = jnp.einsum("rjb,nqbf->nqrjf", a, G[..., F])
        ff = jnp.einsum("nqff->nqf", G[:, :, F][..., F])
        far = root(own[..., None] + ff[:, :, None, None] - 2.0 * cross).mean((0, 2, 3, 4))
        J = a.shape[1]
        between = own[..., None] + own[..., None, :] - 2.0 * jnp.einsum("rjb,nqbc,rkc->nqrjk", a, G, a)
        near = (root(between) * (1.0 - jnp.eye(J))).sum((-1, -2)).mean((0, 2)) / (J * (J - 1))
        return (far - 0.5 * near) / self.half - 1.0

    def follow(self, v, reach: float = np.inf, steps: int = 400, rate: float = 0.05):
        """The logarithms of the strengths that one gets to from ``v`` by going down the gradient, none of them further away than ``reach``."""
        v0 = v = np.asarray(v, np.float64)
        m, s = np.zeros_like(v), np.zeros_like(v)
        for t in range(1, steps + 1):
            g = np.asarray(self._both(jnp.asarray(v, jnp.float32))[1], np.float64)
            m, s = 0.9 * m + 0.1 * g, 0.99 * s + 0.01 * g**2
            v = np.clip(v - rate * min(1.0, 3.0 * (1.0 - t / (steps + 1))) * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.99**t)) + 1e-8), v0 - reach, v0 + reach)
        return v


# ---- the population
def runner(eq, p, att, members: int, horizon: int, marks, imitation: float = 0.7, batch: int = 24):
    """``run(coeffs [A, E, M, K], keys [E], starts [E])`` -> the reward of every actor in three parts ``[A, E, M, 3]``, the return of its ensemble ``[A, E]`` and the
    ensemble's score ``[A, E]``: 0 if it is as good as one of the attractor's own members would be, and 1 less for every half distance of two of these.

    The parts are those of the environment's reward, for one member: its own balances (the energy cycle, the cascade through the scales, the EP flux and the
    waves' geometry inside the attractor's regions), what it brings to the density at every lead (and to the path that the truth took), and what it brings to the
    density of what has changed since the interval began. Of the last two only the change means something (``env.credits``)."""
    env = EnsembleEnv(eq, p, EnvConfig(horizon=horizon, clip=5.0, marks=tuple(marks), **DENSITY), None, members)
    env.each = True
    size = att.e_inf[None] if att.band is None else att.e_inf_b

    def one(q):
        c, k, i = q
        _, info, ret = env.rollout(lambda a, o: a, c, k, att, i)
        half = (att.density.half[att.density.row[i], 1:horizon + 1] / size)[:, None]  # [H, 1, B]
        part = lambda v: jnp.clip(jnp.nan_to_num(v.reshape(horizon, -1, half.shape[-1]) / half, nan=1e3), -20.0, 20.0).mean((0, 2))  # [M] or [1]  # noqa: E731
        both = lambda name: imitation * part(info[f"{name}_density"]) + (1.0 - imitation) * part(info[name])  # noqa: E731
        worth = [jnp.nan_to_num(info["own_given"]).mean(0), -both("credit")]
        if "credit_change" in info:
            worth.append(-jnp.clip(jnp.nan_to_num(info["credit_change"], nan=1e3), -20.0, 20.0).mean((0, 2)))
        return jnp.stack(worth, -1), ret, 1.0 - both("team")[0]

    f = spread(lambda c, k, i: jax.lax.map(one, (c, k, i), batch_size=max(1, batch // parts())))

    def run(coeffs, keys, starts):
        A, E = coeffs.shape[:2]
        again = jnp.tile(jnp.arange(E), A)
        worth, ret, team = f(jnp.asarray(coeffs, jnp.float32).reshape((A * E,) + coeffs.shape[2:]), keys[again], jnp.asarray(starts, jnp.int32)[again])
        return np.asarray(worth, np.float64).reshape((A, E) + worth.shape[1:]), np.asarray(ret).reshape(A, E), np.asarray(team, np.float64).reshape(A, E)

    return run


def learn(run, coeffs, on, starts, rng, generations: int, episodes: int = 12, members: int = 4, sigma: float = 0.4, least: float = 0.15, shrink: float = 0.9,
          guide: Guide | None = None, reach: float = 1.0, legal=lambda c: c, key=None, say=None):
    """The strengths of the terms ``on`` of the equation ``coeffs [K]``, learnt by a population of actors ``exp(mu + sigma z)``.

    Every actor has a twin on the other side of the mean, with the same start and the same random numbers in the same place of an ensemble of twins: what differs
    between the two is what the strengths have done and not the weather. The better one of every pair stays (the best half of the population), and the new mean is the mean of
    those that stay. A reward in parts ``[.., P]`` is a vote of every part on every pair: which of two is the better one is asked part by part, so that no part's
    units or noise can outweigh another's, and the mean goes where most of them point. With a ``guide`` half of the actors are first led by it, from the mean to where the attractor's own days point, at most by ``reach``;
    if their ensembles score better than the others on the same starts the population moves there, and if not the guide's reach is halved. (The ensembles are
    compared by their scores and not by what their members bring, which is more in the wider one.) Both ways take the same number of days."""
    on, K = np.asarray(on, int) if np.asarray(on).dtype != bool else np.flatnonzero(on), len(coeffs)
    mu, key, record = np.log(np.asarray(coeffs, np.float64)[on]), jax.random.key(0) if key is None else key, []
    full = lambda v: legal(np.where(np.isin(np.arange(K), on), 0.0, coeffs) + np.exp(v) @ np.eye(K)[on])  # noqa: E731
    for g in range(generations):
        centres = [mu] if guide is None else [mu, guide.follow(mu, reach)]
        some = np.sort(rng.choice(starts, episodes // len(centres), replace=False))
        z = rng.normal(size=(len(centres), len(some), members, len(on)))
        z[:] = z[0]  # the led and the others explore in the same directions
        arms = np.stack([c + side * sigma * z[i] for i, c in enumerate(centres) for side in (1.0, -1.0)])
        worth, ret, team = run(full(arms), jax.random.split(jax.random.fold_in(key, g), len(some)), some)
        worth = worth if worth.ndim == 4 else worth[..., None]
        votes = np.sign(worth[0::2] - worth[1::2])[..., None, :] * z[..., None]  # [C, E, M, K, P]
        better = votes.mean(-1)
        step, led = sigma * better.mean((0, 1, 2)), None
        if guide is not None:
            d = (team[2:] - team[:2]).mean(0)
            led = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), bool(d.mean() > 0.0), float(np.abs(centres[1] - mu).max()))
            mu, reach = (centres[1], min(1.0, 2.0 * reach)) if led[2] else (mu, 0.5 * reach)
        mu = mu + step
        record.append(dict(strengths=np.exp(mu).round(4).tolist(), score=round(float(team[:2].mean()), 4), ret=round(float(ret[:2].mean()), 3), sigma=round(sigma, 3), led=led,
                           sure=(votes.mean((0, 1, 2)) * np.sqrt(better[..., 0].size)).T.round(2).tolist()))  # [P, K] in standard errors of no vote at all
        if say is not None:
            say(f"generation {g}: score {team[:2].mean():+.4f}, return {ret[:2].mean():.3f}, strengths {np.exp(mu).round(3).tolist()}"
                + (f", the led {led[0]:+.4f} +- {led[1]:.4f} beside the others, {'followed' if led[2] else 'not followed'} ({led[3]:.2f})" if led else ""))
        sigma = max(least, shrink * sigma)
    last = np.log([r["strengths"] for r in record[-max(1, generations // 3):]]).mean(0)
    return full(last), record
