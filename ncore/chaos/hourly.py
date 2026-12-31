"""The physics of an hour: what the given equations miss in sixty minutes, added to them every hour.

N(x) of ``ncore.chaos.residual`` is learnt from the errors of a day and added when the day is over. Until then the equations run without heating and friction, and all that comes of it is put right at
once. Here they are interrupted every hour, as NeuralGCM's coarsest model is, whose learnt physics is computed anew every sixty minutes (Kochkov et al. 2024). With the interval three things change:

    place      in a day the air crosses several cells, and what tells the errors best are the waves of the whole globe. In an hour it crosses none: a net that sees a cell and those around it, the same
               everywhere, is enough, and an hour is two thousand examples of it. (The matrix over the globe's waves that is N(x)'s larger part tells nothing of the errors of unseen hours if it is
               learnt from eighty days.)
    duration   two thirds of an hour's error are divergence: the adjustment of a coarse model that was begun from an analysis, which is gone soon. What adds up in a day is a small part of it, and most of
               that small part is noise. So the net learns the mean of the errors of the hours around, every variable and scale in its own size (:func:`learn`);
    feedback   what is added now changes the state that the next hour's physics sees. That shows only along trajectories of the model with its physics: from any hour of the reanalysis some hours ahead,
               down the gradient of the errors on the way (:func:`teach`; NeuralGCM learns from trajectories of six hours to five days).

    N_1(x, t) = mean(season, hour of the day) + trust * net(x, x less what is usual at this season and hour, the ground, the season, the sun)

A model takes part as in ``ncore.chaos.wide``: ``on_map``, ``ground``, ``from_grid``, ``flat``/``unflat`` with ``wavenumber``, ``part``, ``weight``; its ``march`` adds the physics that it has as ``hourly``
(``models.sphere.Sphere``).
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ncore.chaos.residual import harmonics
from ncore.chaos.wide import convolve

HOURS = 24
EDGES = (5, 11, 15, 18)  # the first total wavenumbers of the scales that are weighed apart


def groups(model):
    """``[D]`` the variable (vorticity, divergence, temperature, ln p_s) and the scale of every number of ``flat``, 5 to a variable."""
    K = (int(np.max(model.part))) // 3
    return np.minimum(np.asarray(model.part) // K, 3) * (len(EDGES) + 1) + np.digitize(np.asarray(model.wavenumber), EDGES)


def usual(context, hour):
    """``[72]`` the season in the place of the hour: what the means are sums of."""
    return (harmonics(context)[None] * (jnp.arange(HOURS) == hour)[:, None]).reshape(-1)


class Hourly:
    """``physics(x, context, hour, model)``: what is added to the state ``x [D]`` (``flat``) that the equations have made in the hour which began at ``hour`` (0..23). All arrays in the model's numbers:
    ``clim [72, D]`` the usual forecast, ``mu``, ``sd``, ``odd``, ``size [C, 1, 1]`` the maps' means and spreads, those of their departures from what is usual, and the unit of what comes out;
    ``weights``: ``mean [72, D]`` of the errors (in units of 1 / ``UNIT`` of their energy's root), ``net``, ``trust [D]``."""

    ARRAYS = ("clim", "mu", "sd", "odd", "size")
    within = None  # the state at which it is asked, from the state and its season (``Residual.within``); None: the state itself
    UNIT = 30.0  # so that a step of the learning that suits the net's weights suits the means as well

    def __init__(self, weights=None, **arrays):
        self.weights = weights
        for k in self.ARRAYS:
            setattr(self, k, jnp.asarray(arrays[k], jnp.float32))

    # ---- use
    def __call__(self, x, context, hour, model, w=None):
        w = self.weights if w is None else w
        return usual(context, hour) @ w["mean"] / (self.UNIT * jnp.asarray(model.weight, jnp.float32)) + self.told(w["net"], x, context, hour, model) * w["trust"]

    def seen(self, x, context, hour, model):
        """``[C, lon, lat]`` the maps of the state, how far they are from what is usual at this season and hour, the ground, the season and the local time."""
        maps, ground = model.on_map(x), jnp.asarray(model.ground)
        sun = 2.0 * jnp.pi * hour / HOURS + jnp.asarray(np.asarray(model.coords.horizontal.nodal_axes[0]), jnp.float32)[:, None] * jnp.ones(ground.shape[1:])
        s, odd = harmonics(context)[1:, None, None] * jnp.ones_like(sun), maps - model.on_map(usual(context, hour) @ self.clim)
        return jnp.concatenate([jnp.clip((maps - self.mu) / self.sd, -6.0, 6.0), jnp.clip(odd / self.odd, -6.0, 6.0), ground, s, s * ground[0],
                                jnp.stack([jnp.cos(sun), jnp.sin(sun), jnp.cos(2.0 * sun), jnp.sin(2.0 * sun)])])

    def told(self, net, x, context, hour, model):
        """``[D]`` what the state foretells beyond season and hour."""
        z = jnp.concatenate([self.seen(x, context, hour, model), net[-1]]).transpose(1, 2, 0)[None]
        z = jax.nn.gelu(convolve(z, net[0]))
        for layer in net[1:-2]:
            z = z + jax.nn.gelu(convolve(z, layer))
        return self._back(convolve(z, net[-2])[0].transpose(2, 0, 1), model)

    def _back(self, out, model):
        """The vector of the maps u, v, T, vorticity, divergence, ln p_s: what is said of the wind itself and of its vorticity and divergence is added up."""
        K, f, hz = len(model.sigma), out * self.size, model.coords.horizontal
        x = model.unflat(model.from_grid(jnp.concatenate([f[:K], f[K:2 * K] * model.side, f[2 * K:3 * K], f[-1:]]).reshape(3 * K + 1, -1)))
        return model.flat(type(x)(vorticity=x.vorticity + hz.to_modal(f[3 * K:4 * K]), divergence=x.divergence + hz.to_modal(f[4 * K:5 * K]), temperature_variation=x.temperature_variation,
                                  log_surface_pressure=x.log_surface_pressure))

    def add(self, X, context, hour, model):
        """The state ``X`` (as ``model.lift`` makes it) with the physics of the hour."""
        x = model.flat(model.resolved(X))
        return jax.tree.map(jnp.add, X, model.lift(model.unflat(self(x if self.within is None else self.within(x, context), context, hour, model))))

    @staticmethod
    def begin(key, model, width: int = 96, near: int = 3, places: int = 8):
        """A net that says nothing yet: ``near`` x ``near`` cells, then the cell alone, and ``places`` maps of its own."""
        C, k = 5 * len(model.sigma) + 1, jax.random.split(key, 5)
        layer = lambda key, n, a, b, s=1.0: (s * np.sqrt(2.0 / (n * n * a)) * jax.random.normal(key, (n, n, a, b)), jnp.zeros(b))  # noqa: E731
        return [layer(k[0], near, 2 * C + 11 + places, width), layer(k[1], 1, width, width), layer(k[2], 1, width, width), layer(k[3], 1, width, C, 0.0),
                0.1 * jax.random.normal(k[4], (places,) + np.asarray(model.ground).shape[1:])]

    # ---- keeping
    def arrays(self) -> dict:
        w = self.weights
        net = {f"hour_net_{i}_{j}": np.asarray(v) for i, layer in enumerate(w["net"]) for j, v in enumerate(layer if isinstance(layer, (tuple, list)) else (layer,))}
        return {**{f"hour_{k}": np.asarray(getattr(self, k)) for k in self.ARRAYS}, "hour_mean": np.asarray(w["mean"]), "hour_trust": np.asarray(w["trust"]), **net}

    @classmethod
    def load(cls, f):
        """From the arrays ``f`` (an open file), or None if there is no physics of an hour among them."""
        if "hour_clim" not in f.files:
            return None
        n = max(int(k.split("_")[2]) for k in f.files if k.startswith("hour_net_"))
        net = [tuple(jnp.asarray(f[f"hour_net_{i}_{j}"]) for j in range(2)) for i in range(n)] + [jnp.asarray(f[f"hour_net_{n}_0"])]
        return cls(dict(mean=jnp.asarray(f["hour_mean"]), trust=jnp.asarray(f["hour_trust"]), net=net), **{k: f[f"hour_{k}"] for k in cls.ARRAYS})


def learn(model, day, context, X, R, key, around: int = 6, steps: int = 1000, batch: int = 16, lr: float = 2e-3, hold: float = 0.12, width: int = 96, near: int = 3, go_on=None, log=None):
    """The physics of an hour from forecasts of one hour begun at successive hours of the reanalysis: ``X [blocks, hours, D]`` what the equations made, ``R`` what came less that (or, of a run that is held
    to the reanalysis, what it took: :func:`held`), ``day [blocks, hours]`` when they began (days and their fractions), ``context [blocks, hours, 2]``. The net learns the mean of the errors of ``around``
    hours about its own; the last ``hold`` of the blocks say how far it is believed. ``go_on``: a physics whose scales are kept and whose net is learnt further. Returns the physics and a report: the
    shares of that mean foretold on these blocks, by variable and scale."""
    say, W, G = log or (lambda *_: None), np.asarray(model.weight, np.float64), groups(model)
    B, n, D = R.shape
    cut, half, hour = B - max(1, int(round(hold * B))), around // 2, np.round((np.asarray(day) % 1.0) * HOURS).astype(np.int32) % HOURS
    h = np.zeros((B, n, HOURS, 3), np.float32)
    np.put_along_axis(h, hour[..., None, None] * np.ones((1, 1, 1, 3), int), np.concatenate([np.ones((B, n, 1)), context], -1)[:, :, None].astype(np.float32), 2)
    h = h.reshape(B, n, -1)
    A = 0.5 * np.eye(h.shape[-1]) + sum(v.T @ v for v in h[:cut].astype(np.float64))
    mean, clim = (np.linalg.solve(A, sum(h[i].T.astype(np.float64) @ v[i] for i in range(cut))).astype(np.float32) for v in (R, X))
    at = np.arange(half, n - half)
    Y = np.empty((B, len(at), D), np.float32)
    for i in range(B):
        c = np.concatenate([np.zeros((1, D)), np.cumsum(R[i] - h[i] @ mean, 0, dtype=np.float64)])
        Y[i] = (c[at + half + 1] - c[at - half]) / (2 * half + 1)
    size = np.array([((Y[:cut] * W)[..., G == g] ** 2).sum(-1).mean() for g in range(G.max() + 1)])
    if go_on is None:
        maps, spread = jax.jit(lambda v: jax.lax.map(model.on_map, v, batch_size=32)), lambda v: v.std((0, 2, 3))[:, None, None]
        some = [(i, j) for i in range(0, cut, max(1, cut // 64)) for j in (at[0], at[len(at) // 2])]
        x = np.stack([X[i, j] for i, j in some])
        now = np.asarray(maps(jnp.asarray(x)))
        odd, new = (np.asarray(maps(jnp.asarray(v))) for v in (x - np.stack([h[i, j] @ clim for i, j in some]), np.stack([Y[i, j - half] for i, j in some])))
        p = Hourly(clim=clim, mu=now.mean((0, 2, 3))[:, None, None], sd=spread(now) + 1e-9, odd=spread(odd) + 1e-9, size=spread(new))
    else:
        p = Hourly(**{k: getattr(go_on, k) for k in Hourly.ARRAYS})
    net, flat = p.begin(key, model, width, near) if go_on is None else go_on.weights["net"], jnp.asarray(W / np.sqrt(size[G]), jnp.float32)
    made = lambda net, x, c, k: jax.vmap(lambda *v: p.told(net, *v, model))(x, c, k)  # noqa: E731
    loss = lambda net, x, c, k, y: (((made(net, x, c, k) - y) * flat) ** 2).sum(-1).mean() / len(size)  # noqa: E731
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.warmup_cosine_decay_schedule(0.0, lr, min(60, steps // 5), max(steps, 1), lr / 40), weight_decay=0.01))
    opt, rng, run, f = tx.init(net), np.random.default_rng(0), [], jax.jit(made)

    @jax.jit
    def step(net, opt, *q):
        v, g = jax.value_and_grad(loss)(net, *q)
        d, opt = tx.update(g, opt, net)
        return optax.apply_updates(net, d), opt, v

    rows = lambda i, j: (X[i, at[j]], context[i, at[j]].astype(np.float32), hour[i, at[j]], Y[i, j])  # noqa: E731
    for i in range(steps):
        net, opt, v = step(net, opt, *rows(rng.integers(0, cut, batch), rng.integers(0, len(at), batch)))
        run.append(float(v))
        if (i + 1) % max(1, steps // 4) == 0:
            say(f"step {i + 1}: learnt {np.mean(run[-80:]):.3f}")
    look = np.array([(i, j) for i in range(cut, B) for j in range(0, len(at), 9)])
    q = [rows(*v.T) for v in np.array_split(look, max(1, len(look) // 32))]
    m, y = np.concatenate([np.asarray(f(net, *v[:3])) for v in q]) * W, np.concatenate([v[3] for v in q]) * W
    of = lambda v: np.array([v[:, G == g].sum() for g in range(len(size))])  # noqa: E731
    share, trust = 1.0 - of((y - m) ** 2) / of(y**2), np.clip(of(m * y) / np.maximum(of(m**2), 1e-30), 0.0, 1.2)
    p.weights = dict(mean=jnp.asarray(mean * W * p.UNIT, jnp.float32), net=net, trust=jnp.asarray(trust[G], jnp.float32))
    say("foretold of the errors that last, on hours not learnt from (vorticity, divergence, temperature, ln ps; scales)\n", share.reshape(4, -1).round(3))
    return p, dict(share=share.tolist(), trust=trust.tolist())


def held(march, model, x, context, hour, physics=None, hours: float = 3.0):
    """The equations held to the reanalysis: after every hour the state is drawn to it by the share ``1 - exp(-1 / hours)`` of the difference. ``x [n + 1, ..]`` the reanalysis at successive hours as
    ``march(x, context)`` (an hour of the equations) takes it, ``context [n, 2]`` and ``hour [n]`` of the hours that begin. With ``physics`` its share is added first. Returns, on the numbers of
    ``flat``, what the equations made of every hour and what it took to hold them (the physics and the drawing). A run that begins at an analysis every hour starts every hour with a shock; one that is
    held stands on the equations' own balance, beside the reanalysis by ``exp(-1 / hours) / (1 - exp(-1 / hours))`` hours of what they miss: the better the physics, the nearer."""
    share = 1.0 - np.exp(-1.0 / hours)

    def go(v, q):
        truth, c, h = q
        y = march(v, c)
        told = 0.0 * model.flat(model.resolved(y)) if physics is None else physics(model.flat(model.resolved(y)), c, h, model)
        z = jax.tree.map(jnp.add, y, model.lift(model.unflat(told)))
        draw = jax.tree.map(lambda a, b: share * (a - b), truth, z)
        return jax.tree.map(jnp.add, z, draw), (model.flat(model.resolved(y)), told + model.flat(model.resolved(draw)))
    return jax.lax.scan(go, jax.tree.map(lambda v: v[0], x), (jax.tree.map(lambda v: v[1:], x), context, hour))[1]


def teach(physics, model, X, day, context, run, seen, window: int = 6, updates: int = 200, batch: int = 4, lr: float = 3e-4, last: float = 0.1, keep: float = 0.97, log=None, judge=None, seed: int = 0):
    """Goes on along trajectories. ``X [blocks, hours, ..]`` states of the reanalysis at successive hours as the equations take them, ``run(w, x, context, hour, window) -> [window, D]`` the numbers of
    ``flat`` after every hour of a run with the weights ``w``, ``seen(x)`` the numbers of ``flat`` of such states. The loss is the energy of the errors at four times of the window, each beside how fast errors grow (hours^1.5).
    ``judge(w)`` is asked four times on the way. Returns the physics with the mean of the last weights."""
    say, w = log or (lambda *_: None), physics.weights
    leads = np.arange(1, window + 1)
    pick = leads[leads % max(1, window // 4) == 0] - 1
    scale, weight = jnp.asarray(1.0 / leads[pick] ** 1.5 / len(pick), jnp.float32), jnp.asarray(np.asarray(model.weight) ** 2, jnp.float32)
    n_dev = min(jax.local_device_count(), batch)

    def loss(w, x, c, h, y):
        e = jax.vmap(lambda x, c, h, y: (run(w, x, c, h, window)[pick] - y) ** 2 @ weight)(x, c, h, y).mean(0)
        return (e * scale).sum(), e

    slope = jax.value_and_grad(loss, has_aux=True)
    if n_dev > 1:  # a part of the batch on every device
        many = jax.pmap(slope, in_axes=(None, 0, 0, 0, 0))
        slope = lambda w, *q: jax.tree.map(lambda v: np.asarray(v).mean(0), many(w, *(v.reshape((n_dev, -1) + v.shape[1:]) for v in q)))  # noqa: E731
    else:
        slope = jax.jit(slope)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(optax.warmup_cosine_decay_schedule(0.1 * lr, lr, max(1, min(10, updates // 5)), updates, last * lr)))
    opt, mean, rng, off, t0 = tx.init(w), w, np.random.default_rng(seed), [], time.time()

    @jax.jit
    def move(w, opt, mean, g):
        d, opt = tx.update(g, opt, w)
        w = optax.apply_updates(w, d)
        return w, opt, jax.tree.map(lambda a, b: keep * a + (1.0 - keep) * b, mean, w)

    hour = np.round((np.asarray(day) % 1.0) * HOURS).astype(np.int32) % HOURS
    for i in range(updates):
        b, h = rng.integers(0, X.shape[0], batch), rng.integers(0, X.shape[1] - window, batch)
        (v, e), g = slope(w, X[b, h], np.asarray(context[b, h], np.float32), hour[b, h], np.stack([seen(X[j, k + 1 + pick]) for j, k in zip(b, h)]))
        if np.isfinite(float(v)):
            w, opt, mean = move(w, opt, mean, g)
        off.append([float(v), *np.asarray(e)])
        if (i + 1) % max(1, updates // 8) == 0:
            say(f"update {i + 1}: loss and the energy of the errors after {leads[pick].tolist()} hours", np.nanmean(off[-max(1, updates // 8):], 0).round(4), f"{(time.time() - t0) / (i + 1):.1f} s each")
        if judge is not None and (i + 1) % max(1, updates // 4) == 0:
            say(f"after {i + 1}:", judge(mean))
    physics.weights = mean
    return physics
