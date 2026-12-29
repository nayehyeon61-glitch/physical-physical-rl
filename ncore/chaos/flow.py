"""A generative model of the attractor: flow matching in the space of the reward's physics.

What is generated is not a field but the state as the reward reads it: the energy cycle (amounts and flows, and so the
Eliassen-Palm flux, which is the transfer between the zonal mean and the eddies), the shape of the waves, their phase
speeds and the entropy productions, all as running means, whitened by ``attractor.Attractor``. One sample is one point
of the attractor in those terms, so the model has to hold the relations between them: a budget that closes, a tilt that
goes with its momentum flux.

    x_t = (1 - t) x_0 + t x_1,   x_0 ~ N(0, I),  x_1 ~ the truth's attractor (and its condition c)
    loss = | v(x_t, t, c) - (x_1 - x_0) |^2                              (Lipman et al. 2023, the continuous sibling
                                                                          of the Edit Flow that makes the equations)

``sample`` integrates dx/dt = v from noise. The samples are the reward's region in place of the truth's own cloud
(``attractor.with_cloud``): a region that is dense where the bank of the truth is thin, and that can be made for a
condition c (the strength of the sun's forcing, a season) the truth was never run at. ``budget_residual`` checks that
the generated cycle is in balance, the test of whether the model has the physics or only the numbers.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ncore.chaos.attractor import BLOCKS, Attractor, whiten, with_cloud
from ncore.chaos.cemrl import mlp, mlp_init


def pack(att: Attractor, feats: dict | None = None):
    """Whitened running-mean features of all blocks side by side ``[N, D]`` and the slices of the blocks."""
    feats = att.ema if feats is None else feats
    z = [whiten(att, b, feats[b]) for b in BLOCKS]
    edges = np.cumsum([0] + [int(v.shape[-1]) for v in z])
    return jnp.concatenate(z, -1), {b: slice(int(edges[i]), int(edges[i + 1])) for i, b in enumerate(BLOCKS)}


def unpack(att: Attractor, z, slices: dict) -> dict:
    """Back to the features' own units (block -> [N, d])."""
    return {b: z[..., s] @ jnp.linalg.pinv(att.white[b]) + att.mu[b] for b, s in slices.items()}


def _velocity(params, x, t, c):
    freq = jnp.exp(jnp.linspace(0.0, 4.0, 8))
    emb = jnp.concatenate([jnp.sin(freq * t), jnp.cos(freq * t)])
    return mlp(params, jnp.concatenate([x, emb, c]), jax.nn.gelu)


class FlowModel:
    def __init__(self, dim: int, cond_dim: int = 0, hidden: tuple = (256, 256, 256), lr: float = 1e-3, key=None):
        self.dim, self.cond_dim = dim, cond_dim
        self.params = mlp_init(jax.random.key(0) if key is None else key, (dim + 16 + cond_dim, *hidden, dim))
        self.tx = optax.adam(lr)
        self.opt = self.tx.init(self.params)

        def update(params, opt, x1, c, key):
            k0, k1 = jax.random.split(key)
            x0, t = jax.random.normal(k0, x1.shape), jax.random.uniform(k1, (x1.shape[0],))
            def loss(p):
                xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
                return ((jax.vmap(lambda a, b, cc: _velocity(p, a, b, cc))(xt, t, c) - (x1 - x0)) ** 2).mean()
            val, g = jax.value_and_grad(loss)(params)
            upd, opt = self.tx.update(g, opt)
            return optax.apply_updates(params, upd), opt, val

        def steps(params, opt, data, cond, key, n, batch):
            def one(carry, k):
                k0, k1 = jax.random.split(k)
                i = jax.random.randint(k0, (batch,), 0, data.shape[0])
                p, o, val = update(*carry, data[i], cond[i], k1)
                return (p, o), val
            (params, opt), losses = jax.lax.scan(one, (params, opt), jax.random.split(key, n))
            return params, opt, losses

        self._steps = jax.jit(steps, static_argnums=(5, 6))

        def sample(params, key, c, n_steps):
            def f(x, t):
                return x + jax.vmap(lambda a, cc: _velocity(params, a, t, cc))(x, c) / n_steps, None
            return jax.lax.scan(f, jax.random.normal(key, (c.shape[0], dim)), jnp.arange(n_steps) / n_steps)[0]

        self._sample = jax.jit(sample, static_argnums=3)

    def fit(self, data, key, cond=None, steps: int = 4000, batch: int = 256):
        cond = jnp.zeros((data.shape[0], self.cond_dim)) if cond is None else jnp.asarray(cond)
        self.params, self.opt, losses = self._steps(self.params, self.opt, jnp.asarray(data), cond, key, steps, batch)
        return np.asarray(losses)

    def sample(self, key, n: int, cond=None, steps: int = 64):
        c = jnp.zeros((n, self.cond_dim)) if cond is None else jnp.broadcast_to(jnp.asarray(cond), (n, self.cond_dim))
        return self._sample(self.params, key, c, steps)


def generated_attractor(att: Attractor, key, n: int = 2048, steps: int = 4000, **kw):
    """Fit a flow model to the truth's attractor and put its samples in the place of the cloud. Returns the attractor
    with the generated region, the model and a report (how well the samples match the truth's cloud)."""
    k0, k1, k2 = jax.random.split(key, 3)
    data, slices = pack(att)
    cut = int(0.75 * data.shape[0])  # the same split as ``attractor.cloud``: the last part stays unseen
    model = FlowModel(data.shape[1], key=k0, **kw)
    losses = model.fit(data[:cut], k1, steps=steps)
    z = model.sample(k2, n)
    held = data[cut + (data.shape[0] - cut) // 4:]
    cov = lambda a: (a - a.mean(0)).T @ (a - a.mean(0)) / a.shape[0]  # noqa: E731
    report = dict(loss_first=float(losses[:50].mean()), loss_last=float(losses[-50:].mean()),
                  mean_gap=float(jnp.abs(z.mean(0) - held.mean(0)).mean()), std_ratio=float(jnp.sqrt(z.var(0).sum() / held.var(0).sum())),
                  cov_gap=float(jnp.abs(cov(z) - cov(held)).mean()))
    return with_cloud(att, {b: z[:, s] for b, s in slices.items()}), model, report


def budget_residual(energy, keys=("E_ZA", "E_EA", "E_EK", "E_ZK", "G_ZA", "C_ZA_EA", "C_EA_EK", "C_EK_ZK", "C_ZA_ZK", "C_TOPO")):
    """Is a set of energy-cycle vectors ``[N, d]`` (the order of ``plane.ENERGY_KEYS``) in balance where the block alone
    can tell? In a steady state the mean tendency of the zonal available potential energy is zero:
    G_ZA = C_ZA_EA + C_ZA_ZK. Returns the mean imbalance as a share of the mean generation."""
    e = {k: energy[..., i] for i, k in enumerate(keys)}
    return float((e["G_ZA"] - e["C_ZA_EA"] - e["C_ZA_ZK"]).mean() / jnp.abs(e["G_ZA"]).mean())
