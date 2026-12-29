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

from ncore.chaos.attractor import Attractor, blocks_of, whiten, with_cloud
from ncore.chaos.cemrl import mlp, mlp_init


def pack(att: Attractor, feats: dict | None = None):
    """Whitened running-mean features of all blocks side by side ``[N, D]`` and the slices of the blocks."""
    feats = att.ema if feats is None else feats
    blocks = blocks_of(att)
    z = [whiten(att, b, feats[b]) for b in blocks]
    edges = np.cumsum([0] + [int(v.shape[-1]) for v in z])
    return jnp.concatenate(z, -1), {b: slice(int(edges[i]), int(edges[i + 1])) for i, b in enumerate(blocks)}


def unpack(att: Attractor, z, slices: dict) -> dict:
    """Back to the features' own units (block -> [N, d]). The numbers of one block can differ by many orders of
    magnitude (an energy in 1e5 J/m2 next to a flow in W/m2), so every feature's own scale is taken out of the
    whitening before it is inverted; a pseudo-inverse of the whole matrix would drop the large numbers as noise."""
    out = {}
    for b, s in slices.items():
        w = np.asarray(att.white[b], np.float64)
        scale = np.sqrt((w**2).sum(1))
        x = np.asarray(z[..., s], np.float64) @ np.linalg.inv(w / scale[:, None]) / scale
        out[b] = jnp.asarray(x + np.asarray(att.mu[b], np.float64), jnp.float32)
    return out


def _velocity(params, x, t, c):
    freq = jnp.exp(jnp.linspace(0.0, 4.0, 8))
    emb = jnp.concatenate([jnp.sin(freq * t), jnp.cos(freq * t)])
    return mlp(params, jnp.concatenate([x, emb, c]), jax.nn.gelu)


class FlowModel:
    def __init__(self, dim: int, cond_dim: int = 0, hidden: tuple = (256, 256, 256), lr: float = 1e-3, key=None, weight_decay: float = 0.0,
                 base: bool = False):
        """``base``: the net is added to the flow that carries the standard normal into itself,
        v = x (2t - 1) / ((1 - t)^2 + t^2), and starts at zero. For data of unit covariance the untrained model is
        then the Gaussian of the data, and the net learns only what a Gaussian leaves out."""
        self.dim, self.cond_dim, self.base = dim, cond_dim, base
        self.params = mlp_init(jax.random.key(0) if key is None else key, (dim + 16 + cond_dim, *hidden, dim))
        if base:
            self.params[-1] = tuple(jnp.zeros_like(v) for v in self.params[-1])

        def velocity(p, x, t, c):
            v = _velocity(p, x, t, c)
            return v + x * (2.0 * t - 1.0) / ((1.0 - t) ** 2 + t**2) if base else v

        self.velocity = velocity
        self.tx = optax.adamw(lr, weight_decay=weight_decay) if weight_decay else optax.adam(lr)
        self.opt = self.tx.init(self.params)

        def loss(p, x1, c, key):
            k0, k1 = jax.random.split(key)
            x0, t = jax.random.normal(k0, x1.shape), jax.random.uniform(k1, (x1.shape[0],))
            xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
            return ((jax.vmap(lambda a, b, cc: velocity(p, a, b, cc))(xt, t, c) - (x1 - x0)) ** 2).mean()

        self.loss = jax.jit(loss)  # the flow-matching loss of ``params`` on a batch (for a look at data that were not learnt)

        def update(params, opt, x1, c, key):
            val, g = jax.value_and_grad(loss)(params, x1, c, key)
            upd, opt = self.tx.update(g, opt, params)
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
                return x + jax.vmap(lambda a, cc: velocity(params, a, t + 0.5 / n_steps, cc))(x, c) / n_steps, None
            return jax.lax.scan(f, jax.random.normal(key, (c.shape[0], dim)), jnp.arange(n_steps) / n_steps)[0]

        self._sample = jax.jit(sample, static_argnums=3)

    def fit(self, data, key, cond=None, steps: int = 4000, batch: int = 256):
        cond = jnp.zeros((data.shape[0], self.cond_dim)) if cond is None else jnp.asarray(cond)
        self.params, self.opt, losses = self._steps(self.params, self.opt, jnp.asarray(data), cond, key, steps, batch)
        return np.asarray(losses)

    def sample(self, key, n: int, cond=None, steps: int = 64):
        c = jnp.zeros((n, self.cond_dim)) if cond is None else jnp.broadcast_to(jnp.asarray(cond), (n, self.cond_dim))
        return self._sample(self.params, key, c, steps)


def to_flow(model: FlowModel, x):
    """Packed states ``[N, D]`` in the coordinates the generating flow lives in ``[N, k]`` (``generated_attractor``)."""
    return (jnp.asarray(x) - model.mean) @ model.basis


def from_flow(model: FlowModel, y):
    """Back from the flow's coordinates to packed states: a point of the plane the truth's states lie in."""
    return model.mean + jnp.asarray(y) @ model.back


def generated_attractor(att: Attractor, key, n: int = 2048, steps: int = 4000, check: int = 250, hold: float = 0.1, gap: int = 16,
                        hidden: tuple = (128, 128), weight_decay: float = 1.0, floor: float = 1e-3, base: bool = True, **kw):
    """Fit a flow model to the truth's attractor and put its samples in the place of the cloud. Returns the attractor
    with the generated region, the model and a report (how well the samples match the truth's cloud).

    The parts of the state are not independent numbers: a flow of the energy cycle is also a transfer in "geometry"
    and a production in "entropy", and a part of the physics that is switched off is a constant. The truth's states
    lie in a plane of fewer dimensions, and a density is only defined in it. So the flow lives in the principal axes
    of the learnt states that carry more than ``floor`` of the largest axis' variance, each scaled to variance 1
    (``to_flow``, ``from_flow``; there one Gaussian of the learnt states is the standard normal, which is what the
    flow has to beat), and every sample lies in the plane: it keeps the identities between the parts exactly.

    A flow that is trained on and on makes its density ever higher at the states it has learnt and lower at all
    others: it gives back the bank and not the attractor (seen with ``liouville.flow_log_density`` at days of a
    reanalysis that were not learnt). So the last share ``hold`` of the cloud's states is only looked at, ``gap`` steps
    after the last learnt one (running means of neighbours in time are the same state), and the flow that does best
    there is kept; the net is small and its weights decay. With ``base`` the flow starts as that Gaussian
    (``FlowModel``), so what is kept is never worse than it on the states looked at (``kept_step`` 0: the Gaussian
    itself). ``hold = 0`` learns all of them for all ``steps``."""
    k0, k1, k2 = jax.random.split(key, 3)
    full, slices = pack(att)
    cut = int(0.75 * full.shape[0])  # the same split as ``attractor.cloud``: the last part stays unseen
    known = np.asarray(full[:cut], np.float64)
    lam, vec = np.linalg.eigh(np.cov(known.T))
    keep = lam > floor * lam.max()
    model = FlowModel(int(keep.sum()), key=k0, hidden=hidden, weight_decay=weight_decay, base=base, **kw)
    model.mean = jnp.asarray(known.mean(0), jnp.float32)
    model.basis = jnp.asarray(vec[:, keep] / np.sqrt(lam[keep]), jnp.float32)  # [D, k]
    model.back = jnp.asarray((vec[:, keep] * np.sqrt(lam[keep])).T, jnp.float32)  # [k, D]
    data = to_flow(model, full[:cut])
    report = {"dimensions": int(keep.sum()), "of": int(full.shape[1])}
    if hold > 0:
        last = int(cut * (1.0 - hold))
        learn, look = data[:last], data[min(last + gap, cut - 1):]
        none = jnp.zeros((look.shape[0], 0))
        judge = jax.random.split(jax.random.fold_in(k1, 1), 8)  # the same noise at every look
        looked = lambda: float(np.mean([model.loss(model.params, look, none, k) for k in judge]))  # noqa: E731
        best, losses = (looked() if base else np.inf, model.params, 0), []
        report["loss_looked_at_start"] = best[0]
        for i in range(max(1, steps // check)):
            k1, ka = jax.random.split(k1)
            losses.append(model.fit(learn, ka, steps=check))
            seen = looked()
            if seen < best[0]:
                best = (seen, model.params, (i + 1) * check)
        model.params, losses = best[1], np.concatenate(losses)
        report.update(loss_looked_at=best[0], kept_step=best[2])
    else:
        losses = model.fit(data, k1, steps=steps)
    z = from_flow(model, model.sample(k2, n))
    held = full[cut + (full.shape[0] - cut) // 4:]
    cov = lambda a: (a - a.mean(0)).T @ (a - a.mean(0)) / a.shape[0]  # noqa: E731
    report.update(loss_first=float(losses[:50].mean()), loss_last=float(losses[-50:].mean()),
                  mean_gap=float(jnp.abs(z.mean(0) - held.mean(0)).mean()), std_ratio=float(jnp.sqrt(z.var(0).sum() / held.var(0).sum())),
                  cov_gap=float(jnp.abs(cov(z) - cov(held)).mean()))
    return with_cloud(att, {b: z[:, s] for b, s in slices.items()}), model, report


def budget_residual(energy, keys=("E_ZA", "E_EA", "E_EK", "E_ZK", "G_ZA", "C_ZA_EA", "C_EA_EK", "C_EK_ZK", "C_ZA_ZK", "C_TOPO")):
    """Is a set of energy-cycle vectors ``[N, d]`` (the order of ``plane.ENERGY_KEYS``) in balance where the block alone
    can tell? In a steady state the mean tendency of the zonal available potential energy is zero:
    G_ZA = C_ZA_EA + C_ZA_ZK. Returns the mean imbalance as a share of the mean generation."""
    e = {k: energy[..., i] for i, k in enumerate(keys)}
    return float((e["G_ZA"] - e["C_ZA_EA"] - e["C_ZA_ZK"]).mean() / jnp.abs(e["G_ZA"]).mean())
