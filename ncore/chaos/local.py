"""The errors of a step place by place: a mean and a flow-matching density whose weights are shared by the whole globe.

A day of the reanalysis is one example of a global field, and a few thousand examples do not hold more than the
Gaussian of a global field (``ncore.chaos.residual``: the global flow was no better than a Gaussian on unseen years).
But a day is also two thousand examples of a column of air with the weather around it, and the error of a day depends on
that weather: its mean square is 1.6 times as large in the fifth of the days with the strongest wind or the strongest
temperature gradient at a place as in the calmest fifth. So what is not Gaussian is learnt in the column,

    mean      the error that the column's own state foretells (as a parametrisation of the missing physics does);
    velocity  the flow that carries a column x_0 of the global Gaussian error to a column x_1 of the real error, given the
              column's state c: x_t = (1 - t) x_0 + t x_1, loss | v(x_t, t, c) - (x_1 - x_0) |^2,

and the Gaussian keeps what is global: its draws are fields with the error's geography and its correlations in space.
The flow moves every column of such a field on its own. As the velocity sees only the column, the flow brings the
columns' own density p(x_1 | c) out right wherever the Gaussian's columns are right at the start, and neighbours stay
correlated because they started so (a Gaussian copula in space with a learnt density in the column). A net that adds
nothing gives the Gaussian back.

A model takes part with ``to_grid(v) -> [C, P]`` and ``from_grid(f) -> v`` (a vector of ``flat`` as fields of C channels
at P points, and back), ``column(y, context) -> [P, F]`` (the numbers the weather of every point is told by) and
``area [P]``, ``channel_weight [C]`` (the energy of a unit error of every channel).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ncore.chaos.cemrl import mlp, mlp_init

_FREQ = np.exp(np.linspace(0.0, 4.0, 6)).astype(np.float32)


def _base(x, t):
    """The velocity that carries a Gaussian into the same Gaussian, whatever its covariance (``flow.FlowModel``)."""
    return x * (2.0 * t - 1.0) / ((1.0 - t) ** 2 + t**2)


def _embed(t):
    return jnp.concatenate([jnp.sin(_FREQ * t), jnp.cos(_FREQ * t)])


class Local:
    """``mean`` and ``velocity`` as small nets on (whitened) columns. ``size [C, P]``: the unit of the error in every
    channel at every point; ``mu``, ``sd [F]``: of the columns' numbers."""

    def __init__(self, size, mu, sd, channel_weight, area):
        self.size, self.mu, self.sd = (jnp.asarray(v, jnp.float32) for v in (size, mu, sd))
        self.weight = jnp.asarray(channel_weight, jnp.float32)[:, None] * self.size**2 * jnp.asarray(area, jnp.float32)
        self.mean_net = self.flow_net = None

    def told(self, column):
        return jnp.clip((column - self.mu) / self.sd, -5.0, 5.0)

    # ---- learning (both nets start as zero, and the pairs that are looked at decide when to stop)
    def _fit(self, net, loss, data, look, key, steps, batch, check, lr, weight_decay, log, name):
        sched = optax.cosine_decay_schedule(lr, steps, 0.05)
        tx = optax.adamw(sched, weight_decay=weight_decay)

        @jax.jit
        def some(net, opt, key, data):  # the data as an argument: what a compiled function closes over is written into its program, a copy more of the largest arrays
            def one(carry, k):
                net, opt = carry
                k0, k1, k2 = jax.random.split(k, 3)
                n, P = data["c"].shape[:2]
                i, j = jax.random.randint(k0, (batch,), 0, n), jax.random.randint(k1, (batch,), 0, P)
                val, g = jax.value_and_grad(loss)(net, {q: v[i, j] for q, v in data.items()}, j, k2)
                upd, opt = tx.update(g, opt, net)
                return (optax.apply_updates(net, upd), opt), val
            (net, opt), vals = jax.lax.scan(one, (net, opt), jax.random.split(key, check))
            return net, opt, vals.mean()

        n, P = look["c"].shape[:2]
        judge = [jax.random.key(11 + q) for q in range(4)]
        rows = np.random.default_rng(0)
        ij = [(rows.integers(0, n, 16384), rows.integers(0, P, 16384)) for _ in judge]
        rate = jax.jit(lambda net, look: jnp.stack([loss(net, {q: v[i, j] for q, v in look.items()}, j, k) for (i, j), k in zip(ij, judge)]).mean())
        seen = lambda net: rate(net, look)  # noqa: E731
        opt, start = tx.init(net), float(seen(net))
        best = (start, net, 0)
        for s in range(steps // check):
            key, k = jax.random.split(key)
            net, opt, val = some(net, opt, k, data)
            now = float(seen(net))
            if log is not None:
                log(f"{name} step {(s + 1) * check:5d}  learnt {float(val):.4f}  looked at {now:.4f}  (without a net {start:.4f})")
            if now < best[0]:
                best = (now, net, (s + 1) * check)
        return best[1], dict(without=start, looked_at=best[0], kept_step=best[2])

    def fit_mean(self, column, error, look, key, hidden=(128, 128), steps=4000, batch=4096, check=500, lr=1e-3, weight_decay=1e-3, log=None):
        """``column [n, P, F]``, ``error [n, P, C]`` (in the model's units), ``look``: the same of pairs that are not learnt."""
        C, F = error.shape[-1], column.shape[-1]
        net = mlp_init(key, (F, *hidden, C))
        net[-1] = tuple(jnp.zeros_like(v) for v in net[-1])
        w = self.weight / self.weight.mean()

        def loss(net, d, j, _):
            out = jax.vmap(lambda c: mlp(net, c, jax.nn.gelu))(self.told(d["c"]))
            return (w.T[j] * (out - d["e"] / self.size.T[j]) ** 2).mean()

        self.mean_net, report = self._fit(net, loss, {"c": column, "e": error}, {"c": look[0], "e": look[1]}, jax.random.fold_in(key, 1), steps, batch, check, lr,
                                          weight_decay, log, "column mean")
        return report

    def fit_flow(self, column, error, gauss, look, key, hidden=(128, 128), steps=4000, batch=4096, check=500, lr=1e-3, weight_decay=1e-3, log=None):
        """``gauss [n, P, C]``: draws of the global Gaussian, the flow's start."""
        C, F = error.shape[-1], column.shape[-1]
        net = mlp_init(key, (C + 2 * _FREQ.size + F, *hidden, C))
        net[-1] = tuple(jnp.zeros_like(v) for v in net[-1])

        def loss(net, d, j, key):
            t = jax.random.uniform(key, (j.shape[0],))
            x0, x1 = d["g"] / self.size.T[j], d["e"] / self.size.T[j]
            xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
            v = jax.vmap(lambda x, s, c: _base(x, s) + mlp(net, jnp.concatenate([x, _embed(s), c]), jax.nn.gelu))(xt, t, self.told(d["c"]))
            return ((v - (x1 - x0)) ** 2).mean()

        self.flow_net, report = self._fit(net, loss, {"c": column, "e": error, "g": gauss}, {"c": look[0], "e": look[1], "g": look[2]}, jax.random.fold_in(key, 2),
                                          steps, batch, check, lr, weight_decay, log, "column flow")
        return report

    # ---- use
    def mean(self, column, net=None):
        """``[C, P]`` the error the columns' states foretell, in the model's units. ``net``: weights to be used in the
        place of the learnt ones (an actor that began as them: ``ncore.chaos.apg``)."""
        net = self.mean_net if net is None else net
        return jax.vmap(lambda c: mlp(net, c, jax.nn.gelu))(self.told(column)).T * self.size

    def draw(self, gauss, column, steps: int = 8):
        """``[C, P]`` a draw of the real error from a draw ``gauss [C, P]`` of the global Gaussian: every column is
        carried along the learnt velocity (midpoint rule)."""
        c, h = self.told(column), 1.0 / steps
        v = jax.vmap(lambda x, s, cc: _base(x, s) + mlp(self.flow_net, jnp.concatenate([x, _embed(s), cc]), jax.nn.gelu), (0, None, 0))

        def f(x, t):
            mid = x + 0.5 * h * v(x, t, c)
            return x + h * v(mid, t + 0.5 * h, c), None

        return jax.lax.scan(f, (gauss / self.size).T, jnp.arange(steps) * h)[0].T * self.size
