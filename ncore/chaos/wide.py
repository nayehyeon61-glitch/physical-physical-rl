"""The part of a day's error that only shows when the neighbours are seen: a linear operator and a net of convolutions.

The columns' net (``ncore.chaos.local``) and a thousand patterns of the globe foretell what a column knows of itself
and what the largest structures bring. But the air crosses several cells of our grid in a day, and much of what the given
equations do wrong (waves that travel too slowly or lose too much, the circulation about a front that the grid does not
hold) depends on the neighbours. Two parts, learnt apart and then weighed variable by variable, layer by layer and
wavenumber by wavenumber on pairs that neither has learnt from:

    operator   linear in the anomaly and the same at every longitude. Then the zonal wavenumbers do not mix, and for each
               of them it is one complex matrix over all total wavenumbers, layers and variables, learnt by ridge
               regression: what the given equations lack of the linear dynamics about the mean state;
    net        convolutions over longitude and latitude with the layers and variables as channels (Rasp & Thuerey 2021): what
               is not linear.

A model takes part with ``wavenumber``, ``zonal`` (the zonal wavenumber of every number of ``flat``, below 0 for the sines),
``part`` (its variable and layer), ``weight``, ``on_map(v) -> [C, lon, lat]``, ``ground [G, lon, lat]`` (what does not change),
``mirror_v`` (what takes the fields of ``to_grid`` out of the mirror) and ``to_grid``/``from_grid``, ``channel_weight``, ``area`` as for
the columns.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ncore.chaos.residual import harmonics


def convolve(x, layer, wide: int = 1):
    """``x [n, lon, lat, C]`` through a layer (kernel, bias) with holes of ``wide - 1`` cells: round the globe in longitude, the last row repeated at the poles."""
    k = (layer[0].shape[0] - 1) // 2 * wide
    if k:
        x = jnp.pad(jnp.concatenate([x[:, -k:], x, x[:, :k]], 1), ((0, 0), (0, 0), (k, k), (0, 0)), mode="edge")
    return jax.lax.conv_general_dilated(x, layer[0], (1, 1), "VALID", rhs_dilation=(wide, wide), dimension_numbers=("NHWC", "HWIO", "NHWC")) + layer[1]


def net_init(key, inputs: int, outputs: int, shape, width: int, blocks: int, places: int = 8):
    """Residual blocks of two 3 x 3 convolutions, every second one with holes, and ``places`` maps of its own that tell the net where it is. It begins as 0."""
    keys = iter(jax.random.split(key, 3 + 2 * blocks))
    layer = lambda a, b, size=1.0: (size * np.sqrt(2.0 / (9 * a)) * jax.random.normal(next(keys), (3, 3, a, b)), jnp.zeros(b))  # noqa: E731
    return dict(places=0.1 * jax.random.normal(next(keys), (places,) + tuple(shape)), first=layer(inputs + places, width),
                blocks=[(layer(width, width), layer(width, width, 0.1)) for _ in range(blocks)], last=(jnp.zeros((1, 1, width, outputs)), jnp.zeros(outputs)))


def net_apply(net, z):
    """``z [n, C, lon, lat]`` -> ``[n, outputs, lon, lat]``."""
    z = jnp.concatenate([z, jnp.broadcast_to(net["places"][None], (z.shape[0],) + net["places"].shape)], 1).transpose(0, 2, 3, 1)
    x = convolve(z, net["first"])
    for i, (a, b) in enumerate(net["blocks"]):
        x = x + convolve(jax.nn.gelu(convolve(jax.nn.gelu(x), a, 1 + i % 2)), b)
    return convolve(jax.nn.gelu(x), net["last"]).transpose(0, 3, 1, 2)


def net_widen(net, key, blocks: int = 0):
    """The same function with twice the channels and ``blocks`` in all: what a small net has learnt is not lost when it is made larger. Every channel is doubled and its weights
    halved where it goes in, with a little noise of opposite sign that tells the two copies apart; the blocks that are added begin as nothing."""
    keys = iter(jax.random.split(key, 2 * len(net["blocks"]) + max(blocks, 0) + 1))

    def into(k):
        noise = 0.1 * k.std() * jax.random.normal(next(keys), k.shape)
        return jnp.concatenate([0.5 * k + noise, 0.5 * k - noise], 2)

    twice = lambda v: jnp.concatenate([v, v], -1)  # noqa: E731
    wide = 2 * net["first"][1].shape[0]
    old = [tuple((into(twice(k)), twice(b)) for k, b in block) for block in net["blocks"]]
    new = [((np.sqrt(2.0 / (9 * wide)) * jax.random.normal(next(keys), (3, 3, wide, wide)), jnp.zeros(wide)), (jnp.zeros((3, 3, wide, wide)), jnp.zeros(wide))) for _ in range(blocks - len(old))]
    return dict(places=net["places"], first=tuple(twice(v) for v in net["first"]), blocks=old + new, last=(into(net["last"][0]), net["last"][1]))


def net_told_more(net, more: int):
    """The same function with ``more`` maps told to it beside the others (behind them, before its own ``places``), which it does not look at yet."""
    k, b = net["first"]
    own = net["places"].shape[0]
    return dict(net, first=(jnp.concatenate([k[:, :, :-own], jnp.zeros(k.shape[:2] + (more, k.shape[3])), k[:, :, -own:]], 2), b))


class Wide:
    """``wide(x, context, model)``: what the forecast ``x [D]`` foretells of the error beyond its season, ``[D]``."""

    ARRAYS = ("clim", "clim_maps", "mu", "sd", "size", "trust_operator", "trust_net", "way_maps", "way_sd")
    way_maps = way_sd = None  # the season [3, C, lon, lat] and the size [C] of the way of a step, if the net is told of it (``told``)

    def __init__(self, zonal, weight):
        """``zonal, weight [D]``: of the model's numbers (see the top of this file)."""
        self.zonal, self.weight = np.asarray(zonal), np.asarray(weight, np.float64)
        self.at = [(np.flatnonzero(self.zonal == k), np.flatnonzero(self.zonal == -k) if k else None) for k in range(int(self.zonal.max()) + 1)]
        self.matrix, self.net = None, None

    # ---- use
    def __call__(self, x, context=None, model=None, began=None):
        w = jnp.asarray(self.weight, jnp.float32)
        out = self.operator((x - harmonics(context) @ self.clim) * w) * self.trust_operator / w
        return out if self.net is None else out + self.back(net_apply(self.net, self.told(x, context, model, began)[None])[0], model) * self.trust_net

    def operator(self, a):
        """The operator on an anomaly ``a [D]``, both in units of energy."""
        out = jnp.zeros_like(a)
        for (p, q), (re, im) in zip(self.at, self.matrix):
            if q is None:
                out = out.at[p].set(a[p] @ re)
            else:
                out = out.at[p].set(a[p] @ re + a[q] @ im).at[q].set(a[q] @ re - a[p] @ im)
        return out

    def told(self, x, context=None, model=None, began=None):
        """What the net is told ``[C, lon, lat]``: the maps of the forecast, how far they are from their season, the ground and the season; with ``way_maps`` also how far the step has moved
        the state from where it ``began`` (``Way``), less its season, and 0 where that is not known (None, NaN)."""
        f, h, ground = model.on_map(x), harmonics(context), jnp.asarray(model.ground)
        season = jnp.broadcast_to((h[1:] if h.shape[0] > 1 else jnp.zeros(2))[:, None, None], (2,) + ground.shape[1:])
        sd = self.sd[:, None, None]
        maps = [(f - self.mu[:, None, None]) / sd, (f - jnp.tensordot(h, self.clim_maps, 1)) / sd, ground, season, season * ground[0]]
        if self.way_maps is not None:
            maps.append(jnp.zeros_like(f) if began is None else jnp.nan_to_num((model.on_map(x - began) - jnp.tensordot(h, self.way_maps, 1)) / self.way_sd[:, None, None]))
        return jnp.concatenate(maps)

    def back(self, out, model):
        """The vector ``[D]`` of the net's maps."""
        return model.from_grid((out * self.size[:, None, None]).reshape(out.shape[0], -1) * model.mirror_v)

    # ---- learning
    def fit(self, model, x, r, context, learnt, looked, key, begin=None, lams=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0), folds: int = 5, log=None, rest: bool = False, **net):
        """``x, r [n, D]`` the model's forecasts of a step and what came less the forecast, ``learnt``/``looked`` the rows to learn from and to look at.
        ``begin``: the weights to go on from (another ``Wide.net``); ``net``: the settings of ``_fit_net``, ``steps=0`` for the operator alone, or ``begin`` as it is.
        ``rest``: the net learns only what the operator leaves (docs/chaos_loop.md, turn 68). Returns
        what is foretold of the error of every row beyond its season ``[n, D]``; of a learnt row by an operator that has not seen its part of the
        years, as what is left there has to be as large as on a new day."""
        w, n = self.weight, len(x)
        H = np.broadcast_to(np.asarray(harmonics(context), np.float64), (n, 1 if context is None else 3))
        season, clim = (np.linalg.lstsq(H[learnt], np.asarray(v[learnt], np.float64), rcond=None)[0] for v in (r, x))
        self.clim = jnp.asarray(clim, jnp.float32)
        self.group = np.unique(np.asarray(model.part) * (int(np.max(model.wavenumber)) + 1) + np.asarray(model.wavenumber), return_inverse=True)[1]
        say = log or (lambda *_: None)
        # each of these arrays can take more than a gigabyte (a finer grid, sixteen layers): they are made some rows at a time and none is kept longer than it is used
        rows = lambda i: np.array_split(i, max(1, len(i) // 256))  # noqa: E731
        y, a, b = (np.empty(np.shape(x), np.float32) for _ in range(3))
        for i in rows(np.arange(n)):
            y[i], a[i] = np.asarray(r[i]) - H[i] @ season, (np.asarray(x[i]) - H[i] @ clim) * w
            b[i] = y[i] * w.astype(np.float32)
        more = net.get("steps", 1) or begin is not None  # a net beside the operator
        y = y if more else None
        linear, a = self._fit_operator(a, b, learnt, looked, np.asarray(model.wavenumber), lams, folds), None
        share = lambda v, i: round(1.0 - float(sum(((b[j] - v[j]) ** 2).sum(dtype=np.float64) for j in rows(i)) / sum((b[j] ** 2).sum(dtype=np.float64) for j in rows(i))), 4)  # noqa: E731
        report = dict(operator=[share(linear, learnt), share(linear, looked)])
        say("of the error beyond its season the operator foretells (learnt, by folds; looked at)", *report["operator"])
        curved, self.trust_net = None, jnp.zeros(len(w))
        if more:
            if rest:
                for i in rows(np.arange(n)):
                    y[i] -= linear[i] / w.astype(np.float32)
            report["net_step"] = self._fit_net(model, x, y, context, learnt, looked, key, begin, say, **net)
            curved = self._net_of(model, x, context) * w.astype(np.float32)
            report["net"] = [share(curved, learnt), share(curved, looked)]
            say("the net", *report["net"])
        t = self._weigh(np.stack([linear[looked], np.zeros_like(linear[looked]) if curved is None else curved[looked]]), b[looked])
        self.trust_operator, self.trust_net = (jnp.asarray(v, jnp.float32) for v in t)
        out = linear
        out *= t[0].astype(np.float32)
        if curved is not None:
            curved *= t[1].astype(np.float32)
            out += curved
        report["both"] = [share(out, learnt), share(out, looked)]
        say("both", *report["both"])
        out /= w.astype(np.float32)
        return out, report

    def _fit_operator(self, a, b, learnt, looked, l, lams, folds):
        """The matrices from the anomalies ``a`` and the errors ``b`` (in units of energy); ``l [D]`` the total wavenumbers, each of which gets the penalty that foretells
        the rows looked at best. Returns what the operator makes of every row, of the learnt ones by folds."""
        out, self.matrix = np.zeros_like(b), []
        for p, q in self.at:
            c = (lambda v, r: v[np.ix_(r, p)].astype(np.float64)) if q is None else (lambda v, r: v[np.ix_(r, p)].astype(np.float64) - 1j * v[np.ix_(r, q)])  # noqa: B023, E731
            fold = np.minimum(np.arange(len(learnt)) * folds // len(learnt), folds - 1)
            x, y = c(a, learnt), c(b, learnt)
            parts = [(x[fold == f].conj().T @ x[fold == f], x[fold == f].conj().T @ y[fold == f]) for f in range(folds)]
            G, C = (sum(v) for v in zip(*parts))
            unit = 0.01 * np.trace(G).real / len(G) * np.eye(len(G))
            new, true = c(a, looked), c(b, looked)
            fits = [np.linalg.solve(G + v * unit, C) for v in lams]
            miss = np.stack([(np.abs(true - new @ F) ** 2).mean(0) for F in fits])
            pick = np.stack([miss[:, l[p] == v].sum(1) for v in l[p]], 1).argmin(0)  # one penalty for every total wavenumber
            choose = lambda Fs: np.stack([Fs[k][:, j] for j, k in enumerate(pick)], 1)  # noqa: B023, E731
            W = choose(fits)
            self.matrix.append((jnp.asarray(W.real, jnp.float32), jnp.asarray(W.imag, jnp.float32)))
            made = np.zeros((len(a), len(p)), W.dtype)
            made[looked] = new @ W
            for f, (g, r) in enumerate(parts):
                made[learnt[fold == f]] = x[fold == f] @ choose([np.linalg.solve(G - g + v * (1 - 1 / folds) * unit, C - r) for v in lams])
            rest = np.setdiff1d(np.arange(len(a)), np.concatenate([learnt, looked]))
            made[rest] = c(a, rest) @ W
            out[:, p] = made.real
            if q is not None:
                out[:, q] = -made.imag
        return out

    def _weigh(self, made, y):
        """How far each of the parts ``made [2, n, D]`` is believed, one pair of numbers for every variable, layer and wavenumber, held near a half and a half where the rows say little."""
        of = lambda u, v: np.bincount(self.group, (np.asarray(u, np.float64) * v).sum(0))  # noqa: E731
        M = np.stack([np.stack([of(u, v) for v in made], -1) for u in made], -2)
        V = np.stack([of(u, y) for u in made], -1)
        dead = M[:, 1, 1] <= 0.0
        hold = 0.05 * np.trace(M, axis1=1, axis2=2)[:, None]
        t = np.linalg.solve(M + (hold[..., None] + 1e-30) * np.eye(2), (V + 0.5 * hold)[..., None])[..., 0]
        t[dead] = np.stack([V[dead, 0] / np.maximum(M[dead, 0, 0], 1e-30), np.zeros(dead.sum())], -1)
        return np.clip(t, 0.0, 1.5)[self.group].T

    def _fit_net(self, m, x, y, context, learnt, looked, key, begin, say, width: int = 48, blocks: int = 4, steps: int = 3000, batch: int = 16, lr: float = 1.5e-3, least: float = 5e-5,
                 warm: int = 200, weight_decay: float = 0.02, keep: float = 0.995, check: int = 250, minutes: float = 1e9, began=None):
        """Learns the net from the errors ``y`` less their season; what counts is their energy. ``began [n, D]``: where the steps began, NaN where that is not known, if the net is to be
        told (``told``). Returns the step that was best on the rows looked at."""
        f32 = lambda v: jnp.asarray(v, jnp.float32)  # noqa: E731
        shape, C, season = np.asarray(m.ground).shape[1:], len(m.channel_weight), np.zeros((len(x), 0)) if context is None else np.asarray(context)
        maps = jax.jit(lambda v: jax.lax.map(m.on_map, v, batch_size=32))
        fields = jax.jit(lambda v: jax.lax.map(lambda i: m.to_grid(i) * m.mirror_v, v, batch_size=32))
        some = learnt[:: max(1, len(learnt) // 300)]
        g = np.asarray(maps(f32(x[some])))
        self.mu, self.sd, self.clim_maps = f32(g.mean((0, 2, 3))), f32(g.std((0, 2, 3)) + 1e-9), maps(self.clim)
        self.size = f32(np.asarray(fields(f32(y[some]))).std((0, 2)))
        if began is not None:
            known = learnt[np.isfinite(began[learnt, 0])]
            H = np.broadcast_to(np.asarray(harmonics(context)), (len(x), 1 if context is None else 3))[known]
            usual = np.linalg.lstsq(H.T @ H, sum(H[i].T @ (x[known[i]] - began[known[i]]) for i in np.array_split(np.arange(len(known)), max(1, len(known) // 1024))), rcond=None)[0]
            part = known[:: max(1, len(known) // 300)]
            self.way_maps = maps(f32(usual))
            self.way_sd = f32(np.asarray(maps(f32(x[part] - began[part]))).std((0, 2, 3)) + 1e-9)
        value = np.asarray(m.channel_weight) * np.asarray(self.size) ** 2
        value, area = f32(value / value.sum()), f32(np.asarray(m.area) / np.asarray(m.area).mean())
        self.net = net_init(key, self.told(f32(x[0]), None if context is None else f32(context[0]), m).shape[0], C, shape, width, blocks) if begin is None else begin

        def off(made, ys):
            t = jax.vmap(lambda v: m.to_grid(v) * m.mirror_v)(ys) / self.size[:, None]
            return (((made - t) ** 2).mean(0) * area * value[:, None]).sum(0).mean()

        def loss(net, xs, ys, cs, bs):
            z = jax.vmap(lambda v, c, b: self.told(v, None if context is None else c, m, b if b.size else None))(xs, cs, bs)
            return off(net_apply(net, z).reshape(len(xs), C, -1), ys)

        rate = optax.warmup_cosine_decay_schedule(0.0, lr, min(warm, steps // 4), max(steps, 1), least)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(rate, weight_decay=weight_decay))

        @jax.jit
        def step(net, opt, mean, xs, ys, cs, bs):
            v, grad = jax.value_and_grad(loss)(net, xs, ys, cs, bs)
            change, opt = tx.update(grad, opt, net)
            net = optax.apply_updates(net, change)
            return net, opt, jax.tree.map(lambda a, b: keep * a + (1.0 - keep) * b, mean, net), v

        judge, start = jax.jit(loss), np.zeros((len(x), 0), np.float32) if began is None else began
        look = np.array_split(looked[:: max(1, len(looked) // 256)], max(1, len(looked[:: max(1, len(looked) // 256)]) // 32))
        seen = lambda net: float(np.mean([judge(net, f32(x[r]), f32(y[r]), f32(season[r]), f32(start[r])) for r in look]))  # noqa: E731
        alone = float(np.mean([jax.jit(off)(0.0, f32(y[r])) for r in look]))  # not 1 where the errors are larger at the poles, whose cells are small
        net, opt, mean, rng, t0, run = self.net, tx.init(self.net), self.net, np.random.default_rng(0), time.time(), []
        best = (seen(net), net, 0)
        for i in range(1, steps + 1):
            r = rng.choice(learnt, min(batch, len(learnt)), replace=False)
            net, opt, mean, v = step(net, opt, mean, f32(x[r]), f32(y[r]), f32(season[r]), f32(start[r]))
            run.append(float(v))
            if i % check == 0 or i == steps:
                now = seen(mean)
                say(f"net step {i:5d}  learnt {np.mean(run[-check:]):.4f}  looked at {now:.4f}  (the season alone {alone:.4f})")
                if now < best[0]:
                    best = (now, mean, i)
                if time.time() - t0 > 60.0 * minutes:
                    break
        self.net = best[1]
        return best[2]

    def _net_of(self, m, x, context, began=None):
        one = lambda q: self.back(net_apply(self.net, self.told(q[0], None if context is None else q[1], m, q[2] if q[2].size else None)[None])[0], m)  # noqa: E731
        run, season = jax.jit(lambda *v: jax.lax.map(one, v, batch_size=16)), np.zeros((len(x), 0)) if context is None else np.asarray(context)
        start = np.zeros((len(x), 0)) if began is None else began
        return np.concatenate([np.asarray(run(*(jnp.asarray(v[r], jnp.float32) for v in (x, season, start)))) for r in np.array_split(np.arange(len(x)), max(1, len(x) // 1024))])

    # ---- keeping
    def arrays(self) -> dict:
        """For ``Residual.save``."""
        d = dict(wide_zonal=self.zonal, **{f"wide_{k}": np.asarray(getattr(self, k), np.float32) for k in self.ARRAYS if getattr(self, k, None) is not None},
                 **{f"wide_operator_{name}": np.concatenate([np.asarray(v[i]).ravel() for v in self.matrix]) for i, name in enumerate(("re", "im"))})
        if self.net is not None:
            d.update({f"wide_net_{i}": np.asarray(v) for i, v in enumerate(jax.tree.leaves(self.net))}, wide_blocks=len(self.net["blocks"]))
        return d

    @classmethod
    def load(cls, f):
        """From the open file of ``Residual.save``."""
        new = cls(f["wide_zonal"], f["weight"])
        for k in cls.ARRAYS:
            if f"wide_{k}" in f.files:
                setattr(new, k, jnp.asarray(f[f"wide_{k}"]))
        ends = np.cumsum([0] + [len(p) ** 2 for p, _ in new.at])
        cut = lambda v: [jnp.asarray(v[a:b].reshape(len(p), len(p))) for a, b, (p, _) in zip(ends, ends[1:], new.at)]  # noqa: E731
        new.matrix = list(zip(cut(f["wide_operator_re"]), cut(f["wide_operator_im"])))
        if "wide_blocks" in f.files:
            like = net_init(jax.random.key(0), 1, 1, (1, 1), 1, int(f["wide_blocks"]))
            new.net = jax.tree.unflatten(jax.tree.structure(like), [jnp.asarray(f[f"wide_net_{i}"]) for i in range(len(jax.tree.leaves(like)))])
        return new


class _Of:
    """The arrays of an open file whose names begin with ``prefix``, under the rest of their names; ``weight`` is the file's own."""

    def __init__(self, f, prefix):
        self.f, self.prefix = f, prefix
        self.files = [k[len(prefix):] for k in f.files if k.startswith(prefix)]

    def __getitem__(self, k):
        return self.f[self.prefix + k if k in self.files else k]


class Far:
    """What the given equations do wrong in a step on the waves that the grid cannot hold and that a core follows on a finer one (``Earth.follow``): the season's error, and what the whole
    state of the finer core, the seen waves and the hidden ones, foretells of the rest with a linear operator, one complex matrix for every zonal wavenumber as in :class:`Wide`."""

    def __init__(self, zonal, out, season, clim, weight, matrix):
        """``zonal, weight [D']``: of the finer core's numbers; ``out [D']``: those that the grid cannot hold; ``season, clim [3, D']``: the harmonics of the error and of the forecast;
        ``matrix``: for every zonal wavenumber (re, im) from all of its numbers to those of ``out``."""
        self.zonal, self.out = np.asarray(zonal), np.asarray(out, bool)
        self.season, self.clim, self.weight = (jnp.asarray(v, jnp.float32) for v in (season, clim, weight))
        self.at = [(p, q, *(None if i is None else np.flatnonzero(self.out[i]) for i in (p, q))) for p, q in Wide(zonal, np.ones(len(self.zonal))).at]
        self.matrix = matrix

    def __call__(self, x, context=None):
        """The change ``[D']`` of the forecast ``x [D']`` of the finer core: 0 on the waves that the grid holds."""
        h = harmonics(context)
        a, d = (x - h @ self.clim) * self.weight, jnp.zeros_like(x)
        for (p, q, i, j), (re, im) in zip(self.at, self.matrix):
            if len(i) and q is None:
                d = d.at[p[i]].set(a[p] @ re)
            elif len(i):
                d = d.at[p[i]].set(a[p] @ re + a[q] @ im).at[q[j]].set(a[q] @ re - a[p] @ im)
        return h @ self.season + d / self.weight

    @classmethod
    def learn(cls, model, out, x, r, context, learnt, looked, log=None, **kw):
        """``model``: the finer core; ``x, r [n, D']``: its forecasts of a step and what came less the forecast; ``learnt``: the rows to learn from, ``looked``: those that say how strong the
        penalties are and how far the operator is believed."""
        out, r = np.asarray(out, bool), np.where(out, r, 0.0).astype(np.float32)
        of = Wide(model.zonal, model.weight)
        of.fit(model, x, r, context, learnt, looked, None, steps=0, log=log, **kw)
        H = np.broadcast_to(np.asarray(harmonics(context), np.float64), (len(x), 1 if context is None else 3))
        trust, matrix = np.asarray(of.trust_operator), []
        for (p, _), (re, im) in zip(of.at, of.matrix):
            i = np.flatnonzero(out[p])
            matrix.append(tuple(jnp.asarray(np.asarray(v)[:, i] * trust[p[i]]) for v in (re, im)))
        return cls(model.zonal, out, np.linalg.lstsq(H[learnt], np.asarray(r[learnt], np.float64), rcond=None)[0], of.clim, model.weight, matrix)

    # ---- keeping
    def arrays(self) -> dict:
        return dict(far_zonal=self.zonal, far_out=self.out, **{f"far_{k}": np.asarray(getattr(self, k)) for k in ("season", "clim", "weight")},
                    **{f"far_{name}": np.concatenate([np.asarray(m[i]).ravel() for m in self.matrix]) for i, name in enumerate(("re", "im"))})

    @classmethod
    def load(cls, f):
        new = cls(*(f[f"far_{k}"] for k in ("zonal", "out", "season", "clim", "weight")), None)
        shapes = [(len(p), len(i)) for p, _, i, _ in new.at]
        ends = np.cumsum([0] + [a * b for a, b in shapes])
        new.matrix = list(zip(*([jnp.asarray(f[f"far_{k}"][a:b].reshape(n)) for a, b, n in zip(ends, ends[1:], shapes)] for k in ("re", "im"))))
        return new


class Way:
    """What a day's way foretells: N(x) is told where the given equations have brought the state in a step, ``x``, and not where it began. How far the day has moved it,
    ``x - began``, shows a front that deepens or a wave that turns, and which of two days that end alike has come from where (docs/chaos_loop.md, turn 72). Two linear operators as in
    :class:`Wide`, one on ``x`` and one on the way, both less their season, learnt together on what N(x) leaves."""

    LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

    def __init__(self, zonal, weight, season, clim, usual, end, move):
        """``season, clim, usual [3, D]``: the harmonics of what is foretold, of the forecast and of the way; ``end, move``: the matrices, (re, im) for every zonal wavenumber."""
        self.zonal, self.weight = np.asarray(zonal), np.asarray(weight)
        self.season, self.clim, self.usual = (jnp.asarray(v, jnp.float32) for v in (season, clim, usual))
        self.end, self.move = Wide(zonal, weight), Wide(zonal, weight)
        self.end.matrix, self.move.matrix = end, move

    def __call__(self, x, began, context=None):
        """The change ``[D]`` of the forecast ``x [D]`` of a step that began at the state ``began [D]``."""
        h, w = harmonics(context), jnp.asarray(self.weight, jnp.float32)
        return h @ self.season + (self.end.operator((x - h @ self.clim) * w) + self.move.operator((x - began - h @ self.usual) * w)) / w

    @classmethod
    def learn(cls, model, x, began, left, context, learnt, looked, lams=LAMS, log=None, folds: int = 0):
        """``left [n, D]``: what the physics that is there leaves of the steps' errors; ``learnt``: the rows to learn from, ``looked``: those that say how strong the penalty of every
        zonal wavenumber is. With ``folds`` returns also what is foretold of every row less its season ``[n, D]``, of a learnt row by operators that have not seen its part of the
        years: what a net is to learn of the rest has to be as large there as on a new day."""
        w, say = np.asarray(model.weight, np.float32), log or (lambda *_: None)
        H = np.broadcast_to(np.asarray(harmonics(context), np.float64), (len(x), 1 if context is None else 3))

        def less(v):
            c = np.linalg.lstsq(H[learnt], np.asarray(v[learnt], np.float64), rcond=None)[0]
            return c, (v - (H @ c).astype(np.float32)) * w
        (clim, a), (usual, b), (season, y) = less(x), less(x - began), less(left)
        end, move, off, all_, chosen = [], [], 0.0, 0.0, []
        told, parts = np.zeros_like(y) if folds else None, np.array_split(np.asarray(learnt), folds) if folds else []
        others = np.setdiff1d(np.arange(len(x)), learnt)
        for p, q in Wide(model.zonal, w).at:
            n = len(p)
            if q is None:
                A, Y = (lambda i: np.concatenate([a[i][:, p], b[i][:, p]], 1)), (lambda i: y[i][:, p])  # noqa: E731
            else:  # a wave and the same wave a quarter of its length on
                A = lambda i: np.concatenate([np.concatenate([v[i][:, k] * f for v in (a, b) for k, f in ks], 1) for ks in (((p, 1), (q, 1)), ((q, 1), (p, -1)))])  # noqa: E731
                Y = lambda i: np.concatenate([y[i][:, p], y[i][:, q]])  # noqa: E731
            X, seen, was = A(learnt), A(looked), Y(looked)
            G, GY = (X.T @ X).astype(np.float64), (X.T @ Y(learnt)).astype(np.float64)
            s, V = np.linalg.eigh(G)
            B = V.T @ GY
            tried = [V @ (B / (s + lam * s.mean())[:, None]) for lam in lams]
            lost = [float(((was - seen @ M) ** 2).sum()) for M in tried] + [float((was**2).sum())]
            M = (tried + [np.zeros_like(tried[0])])[int(np.argmin(lost))]
            off, all_ = off + min(lost), all_ + lost[-1]
            chosen.append((*lams, None)[int(np.argmin(lost))])
            lam = chosen[-1]
            for i, N in [(others, M)] * bool(folds) + [(part, None) for part in parts]:
                if lam is None:
                    continue
                Ai = A(i)
                if N is None:
                    N = np.linalg.solve(G - (Ai.T @ Ai) + lam * s.mean() * np.eye(len(G)), GY - Ai.T @ Y(i))
                out = Ai @ N.astype(np.float32)
                told[np.ix_(i, p)] = out[:len(i)]
                if q is not None:
                    told[np.ix_(i, q)] = out[len(i):]
            cut = lambda k: jnp.asarray(M[k * n:(k + 1) * n], jnp.float32)  # noqa: E731
            end.append((cut(0), jnp.zeros((n, n)) if q is None else cut(1)))
            move.append((cut(1), jnp.zeros((n, n))) if q is None else (cut(2), cut(3)))
        say("of what was left the way of the step foretells, looked at", round(1.0 - off / all_, 4), "; the penalties", chosen)
        way = cls(model.zonal, w, season, clim, usual, end, move)
        return (way, told / w) if folds else way

    # ---- keeping
    def arrays(self) -> dict:
        return dict(way_zonal=self.zonal, **{f"way_{k}": np.asarray(getattr(self, k)) for k in ("weight", "season", "clim", "usual")},
                    **{f"way_{k}_{name}": np.concatenate([np.asarray(m[i]).ravel() for m in getattr(self, k).matrix]) for k in ("end", "move") for i, name in enumerate(("re", "im"))})

    @classmethod
    def load(cls, f):
        new = cls(*(f[f"way_{k}"] for k in ("zonal", "weight", "season", "clim", "usual")), None, None)
        n = [len(p) for p, _ in new.end.at]
        ends = np.cumsum([0] + [k * k for k in n])
        for k in ("end", "move"):
            getattr(new, k).matrix = list(zip(*([jnp.asarray(v[a:b].reshape(m, m)) for a, b, m in zip(ends, ends[1:], n)] for v in (f[f"way_{k}_re"], f[f"way_{k}_im"]))))
        return new


class Versions:
    """What separate parts of the years teach about the given equations' errors: ``versions(x, context, g [V])`` is by how much the physics of one
    member of an ensemble departs from the physics that all of them share,

        sum_v (g_v - mean g) N_v(x) / sqrt(V - 1),        N_v(x) = the season's error and the operator that the v-th part alone teaches.

    With random numbers g of variance 1 the members' physics differ as the versions do. Where the years agree about the error of a state the members
    go on alike, and where they do not the ensemble opens, the zonal mean too. Each of them keeps its numbers for the whole of its run, as each trajectory
    of Alet et al. (2025) has one of four separately learnt models: an error of the physics does not change from day to day by chance."""

    def __init__(self, seasons, operators):
        self.seasons, self.operators = jnp.asarray(seasons, jnp.float32), list(operators)  # [V, 1 or 3, D]; ``Wide`` without a net

    @property
    def count(self) -> int:
        return len(self.operators)

    def __call__(self, x, context, g):
        g = (g - g.mean()) / np.sqrt(self.count - 1.0)
        return sum(g[v] * self.version(v, x, context) for v in range(self.count))

    def version(self, v: int, x, context=None):
        """``N_v(x)`` ``[D]``."""
        return harmonics(context) @ self.seasons[v] + self.operators[v](x, context)

    @classmethod
    def learn(cls, model, x, r, context, groups, looked, lams=(0.03, 0.1, 0.3, 1.0, 3.0), log=None):
        """``groups``: the rows of every part of the years; ``looked``: the rows that choose the penalties of all."""
        seasons, operators = [], []
        for rows in groups:
            take, n = np.concatenate([rows, looked]), len(rows)
            of, c = Wide(model.zonal, model.weight), None if context is None else np.asarray(context)[take]
            of.fit(model, x[take], r[take], c, np.arange(n), np.arange(n, len(take)), None, lams=lams, steps=0, log=log)
            H = np.broadcast_to(np.asarray(harmonics(None if c is None else c[:n]), np.float64), (n, 1 if c is None else 3))
            seasons.append(np.linalg.lstsq(H, np.asarray(r[rows], np.float64), rcond=None)[0])
            operators.append(of)
        return cls(np.stack(seasons), operators)

    # ---- keeping
    def arrays(self) -> dict:
        return dict(own_seasons=np.asarray(self.seasons), **{f"own{v}_{k}": a for v, of in enumerate(self.operators) for k, a in of.arrays().items()})

    @classmethod
    def load(cls, f):
        return cls(f["own_seasons"], [Wide.load(_Of(f, f"own{v}_")) for v in range(len(f["own_seasons"]))])
