"""What the truth says a model gets wrong in one step: the offline part under the reinforcement learning.

The truth here is data: consecutive states, and no actions that led from one to the next. Two things can still be
learnt from every pair of days before any trial and error, by running the model for one step from the first state and
looking at the second (Leith 1978; Danforth, Kalnay & Miyoshi 2007),

    x_{i+1} - M(x_i) = s(season) + m(state) + r

    s   the systematic part: the same every year. It is the drift of the model to a climate of its own, which no noise
        and no reward for the attractor can take away;
    m   the part that the forecast M(x_i) foretells: linear in its leading patterns, place by place from the column
        of air above every point (``local.Local.mean``), and from the neighbours of every point (``wide.Wide``);
    r   what is left. It is not a mistake that can be corrected but a density: its patterns are the ones in which the
        real atmosphere leaves the model in a day, and flow matching gives it the shape a Gaussian does not have,
        given the state. The draws from it are the noise of an ensemble (as the archived analysis increments of
        Piccolo & Cullen 2016 and Crawford et al. 2020, but from a density and conditioned on the state).

So the flow matching does not have to hold the density of all states of the attractor, for which there are a few
hundred independent examples, but the density of one step from a given state, for which every day is an example. This
is the stochastic part z of a world model next to its deterministic part h, the model's own step (Hafner et al. 2019;
Chen et al. 2022), and the generative step around a deterministic forecast of ArchesWeatherGen (Couairon et al. 2024).

What the reinforcement learning adds is what one step cannot show: how strong each of these must be, scale by scale,
for runs of many days to stay near the truth's trajectory, spread as they err, and remain on the attractor.

A model takes part with ``flat(x) -> [D]`` and ``unflat(v) -> state`` (the numbers of a state that its truncation keeps,
and a state made of them), and says of every number its scale ``wavenumber [D]``, the variable and layer it belongs to
``part [D]``, and its ``weight [D]``: the sum of (weight x number)^2 is the energy of a difference between two states.
Patterns are the principal axes in that norm, as winds and temperatures have no common unit but energy. With the
interface of ``ncore.chaos.local`` the column's mean and the column's flow are learnt as well.
"""
from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos.flow import FlowModel
from ncore.chaos.local import Local
from ncore.chaos.spread import parts, spread


def harmonics(context):
    """The seasons as the systematic part sees them: 1, sin, cos of the time of the year (``Attractor.context``); no
    context (a truth without seasons): 1."""
    if context is None:
        return jnp.ones(1)
    context = jnp.asarray(context)
    return jnp.concatenate([jnp.ones(context.shape[:-1] + (1,)), context], -1)


# The strengths of the learnt parts as a law of the scale: the correction terms a model with a ``Residual`` offers, and
# the scale of a unit action. 0 is the strength that one step asks for.
LAW = (("err.season", 0.5), ("err.noise", 1.0), ("err.noise.turn", 1.0), ("err.noise.size", 0.5), ("err.mean", 0.5), ("err.mean.turn", 0.5), ("err.mean.size", 0.25))


def law(s, turn, size):
    """The strengths for every wavenumber from the law's numbers ``s`` (in the order of LAW). The law knows a scale only
    by two numbers without units, so that it means the same in a box of turbulence and on the globe:

        turn   how often its eddies turn over in one step
        size   how large the model's error of one step is beside its eddies

    and a strength is c0 turn^c1 (size / 0.3)^c2. Returns (season, noise ``[l]``, mean ``[l]``)."""
    f = jnp.stack([jnp.ones_like(turn), jnp.log(jnp.clip(turn, 0.03, 3.0)), jnp.log(jnp.clip(size, 0.03, 3.0) / 0.3)])
    return 1.0 + s[0], jnp.exp(s[1:4] @ f), jnp.exp(s[4:7] @ f)


class Corrected:
    """What a model needs to make good the errors learnt from the truth (mixed into ``models.earth.Earth`` and
    ``models.kolmogorov.Kolmogorov``). The model has ``flat``, ``unflat``, ``turns(x) [l]`` (how often the eddies of every
    wavenumber turn over in a step) and the terms of LAW."""
    residual = None  # a ``Residual``
    chance = None  # the Gaussian that the draw starts from, if it is not to be a new one (``Residual.go_on``)

    def make_good(self, y, context=None, a=None, key=None, actor=None, began=None):
        """The model's step ``y`` with what the model misses in a step added, with the strengths of ``law``: the
        season's part, the part that the forecast foretells and, with a ``key``, a draw from the density of the rest.
        ``began``: the state at which the step began, of which ``Way`` is told.
        ``a``: the strengths of all the model's terms; ``actor``: the weights of the column's mean net, if they are not to
        be the ones learnt from the pairs.

        The change is made at the end of the step and not as a tendency during it. A steady heating is answered by rising
        air that cools, so a day's tendency of the size of the mean error took a sixth of that error away; what is
        added at the end is all of it, and with every strength at one a step of the model has the truth's
        distribution of the next state given this one, as far as the three parts hold it."""
        s = jnp.zeros(len(LAW)) if a is None else (jnp.asarray(a) * self.term_scale)[jnp.asarray([self.term_names.index(n) for n, _ in LAW])]
        season, noise, mean = law(s, self.turns(y), self.residual.relative)
        dx = self.residual.increment(self.flat(y), context, season, mean, None if key is None else noise, key, self, actor=actor, gauss=self.chance,
                                     began=None if began is None else self.flat(began))
        return jax.tree.map(jnp.add, y, self.unflat(dx))


def ridge(X, Y, lam: float):
    """The coefficients ``[p, q]`` of Y on X (both centred) with the penalty ``lam`` times the number of rows."""
    X = np.asarray(X, np.float64)
    return np.linalg.solve(X.T @ X + lam * X.shape[0] * np.eye(X.shape[1]), X.T @ np.asarray(Y, np.float64))


class _Within:
    """The arrays of an open file whose names begin with ``start``, under the rest of their names."""

    def __init__(self, f, start: str):
        self.f, self.start, self.files = f, start, [k[len(start):] for k in f.files if k.startswith(start)]

    def __getitem__(self, k):
        return self.f[self.start + k]


class Residual:
    """The three parts of the one-step error, learnt from pairs of consecutive states (``fit``), and the change of the
    state they make (``increment``). All in the vector coordinates of the model (``flat``)."""

    def __init__(self, model, bands):
        """``bands``: ((first, last), ..) the wavenumbers of the scales the report is sorted in."""
        w = np.asarray(model.wavenumber)
        self.wavenumber, self.part, self.weight = w, np.asarray(model.part), np.asarray(model.weight, np.float64)
        self.scale = np.argmax(np.stack([(w >= a) & (w <= b) for a, b in bands]), 0)  # [D] the scale of every number
        self.n_scales = len(bands)
        self.flow = self.local = None
        self.trust = self.level = None  # [l] of the columns' nets: how far the mean is believed, the size of the draws

    @property
    def layers(self) -> int:
        """On so many layers stands the core whose errors these are."""
        return int(np.max(self.part)) // 3

    keep = less = None  # [D] the share of the forecast's eddies that does not die, and the size of the draws beside it (``let_die``)
    memory = None  # [D] how much of what the draw of a step starts from is still there a step later (``remember``)
    paces = None  # [2, D] the two rates of the forecast's waves that the size of a draw goes with (``keep_pace``)
    wide = None  # what the neighbours foretell (``ncore.chaos.wide.Wide``)
    spared = None  # [D] the share of the forecast's waves that the foretold part takes away: deaths too (``find_deaths``)
    fades = None  # [D] the share that the given equations leave of the forecast's waves, the deaths aside (``let_fade``)
    borrowed = None  # [D] the share of a wave that the foretold part keeps alive in the place of the errors' memory (``give_back``), and what the zonal mean lacks of its slow return (``come_back``)
    edge = None  # {rows, back, low, high, pull}: how far the zonal mean state goes on the attractor, and what brings it back from outside (``stay_inside``)
    drain, lives, follow = 0.0, 0.0, ""  # above 0: they are the errors of a core without its filter (``Sphere.cut``); a grid's name: with the waves beyond it followed there (``Earth.follow``)
    mountains = None  # they are the errors of a core over these mountains (``Earth.over``); None: over its own
    own = None  # by how much the physics of the members of an ensemble depart from the one foretold here (``ncore.chaos.wide.Versions``)
    lays = False  # the Gaussian that a draw of the columns' flow starts from is laid out by the flow of the forecast first (``begun``)
    reach = 0  # how many cells around it a column is told of as well (``seen``)
    far = None  # what they miss in a step on the waves that the grid cannot hold, if these are followed (``ncore.chaos.wide.Far``)
    way = None  # what the way of the day foretells beside its end (``ncore.chaos.wide.Way``)
    beside = None  # (other, a, b): another physics learnt from the same pairs and the weights [D] of this one and of that one (``mix``)
    hourly = None  # what the given equations miss in an hour (``ncore.chaos.hourly``): these are the errors of a day of equations to which it is added every hour
    sent = False  # whether a column is told what the flow sends beyond the grid (``seen``)

    # ---- learning
    def fit(self, x, r, context, key, model=None, patterns: int = 512, state_patterns: int = 256, lam=0.3, hold: float = 0.15, folds: int = 5,
            recent: int | None = None, flow_patterns: int = 48, flow_state: int = 4, steps: int = 3000, check: int = 250, hidden: tuple = (128, 128), weight_decay: float = 1e-2,
            columns: dict | None = None, wide=None, log=None, lays: bool = False, reach: int = 0, sent: bool = False):
        """``x [n, D]`` the model's forecasts of a step, ``r [n, D]`` = what came less the forecast, ``context [n, 2]``
        (or None), in order of time. The last share ``hold`` of the pairs is not learnt but looked at. It sets the size
        of what is left: the errors that were learnt from are smaller than the next ones, by a fifth and more with a
        few hundred predictors and a thousand pairs, and an ensemble with noise of that size would be too sure of
        itself. For the same reason what is left of a learnt pair is foretold by a regression on the other ``folds``.

        With a ``model`` that has columns (``ncore.chaos.local``) the column's mean and the column's flow are learnt
        (``columns``: the settings of ``Local.fit_mean`` and ``Local.fit_flow``). They see two thousand columns a day and have enough of the
        last ``recent`` pairs (None: of all); it is the patterns of the globe, of which a day is one example, that need many years.
        Without, the flow is one of the leading ``flow_patterns`` of the error, told the first ``flow_state`` patterns
        of the forecast and the season: every number of a condition is one more by which a small bank can be learnt by
        heart (with 14 of them and 2,500 pairs the flow of the test problem was worse than a Gaussian after 700 steps,
        with 4 it was better and went on improving). ``wide``: what the neighbours foretell, learnt before (``Wide``), and what it says of the pairs (what
        ``Wide.fit`` returns): everything here is then learnt from what it leaves. ``lays``: the columns' flow starts from noise that the model lays
        out first (``begun``). ``reach``: the columns are told of so many cells around them, ``sent``: and of what the flow sends beyond the grid (``seen``). Returns a report."""
        n, w, self.reach, self.sent = x.shape[0], self.weight, reach, sent
        last = int(n * (1.0 - hold))
        first = 0 if recent is None else max(0, n - int(recent))
        H = np.broadcast_to(np.asarray(harmonics(context), np.float64), (n, 1 if context is None else 3))
        solve = lambda y: np.linalg.lstsq(H[:last], y[:last], rcond=None)[0]  # noqa: E731
        rest, anom = np.asarray(r, np.float64) * w, np.asarray(x, np.float64) * w  # changed in place: with forty years each takes most of a gigabyte
        alive, self.wide = rest[last:].copy(), None if wide is None else wide[0]
        if wide is not None:
            rest -= wide[1] * w
        season, clim = solve(rest), solve(anom)
        rest -= H @ season
        anom -= H @ clim

        def axes(y, k):  # principal axes in the model's coordinates and the spread along them
            y = y[:last]
            wide = y.shape[1] > last
            lam, vec = np.linalg.eigh(y @ y.T if wide else y.T @ y)
            lam, vec = lam[::-1][:k], vec[:, ::-1][:, :k]
            return (vec / np.sqrt(lam)).T @ y if wide else vec.T, np.sqrt(lam / last)

        patterns, state_patterns = (min(v, last - 4, x.shape[1]) for v in (patterns, state_patterns))
        f32 = lambda q: jnp.asarray(q, jnp.float32)  # noqa: E731
        group = self.part * (self.wavenumber.max() + 1) + self.wavenumber
        # the part that the forecast's patterns foretell
        Vx, sx = axes(anom, state_patterns)
        z = anom @ Vx.T / sx  # amplitudes of variance 1 on the learnt pairs
        alive, anom = anom[last:] + alive - H[last:] @ season, None  # the truth's departures from the season's mean
        fold, sums = np.minimum(np.arange(last) * folds // last, folds - 1), lambda i: (z[i].T @ z[i], z[i].T @ rest[i])  # noqa: E731
        parts = [sums(np.flatnonzero(fold == f)) for f in range(folds)]
        ZZ, ZR = (sum(v) for v in zip(*parts))
        of = lambda Z, R, m, q: np.linalg.solve(Z + q * m * np.eye(len(Z)), R)  # noqa: E731
        lams = tuple(np.atleast_1d(lam))  # of several penalties every variable, layer and wavenumber gets the one that foretells the pairs looked at best
        off = np.stack([np.bincount(group, ((rest[last:] - z[last:] @ of(ZZ, ZR, last, q)) ** 2).mean(0)) for q in lams])
        which = off.argmin(0)[group]

        def coefficients(Z, R, m):
            C = np.empty_like(R)
            for i, q in enumerate(lams):
                C[:, which == i] = of(Z, R[:, which == i], m, q)
            return C

        W = coefficients(ZZ, ZR, last)
        rest[last:] -= z[last:] @ W
        for f, (Z, R) in enumerate(parts):  # a learnt pair is foretold without its neighbours in time
            i = np.flatnonzero(fold == f)
            rest[i] -= z[i] @ coefficients(ZZ - Z, ZR - R, last - len(i))
        left = rest
        self.season, self.clim, self.to_z, self.mean = f32(season / w), f32(clim / w), f32((Vx * w).T / sx), f32(W / w)
        report = dict(pairs=int(n), learnt=int(last), patterns=int(patterns), state_patterns=int(state_patterns),
                      penalty_by_wavenumber={int(k): round(float(np.mean(np.asarray(lams)[which[self.wavenumber == k]])), 3) for k in np.unique(self.wavenumber)})
        cols, net = None, dict(columns or {}, log=log)
        if model is not None and hasattr(model, "column"):
            k0, key = jax.random.split(key)
            cols = self._fit_columns(model, x, left, context, first, last, k0, report, net)
        # the density of what is left: a Gaussian in its patterns and, for what they do not hold, in every wavenumber
        V, s = axes(left, patterns)
        a = left @ V.T / s
        size = np.sqrt([(a[last:, max(0, k - k // 8):k + k // 8 + 1] ** 2).mean() for k in range(patterns)])  # neighbours in rank share it
        out = left[last:] - (a[last:] * s) @ V
        var = np.bincount(group, (out**2).mean(0), minlength=group.max() + 1) / np.maximum(np.bincount(group, minlength=group.max() + 1), 1)
        self.draws, self.read, self.rough = f32((size * s)[:, None] * V / w), f32((V * w).T / (size * s)), f32(np.sqrt(var)[group] / w)
        self.relative = f32(self._relative(alive, left[last:]))
        report["share_in_patterns_looked_at"] = round(1.0 - float((out**2).mean() / (left[last:] ** 2).mean()), 4)
        k0, k1 = jax.random.split(key)
        if cols is not None:
            self.lays = lays
            keys, spans = jax.random.split(k0, n - first), (slice(first, last), slice(last, n))
            begin = jax.jit(lambda k, v: jax.lax.map(lambda i: model.to_grid(self.begun(self._gauss(i[0]), i[1], model)).T, (k, v), batch_size=64))
            maps = jax.jit(lambda v: jax.lax.map(lambda i: model.to_grid(i).T, v, batch_size=64))
            gauss, field = ([f(i) for i in spans] for f in (lambda i: begin(keys[i.start - first:i.stop - first], f32(x[i])), lambda i: maps(f32(left[i] / w))))
            report["column_flow"] = self.local.fit_flow(cols[0], field[0], gauss[0], (cols[1], field[1], gauss[1]), k1, **net)
            # and its draws get the energy that the error has at every wavenumber
            draw = jax.jit(lambda g, c: jax.lax.map(lambda i: model.from_grid(self.local.draw(i[0].T, i[1])), (g, c), batch_size=16))(gauss[1], cols[1])
            seen, drawn = (np.bincount(self.wavenumber, (np.asarray(v, np.float64) ** 2).mean(0)) for v in (left[last:], np.asarray(draw) * w))
            self.level = f32(np.sqrt(seen / np.maximum(drawn, 1e-30)))
            report["level"] = np.asarray(self.level).round(3).tolist()
        else:
            y = np.concatenate([a[:last], a[last:] / size])[:, :min(flow_patterns, patterns)]
            self.k_flow, self.k_state = y.shape[1], min(flow_state, z.shape[1])
            cond = z[:, :self.k_state] if context is None else np.concatenate([z[:, :self.k_state], np.asarray(context)], -1)
            report.update(self._fit_flow(f32(y), f32(cond), last, k0, k1, steps, check, hidden, weight_decay, log))
        report.update(self.explained(x[last:], r[last:], None if context is None else np.asarray(context)[last:], model))
        return report

    def seen(self, model, x, context):
        """What the columns of a state tell their nets. An eddy viscosity that differs from place to place needs the curvature of the small waves, which a point does not have;
        with a ``reach`` of 4 the nets see it in nine by nine cells, as the small convolutional closures of Srinivasan, Chekroun and McWilliams (2024) do. What the grid
        cannot hold of the flow's own products acts back on it (``BoxOps.back``), and no net of nine by nine cells can work that out from the vorticity; with ``sent`` they are told."""
        more = dict(**({"reach": self.reach} if self.reach else {}), **({"sent": True} if self.sent else {}))
        return model.column(x, context, **more)

    def _fit_columns(self, model, x, left, context, first, last, key, report, net):
        """The numbers of the columns of the pairs from ``first`` on, which the columns' mean is learnt from. What that mean foretells
        is taken off ``left`` (in units of energy), of all the pairs. The columns are the largest arrays of the learning (sixteen layers, 2,800 days: 2.7 GB in single
        precision): they are kept in half precision, and those learnt from and those looked at apart, so that none is held twice."""
        f32, w, spans = lambda v: jnp.asarray(v, jnp.float32), self.weight, (slice(first, last), slice(last, None))  # noqa: E731
        ctx = jnp.zeros((x.shape[0], 0)) if context is None else f32(context)
        column = lambda v: self.seen(model, model.unflat(v[0]), None if context is None else v[1])  # noqa: E731
        told = jax.jit(lambda v, c: jax.lax.map(lambda i: column(i).astype(jnp.float16), (v, c), batch_size=64))
        maps = jax.jit(lambda v: jax.lax.map(lambda i: model.to_grid(i).T, v, batch_size=64))
        cols, field = [told(f32(x[i]), ctx[i]) for i in spans], [maps(f32(left[i] / w)) for i in spans]  # [days, P, F], [days, P, C]
        size = jnp.sqrt((field[0] ** 2).mean(0)).T  # [C, P]
        some = f32(cols[0][::7])
        mu, sd, some = some.mean((0, 1)), some.std((0, 1)) + 1e-6, None
        self.local = Local(jnp.maximum(size, 1e-3 * size.max(1, keepdims=True)), mu, sd, model.channel_weight, model.area)
        report["column_mean"] = self.local.fit_mean(cols[0], field[0], (cols[1], field[1]), key, **net)
        del field
        off = np.asarray(jax.jit(lambda v, c: jax.lax.map(lambda i: model.from_grid(self.local.mean(column(i))), (v, c), batch_size=64))(f32(x), ctx), np.float64) * w
        # A column sees nothing of the size of the largest waves. What the net says there is the sum of its small mistakes
        # everywhere, so it is believed wavenumber by wavenumber: as far as it was right about the pairs it had not learnt.
        both, own = (np.bincount(self.wavenumber, (off[last:] * v[last:]).mean(0)) for v in (left, off))
        self.trust = f32(np.clip(both / np.maximum(own, 1e-30), 0.0, 1.5))
        report["trust"] = np.asarray(self.trust).round(3).tolist()
        left -= off * np.asarray(self.trust)[self.wavenumber]
        return cols

    def _fit_flow(self, y, cond, last, k0, k1, steps, check, hidden, weight_decay, log):
        """The flow of the leading amplitudes given the state, on top of the Gaussian."""
        self.flow = FlowModel(y.shape[1], cond.shape[1], hidden=hidden, key=k0, weight_decay=weight_decay, base=True)
        judge = jax.random.split(jax.random.fold_in(k1, 1), 8)
        looked = lambda: float(np.mean([self.flow.loss(self.flow.params, y[last:], cond[last:], q) for q in judge]))  # noqa: E731
        start = looked()
        best = (start, self.flow.params, 0)
        for i in range(steps // check):
            k1, ka = jax.random.split(k1)
            learnt = self.flow.fit(y[:last], ka, cond=cond[:last], steps=check)
            seen = looked()
            if log is not None:
                log(f"flow step {(i + 1) * check:5d}  learnt {learnt[-50:].mean():.4f}  looked at {seen:.4f}  (Gaussian {start:.4f})")
            if seen < best[0]:
                best = (seen, self.flow.params, (i + 1) * check)
        self.flow.params = best[1]
        return dict(kept_step=best[2], loss_looked_at_gaussian=start, loss_looked_at=best[0])

    def let_die(self, x, r, context, model, eddies, kind) -> dict:
        """The deaths. What the three parts foretell together, F = M(x) + s + m, can still hold eddies that the truth turns out not to
        have: m reads the largest patterns and the columns, and neither sees that the small eddies of a forecast are less to be believed.
        Then r is not independent of F, a draw of it comes on top of eddies that should have gone, and in free runs the small scales
        gain energy without end in sight. With the departures from the season's mean state, wavenumber by wavenumber,

            Y = keep F + e,    keep = <Y F> / <F F> (at most 1),

        and the draws get the energy of e. ``x, r``: pairs that the nets have not learnt; ``eddies [D]``: which numbers can die (the zonal
        mean does not), ``kind [D]``: those that share a rate (the variable). Returns what it finds."""
        season, mean, _, _ = self.parts(x, r, context, model)
        F = np.asarray(x) - np.asarray(harmonics(context)) @ np.asarray(self.clim) + mean
        left = np.asarray(r) - season - mean
        size = int(self.wavenumber.max()) + 1
        g, w2 = np.asarray(kind) * size + self.wavenumber, self.weight**2 * np.asarray(eddies)
        by = lambda a, b: np.bincount(g, (np.asarray(a, np.float64) * b).mean(0) * w2, minlength=(int(np.max(kind)) + 1) * size)  # noqa: E731
        FF, LL = np.maximum(by(F, F), 1e-30), np.maximum(by(left, left), 1e-30)
        keep = np.clip(1.0 + by(left, F) / FF, 0.0, 1.0)
        e = left + (1.0 - keep[g]) * F
        less = np.sqrt(by(e, e) / LL)
        self.keep, self.less = (jnp.asarray(np.where(eddies, v[g], 1.0), jnp.float32) for v in (keep, less))
        return dict(dies=(1.0 - keep).reshape(-1, size).round(3).tolist(), draws=less.reshape(-1, size).round(3).tolist())

    def find_deaths(self, x, context, model, waves, kind) -> dict:
        """What foretells the error best makes every wave smaller that is not to be believed, and the smaller the wave the more: the death of the waves, hidden in the weights
        of the nets, where nobody can read it. It belongs to the chaos and not to the physics that the given equations lack. So the share of the wave itself in what is foretold,
        m = -spared X + the rest, is read wavenumber by wavenumber and variable by variable. A wave dies as a whole: its death is the share that all of its variables lose (and what
        one of them loses beside that, as the divergence at every scale, is physics). It is left out like the other deaths where the given equations get what is foretold
        (``increment`` without ``dies``), for it is for the equation to find. The generating model stays as it is.
        ``x``: forecasts that the nets have not learnt; ``waves [D]``: the numbers that can die, ``kind [D]``: the variable. Returns the shares of the variables and what they have in common."""
        size = int(self.wavenumber.max()) + 1
        _, mean, _, _ = self.parts(x, np.zeros_like(x), context, model)
        X = np.asarray(x) - np.asarray(harmonics(context)) @ np.asarray(self.clim)
        g, w2 = np.asarray(kind) * size + self.wavenumber, self.weight**2 * np.asarray(waves)
        by = lambda a, b: np.bincount(g, (np.asarray(a, np.float64) * b).mean(0) * w2, minlength=(int(np.max(kind)) + 1) * size)  # noqa: E731
        share = np.clip(-by(mean, X) / np.maximum(by(X, X), 1e-30), 0.0, 1.0).reshape(-1, size)
        self.spared = jnp.asarray(np.where(waves, share.min(0)[self.wavenumber], 0.0), jnp.float32)
        return dict(variables=share.round(3).tolist(), spared=share.min(0).round(3).tolist())

    def let_fade(self, x, r, context, model, waves, kind, small: int) -> dict:
        """What the given equations lose. Without the deaths (``find_deaths``, ``let_die``) they keep every wave whole, also where the truth takes something away that is no
        death: from one variable alone, as from the divergence at every scale, or from waves that are too large to die in the turbulence of the day. It is little in a day
        (some per cent of the energy) and much in a season: the planetary waves of free runs had a fifth too much energy. With the departures of the truth, Y, and of the
        given equations' forecast, F, from the season's mean state

            Y = keep F + e,    keep = <Y F> / <F F> = death x fades,

        for every variable and wavenumber. The death is what the variables of a wave with a wavenumber of ``small`` or more have in common, as in ``find_deaths``, and is
        for the equation to find. The rest is physics and is given. ``x, r``: pairs that the nets have not learnt; ``waves [D]``, ``kind [D]`` as in ``find_deaths``."""
        season, mean, _, _ = self.parts(x, r, context, model)
        X = np.asarray(x) - np.asarray(harmonics(context)) @ np.asarray(self.clim)
        F, Y = X + mean + (0.0 if self.spared is None else np.asarray(self.spared) * X), X + np.asarray(r) - season
        size = int(self.wavenumber.max()) + 1
        g, w2 = np.asarray(kind) * size + self.wavenumber, self.weight**2 * np.asarray(waves)
        by = lambda a, b: np.bincount(g, (np.asarray(a, np.float64) * b).mean(0) * w2, minlength=(int(np.max(kind)) + 1) * size)  # noqa: E731
        keep = np.clip(by(Y, F) / np.maximum(by(F, F), 1e-30), 1e-3, 1.0).reshape(-1, size)
        death = np.where(np.arange(size) >= small, keep.max(0), 1.0)
        self.fades = jnp.asarray(np.where(waves, (keep / death).ravel()[g], 1.0), jnp.float32)
        return dict(loses=(1.0 - keep).round(4).tolist(), dies=(1.0 - death).round(4).tolist(), fades=(1.0 - keep / death).round(4).tolist())

    def remember(self, first, then, kind) -> dict:
        """The memory. Two draws of the density have nothing to do with each other, and the errors of two days in ERA5 do: a process that the
        model does not have goes on for some days. An ensemble without it is too sure of itself in the second week, for errors that go the same way
        for days add up faster than errors that do not. ``first, then [n, D]``: what is left of the errors of a step and of the step after it, of pairs that
        the nets have not learnt; ``kind [D]``: the numbers that share a memory. Their correlation at every wavenumber (and its two neighbours) becomes that of the
        Gaussians which the draws of two steps start from (``go_on``), so that the density of one step stays what it is."""
        size = int(self.wavenumber.max()) + 1
        n, w2 = (int(np.max(kind)) + 1) * size, self.weight**2
        g = np.asarray(kind) * size + self.wavenumber
        near = lambda v: (lambda q: q[:, 1:-1] + 0.5 * (q[:, :-2] + q[:, 2:]))(np.pad(v.reshape(-1, size), ((0, 0), (1, 1))))  # noqa: E731
        by = lambda a, b: near(np.bincount(g, (np.asarray(a, np.float64) * b).mean(0) * w2, minlength=n))  # noqa: E731
        both = by(first, then) / np.maximum(np.sqrt(by(first, first) * by(then, then)), 1e-30)
        self.memory = jnp.asarray(np.clip(both, 0.0, 0.95).ravel()[g], jnp.float32)
        return dict(remembers=np.clip(both, 0.0, 0.95).round(3).tolist())

    def give_back(self, x, r, context, model, kind, rounds: int = 20) -> dict:
        """The memory, counted once. The errors of two days go the same way (``remember``), and the state of today holds the error of yesterday. So a regression of today's
        error on today's state that is told nothing of yesterday's error takes the memory of the errors for a longer life of the waves themselves (of waves that keep a and errors that
        keep rho in a day it finds (a + rho) / (1 + a rho) and not a). Draws with a memory on top of such waves count it twice, and the waves that live longest pile up.
        What the regression left, e, is the true error E less the life that was borrowed, e = E - b X, and at every wavenumber (with its two neighbours) b and rho follow from

            E(t) = rho E(t-1) + new,    where the new part has nothing to do with X(t) or with E(t-1).

        b X, less what e itself still loses of X, is taken off wherever the foretold part is used (``increment``); the memory is for the draws, or for the births of the equation.
        The deaths are left out of e first, e = Y - keep F as in ``let_fade``. ``x, r, context``: the forecasts of days in a row and their errors, which the nets have not learnt; ``kind [D]``: the numbers that share a memory."""
        season, mean, _, _ = self.parts(x, r, context, model)
        X = np.asarray(x) - np.asarray(harmonics(context)) @ np.asarray(self.clim)
        F, Y = X + mean + (0.0 if self.spared is None else np.asarray(self.spared) * X), X + np.asarray(r) - season
        size = int(self.wavenumber.max()) + 1
        n, g, w2 = (int(np.max(kind)) + 1) * size, np.asarray(kind) * size + self.wavenumber, self.weight**2
        by = lambda a, b: np.bincount(g, (np.asarray(a, np.float64) * b).mean(0) * w2, minlength=n)  # noqa: E731
        near = lambda v: (lambda q: q[:, 1:-1] + 0.5 * (q[:, :-2] + q[:, 2:]))(np.pad(v.reshape(-1, size), ((0, 0), (1, 1))))  # noqa: E731
        e = Y - np.clip(by(Y, F) / np.maximum(by(F, F), 1e-30), 0.0, 1.0)[g] * F
        X0, X1, e0, e1 = X[:-1], X[1:], e[:-1], e[1:]
        x11, x01, x00, xe11, xe10, xe00, xe01, ee00, ee01 = (near(by(*v)) for v in ((X1, X1), (X0, X1), (X0, X0), (X1, e1), (X1, e0), (X0, e0), (X0, e1), (e0, e0), (e0, e1)))
        x11, b = np.maximum(x11, 1e-30), 0.0
        for _ in range(rounds):
            c, d = xe10 + b * x01, np.maximum(ee00 + 2.0 * b * xe00 + b**2 * x00, 1e-30)
            p, q = xe11 + b * x11, ee01 + b * (xe10 + xe01) + b**2 * x01
            rho = (q - p * c / x11) / np.maximum(d - c**2 / x11, 1e-30)
            b = np.clip(b + (rho * c - p) / x11, 0.0, 0.3)
        lost = -xe11 / x11  # what a wave loses without any memory is no part of it
        share = np.where(d < 0.5 * x11, np.clip(b - lost, 0.0, None), 0.0)  # where a day's error is half of the state there is no life to speak of
        self.borrowed = jnp.asarray(share.ravel()[g], jnp.float32)
        return dict(remembers=rho.round(3).tolist(), borrowed=share.round(4).tolist())

    def come_back(self, days, when, runs, slow, before=None, gap: int = 7, over: float = 1.1) -> dict:
        """The slow return. How fast the zonal mean state comes back to the usual one of the season, a hundredth to a tenth a day, is lost among the other errors of a single day, so what
        was learnt from forecasts of a day brings it back too slowly, and in months of free runs it wanders far (docs/chaos_loop.md, turn 60). The rate is read from days that are ``gap``
        apart, in the truth and in free runs of the equation. Where the runs wander more than ``over`` times as far as the truth, by variable, layer and band of the total wavenumber, the
        rate that they lack is added to the learnt part, together with the borrowed life (``give_back``), which has the same form.

        ``days [T, D], when [T]``: states of the truth and the whole numbers of their days; ``runs``: the states of free runs ``[(states [T', D], their days [T'])]``; ``slow [D]``: True
        for the numbers in question (the zonal mean of the wind and the temperature; the divergence follows them within a day); ``before``: the truth's rate is read from the days before
        this one (what is usual is, too)."""
        at = np.flatnonzero(slow)
        l, part = self.wavenumber[at], self.part[at]
        year = lambda d: np.stack([np.ones(len(d))] + [f(2.0 * np.pi * k * np.asarray(d) / 365.25) for k in (1, 2, 3) for f in (np.sin, np.cos)], 1)  # noqa: E731
        when, X = np.asarray(when), np.asarray(days)[:, at].astype(np.float64)
        if before is not None:
            X, when = X[when < before], when[when < before]
        usual = np.linalg.lstsq(year(when), X, rcond=None)[0]
        X, row = X - year(when) @ usual, {int(d): i for i, d in enumerate(when)}
        pairs = np.array([(i, row[d + gap]) for d, i in row.items() if d + gap in row])
        R = [np.asarray(x)[10:, at] - year(d[10:]) @ usual for x, d in runs]  # the first days still hold the start
        truth, free = (X[pairs[:, 0]], X[pairs[:, 1]]), (np.concatenate([x[:-gap] for x in R]), np.concatenate([x[gap:] for x in R]))
        rate = lambda a, b: -np.log(max((a * b).sum() / max((a**2).sum(), 1e-30), 1e-2)) / gap  # noqa: E731
        edges = [e for e in ((1, 2), (3, 5), (6, 10), (11, int(l.max()))) if e[0] <= e[1]]
        add, found = np.zeros(len(self.wavenumber)), {}

        def lacks(m):
            far = np.sqrt((free[0][:, m] ** 2).sum(1).mean() / max((X[:, m] ** 2).sum(1).mean(), 1e-30)) if m.any() else 0.0
            return max(0.0, rate(*(v[:, m] for v in truth)) - rate(*(v[:, m] for v in free))) if far > over else 0.0

        for q in np.unique(part):
            here = part == q
            r = [lacks(here & (l >= lo) & (l <= hi)) for lo, hi in edges]
            v = np.where(l[here] == 0, lacks(here & (l == 0)), np.interp(l[here], [0.5 * (lo + hi) for lo, hi in edges], r))
            add[at[here]], found[int(q)] = v, np.round([lacks(here & (l == 0)), *r], 4).tolist()
        self.borrowed = jnp.asarray(add + (0.0 if self.borrowed is None else np.asarray(self.borrowed)), jnp.float32)
        return dict(pairs=len(pairs), returns=found)

    def stay_inside(self, days, context, slow, keep: float = 0.999, most: float = 0.995, pull: float = 0.5) -> dict:
        """The edge of the attractor. What the learnt physics says of a zonal mean state that the truth never had is a guess, and where the guess points outwards a free run goes on
        for ever: on 16 layers the winter stratosphere over the south pole got 60 K too cold, where the coldest winter day of ERA5 in 40 years of every second day was 18 K below the usual one (docs/chaos_loop.md, turn 59). The
        departures of the numbers ``slow [D]`` from the usual state of the season are written in the patterns that go together on the attractor (the eigenvectors of their covariance,
        in energy, as many as hold the share ``keep``), and each has the range [low, high] that holds the share ``most`` of the truth's ``days [T, D]`` on either side. Inside of it
        nothing changes. Of what lies outside the share ``pull`` is taken away in every step, as Li et al. (2022, arXiv 2106.06898) hand a learnt flow over to a contraction by a half
        outside of the region that it has learnt."""
        at = np.flatnonzero(slow)
        w = np.asarray(self.weight)[at]
        X = (np.asarray(days)[:, at] - np.asarray(harmonics(context), np.float64) @ np.asarray(self.clim, np.float64)[:, at]) * w
        val, vec = np.linalg.eigh(X.T @ X / len(X))
        val, vec = val[::-1], vec[:, ::-1]
        J = int(np.searchsorted(np.cumsum(val) / val.sum(), keep)) + 1
        score = X @ vec[:, :J]
        low, high = np.quantile(score, 1.0 - most, axis=0), np.quantile(score, most, axis=0)
        rows, back = np.zeros((J, len(slow)), np.float32), np.zeros((J, len(slow)), np.float32)
        rows[:, at], back[:, at] = vec[:, :J].T * w, vec[:, :J].T / w
        self.edge = {k: jnp.asarray(v, jnp.float32) for k, v in dict(rows=rows, back=back, low=low, high=high, pull=pull).items()}
        return dict(patterns=J, share_outside=round(float(((score < low) | (score > high)).mean()), 4), taken=round(float((((score - np.clip(score, low, high)) ** 2).sum() / (score**2).sum()) ** 0.5), 4))

    def outside(self, d):
        """What a step takes from the departure ``d [D]`` from the usual state for lying outside the attractor (``stay_inside``)."""
        e = self.edge
        score = e["rows"] @ d
        return e["pull"] * ((score - jnp.clip(score, e["low"], e["high"])) @ e["back"])

    def keep_pace(self, x, context, waves) -> dict:
        """The pace. The density of the draws has the same size on every day, for a net that sees one column knows nothing of the globe's day. In
        ERA5 all that is born in a day, winds and temperatures of all scales, is large or small together: the energy goes with the rate at
        which the waves of the day turn and with the rate at which they rise and sink, each with an exponent of 1.0 +- 0.1. So the draws of a day get

            epsilon(t) = sqrt(R D) / its mean,    R, D the rms vorticity and the rms divergence of the travelling waves of the forecast,

        times their energy, and there is no number to fit but the mean. ``x``: the forecasts of the pairs, whose first two kinds of
        ``part`` are the vorticity and the divergence of the layers; ``waves [D]``: the numbers of the travelling waves. This is what makes the
        births on the generated attractor a function of time."""
        layers = self.layers  # vorticity, divergence and temperature of each, and the surface pressure
        rate = np.where(np.asarray(waves), self.weight**2 * self.wavenumber * (self.wavenumber + 1.0), 0.0)  # an energy as an enstrophy
        self.paces = np.stack([np.where(self.part // layers == k, rate, 0.0) for k in (0, 1)])
        each = np.asarray(jax.vmap(self.pace)(jnp.asarray(np.asarray(x) - np.asarray(harmonics(context)) @ np.asarray(self.clim), jnp.float32)))
        self.paces = jnp.asarray(self.paces / each.mean() ** 2, jnp.float32)
        return dict(pace_sd=round(float(each.std() / each.mean()), 4))

    def pace(self, waves):
        """epsilon(t) of the day with the departures ``waves [D]`` from the season's mean state."""
        return jnp.sqrt(jnp.sqrt((self.paces @ waves**2).prod() + 1e-30))

    def go_on(self, gauss, key):
        """The Gaussian that the next draw starts from, after ``gauss``."""
        new = self._gauss(key)
        return new if self.memory is None or gauss is None else self.memory * gauss + jnp.sqrt(1.0 - self.memory**2) * new

    def yesterday(self, model, p, states, context, rows, batch: int = 32):
        """``[len(rows), D]``: what the step that led to each of the states ``rows`` of a bank of consecutive states has brought and nothing had
        foretold (``by_chance``). At the start of a forecast this is not chance any more. It has happened and can be read, and by the
        ``memory`` a part of it comes again."""
        bare, rows = copy.copy(model), np.asarray(rows)
        bare.residual = None
        at = lambda i: jax.tree.map(lambda v: v[i], states)  # noqa: E731

        def one(i):
            x = model.flat(bare.step(at(i - 1), p))
            return x, model.flat(at(i)) - x

        x, r = spread(lambda i: jax.lax.map(one, i, batch_size=max(1, batch // parts())))(jnp.asarray(rows, jnp.int32))
        return self.by_chance(np.asarray(x), np.asarray(r), None if context is None else np.asarray(context)[rows - 1], model)

    def begin(self, last):
        """The Gaussian of the draw that has brought ``last [D]``: what ``go_on`` goes on from if that is known. (The flow, which moves the numbers
        of a draw by little, is not undone.)"""
        return last / (1.0 if self.level is None else self.level[self.wavenumber]) / (1.0 if self.less is None else self.less)

    def _relative(self, anom, left):
        """``[l]`` the size of what is left of the error beside the size of the truth's eddies, wavenumber by wavenumber."""
        tot = lambda v: np.bincount(self.wavenumber, (v**2).mean(0))  # noqa: E731
        return np.sqrt(tot(left) / np.maximum(tot(anom), 1e-30))

    def parts(self, x, r, context, model=None, began=None):
        """The pairs' errors taken apart: what the season makes, what the forecast foretells, the amplitudes of the rest
        in its patterns (of variance 1 where the Gaussian has the right size) and the forecast's own amplitudes. ``began [n, D]``: the states at which the steps
        began, NaN where that is not known, for the part that the way of the step foretells (``Way``)."""
        H, x, r = np.asarray(harmonics(context)), np.asarray(x), np.asarray(r)
        season = H @ np.asarray(self.season)
        z = (x - H @ np.asarray(self.clim)) @ np.asarray(self.to_z)
        mean = z @ np.asarray(self.mean)
        over = lambda f, n: np.asarray(jax.jit(lambda v, c: jax.lax.map(lambda q: f(q[0], None if context is None else q[1]), (v, c), batch_size=n))(  # noqa: E731
            jnp.asarray(x, jnp.float32), jnp.zeros((x.shape[0], 0)) if context is None else jnp.asarray(context)))
        none = np.zeros((x.shape[0], 0))
        told = lambda f: np.asarray(jax.jit(lambda *v: jax.lax.map(lambda q: f(q[0], None if context is None else q[1], None if began is None else q[2]), v, batch_size=16))(  # noqa: E731
            *(jnp.asarray(none if v is None else v, jnp.float32) for v in (x, context, began))))
        if self.local is not None:
            mean = mean + over(lambda v, c: model.from_grid(self.local.mean(self.seen(model, model.unflat(v), c))) * self.trust[self.wavenumber], 64)
        if self.wide is not None:
            mean = mean + told(lambda v, c, b: self.wide(v, c, model, b))
        if self.way is not None and began is not None:
            mean = mean + np.nan_to_num(told(lambda v, c, b: self.way(v, b, c)))
        return season, mean, (r - season - mean) @ np.asarray(self.read), z

    def by_chance(self, x, r, context, model=None):
        """What the pairs' errors have that nothing foretells ``[n, D]``: what a draw of the density stands for."""
        season, mean, _, _ = self.parts(x, r, context, model)
        left = np.asarray(r) - season - mean
        if self.keep is None:
            return left
        return left + (1.0 - np.asarray(self.keep)) * (np.asarray(x) - np.asarray(harmonics(context)) @ np.asarray(self.clim) + mean)

    def explained(self, x, r, context, model=None) -> dict:
        """The share of the error's energy, scale by scale, that is taken off by the season's part, and by it together
        with the part the forecast foretells."""
        season, mean, _, _ = self.parts(x, r, context, model)
        tot = lambda v: np.bincount(self.scale, ((np.asarray(v) * self.weight) ** 2).mean(0), minlength=self.n_scales)  # noqa: E731
        t = tot(r)
        return dict(taken_off_by_season=(1.0 - tot(r - season) / t).round(4).tolist(), taken_off_by_season_and_state=(1.0 - tot(r - season - mean) / t).round(4).tolist())

    # ---- use
    def _gauss(self, key, y=None):
        """A draw of the Gaussian of what is left (``y``: its leading amplitudes, if they are given)."""
        k1, k2 = jax.random.split(key)
        a = jax.random.normal(k1, (self.draws.shape[0],))
        return (a if y is None else a.at[: y.shape[0]].set(y)) @ self.draws + self.rough * jax.random.normal(k2, self.rough.shape)

    def begun(self, gauss, x, model):
        """What the columns' flow starts from: the draw ``gauss [D]`` of the Gaussian or, with ``lays``, that draw laid out by the flow of the forecast ``x``
        (``model.lay``). The flow moves every column on its own. It can make the noise of a place strong or weak, for the column tells how the flow strains there, but
        along which axis the waves of an error stand is told by the neighbours, and of that it learns what a column shows of it: half. A source that knows
        the condition leaves the flow the rest to learn (Lee et al. 2026, arXiv 2602.05951)."""
        return model.lay(gauss, model.unflat(x)) if self.lays else gauss

    def of_member(self, x, context, own, h):
        """What the physics of one member of an ensemble adds to the physics that all of them share (``Versions``). It neither sees nor changes the global means (temperature of every
        layer, surface pressure): the equations keep them, so that in a free run nothing but the learnt physics brings them back, and what separate decades say of it differs most
        (volcanoes, trends). Among members that differed there too three in ten had a layer that heated itself and ran away within three months, and the others settled at means of
        their own up to 5 K from ERA5's (docs/chaos_loop.md, turn 60)."""
        mean = jnp.asarray(self.wavenumber) == 0
        return jnp.where(mean, 0.0, self.own(jnp.where(mean, h @ self.clim, x), context, own))

    def foretold(self, x, context=None, model=None, began=None, actor=None):
        """The part of a step's error that the forecast ``x`` foretells, without the season's, and what the columns see (None without their nets)."""
        mean, column = ((x - harmonics(context) @ self.clim) @ self.to_z) @ self.mean, None
        if self.local is not None:
            column = self.seen(model, model.unflat(x), context)
            mean = mean + model.from_grid(self.local.mean(column, actor)) * self.trust[self.wavenumber]
        if self.wide is not None:
            mean = mean + self.wide(x, context, model, began)
        if self.way is not None and began is not None:
            mean = mean + self.way(x, began, context)
        return mean, column

    def mix(self, other, mine, theirs, left, group, hold: float = 0.01):
        """Weighs this physics and ``other`` for every ``group`` [D] of numbers (by variable, layer and wavenumber), so that together they
        leave the least of the errors ``left`` [N, D] of days that neither has learnt from: ``mine`` and ``theirs`` [N, D] are what they foretell of these, the
        season's part with it. ``hold`` draws the weights to a half each."""
        add = lambda p, q: np.bincount(group, np.einsum("ij,ij->j", p, q, dtype=np.float64), group.max() + 1)  # noqa: E731
        aa, bb, ab, ar, br = add(mine, mine), add(theirs, theirs), add(mine, theirs), add(mine, left), add(theirs, left)
        k = hold * (aa + bb) / 2 + 1e-12
        det = (aa + k) * (bb + k) - ab**2
        a, b = (((bb + k) * (ar + k / 2) - ab * (br + k / 2)) / det)[group], (((aa + k) * (br + k / 2) - ab * (ar + k / 2)) / det)[group]
        self.beside = (other, jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32))
        return self

    def increment(self, x, context=None, season=1.0, learnt=1.0, noise=None, key=None, model=None, flow_steps: int = 8, actor=None, dies: bool = True, gauss=None, own=None, began=None):
        """The change of the state ``[D]`` at the end of a step, from the forecast's vector ``x``: ``season`` times the
        season's part, ``learnt`` times the part that the forecast foretells and, with a ``key``, a draw of what is left
        with the strength ``noise``. The strengths are numbers or one for every wavenumber ``[l]``. ``actor``: other
        weights for the column's mean net; ``dies``: False leaves out the deaths (``let_die``, ``find_deaths``) and leaves what is lost beside them (``let_fade``); ``gauss``: what the draw starts from
        (``go_on``; not with a flow of the globe's patterns, which has a start of its own); ``own``: the numbers of a member that has a physics of its own
        (``Versions``); ``began``: the state at which the step began (``Way``)."""
        by = lambda v: jnp.asarray(v)[self.wavenumber] if jnp.ndim(v) else v  # noqa: E731
        h = harmonics(context)
        z = (x - h @ self.clim) @ self.to_z
        mean, column = self.foretold(x, context, model, began, actor)
        if self.beside is not None:
            other, a, b = self.beside
            usual = h @ self.season
            mean = a * (mean + usual) + b * (other.foretold(x, context, model, began)[0] + h @ other.season) - usual
        if not dies and self.spared is not None:
            mean = mean + self.spared * (x - h @ self.clim)
        if own is not None and self.own is not None:
            mean = mean + self.of_member(x, context, own, h)
        if self.borrowed is not None:
            mean = mean - self.borrowed * (x - h @ self.clim)
        if self.edge is not None:
            mean = mean - self.outside(x - h @ self.clim)
        dx = season * (h @ self.season) + by(learnt) * mean
        dies, fade = dies and self.keep is not None, not dies
        lost = self.keep if dies else self.fades if fade else None
        if lost is not None:
            dx = dx - (1.0 - lost) * (x - h @ self.clim + by(learnt) * mean)
        if key is None or noise is None:
            return dx
        k0, k1 = jax.random.split(key)
        start = self._gauss(k1) if gauss is None else gauss
        if self.local is not None and self.local.flow_net is not None:
            draw = model.from_grid(self.local.draw(model.to_grid(self.begun(start, x, model)), column, flow_steps)) * self.level[self.wavenumber]
        elif self.flow is not None:
            cond = z[:self.k_state] if context is None else jnp.concatenate([z[:self.k_state], jnp.asarray(context)])
            draw = self._gauss(k1, self.flow._sample(self.flow.params, k0, cond[None], flow_steps)[0])
        else:
            draw = start
        if self.paces is not None:
            draw = draw * jnp.sqrt(self.pace(x - h @ self.clim))
        return dx + by(noise) * (draw * self.less if dies else draw)

    # ---- keeping
    ARRAYS = ("season", "clim", "to_z", "mean", "draws", "read", "rough", "relative")

    def save(self, path):
        np.savez(path, **self.arrays())

    def arrays(self) -> dict:
        d = dict(wavenumber=self.wavenumber, part=self.part, weight=self.weight, scale=self.scale, drain=self.drain, lives=self.lives, follow=self.follow, **{k: np.asarray(getattr(self, k), np.float32) for k in self.ARRAYS})
        nets = {}
        if self.keep is not None:
            d.update(keep=np.asarray(self.keep), less=np.asarray(self.less))
        d.update({k: np.asarray(getattr(self, k)) for k in ("memory", "paces", "spared", "fades", "borrowed", "mountains") if getattr(self, k) is not None})
        if self.edge is not None:
            d.update({f"edge_{k}": np.asarray(v) for k, v in self.edge.items()})
        for part in (self.wide, self.own, self.hourly, self.far, self.way):
            if part is not None:
                d.update(part.arrays())
        if self.flow is not None:
            d.update(k_flow=self.k_flow, k_state=self.k_state)
            nets["flow"] = self.flow.params
        if self.local is not None:
            d.update({f"local_{k}": np.asarray(getattr(self.local, k)) for k in ("size", "mu", "sd", "weight")}, trust=np.asarray(self.trust), level=np.asarray(self.level), lays=self.lays, reach=self.reach, sent=self.sent)
            nets.update(column_mean=self.local.mean_net, column_flow=self.local.flow_net)
        if self.beside is not None:  # of the other physics only what it foretells
            other, a, b = self.beside
            d.update(beside_a=np.asarray(a), beside_b=np.asarray(b), **{f"beside.{k}": v for k, v in other.only_foretells().arrays().items()})
        return dict(**d, **{f"net.{name}.{i}.{j}": np.asarray(v) for name, net in nets.items() for i, layer in enumerate(net) for j, v in enumerate(layer)})

    def only_foretells(self):
        """These errors without all that does not enter ``foretold``."""
        new = copy.copy(self)
        new.own = new.hourly = new.far = new.edge = new.beside = new.keep = new.less = new.memory = new.paces = new.spared = new.fades = new.borrowed = new.mountains = None
        return new

    @classmethod
    def load(cls, path):
        """From a file, or from arrays by name as an open file gives them."""
        f, new = path if hasattr(path, "files") else np.load(path), cls.__new__(cls)
        new.wavenumber, new.part, new.weight, new.scale = f["wavenumber"], f["part"], f["weight"], f["scale"]
        new.n_scales, new.flow, new.local, new.drain = int(new.scale.max()) + 1, None, None, float(f["drain"]) if "drain" in f.files else 0.0
        new.lives, new.follow = float(f["lives"]) if "lives" in f.files else 0.0, str(f["follow"]) if "follow" in f.files else ""
        for k in cls.ARRAYS + tuple(k for k in ("keep", "less", "memory", "paces", "spared", "fades", "borrowed", "mountains") if k in f.files):
            setattr(new, k, jnp.asarray(f[k]))
        if "edge_rows" in f.files:
            new.edge = {k: jnp.asarray(f[f"edge_{k}"]) for k in ("rows", "back", "low", "high", "pull")}
        if "wide_zonal" in f.files:
            from ncore.chaos.wide import Wide
            new.wide = Wide.load(f)
        if "hour_clim" in f.files:
            from ncore.chaos.hourly import Hourly
            new.hourly = Hourly.load(f)
        if "far_out" in f.files:
            from ncore.chaos.wide import Far
            new.far = Far.load(f)
        if "way_zonal" in f.files:
            from ncore.chaos.wide import Way
            new.way = Way.load(f)
        if "own_seasons" in f.files:
            from ncore.chaos.wide import Versions
            new.own = Versions.load(f)

        def net(name):
            layers = sorted({int(k.split(".")[2]) for k in f.files if k.startswith(f"net.{name}.")})
            return [tuple(jnp.asarray(f[f"net.{name}.{i}.{j}"]) for j in range(2)) for i in layers]

        if "k_flow" in f.files:
            params, new.k_flow, new.k_state = net("flow"), int(f["k_flow"]), int(f["k_state"])
            new.flow = FlowModel(new.k_flow, params[0][0].shape[0] - new.k_flow - 16, hidden=tuple(w.shape[1] for w, _ in params[:-1]), base=True)
            new.flow.params = params
        if "local_size" in f.files:
            new.local = Local.__new__(Local)
            for k in ("size", "mu", "sd", "weight"):
                setattr(new.local, k, jnp.asarray(f[f"local_{k}"]))
            new.local.mean_net, new.local.flow_net = net("column_mean"), net("column_flow")
            new.trust, new.level, new.lays = jnp.asarray(f["trust"]), jnp.asarray(f["level"]), "lays" in f.files and bool(f["lays"])
            new.reach, new.sent = int(f["reach"]) if "reach" in f.files else 0, "sent" in f.files and bool(f["sent"])
        if "beside_a" in f.files:
            new.beside = (cls.load(_Within(f, "beside.")), jnp.asarray(f["beside_a"]), jnp.asarray(f["beside_b"]))
        return new
