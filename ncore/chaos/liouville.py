"""The way to the attractor: a forecast as a probability density, and when the state stops being a point.

In a chaotic system a single trajectory cannot be known; what can be known of the state is a density rho(X, t) in
phase space. It is carried by the flow as a fluid's density is, Liouville's equation (Ehrendorfer in Palmer & Hagedorn
2006, eq. 4.31-4.35):

    d rho / dt + sum_k d(rho Xdot_k) / dX_k = 0,       rho(X, t) = rho0(Xi) exp(-int_0^t psi dt'),   psi = div Xdot

with Xi the point the trajectory through X started from. ``log_density`` is that solution for any flow. Flow matching
(``flow.FlowModel``) is such a flow, in a time from 0 to 1 that carries a Gaussian into the attractor, so the same
function gives the density of a generated attractor at any state (``flow_log_density``).

When a trajectory must give way to a density is read from the truth's own series (``structure``, ``regime``):

    D(tau) = <|x(t + tau) - x(t)|^2> / (2 var) = 1 - correlation
    D ~ tau^2    the state moves along its trajectory: one increment is remembered by the next
    D ~ tau      the increments are forgotten: the fast variables act on the slow ones as a white noise, and the slow
                 ones walk at random with a drift. This is the range tau_x << tau << tau_y in which Hasselmann (1976)
                 replaces the weather by a stochastic forcing and the density obeys a Fokker-Planck equation (in a
                 turbulence: the Langevin model of the inertial range, Pope 2000, 12.3)
    D -> 1       the attractor: the state at t + tau is as far from the state at t as any state

``Forecast`` is the density on the way, p(z(t + tau) | z(t), tau, season), for the state as the reward reads it. Its
base is Hasselmann's model for every feature by itself, a linear feedback and a white noise,
    z(t + tau) = r(tau) z(t) + sqrt(1 - r(tau)^2) y,     y ~ N(0, 1)        (r: the feature's own correlation at tau)
which at tau = 0 is the point z(t) and for large tau the climate's density. Flow matching learns what this leaves
out: the density of y given the whole state, the lead and the season (what one feature says of another, a spread that
depends on where on the attractor the state is). The flow starts as the base itself (``FlowModel(base=True)``) and the
one that does best on days that are only looked at is kept, so it is the base where there is nothing more to learn.
``verify`` asks on days that were not learnt whether that is more than the base knows (the ensemble's score, and
whether its spread tells the error).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from ncore.chaos.flow import FlowModel


# ---- Liouville's equation along a trajectory
def log_density(velocity, logp0, x, t0: float = 0.0, t1: float = 1.0, steps: int = 64):
    """ln rho(x, t1) for the density that the flow dX/dt = velocity(X, t) has made of rho(., t0) = exp(logp0): back
    along the trajectory through ``x`` to its start (midpoint steps), adding up the flow's divergence on the way."""
    dt = (t1 - t0) / steps

    def back(carry, i):
        y, total = carry
        t = t1 - i * dt
        mid, tm = y - 0.5 * dt * velocity(y, t), t - 0.5 * dt
        psi = jnp.trace(jax.jacfwd(lambda z: velocity(z, tm))(mid))
        return (y - dt * velocity(mid, tm), total + dt * psi), None

    (start, total), _ = jax.lax.scan(back, (jnp.asarray(x, jnp.float32), 0.0), jnp.arange(steps))
    return logp0(start) - total


def flow_log_density(model: FlowModel, x, cond=None, steps: int = 32):
    """ln of the density of a flow-matching model at the points ``x [N, D]`` (in the model's own, whitened space)."""
    x = jnp.asarray(x)
    c = jnp.zeros((x.shape[0], model.cond_dim)) if cond is None else jnp.broadcast_to(jnp.asarray(cond), (x.shape[0], model.cond_dim))
    gauss = lambda z: -0.5 * (z**2).sum() - 0.5 * z.shape[0] * np.log(2.0 * np.pi)  # noqa: E731
    return jax.jit(jax.vmap(lambda xi, ci: log_density(lambda z, s: model.velocity(model.params, z, s, ci), gauss, xi, steps=steps)))(x, c)


# ---- when the increments are forgotten
def structure(x, lags):
    """``[len(lags)]`` D(lag) of a series ``x [N, d]`` of anomalies, all numbers together: 1 - their correlation at the lag."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(0)
    return np.array([((x[lag:] - x[:-lag]) ** 2).mean() for lag in lags]) / (2.0 * (x**2).mean())


def regime(lags, d, step: float = 1.0) -> dict:
    """The times of a structure function (``step``: the time between two states): ``exponent`` between neighbouring
    lags (2: a trajectory, 1: a random walk, 0: the attractor), ``memory`` the lag at which the exponent falls through
    1.5 (the increments stop adding up), ``decorrelation`` the lag at which D passes 1 - 1/e. A time that the lags do
    not reach is given as nan."""
    lags, d = np.asarray(lags, np.float64) * step, np.asarray(d, np.float64)
    mid = np.sqrt(lags[1:] * lags[:-1])
    ex = np.diff(np.log(d)) / np.diff(np.log(lags))

    def cross(x, y, level):  # the first x (log-interpolated) at which y falls (or rises) through level
        s = np.sign(y - level)
        hit = np.nonzero(s[1:] != s[:-1])[0]
        if hit.size == 0:
            return float("nan")
        i = int(hit[0])
        return float(np.exp(np.log(x[i]) + (level - y[i]) / (y[i + 1] - y[i]) * (np.log(x[i + 1]) - np.log(x[i]))))

    return {"exponent": ex, "at": mid, "memory": (float(mid[0]) if ex[0] < 1.5 else cross(mid, ex, 1.5)), "memory_resolved": bool(ex[0] >= 1.5),
            "decorrelation": cross(lags, d, 1.0 - np.exp(-1.0))}


# ---- the density on the way: flow matching on Hasselmann's base
def crps_gauss(y, mu, sd):
    """The continuous ranked probability score of a Gaussian forecast (Gneiting & Raftery 2007)."""
    z = (y - mu) / sd
    return sd * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def crps_members(y, x):
    """The same score of an ensemble ``x [.., M]`` for the outcome ``y [..]`` (the fair estimate)."""
    m = x.shape[-1]
    xs = jnp.sort(x, -1)
    spread = (xs * (2.0 * jnp.arange(m) - m + 1.0)).sum(-1) / (m * (m - 1.0))  # half the mean distance of two members
    return jnp.abs(x - y[..., None]).mean(-1) - spread


class Forecast:
    def __init__(self, z, context=None, leads: int = 32, learn=None, key=None, hidden: tuple = (256, 256, 256), weight_decay: float = 1e-4):
        """``z [N, D]``: the standardised anomalies of the state's features in order of time, one per step; ``context
        [N, c]``: what else is known at each time (the season); ``learn = (first, last)``: the part of the series the
        correlations and the flow are learnt on (all by default)."""
        self.z = np.asarray(z, np.float32)
        self.context = np.zeros((self.z.shape[0], 0), np.float32) if context is None else np.asarray(context, np.float32)
        self.leads, self.learn = leads, (1, self.z.shape[0]) if learn is None else (max(1, learn[0]), learn[1])
        a, b = self.learn
        x = self.z[a:b]
        var = np.maximum((x**2).mean(0), 1e-12)
        self.r = np.stack([np.ones(x.shape[1])] + [(x[lag:] * x[:-lag]).mean(0) / var for lag in range(1, leads + 1)]).astype(np.float32)  # [leads + 1, D]
        self.r = np.clip(self.r, -0.999, 0.999)
        self.r[0] = 1.0
        d = self.z.shape[1]
        self.model = FlowModel(d, 2 * d + 2 + self.context.shape[1], hidden, key=key, weight_decay=weight_decay, base=True)

    def cond(self, i, lead):
        """What the flow is told for the forecasts from the times ``i`` at the leads ``lead``: the state, its change
        since the last step, the lead and the context."""
        i, lead = np.asarray(i), np.asarray(lead, np.float32)
        return np.concatenate([self.z[i], self.z[i] - self.z[i - 1], (lead / self.leads)[:, None], (np.log(lead) / np.log(self.leads))[:, None], self.context[i]], -1)

    def target(self, i, lead):
        """The outcome in the base's own units: what Hasselmann's model calls the noise."""
        r = self.r[np.asarray(lead)]
        return (self.z[np.asarray(i) + np.asarray(lead)] - r * self.z[np.asarray(i)]) / np.sqrt(1.0 - r**2)

    def pairs(self, first: int, last: int):
        """All (time, lead) whose outcome is still inside ``[first, last)``."""
        i, lead = np.meshgrid(np.arange(max(1, first), last), np.arange(1, self.leads + 1), indexing="ij")
        ok = (i + lead) < last
        return i[ok], lead[ok]

    def fit(self, key, steps: int = 12000, batch: int = 512, check: int = 1000, hold: float = 0.1, log=None):
        """Learn on the first part of ``learn``; the last share ``hold`` of it is only looked at, and the flow that
        does best there is kept. Returns the losses (learnt, looked at) at every check."""
        a, b = self.learn
        cut = int(b - hold * (b - a))
        (i0, l0), (i1, l1) = self.pairs(a, cut), self.pairs(cut, b)
        x0, c0, x1, c1 = (jnp.asarray(v) for v in (self.target(i0, l0), self.cond(i0, l0), self.target(i1, l1), self.cond(i1, l1)))
        judge = jax.random.split(jax.random.fold_in(key, 1), 4)  # the same noise at every look
        looked = lambda: float(np.mean([self.model.loss(self.model.params, x1, c1, k) for k in judge]))  # noqa: E731
        best, hist = (looked(), self.model.params, 0), []  # before any step the flow is the base itself
        self.start = best[0]
        for n in range(steps // check):
            key, k0 = jax.random.split(key)
            losses = self.model.fit(x0, k0, c0, steps=check, batch=batch)
            seen = looked()
            hist.append((float(losses.mean()), seen))
            if seen < best[0]:
                best = (seen, self.model.params, (n + 1) * check)
            if log is not None:
                log(f"  flow step {(n + 1) * check:6d}  loss {hist[-1][0]:.4f}  not learnt {seen:.4f}  (the base alone {self.start:.4f})")
        self.model.params, self.kept_step = best[1], best[2]
        return np.asarray(hist)

    def base(self, i, lead):
        """Hasselmann's forecast: mean and spread ``[.., D]`` of every feature."""
        r = self.r[np.asarray(lead)]
        return r * self.z[np.asarray(i)], np.sqrt(1.0 - r**2)

    def sample(self, key, i, lead, members: int = 64, steps: int = 32):
        """``[len(i), members, D]`` an ensemble of states at ``i + lead`` forecast from the states at ``i``."""
        i, lead = np.atleast_1d(i), np.atleast_1d(lead)
        c = jnp.repeat(jnp.asarray(self.cond(i, lead)), members, 0)
        y = self.model.sample(key, c.shape[0], c, steps).reshape(len(i), members, -1)
        mu, sd = self.base(i, lead)
        return mu[:, None] + sd[:, None] * y

    def verify(self, key, first: int, last: int, leads=(1, 2, 3, 5, 8, 12, 16, 24, 32), every: int = 3, members: int = 64, groups: dict | None = None) -> dict:
        """On the times ``[first, last)`` (not learnt): for every lead the score (CRPS, smaller is better) of the flow's
        ensemble, of the base and of the climate; the rms error of the two means; the ensemble's spread over its
        mean's error; the correlation over the cases of the spread with the error; the predictive information (nats
        per feature, the Gaussian relative entropy of the forecast to the climate) of the flow and of the base; and
        ``log_density_gain``, the flow's log-density of what happened (Liouville's equation) less the base's, in nats
        per forecast: the one score here that sees how the features go together, which the base does not model.
        ``groups``: name -> indices of features, scored apart as well (their score relative to the climate's)."""
        out = {"lead": [], "crps_flow": [], "crps_base": [], "crps_climate": [], "rmse_flow": [], "rmse_base": [], "spread_over_error": [],
               "spread_error_corr": [], "info_flow": [], "info_base": [], "log_density_gain": [], "log_density_gain_stderr": [],
               "groups": {g: {"flow": [], "base": []} for g in (groups or {})}}
        a, b = self.learn
        climate = jnp.asarray(self.z[a:b][:: max(1, (b - a) // 256)].T)  # [D, M'] days of the learnt part as the climate's ensemble
        for lead in leads:
            i = np.arange(max(1, first), last - lead, every)
            if i.size < 8:
                continue
            key, k = jax.random.split(key)
            x = self.sample(k, i, np.full(i.size, lead), members)  # [n, M, D]
            y = jnp.asarray(self.z[i + lead])
            mu, sd = self.base(i, np.full(i.size, lead))
            c_flow, c_base = crps_members(y, jnp.moveaxis(x, 1, -1)), crps_gauss(y, mu, sd)
            c_clim = crps_members(y, jnp.broadcast_to(climate, (i.size,) + climate.shape))
            m, s = x.mean(1), x.std(1, ddof=1)
            err = y - m
            noise = jnp.asarray(self.target(i, np.full(i.size, lead)))  # what happened, in the base's units: for the base a standard normal
            gain = np.asarray(flow_log_density(self.model, noise, jnp.asarray(self.cond(i, np.full(i.size, lead)))), np.float64) + np.asarray(
                0.5 * (noise**2).sum(-1) + 0.5 * noise.shape[1] * np.log(2.0 * np.pi), np.float64)
            out["log_density_gain"].append(float(gain.mean()))
            out["log_density_gain_stderr"].append(float(gain.std() / np.sqrt(gain.size)))
            out["lead"].append(int(lead))
            for name, v in (("crps_flow", c_flow.mean()), ("crps_base", c_base.mean()), ("crps_climate", c_clim.mean()), ("rmse_flow", jnp.sqrt((err**2).mean())),
                            ("rmse_base", jnp.sqrt(((y - mu) ** 2).mean())), ("spread_over_error", jnp.sqrt((s**2).mean() / (err**2).mean())),
                            ("spread_error_corr", np.corrcoef(np.asarray(jnp.sqrt((s**2).mean(-1))), np.asarray(jnp.sqrt((err**2).mean(-1))))[0, 1]),
                            ("info_flow", 0.5 * (m**2 + s**2 - 1.0 - jnp.log(s**2)).mean()), ("info_base", 0.5 * (mu**2 + sd**2 - 1.0 - np.log(sd**2)).mean())):
                out[name].append(float(v))
            for g, idx in (groups or {}).items():
                idx = np.asarray(idx)
                out["groups"][g]["flow"].append(float(c_flow[:, idx].mean() / c_clim[:, idx].mean()))
                out["groups"][g]["base"].append(float(c_base[:, idx].mean() / c_clim[:, idx].mean()))
        return out
