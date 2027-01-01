"""The attractor of the truth as the region of the reward.

A long run of the true system gives a bank of states. From it:

* ``ref`` / ``d0``   the attractor as a cloud of points, one cloud for every part of the reward (energy, geometry, wave,
                     entropy), in the running-mean features of ``model.blocks``, whitened. A state is inside the region
                     when it is as near to the cloud as fresh states of the truth are; ``region`` falls off outside.
                     This is DeepMimic's reward over many reference clips (the maximum over clips = the nearest
                     neighbour), with the clips replaced by the attractor. A generative model's samples can take the
                     cloud's place (``with_cloud``).
* ``growth``         the short-term attractor: how fast two runs of the truth that start ``eps`` apart diverge. Around a
                     true trajectory the reachable set is a tube of this radius; where it has grown to the size of the
                     attractor (``e_inf``) the trajectory is forgotten and only the region is left. ``weight`` is the
                     share of the forecast that can still be known at a lead.
* ``states``         reference state initialisation: an episode starts from any state of the bank (DeepMimic 5.2).

A model is anything with ``step(x, p, a)``, ``blocks(x, p, a)`` (a dict of vectors with the keys BLOCKS; the first two
numbers of "entropy" are productions that the second law wants positive), ``track(x, p)``, ``perturb(key, x, size)`` and
``rest(key, p)``; ``a`` are the strengths of its correction terms. A model with ``needs_prev`` reads its features from
two states one step apart, ``blocks(x, p, a, prev)``, as a reanalysis has to be read.

The truth need not be a model: ``era5.attractor_from`` makes the same object from the reanalysis itself (the features
as anomalies from the march of the seasons, ``offset``; the short-term attractor from the growth of the distance
between analogues), and ``build`` is then not used.

The parts of the reward are the keys of ``ema`` (``blocks_of``): the four of BLOCKS, and "scale" (the turbulence by
total wavenumber, ``scales``) where the truth is read on the sphere. Where the track is sorted by scale (``band``),
every scale has its own tube and its own share that is still predictable (``growth_b``, ``weight_b``): the small
scales are forgotten first (Lorenz 1969; Palmer & Hagedorn 2006 ch. 3).
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

BLOCKS = ("energy", "geometry", "wave", "entropy")


class Attractor(NamedTuple):
    states: Any  # [N, ..] consecutive states of the truth, one per step of the reinforcement learning
    track: jnp.ndarray  # [N, D] what the short-term attractor is measured in
    ema: dict  # block -> [N, d] running-mean features of the truth
    obs_mu: dict  # block -> [d] mean and spread of the instantaneous features (the policy's observation)
    obs_sd: dict
    mu: dict  # block -> [d] centre and whitening [d, d] of the running-mean features
    white: dict
    ref: dict  # block -> [M, d] the cloud, whitened
    d0: dict  # block -> the distance to the cloud that still counts as inside
    growth: jnp.ndarray  # [H + 1] rms distance of twin runs at every lead
    e_inf: jnp.ndarray  # rms distance of two unrelated states of the attractor
    eps: jnp.ndarray  # size of the twins' first distance (the uncertainty of an initial state)
    sigma: jnp.ndarray  # [2] the truth's mean entropy productions (scale of the second-law gate)
    offset: Any = None  # block -> [N, d] what is taken off the features at every state of the bank (the seasons' march)
    context: Any = None  # [N, c] what the policy is told about every state of the bank (the time of the year)
    band: Any = None  # [B, D] the scale (largest first) every number of the track belongs to
    growth_b: Any = None  # [B, H + 1] the tube of every scale, with sum_b growth_b^2 the whole distance as ``growth``
    e_inf_b: Any = None  # [B] the size of the attractor in every scale
    size: Any = None  # block -> the rms distance of two unrelated points of the cloud (``sized``): the unit of an excess
    density: Any = None  # a ``generate.Density``: the short-term attractor of some starts as members at every lead


def blocks_of(att: Attractor) -> tuple:
    """The parts of the reward this attractor has, in their order."""
    return tuple(att.ema)


def root(x):
    """The square root with the derivative 0 at 0 (there it is infinite, and one such number spoils a whole gradient)."""
    some = x > 0
    return jnp.where(some, jnp.sqrt(jnp.where(some, x, 1.0)), 0.0)


RENEWED = 2.9  # the power of the wavenumber in the rate at which waves are renewed in ERA5, n 10 to 30


def renewed(h, mean, other, keep, ratio):
    """The waves ``h`` after a part of what departs from the ``mean`` has died and the same energy of ``other`` waves of the attractor has been born in its place. It goes on with the factor
    ``keep`` at the edge of the grid and keep^(ratio^2.9) at the wavenumber that is ``ratio`` times the edge's."""
    goes = keep ** jnp.asarray(ratio**RENEWED, jnp.float32)
    return mean + goes * (h - mean) + root(1.0 - goes**2) * (other - mean)


def knn(ref, z, k: int = 5):
    """Root-mean-square distance from ``z`` to its ``k`` nearest points of ``ref``."""
    d2 = ((ref - z) ** 2).sum(-1)
    return jnp.sqrt(-jax.lax.top_k(-d2, k)[0].mean())


def whiten(att: Attractor, block: str, feat):
    return (feat - att.mu[block]) @ att.white[block]


def kernel(x):
    """1 at 0 with a long tail, 1 / (1 + x^2): far from the attractor the reward still says which way is nearer (a
    Gaussian is flat there), near it the reward is as sharp as a Gaussian of the same width."""
    return 1.0 / (1.0 + x**2)


def region(att: Attractor, block: str, feat, k: int = 5, width: float = 1.0):
    """1 inside the attractor's region of this part, ``kernel`` of the excess distance outside; and the distance. The
    excess is measured in inside-distances, or in sizes of the attractor where they are known (``sized``)."""
    dist = knn(att.ref[block], whiten(att, block, feat), k)
    d = dist / att.d0[block]
    if att.size is None:
        return kernel(jax.nn.relu(d - 1.0) / width), d
    return kernel(jax.nn.relu(dist - att.d0[block]) / (att.size[block] * width)), d


def weight(att: Attractor):
    """[H + 1] the share of a forecast that is still predictable at each lead: 1 - (E(tau) / E_inf)^2, from 1 to 0."""
    return jnp.clip(1.0 - (att.growth / att.e_inf) ** 2, 0.0, 1.0)


def weight_b(att: Attractor):
    """``[B, H + 1]`` the predictable share of every scale at each lead, and ``[B]`` every scale's share of the
    attractor's size (of the squared distance of two unrelated states)."""
    return jnp.clip(1.0 - (att.growth_b / att.e_inf_b[:, None]) ** 2, 0.0, 1.0), att.e_inf_b**2 / (att.e_inf_b**2).sum()


def running_mean(feats: dict, steps: int) -> dict:
    """Exponential running mean over about ``steps`` steps along the first axis."""
    alpha = 1.0 / steps
    def one(x):
        return jax.lax.scan(lambda m, v: ((m + alpha * (v - m),) * 2), x[0], x)[1]
    return {k: one(v) for k, v in feats.items()}


def _whitening(x, floor: float = 0.01):
    """Centre and a matrix W so that (x - mu) @ W has unit covariance; weak directions are held at ``floor``."""
    mu = x.mean(0)
    sd = jnp.maximum(x.std(0), 0.05 * jnp.abs(mu) + 1e-6)
    z = (x - mu) / sd
    lam, vec = jnp.linalg.eigh(z.T @ z / x.shape[0])
    return mu, (vec / jnp.sqrt(jnp.maximum(lam, floor * lam.max()))) / sd[:, None]


def cloud(feats: dict, k: int = 5, m: int = 1024, quantile: float = 0.9, heldout: float = 0.25):
    """Whitening, cloud and inside-distance of every block from ``[N, d]`` running-mean features in order of time: the
    first part of the run is the cloud (at most ``m`` points), the rest are fresh states that say how far inside is."""
    mu, white, ref, d0 = {}, {}, {}, {}
    for b, x in feats.items():
        n = x.shape[0]
        cut = int(n * (1.0 - heldout))
        mu[b], white[b] = _whitening(x[:cut])
        z = (x - mu[b]) @ white[b]
        ref[b] = z[:cut][:: max(1, cut // m)]
        fresh = z[cut + (n - cut) // 4:]  # leave a gap so that the fresh states are not neighbours in time
        d0[b] = jnp.quantile(jax.vmap(lambda v: knn(ref[b], v, k))(fresh), quantile)
    return mu, white, ref, d0


def build(model, p, key, n: int = 4096, spinup: int = 500, horizon: int = 64, twins: int = 64, eps: float = 0.02, ema_steps: int = 8,
          k: int = 5, m: int = 1024, batch: int = 64) -> Attractor:
    """Run the truth (parameters ``p``) and make its attractor. ``eps``: first distance of the twins as a share of e_inf."""
    k0, k1, k2 = jax.random.split(key, 3)
    run = jax.jit(lambda x, length: jax.lax.scan(lambda u, _: (lambda v: (v, v))(model.step(u, p, None)), x, None, length=length), static_argnums=1)
    x0 = run(model.rest(k0, p), spinup)[0]
    states = run(x0, n)[1]
    feats = jax.jit(lambda s: jax.lax.map(lambda x: model.blocks(x, p, None), s, batch_size=batch))(states)
    track = jax.jit(lambda s: jax.lax.map(lambda x: model.track(x, p).reshape(-1), s, batch_size=batch))(states)
    e_inf = jnp.sqrt(((track - track[jax.random.permutation(k1, n)]) ** 2).mean())
    # twins: the same states a little apart, run side by side with the bank
    idx = jnp.linspace(0, n - horizon - 1, twins).astype(jnp.int32)
    size = eps * e_inf

    @jax.jit
    def twin_errors(keys):
        x = jax.vmap(lambda kk, i: model.perturb(kk, jax.tree.map(lambda s: s[i], states), size))(keys, idx)
        err0 = jax.vmap(lambda u, i: ((model.track(u, p).reshape(-1) - track[i]) ** 2).mean())(x, idx)
        def f(u, t):
            u = jax.vmap(lambda v: model.step(v, p, None))(u)
            return u, jax.vmap(lambda v, i: ((model.track(v, p).reshape(-1) - track[i + t]) ** 2).mean())(u, idx)
        return jnp.concatenate([err0[None], jax.lax.scan(f, x, jnp.arange(1, horizon + 1))[1]])

    growth = jnp.sqrt(twin_errors(jax.random.split(k2, twins)).mean(1))
    ema = running_mean(feats, ema_steps)
    mu, white, ref, d0 = cloud(ema, k, m)
    obs_mu = {b: v.mean(0) for b, v in feats.items()}
    obs_sd = {b: jnp.maximum(v.std(0), 0.05 * jnp.abs(v.mean(0)) + 1e-6) for b, v in feats.items()}
    sigma = jnp.maximum(jnp.abs(feats["entropy"][:, :2]).mean(0), 1e-6)
    return Attractor(states, track, ema, obs_mu, obs_sd, mu, white, ref, d0, growth, e_inf, size, sigma)


def sized(att: Attractor) -> Attractor:
    """Measure how far outside a state is in sizes of the attractor and not in inside-distances. The inside-distance is
    the distance between neighbours of the cloud: with a thousand points it is a tenth of the attractor's size in a
    part of two numbers (the entropy) and three quarters in a part of ten. Measured in it, a part of few numbers
    falls to nothing one standard deviation outside, where a part of many hardly notices, and a reward that is
    nothing everywhere teaches nothing."""
    return att._replace(size={b: jnp.sqrt(2.0 * z.var(0).sum()) for b, z in att.ref.items()})


def loosen(att: Attractor, factor: float) -> Attractor:
    """The same attractor with a tolerance ``factor`` times as wide (the regions' inside-distance and the tube). A
    curriculum starts loose, where a model that is far off still feels which way is better, and tightens to 1."""
    return att._replace(d0={b: v * factor for b, v in att.d0.items()}, growth=att.growth * factor,
                        growth_b=None if att.growth_b is None else att.growth_b * factor,
                        size=None if att.size is None else {b: v * factor for b, v in att.size.items()})


def with_cloud(att: Attractor, samples: dict, k: int = 5, quantile: float = 0.9) -> Attractor:
    """Put a generative model's samples (block -> [M, d], whitened as ``att``) in the place of the truth's cloud. The
    inside-distance is set again with the truth's own running-mean features, so the truth stays inside the region."""
    d0 = {}
    for b, z in samples.items():
        x = whiten(att, b, att.ema[b])[:: max(1, att.ema[b].shape[0] // 512)]
        d0[b] = jnp.quantile(jax.vmap(lambda v: knn(z, v, k))(x), quantile)
    new = att._replace(ref={**att.ref, **samples}, d0={**att.d0, **d0})
    return new if att.size is None else sized(new)
