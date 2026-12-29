"""Edit Flows (Havasi et al. 2025, arXiv:2506.09018) for the structure of an equation: which terms it is made of.

An equation is a sequence of tokens (here: the names of its correction terms; any vocabulary works). The generator is a
continuous-time Markov chain over sequences whose moves are the three edits: insert a token, delete one, substitute one.
A network gives, for the sequence x_t at time t, the rate of every edit:

    lam_ins(i) Q_ins(a | i)   insert token a after position i          lam_del(i)   delete the token at i
    lam_sub(i) Q_sub(a | i)   put a in the place of the token at i

Training needs pairs (x0, x1), here (an equation, a better one). The two are aligned with blanks (a minimal edit
script), a point z_t of the path takes every aligned position from x1 with probability kappa(t) = t^3 and from x0
otherwise, x_t is z_t without its blanks, and the loss is the paper's eq. (23):

    L = sum of all rates at x_t  -  sum over positions where z_t still differs from z1 of
        kappa'(t) / (1 - kappa(t)) * log rate(the edit that makes that position right)

Sampling runs the chain from x0 at t = 0 to t = 1 with Euler steps: every edit happens with probability h * rate, all at
once. No language model takes part: the proposals come from the flow alone, which learns from the equations the
reinforcement learning has scored. A context vector (the parts of the reward the parent equation misses: energy,
geometry, time) tells the flow what is wrong with the equation it edits.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

BLANK = -1


# ---- alignment (numpy): a minimal edit script as two rows with blanks
def align(x0, x1, n: int):
    """Aligned rows z0, z1 of length ``n`` (padded with blank over blank): without blanks they are x0 and x1; a column
    is (a, a) keep, (a, b) substitute, (a, blank) delete or (blank, b) insert."""
    x0, x1 = list(x0), list(x1)
    A, B = len(x0), len(x1)
    D = np.zeros((A + 1, B + 1), np.int32)
    D[:, 0], D[0, :] = np.arange(A + 1), np.arange(B + 1)
    for i in range(1, A + 1):
        for j in range(1, B + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (x0[i - 1] != x1[j - 1]))
    z0, z1, i, j = [], [], A, B
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (x0[i - 1] != x1[j - 1]):
            z0.append(x0[i - 1]); z1.append(x1[j - 1]); i -= 1; j -= 1  # noqa: E702
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            z0.append(x0[i - 1]); z1.append(BLANK); i -= 1  # noqa: E702
        else:
            z0.append(BLANK); z1.append(x1[j - 1]); j -= 1  # noqa: E702
    z0, z1 = z0[::-1], z1[::-1]
    assert len(z0) <= n, "the aligned length exceeds n"
    pad = [BLANK] * (n - len(z0))
    return np.array(z0 + pad, np.int32), np.array(z1 + pad, np.int32)


# ---- the network: a small transformer encoder in plain JAX
def init(key, vocab: int, max_len: int, d: int = 64, layers: int = 2, heads: int = 4, ctx_dim: int = 3):
    ks = iter(jax.random.split(key, 8 + 6 * layers))
    w = lambda m, n, s=None: jax.random.normal(next(ks), (m, n)) * (s if s is not None else 1.0 / np.sqrt(m))  # noqa: E731
    p = dict(tok=w(vocab + 2, d, 0.1), pos=w(max_len + 1, d, 0.1), time=w(16, d), ctx=w(ctx_dim, d), rate=w(d, 3, 0.01), rate_b=jnp.full(3, -2.0),
             ins=w(d, vocab, 0.01), sub=w(d, vocab, 0.01), blocks=[])
    for _ in range(layers):
        p["blocks"].append(dict(q=w(d, d), k=w(d, d), v=w(d, d), o=w(d, d, 0.01), m1=w(d, 2 * d), m2=w(2 * d, d, 0.01), g1=jnp.ones(d), g2=jnp.ones(d)))
    p["g"] = jnp.ones(d)
    return dict(params=p, vocab=vocab, max_len=max_len, heads=heads)


def _norm(x, g):
    return g * (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)


def apply(model, params, x, t, ctx):
    """x ``[L + 1]``: BOS (= vocab), tokens, PAD (= vocab + 1). Returns the rates ``[L + 1, 3]`` (insert after, delete,
    substitute) and the log-probabilities of the inserted and of the substituted token ``[L + 1, vocab]``."""
    V, H, p = model["vocab"], model["heads"], params
    valid = x != V + 1
    freq = jnp.exp(jnp.linspace(0.0, 4.0, 8))
    h = p["tok"][x] + p["pos"] + jnp.concatenate([jnp.sin(freq * t), jnp.cos(freq * t)]) @ p["time"] + ctx @ p["ctx"]
    for b in p["blocks"]:
        y = _norm(h, b["g1"])
        split = lambda a: a.reshape(a.shape[0], H, -1).transpose(1, 0, 2)  # noqa: E731
        q, k, v = split(y @ b["q"]), split(y @ b["k"]), split(y @ b["v"])
        att = jax.nn.softmax(jnp.where(valid[None, None, :], q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1]), -1e9), -1)
        h = h + (att @ v).transpose(1, 0, 2).reshape(h.shape) @ b["o"]
        h = h + jax.nn.gelu(_norm(h, b["g2"]) @ b["m1"]) @ b["m2"]
    h = _norm(h, p["g"])
    token = valid & (x != V)
    lam = jax.nn.softplus(h @ p["rate"] + p["rate_b"]) * jnp.stack([valid, token, token], -1)
    same = jax.nn.one_hot(jnp.clip(x, 0, V - 1), V, dtype=bool) & token[:, None]
    return lam, jax.nn.log_softmax(h @ p["ins"], -1), jax.nn.log_softmax(jnp.where(same, -1e9, h @ p["sub"]), -1)


def _compact(flags, tokens, size, pad):
    """The flagged tokens in order, padded to ``size``."""
    idx = jnp.where(flags, jnp.cumsum(flags) - 1, size)
    return jnp.full(size, pad, tokens.dtype).at[idx].set(tokens, mode="drop")


def loss_one(model, params, z0, z1, ctx, key):
    V, L = model["vocab"], model["max_len"]
    k0, k1 = jax.random.split(key)
    t = jax.random.uniform(k0, (), minval=0.0, maxval=0.999)
    kappa, dkappa = t**3, 3.0 * t**2
    zt = jnp.where(jax.random.uniform(k1, z0.shape) < kappa, z1, z0)
    has = zt != BLANK
    pos = jnp.cumsum(has)  # of a token: its index in x_t (BOS is 0); of a blank: the token it would be inserted after
    x = _compact(jnp.concatenate([jnp.ones(1, bool), has]), jnp.concatenate([jnp.full(1, V), jnp.where(has, zt, 0)]), L + 1, V + 1)
    lam, q_ins, q_sub = apply(model, params, x, t, ctx)
    pos = jnp.clip(pos, 0, L)
    tgt = jnp.clip(z1, 0, V - 1)
    log_ins = jnp.log(lam[pos, 0] + 1e-20) + q_ins[pos, tgt]
    log_del = jnp.log(lam[pos, 1] + 1e-20)
    log_sub = jnp.log(lam[pos, 2] + 1e-20) + q_sub[pos, tgt]
    edit = jnp.where(~has, log_ins, jnp.where(z1 == BLANK, log_del, log_sub))
    return lam.sum() - dkappa / (1.0 - kappa) * (jnp.where(zt != z1, edit, 0.0)).sum()


def euler_step(model, params, x, t, h, ctx, key):
    """One step of the chain: every edit with probability h * rate, all applied at once."""
    V, L = model["vocab"], model["max_len"]
    lam, q_ins, q_sub = apply(model, params, x, t, ctx)
    k0, k1, k2, k3, k4 = jax.random.split(key, 5)
    ins = jax.random.uniform(k0, (L + 1,)) < h * lam[:, 0]
    change = jax.random.uniform(k1, (L + 1,)) < h * (lam[:, 1] + lam[:, 2])
    delete = change & (jax.random.uniform(k2, (L + 1,)) * (lam[:, 1] + lam[:, 2]) < lam[:, 1])
    tok = jnp.where(change & ~delete, jax.random.categorical(k3, q_sub), x)
    new = jax.random.categorical(k4, q_ins)
    keep = (x != V + 1) & ~delete
    flags = jnp.stack([keep, ins & (x != V + 1)], -1).reshape(-1)
    return _compact(flags, jnp.stack([tok, new], -1).reshape(-1), L + 1, V + 1)


def sample(model, params, x0, ctx, key, steps: int = 32):
    """Run the chain from ``x0`` (``[L + 1]`` with BOS and PAD) to t = 1."""
    h = 1.0 / steps
    def f(x, kt):
        return euler_step(model, params, x, kt[1], h, ctx, kt[0]), None
    return jax.lax.scan(f, x0, (jax.random.split(key, steps), jnp.arange(steps) * h))[0]


def encode(model, seq):
    """A list of tokens -> ``[L + 1]`` with BOS and PAD."""
    V, L = model["vocab"], model["max_len"]
    seq = list(seq)[:L]
    return np.array([V] + seq + [V + 1] * (L - len(seq)), np.int32)


def decode(model, x):
    return [int(v) for v in np.asarray(x) if v < model["vocab"]]


class EditFlow:
    """The flow with its optimiser and its pairs. ``add(x0, x1, ctx)`` gives it a pair to learn from."""

    def __init__(self, vocab: int, max_len: int, key=None, ctx_dim: int = 3, lr: float = 2e-3, **kw):
        self.model = init(jax.random.key(0) if key is None else key, vocab, max_len, ctx_dim=ctx_dim, **kw)
        self.params, self.ctx_dim, self.n = self.model.pop("params"), ctx_dim, 2 * max_len
        self.tx = optax.adam(lr)
        self.opt = self.tx.init(self.params)
        self.pairs = []

        def update(params, opt, z0, z1, ctx, key):
            f = lambda p: jax.vmap(lambda a, b, c, k: loss_one(self.model, p, a, b, c, k))(z0, z1, ctx, jax.random.split(key, z0.shape[0])).mean()  # noqa: E731
            val, g = jax.value_and_grad(f)(params)
            upd, opt = self.tx.update(g, opt)
            return optax.apply_updates(params, upd), opt, val

        self._update = jax.jit(update)
        self._sample = jax.jit(lambda params, x0, ctx, key, steps: jax.vmap(lambda x, c, k: sample(self.model, params, x, c, k, steps))(
            x0, ctx, jax.random.split(key, x0.shape[0])), static_argnums=4)

    def add(self, x0, x1, ctx=None):
        z0, z1 = align(x0, x1, self.n)
        self.pairs.append((z0, z1, np.zeros(self.ctx_dim, np.float32) if ctx is None else np.asarray(ctx, np.float32)))

    def train(self, steps: int, key, batch: int = 64):
        rng, losses = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1))), []
        for k in jax.random.split(key, steps):
            idx = rng.integers(0, len(self.pairs), batch)
            z0, z1, ctx = (np.stack([self.pairs[i][j] for i in idx]) for j in range(3))
            self.params, self.opt, val = self._update(self.params, self.opt, z0, z1, ctx, k)
            losses.append(float(val))
        return losses

    def propose(self, parents, key, ctx=None, steps: int = 32):
        """Edit every parent (a list of token lists) once; returns the children as token lists."""
        x0 = np.stack([encode(self.model, p) for p in parents])
        ctx = np.zeros((len(parents), self.ctx_dim), np.float32) if ctx is None else np.asarray(ctx, np.float32)
        return [decode(self.model, x) for x in self._sample(self.params, x0, ctx, key, steps)]
