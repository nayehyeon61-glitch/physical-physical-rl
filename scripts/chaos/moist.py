"""Stage 1 with latent heat (``ncore.chaos.models.moist``): the fine grid's runs, the law of the condensation that hides inside the cells of a coarse grid, the strengths of the
coarse grid's terms by reinforcement learning, and what the terms are worth on runs that nothing was learnt from.

    python scripts/chaos/moist.py truth --out DIR [--runs 4 --time 60 --seed 0]     (seed 0: to learn from; seed 1: to test on)
    python scripts/chaos/moist.py learn --out DIR [--terms mix renew hidden chance back --name all]
    python scripts/chaos/moist.py test  --out DIR"""
import argparse
import functools
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import population
from ncore.chaos.models.moist import BALANCES, TERMS, Inside, Moist, State, Water, learn_inside
from ncore.chaos.water import SCALES, Game, Truth

START = dict(mix=0.0151, renew=0.64, hidden=1.0, chance=1.0, back=1.0)  # stage 1's own strengths (turn 6 of docs/chaos_loop.md), and the law's as it was measured


def truth(a, say):
    w = Water(lam=a.lam, te=a.te)
    F, m = Moist(a.fine, w, dt=a.fine_dt), Moist(a.n, w, dt=a.dt)

    def seen(x):
        return F.onto(m, x), F.onto(m, F.g.fft(F.visible(F.g.ifft(x[2])))), F.balances(x)

    @functools.partial(jax.jit, static_argnums=1)
    def go(s, n):
        return jax.lax.map(lambda s: jax.lax.scan(lambda s, _: ((q := F.step(s)), seen(q.x)), s, None, length=n), s)

    s = jax.vmap(F.begin)(jax.random.split(jax.random.key(a.seed), a.runs))
    s, _ = go(s, int(30 / F.every))
    kept = []
    for i in range(int(a.time / F.every) // 40):
        s, r = go(s, 40)
        kept.append([np.asarray(v) for v in r])
        assert np.isfinite(kept[-1][2]).all(), "the fine grid has blown up: a shorter --fine-dt"
        say(f"{(i + 1) * 40 * F.every:.0f} of {a.time:.0f}: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(BALANCES, kept[-1][2].mean((0, 1)))))
    x, C, b = (np.concatenate(v, 1) for v in zip(*kept))
    np.savez(a.out / f"truth_{a.seed}.npz", x=x, C=C, b=b, water=np.array(w))


def coarse(a):
    z = np.load(a.out / "truth_0.npz")
    m = Moist(a.n, Water(*(float(v) for v in z["water"])), dt=a.dt)
    f = a.out / "inside.json"
    if not f.exists():
        q, knows = learn_inside(m, z["x"], z["C"])
        json.dump(dict(q._asdict(), knows=knows), open(f, "w"), indent=1)
    q = json.load(open(f))
    m.inside = Inside(**{k: q[k] for k in Inside._fields})
    return m, q


def learn(a, say):
    m, q = coarse(a)
    say("the law of the hidden condensation: " + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))
    z = np.load(a.out / "truth_0.npz")
    game = Game(m, Truth(z["x"], z["b"]))
    on = [i for i, n in enumerate(TERMS) if n in a.terms]
    c0 = np.array([START[n] if n in a.terms else 0.0 for n in TERMS])
    c, record = population.learn(game.run, c0, on, game.starts, np.random.default_rng(a.seed), a.generations, episodes=a.episodes, members=a.members, say=say)
    json.dump(dict(terms=TERMS, on=on, strengths=np.asarray(c).tolist(), record=record), open(a.out / f"{a.name}.json", "w"), indent=1)
    say(f"{a.name}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(TERMS, c)))


def test(a, say):
    m, q = coarse(a)
    z = np.load(a.out / "truth_1.npz")
    game = Game(m, Truth(z["x"], z["b"]))
    of = lambda *names: np.array([START[n] if n in names else 0.0 for n in TERMS])  # noqa: E731
    laws = {"the equations alone": of(), "stage 1's terms": of("mix", "renew"), "and the hidden heat": of("mix", "renew", "hidden", "chance"), "and the energy given back": of(*TERMS)}
    for f in a.found:
        v = json.load(open(a.out / f"{f}.json"))["strengths"]
        laws[f] = np.array(v + [0.0] * (len(TERMS) - len(v)))
    starts = game.starts[:: a.every]
    keys = jax.random.split(jax.random.key(7), len(starts))
    out, ref = {}, None
    for name, c in laws.items():
        _, _, score, near, off = game.parts(np.tile(c, (1, len(starts), a.members, 1)), keys, starts)
        s = [np.concatenate([v[0][:, 3::4] for v in part[:2]], -1) for part in (score, near, off)]  # [E, 3 leads, 5 balances + 6 scales]
        ref = s[0] if ref is None else ref
        d = 100.0 * (s[0] / ref.mean(0) - ref / ref.mean(0))
        block = max(1, len(starts) // 16)  # starts that follow each other are not independent
        e = np.stack([d[i::1][:block * (len(d) // block)].reshape((-1, block) + d.shape[1:]).mean(1) for i in (0,)])[0]
        mean, err = d.mean(0), e.std(0, ddof=1) / np.sqrt(len(e))
        wide = np.sqrt((s[1] ** 2).mean(0) / 2 * (1 + 1 / a.members)) / np.sqrt((s[2] ** 2).mean(0))
        out[name] = dict(strengths=c.tolist(), beside=mean.tolist(), error=err.tolist(), wide=wide.tolist())
        say(f"{name} {np.round(c, 3).tolist()}")
        for j, n in enumerate(BALANCES + SCALES):
            say(f"    {n:24s} beside the equations alone after 1, 2, 3: " + " ".join(f"{mean[t, j]:+6.1f}+-{err[t, j]:.1f}%" for t in range(3)) + "   spread/error " + " ".join(f"{wide[t, j]:.2f}" for t in range(3)))

    # left alone for a long time
    @jax.jit
    def free(c, key):
        def one(s, k):
            s = m.step(s, c, k)
            return s, (m.balances(s.x, c, s.chance), jnp.stack([(m.track(s.x).reshape(-1) ** 2 * b).sum() for b in game.band]))
        x0 = jnp.asarray(z["x"][:, 0])
        go = lambda x, k: jax.lax.scan(one, State(x, m.noise(jax.random.fold_in(k, 1))), jax.random.split(k, int(a.time / m.every)))[1]  # noqa: E731
        return jax.vmap(go)(x0, jax.random.split(key, len(x0)))
    skip = int(10 / m.every)
    energy = np.asarray(jax.vmap(jax.vmap(lambda x: jnp.stack([(m.track(x).reshape(-1) ** 2 * b).sum() for b in game.band])))(jnp.asarray(z["x"])))
    names = BALANCES + tuple(f"energy {n}" for n in SCALES)
    fine = np.concatenate([z["b"], energy], -1)[:, skip:]
    say("left alone, means over time | " + " | ".join(names))
    fmt = lambda v: " ".join(f"{q:8.3f}" for q in v)  # noqa: E731
    say(f"    {'the fine grid':26s}" + fmt(fine.mean((0, 1))))
    out["the fine grid"] = dict(free=fine.mean((0, 1)).tolist(), error=(fine.mean(1).std(0, ddof=1) / len(fine) ** 0.5).tolist())
    for name, c in laws.items():
        b, e = free(jnp.asarray(c, jnp.float32), jax.random.key(3))
        v = np.concatenate([np.asarray(b), np.asarray(e)], -1)[:, skip:]
        out[name]["free"] = v.mean((0, 1)).tolist()
        say(f"    {name:26s}" + fmt(v.mean((0, 1))))
    json.dump(out, open(a.out / "test.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("truth", "learn", "test"))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/chaos/moist"))
    p.add_argument("--fine", type=int, default=128)
    p.add_argument("--fine-dt", type=float, default=0.005, help="the fine grid's time step")
    p.add_argument("--n", type=int, default=32, help="points of the coarse grid along a side")
    p.add_argument("--dt", type=float, default=0.015625, help="the coarse grid's time step")
    p.add_argument("--lam", type=float, default=3.0, help="how much heat the condensation gives (N2 = 1: above it, saturated air is unstable)")
    p.add_argument("--te", type=float, default=32.0, help="the time in which dry air takes up water")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--time", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--terms", nargs="*", default=list(TERMS))
    p.add_argument("--name", default="all")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--every", type=int, default=4, help="test: every how many starts")
    p.add_argument("--found", nargs="*", default=["dry", "all"], help="test: names of what learn has found")
    a, t0 = p.parse_args(), time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    {"truth": truth, "learn": learn, "test": test}[a.do](a, lambda s: print(f"{time.time() - t0:6.0f}s {s}", flush=True))
