"""The physics of an hour (``ncore.chaos.hourly``): the reanalysis hour by hour, what an hour of the equations makes of it, the net that foretells what they miss, and the same net taught along trajectories.

    python scripts/chaos/hourly.py fetch --cache CACHE --unseen HIDDEN --out STATES [--from 1980-01-01 --to 2017-12-31 --stride 29]
    python scripts/chaos/hourly.py pairs STATES --cache CACHE --unseen HIDDEN --out PAIRS
    python scripts/chaos/hourly.py learn PAIRS --cache CACHE --unseen HIDDEN --out hour.npz
    python scripts/chaos/hourly.py pairs STATES --cache CACHE --unseen HIDDEN --hold 3 --hourly hour.npz --out HELD
    python scripts/chaos/hourly.py learn HELD --cache CACHE --unseen HIDDEN --around 2 --skip 9 --go-on hour.npz --out hour2.npz
    XLA_FLAGS=--xla_force_host_platform_device_count=4 \\
    python scripts/chaos/hourly.py teach STATES hour.npz --cache CACHE --unseen HIDDEN --window 6 --updates 200 --out taught.npz

The core is the one of ``scripts/chaos/finer.py states`` (T21 with the waves up to T31 followed), over the same mountains; HIDDEN is the file of ``finer.py hidden``. ``fetch`` reads the hourly ERA5 of WeatherBench 2
(240 x 121 points, chunks of 48 hours, about 170 MB each) and averages it over the cells of the 128 x 64 grid that all other states are read from. ``pairs`` begins every hour at the
analysis; with ``--hold HOURS`` it is one run of a block of two days, drawn to the analyses with this time scale, and what is learnt is what it takes to hold it (with ``--hourly FILE`` this physics is in
the run and the drawing holds only what it misses). The day's pairs of a core with a physics of the hour come from ``finer.py forecasts --hourly FILE --pairs PAIRS``; ``learn_errors.py --pairs PAIRS`` learns from them what is left for the end
of the day, and its errors bring the physics of the hour along.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2]), str(pathlib.Path(__file__).resolve().parent)]
from finer import FINE, Blocks, twin  # noqa: E402
from ncore.chaos.era5 import Store  # noqa: E402
from ncore.chaos.finer import season  # noqa: E402
from ncore.chaos.hourly import Hourly, held, learn, teach  # noqa: E402
from ncore.chaos.models.earth import EarthParams  # noqa: E402

HOUR = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr"
BEGIN = dt.date(1959, 1, 1).toordinal()
NAMES = {"T": "temperature", "u": "u_component_of_wind", "v": "v_component_of_wind", "ps": "surface_pressure"}


def core(a):
    """The coarse core over the finer model's mountains with the waves beyond its grid followed, and which numbers of the finer core are its own."""
    two = twin(Blocks(FINE, a.cache), a.layers)
    low = two.low
    low.hold(a.unseen)
    low.follow(a.grid, a.drain)
    at = low.flat(low.resolved(low.beyond.unflat(jnp.arange(low.beyond.weight.shape[0], dtype=jnp.float32))))
    return two, low, np.asarray(at).round().astype(int)


def cells(new, old):
    """``[new, old]`` the share of every new cell that every old one covers; ``new``, ``old`` the edges."""
    v = np.maximum(np.minimum(new[1:, None], old[None, 1:]) - np.maximum(new[:-1, None], old[None, :-1]), 0.0)
    return v


def averages(lon, lat, lon0, lat0):
    """``(B [lon, lon0], A [lat, lat0])``: the means of a field ``[lon0, lat0]`` over the cells of the coarser grid, both with their points in the middle of the cells and the first longitude at 0."""
    def edges(v):
        v = np.degrees(v) if np.abs(v).max() < 1.6 else np.asarray(v)
        up = v[-1] > v[0]
        w = v if up else v[::-1]
        return np.sin(np.radians(np.concatenate([[-90.0], 0.5 * (w[1:] + w[:-1]), [90.0]]))), up
    (e1, up1), (e0, up0) = edges(lat), edges(lat0)
    A = cells(e1, e0)
    A = A if up0 else A[:, ::-1]
    A = A if up1 else A[::-1]
    round_ = lambda n: (np.arange(n + 1) - 0.5) * 360.0 / n  # noqa: E731
    B = sum(cells(round_(len(lon)), round_(len(lon0)) + turn) for turn in (-360.0, 0.0, 360.0))
    return tuple((v / v.sum(1, keepdims=True)).astype(np.float32) for v in (B, A))


def say_from(t0):
    return lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)


def fetch(a, say):
    two, low, _ = core(a)
    fine, era, hour = low.beyond, Blocks(FINE, a.cache).s, Store(a.url, cache=a.cache + "/hour")
    assert np.allclose(hour.level, era.level), "the two copies of ERA5 have other levels"
    B, A = averages(era.lon, era.lat, hour.lon, hour.lat)
    M, L = fine.coords.horizontal.modal_shape
    state = jax.jit(lambda q: fine.flat(jax.tree.map(lambda v: v[..., :M, :L], two.begin(q))))

    def read(c):
        with concurrent.futures.ThreadPoolExecutor(len(NAMES)) as ex:
            got = {k: ex.submit(hour._array, v, (c, 0, 0) if k == "ps" else (c, 0, 0, 0)) for k, v in NAMES.items()}
            return {k: np.einsum("Xx,...xy,Yy->...XY", B, np.asarray(v.result(), np.float32), A, optimize=True) for k, v in got.items()}

    first, last = ((dt.date.fromisoformat(v).toordinal() - BEGIN) // 2 for v in (a.begin, a.end))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in range(first, last + 1, a.stride) if not (out / f"hour{c:05d}.npz").exists()]
    say(len(todo), "blocks of 48 hours")
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        ahead = [ex.submit(read, c) for c in todo[:1]]
        for i, c in enumerate(todo):
            g = ahead.pop().result()
            ahead += [ex.submit(read, c) for c in todo[i + 1:i + 2]]
            x = np.stack([np.asarray(state({k: jnp.asarray(v[h]) for k, v in g.items()})) for h in range(48)])
            tmp = out / "part.tmp.npz"
            np.savez(tmp, day=BEGIN + 2 * c + np.arange(48) / 24.0, x=x)
            tmp.rename(out / f"hour{c:05d}.npz")
            if (i + 1) % 20 == 0 or i + 1 == len(todo):
                say(f"{i + 1} of {len(todo)}; finite: {np.isfinite(x).all()}")


def marching(low, at):
    """``run(w, x, context, hour, n, physics) -> [n, D]`` the coarse grid's numbers after every hour of a run from the finer core's numbers ``x``, with the physics' weights ``w``."""
    fine, at = low.beyond, jnp.asarray(at)

    def run(w, x, context, hour, n, physics):
        @jax.checkpoint
        def go(v, h):
            y = fine.flat(fine.march(fine.unflat(v), EarthParams(context=context), None, fine.hour_steps))
            q = y[at] if physics is None else y[at] + physics(y[at], context, h % 24, low, w)
            return y.at[at].set(q), q
        return jax.lax.scan(go, x, hour + jnp.arange(n))[1]
    return run


def when(day):
    return season(np.floor(np.asarray(day) + 1e-6).astype(int)).astype(np.float32)


def pairs(a, say):
    _, low, at = core(a)
    run, physics = marching(low, at), None if a.hourly is None else Hourly.load(np.load(a.hourly))
    one = jax.jit(jax.vmap(lambda x, c, h: run(None, x, c, h, 1, None)[0]))
    fine = low.beyond
    whole = jax.jit(lambda x, c, h: held(lambda v, c: fine.march(v, EarthParams(context=c), None, fine.hour_steps), low, jax.vmap(fine.unflat)(x), c, h, physics, a.hold))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(sorted(pathlib.Path(a.source).glob("hour*.npz"))[a.part::a.parts]):
        if (out / q.name).exists():
            continue
        f = np.load(q)
        x, day = f["x"], f["day"]
        begins = jnp.asarray(when(day[:-1])), jnp.asarray(np.round((day[:-1] % 1) * 24).astype(np.int32) % 24)
        if a.hold:
            X, R = (np.asarray(v) for v in whole(jnp.asarray(x), *begins))
        else:
            X = np.asarray(one(jnp.asarray(x[:-1]), *begins))
            R = x[1:, at] - X
        tmp = out / f"part{a.part}.tmp.npz"
        np.savez(tmp, day=day[:-1], context=when(day[:-1]), X=X, R=R)
        tmp.rename(out / q.name)
        if i % 20 == 0:
            say(f"{i + 1}; finite: {np.isfinite(X).all()}")


def learn_it(a, say):
    _, low, _ = core(a)
    g = [np.load(q) for q in sorted(pathlib.Path(a.source).glob("hour*.npz"))]
    p, report = learn(low, *(np.stack([q[k][a.skip:] for q in g]) for k in ("day", "context", "X", "R")), jax.random.key(a.seed), around=a.around, steps=a.updates, width=a.width, lr=a.rate or 2e-3,
                      go_on=None if a.go_on is None else Hourly.load(np.load(a.go_on)), log=say)
    np.savez(a.out, **p.arrays())


def teach_it(a, say):
    _, low, at = core(a)
    g = [np.load(q) for q in sorted(pathlib.Path(a.source).glob("hour*.npz"))]
    day, physics, run = np.stack([q["day"] for q in g]), Hourly.load(np.load(a.physics)), marching(low, at)
    p = teach(physics, low, np.stack([q["x"] for q in g]), day, np.stack([when(d) for d in day]), lambda w, x, c, h, n: run(w, x, c, h, n, physics), lambda x: x[:, at],
              window=a.window, updates=a.updates, batch=a.batch, lr=a.rate or 3e-4, last=a.last, log=say, seed=a.seed)
    np.savez(a.out, **p.arrays())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fetch", "pairs", "learn", "teach"))
    ap.add_argument("source", nargs="?", help="pairs, teach: the directory of the states; learn: that of the pairs")
    ap.add_argument("physics", nargs="?", help="teach: the physics to go on from")
    ap.add_argument("--cache", required=True, help="where the blocks of the fine grid's analyses are kept")
    ap.add_argument("--unseen", required=True, metavar="HIDDEN", help="the waves beyond the grid on days of the attractor, and their mountains (finer.py hidden)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=HOUR)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--grid", default="T31")
    ap.add_argument("--drain", type=float, default=0.7)
    ap.add_argument("--from", dest="begin", default="1980-01-01")
    ap.add_argument("--to", dest="end", default="2017-12-31")
    ap.add_argument("--stride", type=int, default=29, help="fetch: every so many-th block of two days")
    ap.add_argument("--hold", type=float, default=0.0, metavar="HOURS", help="pairs: hold the run of a block to the analyses with this time scale instead of beginning every hour anew")
    ap.add_argument("--hourly", metavar="FILE", help="pairs, with --hold: with this physics of the hour in the run")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--around", type=int, default=6, help="learn: the net learns the mean of the errors of so many hours")
    ap.add_argument("--skip", type=int, default=0, help="learn: leave out the first hours of a block, in which a held run finds its balance")
    ap.add_argument("--go-on", metavar="FILE", help="learn: go on with the net of this physics, on its scales")
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--window", type=int, default=6, help="teach: the hours of a trajectory")
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--rate", type=float, help="the largest rate of learning (learn: 0.002, teach: 0.0003)")
    ap.add_argument("--last", type=float, default=0.1, help="teach: the last rate beside the first")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.hourly and not a.hold:
        ap.error("--hourly belongs to a run that is held (--hold)")
    say = say_from(time.time())
    dict(fetch=fetch, pairs=pairs, learn=learn_it, teach=teach_it)[a.what](a, say)


if __name__ == "__main__":
    main()
