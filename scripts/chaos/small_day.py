"""What the coarse grid cannot hold of the weather in the cells that are scored, foretold for the first days (turn 79 of docs/chaos_loop.md).

    python scripts/chaos/small_day.py make --starts pairs --data data/era5 --unseen data/unseen.npz --states data/states31 --weather data/wb2 --reading data/wb2/reading_fine_wide.npz --out data/small_learn.npz
    python scripts/chaos/small_day.py make --first 2018-01-01 --every 20 --count 36 .. --out data/small_dates.npz
    python scripts/chaos/small_day.py fit --learn data/small_learn.npz --dates data/small_dates.npz --out data/small.npz      # for weatherbench.py ours --small

The value of a cell (5.6 degrees) holds weather of waves that the equation's grid (n <= 30) does not have. ``make`` keeps, for every start, what the best reading of the analysed state leaves open of
the analysed weather on that day, and what the waves n 31 to 63 of a run of the primitive equations at T63 say for the same day and the following ones; with ``--starts pairs`` (days of years before
``--until``) also what is left open on those following days, to learn from. ``fit`` learns for every lead time and variable two numbers: how far the small waves are believed, and how much of what is
open today is still so then. The equation and its state are not touched: this belongs to the reading of a forecast.
"""
import argparse
import datetime as dt
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import bench  # noqa: E402
from ncore.chaos.finer import Higher, cells, fine_days, season  # noqa: E402
from ncore.chaos.models.earth import load  # noqa: E402
from finer import Blocks  # noqa: E402
from higher_day import URL, coarse  # noqa: E402

LIKE = ("z500", "t850", "u850", "v850", "T8", "msl", "u8", "v8")  # which raw number of the finer core speaks for which of ``bench.NAMES``


class Open:
    """The weather of days less the best reading of their analysed states."""

    def __init__(self, a):
        self.a, self.old, self.meta = a, *load(a.data)
        self.lat = np.asarray(self.meta["lat"])
        self.start = dt.date.fromisoformat(self.meta["start"]).toordinal()
        self.level = [int(round(v / 100)) for v in self.meta["level"]].index(850)
        m = coarse(a)
        g = np.load(a.unseen)
        m._between(str(g["grid"]))
        m.over(m._lower(jnp.asarray(g["mountains"], jnp.float32)))
        m.hold(a.unseen)
        m.follow(str(g["grid"]))
        read = bench.Reading(m.beyond, self.lat, full=True, cell=180.0 / 64)
        read.load(pathlib.Path(a.reading))
        self.read = jax.jit(lambda v, c: jax.lax.map(lambda q: read(read.m.unflat(q[0]), q[1]), (v, c), batch_size=16))
        self.era = {n: None if n in ("t850", "u850", "v850") else np.load(pathlib.Path(a.weather) / f"era_{n}.npy", mmap_mode="r") for n in bench.NAMES}

    def __call__(self, days, y=None):
        """``[len(days), V, lon, lat]`` for ordinals; ``y``: their weather, if the files do not hold it."""
        i = np.asarray(days) - self.start
        if y is None:
            y = np.stack([np.asarray(self.era[n][i]) if self.era[n] is not None else np.asarray(self.old[{"t": "T"}.get(n[0], n[0])][i][:, self.level]) for n in bench.NAMES], 1)
        return y - np.asarray(self.read(jnp.asarray(fine_days(self.a.states, days)[1]), jnp.asarray(season(np.asarray(days)))))


def make(a, say):
    opened, era, K = Open(a), Blocks(a.url, a.cache), a.days
    if a.starts == "pairs":  # starts whose following days are there as well, spread evenly over the years
        there = np.unique(np.concatenate([np.load(f)["day"] for f in pathlib.Path(a.states).glob("block*.npz")]))
        there = there[(there >= opened.start) & (there < dt.date.fromisoformat(a.until).toordinal())]
        at = there[np.all([np.isin(there + k, there) for k in range(K + 1)], 0)]
        at = at[np.unique(np.linspace(0, len(at) - 1, a.count).astype(int))]
    else:
        at = dt.date.fromisoformat(a.first).toordinal() + a.every * np.arange(a.count)
    higher = Higher(coarse(a), era.s.level, era.s.lat, era.s._array("geopotential_at_surface", (0, 0)))
    core, n = higher.cores[0]
    reading = bench.Reading(core, opened.lat)
    reading.over, reading.back = cells(n, core.lat, 64, opened.lat)
    small = higher.small(reading, days=K)
    which, out, start = [reading.raw.index(v) for v in LIKE], [], era.s.t0.date().toordinal()
    for day, (begun, f) in zip(at, era.each((at - start) // era.days)):
        out.append(small({k: v[day - begun] for k, v in f.items() if k != "w"})[:, which])
        if len(out) % 20 == 1:
            say(f"{len(out)} of {len(at)} starts")
    days = at[:, None] + np.arange(K + 1 if a.starts == "pairs" else 1)
    if a.truth:  # the file of weatherbench.py: [dates, 1 + days, V, lon, lat] from the day of the start
        t = np.load(a.truth)
        if a.starts == "pairs" or [dt.date.fromordinal(int(v)).isoformat() for v in at] != t["dates"].tolist():
            raise ValueError("--truth belongs to other dates")
        np.savez(a.out, day=at, small=np.stack(out).astype(np.float32), open=opened(at, t["truth"][:, 0])[:, None].astype(np.float32), lat=opened.lat)
        return
    left = np.concatenate([opened(q) for q in np.array_split(days.reshape(-1), max(1, days.size // 64))]).reshape(days.shape + out[0].shape[1:])
    np.savez(a.out, day=at, small=np.stack(out).astype(np.float32), open=left.astype(np.float32), lat=opened.lat)


def learn(small, opened, w):
    """``small [n, 1 + K, V, lon, lat]``, ``opened`` alike: two numbers ``[K, V, 2]`` for (the small waves of the day, what was open at the start), and the share of its size that stays open ``[K, V]``."""
    K, V = small.shape[1] - 1, small.shape[2]
    numbers, left = np.zeros((K, V, 2)), np.ones((K, V))
    for k in range(K):
        for v in range(V):
            x, y = np.stack([small[:, k + 1, v], opened[:, 0, v]]).astype(np.float64), opened[:, k + 1, v].astype(np.float64)
            numbers[k, v] = np.linalg.solve(np.einsum("anij,bnij,j->ab", x, x, w), np.einsum("anij,nij,j->a", x, y, w))
            left[k, v] = np.sqrt((((y - np.tensordot(numbers[k, v], x, 1)) ** 2) * w).sum() / ((y ** 2) * w).sum())
    return numbers, left


def foretell(numbers, small, start):
    """``[n, K, V, lon, lat]``."""
    return np.einsum("kv,nkvij->nkvij", numbers[..., 0], small[:, 1:]) + np.einsum("kv,nvij->nkvij", numbers[..., 1], start)


def fit(a, say):
    f, g = np.load(a.learn), np.load(a.dates)
    if f["day"].max() >= dt.date.fromisoformat(a.until).toordinal():
        raise ValueError("the days learnt from must lie before --until")
    w = np.cos(np.radians(f["lat"]) if np.abs(f["lat"]).max() > 1.6 else f["lat"])
    small, opened = f["small"], f["open"]
    half, kept = len(small) // 2, []
    for mine, others in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):  # what it is worth on years not learnt from
        e = opened[others][:, 1:] - foretell(learn(small[mine], opened[mine], w)[0], small[others], opened[others][:, 0])
        kept.append((e ** 2 * w).mean((0, 3, 4)) / (opened[others][:, 1:] ** 2 * w).mean((0, 3, 4)))
    numbers, left = learn(small, opened, w)
    for k in range(len(numbers)):
        say(f"day {k + 1}: foretold of the energy, on the other half of the years, %", dict(zip(bench.NAMES, (100 * (1 - np.mean(kept, 0)[k])).round(1).tolist())), "believed", numbers[k].round(2).tolist())
    np.savez(a.out, day=g["day"], add=foretell(numbers, g["small"], g["open"][:, 0]).astype(np.float32), left=left, numbers=numbers)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("make", "fit"))
    ap.add_argument("--out", required=True)
    for name in ("data", "unseen", "states", "weather", "reading", "learn", "dates"):
        ap.add_argument("--" + name)
    ap.add_argument("--truth", help="make: truth.npz of weatherbench.py for the same dates, where --data does not hold them")
    ap.add_argument("--starts", choices=("dates", "pairs"), default="dates")
    ap.add_argument("--first", default="2018-01-01")
    ap.add_argument("--until", default="2018-01-01", help="the first day that is not learnt from")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--cache", default="data/era5_240")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    dict(make=make, fit=fit)[a.what](a, say)
    say("done")


if __name__ == "__main__":
    main()
