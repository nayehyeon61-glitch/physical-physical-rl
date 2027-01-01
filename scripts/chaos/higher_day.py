"""The first day of a forecast at T63 as well (``ncore.chaos.finer.Higher``, turn 77 of docs/chaos_loop.md), on top of what ``first_day.py`` adds.

    python scripts/chaos/higher_day.py days --first 2014-04-01 --until 2017-12-20 --count 120 --data data/era5 --out data/higher_learn.npz
    python scripts/chaos/higher_day.py days --first 2018-01-01 --every 20 --count 36 --data data/era5 --out data/higher_dates.npz
    python scripts/chaos/higher_day.py add --learn data/higher_learn.npz --dates data/higher_dates.npz --first-day data/first_day.npz --errors .. --data .. --hidden .. --core .. --pairs .. --fine .. \\
        --out data/first_day_higher.npz

``days`` runs a day from ERA5 (1.5 degrees, public) at T63 and at T42: 6 to 8 s on four cores. ``add`` takes the error that the learnt physics, the T42 day's operator and yesterday's error leave, and
finds again in it the difference of the two days: one number for every variable and wavenumber. Forty days are enough for them; a matrix as in ``first_day.py`` learnt from so few days by heart
(+34 % on unseen days) and would need about a thousand. The days learnt from must lie before ``--until`` of ``first_day.py`` (2018) and after those that the learnt physics was taught on.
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
from ncore.chaos.finer import Higher, goes_on  # noqa: E402
from ncore.chaos.models.earth import Earth, load  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
import first_day  # noqa: E402
from finer import Blocks  # noqa: E402

URL = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"


def coarse(a):
    data, meta = load(a.data)
    m = Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), data["zs"])
    m.alike = True
    return m


def days(a, say):
    era, first = Blocks(a.url, a.cache), dt.date.fromisoformat(a.first).toordinal()
    each = a.every or (dt.date.fromisoformat(a.until).toordinal() - first) // max(a.count - 1, 1)
    at = first + each * np.arange(a.count)
    start, out = era.s.t0.date().toordinal(), []
    higher = Higher(coarse(a), era.s.level, era.s.lat, era.s._array("geopotential_at_surface", (0, 0)))
    for day, (begun, f) in zip(at, era.each((at - start) // era.days)):
        (x, high), (_, mid) = higher.days({k: v[day - begun] for k, v in f.items() if k != "w"})
        out.append((x, high, mid))
        if len(out) % 20 == 1:
            say(f"{len(out)} of {a.count} days")
    np.savez(a.out, day=at, **{k: np.stack([o[i] for o in out]) for i, k in enumerate(("start", "high", "mid"))})


def left(a, f, m, say):
    """The days of ``f`` that the files hold: which, and the error after N(x), the T42 day and yesterday's error."""
    told, share, errors = first_day.learn(a, say), first_day.learn_to_go_on(a, say), Residual.load(a.errors)
    pairs, core = np.load(a.pairs), np.load(a.core)
    X, R, context = pairs["X"], pairs["R"], pairs["context"].astype(np.float32)
    at, coarse_at = ({int(d): i for i, d in enumerate(v["idx"])} for v in (pairs, core))
    day = f["day"] - dt.date.fromisoformat(a.bank).toordinal()
    use = np.array([int(d) in coarse_at and all(int(d) - k in at for k in range(3)) for d in day])
    inc = jax.jit(lambda x, c, b: errors.increment(x, c, model=m, dies=False, began=b))
    after = lambda d: R[at[d]] - np.asarray(inc(jnp.asarray(X[at[d]]), jnp.asarray(context[at[d]]), jnp.asarray(X[at[d - 1]] + R[at[d - 1]])))  # noqa: E731
    d = [int(v) for v in day[use]]
    now, before = (np.stack([after(v - k) for v in d]) for k in (0, 1))
    return use, now - told(f["mid"][use] - core["X"][[coarse_at[v] for v in d]], context[[at[v] for v in d]]) - share * before


def add(a, say):
    m, f, g, first = coarse(a), np.load(a.learn), np.load(a.dates), np.load(a.first_day)
    if f["day"].max() >= dt.date.fromisoformat(a.until).toordinal() or not np.array_equal(g["day"], first["day"]):
        raise ValueError("the days learnt from must lie before --until, and the dates must be those of --first-day")
    m.hold(a.hidden)
    use, error = left(a, f, m, say)
    l, part = np.asarray(m.wavenumber), np.asarray(m.part)
    share = goes_on((f["high"] - f["mid"])[use], error, m.weight, part // (part.max() // 3) * (l.max() + 1) + l)
    out = first["add"].copy()
    out[:, 0] += share * (g["high"] - g["mid"])
    np.savez(a.out, day=first["day"], add=out)
    say(f"learnt from {use.sum()} days; of the difference in vorticity is believed, by wavenumber:", np.round([share[(part == 0) & (l == n)][0] for n in range(1, l.max() + 1)], 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("days", "add"))
    for name in ("data", "out"):
        ap.add_argument("--" + name, required=True)
    for name in ("learn", "dates", "first-day", "errors", "hidden", "core", "pairs", "fine"):
        ap.add_argument("--" + name)
    ap.add_argument("--first", default="2018-01-01")
    ap.add_argument("--until", default="2018-01-01", help="days: the last day when --every is not given; add: the first day that is not learnt from")
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--yesterday", type=int, default=800)
    ap.add_argument("--bank", default="2010-01-02")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--cache", default="data/era5_240")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    dict(days=days, add=add)[a.what](a, say)
    say("done")


if __name__ == "__main__":
    main()
