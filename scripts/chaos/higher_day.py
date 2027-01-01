"""The first day of a forecast at T63 as well (``ncore.chaos.finer.Higher``, turn 77 of docs/chaos_loop.md), on top of what ``first_day.py`` adds.

    python scripts/chaos/higher_day.py days --first 2014-04-01 --until 2017-12-20 --count 120 --data data/era5 --out data/higher_learn.npz
    python scripts/chaos/higher_day.py days --first 2018-01-01 --every 20 --count 36 --data data/era5 --out data/higher_dates.npz
    python scripts/chaos/higher_day.py add --learn data/higher_learn.npz --dates data/higher_dates.npz --first-day data/first_day.npz --errors .. --data .. --hidden .. --core .. --pairs .. --fine .. \\
        --out data/first_day_higher.npz
    python scripts/chaos/higher_day.py matrix --learn data/higher_many.npz .. --states data/states31 .. --out data/first_day_matrix.npz

``days`` runs a day from ERA5 (1.5 degrees, public) at T63 and at T42: 6 to 8 s on four cores. ``add`` takes the error that the learnt physics, the T42 day's operator and yesterday's error leave, and
finds again in it the difference of the two days: one number for every variable and wavenumber. Forty days are enough for them; a matrix as in ``first_day.py`` learnt from so few days by heart
(+34 % on unseen days) and would need about a thousand. ``matrix`` (turn 78) has them: from 800 days of T63 alone (``days --only-high``, several files for ``--learn``) it learns one number for every
variable and wavenumber on (T63's day) - (the coarse core's day), and a matrix for every zonal wavenumber on what the numbers leave. It stands in the place of T42's matrix in ``--first-day``. The days learnt from must lie before ``--until`` of ``first_day.py`` (2018) and after those that the learnt physics was taught on.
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
from ncore.chaos.finer import FirstDay, Higher, fine_days, goes_on, season  # noqa: E402
from ncore.chaos.models.earth import Earth, EarthParams, load  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
import first_day  # noqa: E402
from finer import FINE, Blocks, twin  # noqa: E402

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
        (x, high), *rest = higher.days({k: v[day - begun] for k, v in f.items() if k != "w"}, only_high=a.only_high)
        out.append((x, high) + tuple(after for _, after in rest))
        if len(out) % 20 == 1:
            say(f"{len(out)} of {a.count} days")
    np.savez(a.out, day=at, **{k: np.stack([o[i] for o in out]) for i, k in enumerate(("start", "high", "mid")[:len(out[0])])})


def left(a, day, m, say):
    """Of the days ``day`` those that the files hold: which, the error after N(x) and yesterday's error, the coarse core's day, the season; and the T42 day's matrix."""
    told, share, errors = first_day.learn(a, say), first_day.learn_to_go_on(a, say), Residual.load(a.errors)
    pairs, core = np.load(a.pairs), np.load(a.core)
    X, R, context = pairs["X"], pairs["R"], pairs["context"].astype(np.float32)
    at, coarse_at = ({int(d): i for i, d in enumerate(v["idx"])} for v in (pairs, core))
    day = day - dt.date.fromisoformat(a.bank).toordinal()
    use = np.array([int(d) in coarse_at and all(int(d) - k in at for k in range(3)) for d in day])
    inc = jax.jit(lambda x, c, b: errors.increment(x, c, model=m, dies=False, began=b))
    after = lambda d: R[at[d]] - np.asarray(inc(jnp.asarray(X[at[d]]), jnp.asarray(context[at[d]]), jnp.asarray(X[at[d - 1]] + R[at[d - 1]])))  # noqa: E731
    d = [int(v) for v in day[use]]
    now, before = (np.stack([after(v - k) for v in d]) for k in (0, 1))
    return use, now - share * before, core["X"][[coarse_at[v] for v in d]], context[[at[v] for v in d]], told


def alike(m):
    """A number for every variable and wavenumber, as ``goes_on`` takes them."""
    l, part = np.asarray(m.wavenumber), np.asarray(m.part)
    return part // (part.max() // 3) * (l.max() + 1) + l


def add(a, say):
    m, f, g, first = coarse(a), np.load(a.learn[0]), np.load(a.dates), np.load(a.first_day)
    if f["day"].max() >= dt.date.fromisoformat(a.until).toordinal() or not np.array_equal(g["day"], first["day"]):
        raise ValueError("the days learnt from must lie before --until, and the dates must be those of --first-day")
    m.hold(a.hidden)
    use, error, core, context, told = left(a, f["day"], m, say)
    l, part = np.asarray(m.wavenumber), np.asarray(m.part)
    share = goes_on((f["high"] - f["mid"])[use], error - told(f["mid"][use] - core, context), m.weight, alike(m))
    out = first["add"].copy()
    out[:, 0] += share * (g["high"] - g["mid"])
    np.savez(a.out, day=first["day"], add=out)
    say(f"learnt from {use.sum()} days; of the difference in vorticity is believed, by wavenumber:", np.round([share[(part == 0) & (l == n)][0] for n in range(1, l.max() + 1)], 2))


def core_days(a, days):
    """The coarse core's own day from the analyses of ``--states``, as ``first_day.py`` runs it: on the mountains of its twin, with which
    the days of ``--core`` were made. (On those of ``--data`` the surface pressure parts from them more than in any weather.)"""
    m = twin(Blocks(a.fine_url, a.fine_cache)).low
    m.hold(a.hidden)
    m.follow("T31", a.drain)
    march = jax.jit(lambda v, c: m.flat(m.resolved(m.march(m.beyond.unflat(v), EarthParams(context=c), None, m.substeps))))
    context = season(days)
    return np.stack([np.asarray(march(jnp.asarray(v), jnp.asarray(c))) for v, c in zip(fine_days(a.states, days)[1], context)]), context


def matrix(a, say):
    m, g, first = coarse(a), np.load(a.dates), np.load(a.first_day)
    files = [np.load(f) for f in a.learn]
    day, one = np.unique(np.concatenate([f["day"] for f in files]), return_index=True)
    high = np.concatenate([f["high"] for f in files])[one]
    if day.max() >= dt.date.fromisoformat(a.until).toordinal() or not np.array_equal(g["day"], first["day"]):
        raise ValueError("the days learnt from must lie before --until, and the dates must be those of --first-day")
    m.hold(a.hidden)
    use, error, core, context, told = left(a, day, m, say)
    d = high[use] - core
    share, rest = goes_on(d, error, m.weight, alike(m)), FirstDay(m.zonal, m.weight, m.wavenumber)
    gains = rest.fit(d, error - share * d, context)
    say(f"learnt from {use.sum()} days; of the energy that the numbers leave, the matrix foretells {gains[0]:.3f} (by folds), {gains[1]:.3f} (looked at)")
    now, context = core_days(a, g["day"])
    size = lambda v: float(((v * m.weight) ** 2).sum(1).mean())  # noqa: E731
    say(f"energy of T63's day - the core's: {size(g['high'] - now):.2f} on the dates, {size(d):.2f} on the days learnt from")
    if size(g["high"] - now) > 2.0 * size(d):
        raise ValueError("the coarse core's days of the dates are not made as those learnt from")
    out, d = first["add"].copy(), g["high"] - now
    out[:, 0] += share * d + rest(d, context) - told(g["mid"] - now, context)
    np.savez(a.out, day=first["day"], add=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("days", "add", "matrix"))
    for name in ("data", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--learn", nargs="*", help="files of days; add takes one, matrix all")
    for name in ("dates", "states", "first-day", "errors", "hidden", "core", "pairs", "fine"):
        ap.add_argument("--" + name)
    ap.add_argument("--first", default="2018-01-01")
    ap.add_argument("--until", default="2018-01-01", help="days: the last day when --every is not given; add: the first day that is not learnt from")
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--only-high", action="store_true", help="days: at T63 alone, which is what matrix learns from")
    ap.add_argument("--drain", type=float, default=0.7)
    ap.add_argument("--yesterday", type=int, default=800)
    ap.add_argument("--bank", default="2010-01-02")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--cache", default="data/era5_240")
    ap.add_argument("--fine-url", default=FINE, help="matrix: the ERA5 whose mountains the coarse core stands on, as in first_day.py")
    ap.add_argument("--fine-cache", default="data/era5_fine")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    dict(days=days, add=add, matrix=matrix)[a.what](a, say)
    say("done")


if __name__ == "__main__":
    main()
