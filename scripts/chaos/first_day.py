"""What the first day on a finer grid adds to forecasts of the coarse equation (``ncore.chaos.finer.FirstDay``, turn 64 of docs/chaos_loop.md).

    python scripts/chaos/first_day.py --errors runs/chaos/earth_errors/errors.npz --data data/era5 --hidden data/hidden.npz --states data/states31 --core data/pairs31.npz \\
        --pairs data/pairs_hourly.npz --fine data/finer.npz --first 2018-01-01 --every 20 --count 36 --out data/first_day.npz
    python scripts/chaos/weatherbench.py ours .. --first-day data/first_day.npz

Learnt from the days before ``--until``: the error left by the learnt physics (``--errors`` on the ``--pairs`` it was learnt from) from the difference between a day of the primitive equations on T42
(``--fine``, from ``finer.py days`` and ``join``) and on the coarse core that follows the waves beyond its grid (``--core``, ``--states``, ``--hidden``, from ``finer.py forecasts``, ``states`` and
``hidden``). Then both grids are run for a day from ERA5 of every date: one day at T42 for each, 3 to 4 s on four cores. The analysis has to have the waves up to T42: two thirds of the gain is theirs.
With ``--days 2`` the finer grid goes on for a day: from what the learnt equation expects of the seen waves after the first (P + N(x) and the addition, without chance) and its own forecast of the rest.
What the operator makes of the later days is believed as far as ``--later`` says.
With ``--yesterday 800`` the error that the learnt equation made on the day before the start, which is known by then, is added after the first day too, as far as the errors of the last 800 days
before ``--until`` were found again on the day after (turn 67).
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
from ncore.chaos.finer import FirstDay, fine_days, goes_on, season  # noqa: E402
from ncore.chaos.models.earth import Earth, EarthParams, load  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
from finer import FINE, Blocks, twin  # noqa: E402


def began(pairs, row, days):
    """Where the forecasts of ``days`` began: what came at the end of the day before, NaN where the pairs do not hold that day."""
    X, R = pairs["X"], pairs["R"]
    return np.stack([X[row[d - 1]] + R[row[d - 1]] if d - 1 in row else np.full(X.shape[1], np.nan, np.float32) for d in days])


def learn(a, say):
    """The operator, and the error left on the days of the pairs, by their ordinals."""
    data, meta = load(a.data)
    m = Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), data["zs"])
    m.alike = True
    m.hold(a.hidden)
    pairs, core, fine = np.load(a.pairs), np.load(a.core), np.load(a.fine)
    at, ap, af = ({int(d): i for i, d in enumerate(v)} for v in (pairs["idx"], core["idx"], fine["rows"]))
    first, until = (dt.date.fromisoformat(v).toordinal() for v in (a.bank, a.until))
    days = np.array(sorted(d for d in set(at) & set(ap) & set(af) if first + d < until))
    i = np.array([at[d] for d in days])
    X, R, context = (pairs[k][i] for k in ("X", "R", "context"))
    usual, mean, *_ = Residual.load(a.errors).parts(X, R, context, m, began(pairs, at, days))
    told = FirstDay(m.zonal, m.weight, m.wavenumber)
    share = told.fit(fine["after"][[af[d] for d in days]] - core["X"][[ap[d] for d in days]], R - np.asarray(usual) - np.asarray(mean), context)
    say(f"{len(days)} days; of the energy of the error left it foretells {100 * share[0]:.1f} % (days learnt from, by folds), {100 * share[1]:.1f} % (looked at)")
    return told


def learn_to_go_on(a, say):
    """How much of yesterday's error is found again today: one number for every variable and wavenumber."""
    data, meta = load(a.data)
    m = Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), data["zs"])
    m.alike = True
    m.hold(a.hidden)
    pairs, until = np.load(a.pairs), dt.date.fromisoformat(a.until).toordinal() - dt.date.fromisoformat(a.bank).toordinal()
    row = {int(d): i for i, d in enumerate(pairs["idx"])}
    days = np.array(sorted(d for d in row if d < until and d - 1 in row))[-a.yesterday:]
    use = np.unique(np.concatenate([days, days - 1]))
    X, R, context = (pairs[k][np.array([row[d] for d in use])] for k in ("X", "R", "context"))
    errors, left, start = Residual.load(a.errors), np.empty_like(R), began(pairs, row, use)
    for s in np.array_split(np.arange(len(use)), max(1, len(use) // 200)):
        usual, mean, *_ = errors.parts(X[s], R[s], context[s], m, start[s])
        left[s] = R[s] - np.asarray(usual) - np.asarray(mean)
    now, before = np.searchsorted(use, days), np.searchsorted(use, days - 1)
    l, part = np.asarray(m.wavenumber), np.asarray(m.part)
    kind = part // (part.max() // 3)  # vorticity, divergence, temperature, surface pressure
    share = goes_on(left[before], left[now], m.weight, kind * (l.max() + 1) + l)
    say(f"{len(days)} days with the day before them; of the error of temperature goes on, by wavenumber:", np.round([share[(kind == 2) & (l == n)][0] for n in range(1, l.max() + 1)], 2))
    return share


def numbers(coarse, fine):
    """Where the finer model keeps the numbers of the coarse one."""
    key = lambda m: list(zip(np.asarray(m.part).tolist(), np.asarray(m.zonal).tolist(), np.asarray(m.wavenumber).tolist()))  # noqa: E731
    where = {k: i for i, k in enumerate(key(fine))}
    return np.array([where[k] for k in key(coarse)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("errors", "data", "hidden", "states", "core", "pairs", "fine", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--until", default="2018-01-01", help="the first day that is not learnt from")
    ap.add_argument("--bank", default="2010-01-02", help="the day of number 0 in the files of pairs")
    ap.add_argument("--first", default="2018-01-01")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--days", type=int, default=1, help="how many days of a forecast the finer grid is run for")
    ap.add_argument("--later", type=float, nargs="*", default=[1.0], help="how far the additions of the second day, the third, .. are believed (the last number for all that follow)")
    ap.add_argument("--yesterday", type=int, default=0, help="adds what goes on of yesterday's error, learnt from so many days")
    ap.add_argument("--drain", type=float, default=0.7)
    ap.add_argument("--url", default=FINE)
    ap.add_argument("--cache", default="data/era5_fine")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    told = learn(a, say)
    share = learn_to_go_on(a, say) if a.yesterday else None

    era = Blocks(a.url, a.cache)
    two = twin(era)
    low, start = two.low, era.s.t0.date().toordinal()
    low.hold(a.hidden)
    low.follow("T31", a.drain)
    days = dt.date.fromisoformat(a.first).toordinal() + a.every * np.arange(a.count)
    begun = fine_days(a.states, days)[1]
    errors = Residual.load(a.errors)
    high, march = two.high, lambda v, c: low.flat(low.resolved(low.march(low.beyond.unflat(v), EarthParams(context=c), None, low.substeps)))
    in_high, in_beyond, numbers_low = numbers(low, high), numbers(low.beyond, high), numbers(low, low.beyond)
    finer = jax.jit(lambda v: high.flat(high.step(high.unflat(v), two.p)))
    analysis = jax.jit(lambda g: high.flat(high.from_data(g)))
    coarse, hourly = jax.jit(march), jax.jit(lambda v, c: march(v, c))
    if a.days > 1 or a.yesterday:  # the learnt equation's own day, the physics of the hour in it
        low.interrupted = errors.hourly
        hourly(jnp.asarray(begun[0]), jnp.asarray(season(days[:1])[0]))
        low.interrupted = None
    add = np.zeros((len(days), a.days, len(low.weight)), np.float32)
    for n, (day, g) in enumerate(era.each((days - start) // era.days)):
        x, y = np.array(analysis({k: jnp.asarray(v[days[n] - day]) for k, v in g.items()})), begun[n]
        for h in range(a.days):
            context = season(days[n:n + 1] + h)
            after = np.array(finer(jnp.asarray(x)))
            d = after[in_high] - np.asarray(coarse(jnp.asarray(y), jnp.asarray(context[0])))
            add[n, h] = told(d[None], context)[0] * (1.0 if h == 0 else a.later[min(h - 1, len(a.later) - 1)])
            if h + 1 < a.days:
                X = np.asarray(hourly(jnp.asarray(y), jnp.asarray(context[0])))[None]
                usual, mean, *_ = errors.parts(X, np.zeros_like(X), context, low, y[None][:, numbers_low])
                after[in_high] = X[0] + np.asarray(usual)[0] + np.asarray(mean)[0] + add[n, h]
                x, y = after, after[in_beyond]
        if a.yesterday:
            b, i = divmod(int(days[n]) - 1 - start, era.days)
            context = season(days[n:n + 1] - 1)
            y = np.array(analysis({k: jnp.asarray(v[i]) for k, v in era.read(b).items()}))[in_beyond]
            X = np.asarray(hourly(jnp.asarray(y), jnp.asarray(context[0])))[None]
            usual, mean, *_ = errors.parts(X, np.zeros_like(X), context, low, y[None][:, numbers_low])
            add[n, 0] += share * (begun[n][numbers_low] - X[0] - np.asarray(usual)[0] - np.asarray(mean)[0])
        if n % 6 == 5:
            say(f"{n + 1} of {len(days)} dates")
    np.savez(a.out, day=days, add=add)
    say("done")


if __name__ == "__main__":
    main()
