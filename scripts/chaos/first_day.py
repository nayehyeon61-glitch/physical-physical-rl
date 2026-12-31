"""What the first day on a finer grid adds to forecasts of the coarse equation (``ncore.chaos.finer.FirstDay``, turn 64 of docs/chaos_loop.md).

    python scripts/chaos/first_day.py --errors runs/chaos/earth_errors/errors.npz --data data/era5 --hidden data/hidden.npz --states data/states31 --core data/pairs31.npz \\
        --pairs data/pairs_hourly.npz --fine data/finer.npz --first 2018-01-01 --every 20 --count 36 --out data/first_day.npz
    python scripts/chaos/weatherbench.py ours .. --first-day data/first_day.npz

Learnt from the days before ``--until``: the error left by the learnt physics (``--errors`` on the ``--pairs`` it was learnt from) from the difference between a day of the primitive equations on T42
(``--fine``, from ``finer.py days`` and ``join``) and on the coarse core that follows the waves beyond its grid (``--core``, ``--states``, ``--hidden``, from ``finer.py forecasts``, ``states`` and
``hidden``). Then both grids are run for a day from ERA5 of every date: one day at T42 for each, 3 to 4 s on four cores. The analysis has to have the waves up to T42: two thirds of the gain is theirs.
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
from ncore.chaos.finer import FirstDay, fine_days, season  # noqa: E402
from ncore.chaos.models.earth import Earth, EarthParams, load  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
from finer import FINE, Blocks, twin  # noqa: E402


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
    usual, mean, *_ = Residual.load(a.errors).parts(X, R, context, m)
    told = FirstDay(m.zonal, m.weight, m.wavenumber)
    share = told.fit(fine["after"][[af[d] for d in days]] - core["X"][[ap[d] for d in days]], R - np.asarray(usual) - np.asarray(mean), context)
    say(f"{len(days)} days; of the energy of the error left it foretells {100 * share[0]:.1f} % (days learnt from, by folds), {100 * share[1]:.1f} % (looked at)")
    return told


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("errors", "data", "hidden", "states", "core", "pairs", "fine", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--until", default="2018-01-01", help="the first day that is not learnt from")
    ap.add_argument("--bank", default="2010-01-02", help="the day of number 0 in the files of pairs")
    ap.add_argument("--first", default="2018-01-01")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--drain", type=float, default=0.7)
    ap.add_argument("--url", default=FINE)
    ap.add_argument("--cache", default="data/era5_fine")
    a = ap.parse_args()
    t0 = time.time()
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    told = learn(a, say)

    era = Blocks(a.url, a.cache)
    two = twin(era)
    low, start = two.low, era.s.t0.date().toordinal()
    low.hold(a.hidden)
    low.follow("T31", a.drain)
    days = dt.date.fromisoformat(a.first).toordinal() + a.every * np.arange(a.count)
    begun, context = fine_days(a.states, days)[1], season(days)
    coarse = jax.jit(lambda v, c: low.flat(low.resolved(low.march(low.beyond.unflat(v), EarthParams(context=c), None, low.substeps))))
    finer = jax.jit(lambda g: low.flat(two.seen(two.high.step(two.high.from_data(g), two.p))))
    d = np.zeros((len(days), len(low.weight)), np.float32)
    for n, (day, g) in enumerate(era.each((days - start) // era.days)):
        d[n] = finer({k: jnp.asarray(v[days[n] - day]) for k, v in g.items()}) - coarse(jnp.asarray(begun[n]), jnp.asarray(context[n]))
        if n % 6 == 5:
            say(f"{n + 1} of {len(days)} dates")
    np.savez(a.out, day=days, add=told(d, context).astype(np.float32))
    say("done")


if __name__ == "__main__":
    main()
