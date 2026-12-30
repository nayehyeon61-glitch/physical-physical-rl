"""Learn the strengths of an equation of the chaos by a population of actors that is one ensemble (``ncore.chaos.population``), alone and led by the attractor.

    CORES=4 python scripts/chaos/population.py globe --given physics --data /data/era5 --errors ERRORS --out OUT --every 4 --tau 5 --horizon 6 --waves 40 \\
        --law "z:birth.all=0.16+z:birth.4=0.757+z:die.8=1.4+z:born.hold=0.667+..+z:own.physics=0.5+z:own.chaos=0.2" --led no yes

The attractor's density from the starts of the learning years is made as in ``find_equation.py`` (and read again from --out). For the guide a few states on the free
paths of the generating model are taken and one day is run from each with every term. What was learnt is judged with ``find_equation.py --only-test``.
"""
import json
import pathlib
import sys
import time

import jax
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import find_equation as search  # noqa: E402

from ncore.chaos import generate  # noqa: E402
from ncore.chaos import population as P  # noqa: E402
from ncore.chaos.models.earth import TRACK_BANDS  # noqa: E402


def groups_of(model, bands):
    """A group for every variable at every range of total wavenumbers of its eddies, and one for its zonal mean; -1 for the rest."""
    K, l, zonal = len(model.sigma), np.asarray(model.wavenumber), np.asarray(model.zonal) == 0
    kind = np.where(model.part < K, 0, np.where(model.part < 2 * K, 1, np.where(model.part < 3 * K, 2, 3)))
    out = np.where(zonal & (l > 0) & (l <= bands[-1][1]), 0, -1)
    for i, (lo, hi) in enumerate(bands):
        out[~zonal & (l >= lo) & (l <= hi)] = i + 1
    return np.where(out < 0, -1, kind * (len(bands) + 1) + out)


def main():
    ap = search.options()
    ap.add_argument("--law", required=True, help="the equation, with the strengths to begin from")
    ap.add_argument("--led", nargs="+", default=["no", "yes"], choices=("no", "yes"), help="whether the attractor leads half of the actors; both: one after the other")
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--least", type=float, default=0.15, help="the smallest spread that is there to explore")
    ap.add_argument("--imitation", type=float, default=0.7, help="the share of the attractor's density in the reward; the rest is the truth's own path")
    ap.add_argument("--guide-starts", type=int, default=12)
    ap.add_argument("--guide-days", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    a = search.parsed(ap)
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    pb, truth, _, gen = search.globe(a, say)
    eq, names, index = pb.eq, pb.eq.term_names, {n: i for i, n in enumerate(pb.eq.term_names)}
    law = search.law_of(a.law, index, pb.fit)
    on = [i for i in np.flatnonzero(law) if eq.terms[i].kind != "born"]
    say("begins at", {names[i]: round(float(law[i]), 4) for i in np.flatnonzero(law)}, "and learns", [names[i] for i in on])
    record, guide = dict(args={k: v for k, v in vars(a).items()}, on=[names[i] for i in on]), None
    if "yes" in a.led:
        f = out / "day.npz"
        if not f.exists():
            first = np.linspace(12, int(a.share * len(truth.track)) - max(a.guide_days) - 2, a.guide_starts).astype(int)
            states, rows = P.paths(generate.Generator(gen), pb.p, truth._replace(states=truth.states.x), first, a.guide_days, jax.random.key(21))
            every = [i for i in range(eq.n_terms) if eq.terms[i].kind in ("birth", "die") and law[i]]
            day = P.one_day(eq, gen, pb.p, truth, states, rows, every, np.where([t.kind == "born" for t in eq.terms], law, 0.0), jax.random.key(22), groups_of(eq.model, [(lo, min(hi, eq.model.scales.held)) for lo, hi in TRACK_BANDS]))
            np.savez(f, **day._asdict())
        day = P.Day(**{k: v for k, v in np.load(f).items()})
        guide = P.Guide(day, on, names)
        begun = np.log(law[on])
        best = guide.follow(begun)
        say(f"the guide: {day.gram.shape[0]} states on the attractor's own paths; a day of the equation is worse than one of the attractor by {float(guide.excess(begun).mean()):.3f} at the beginning,"
            f" {float(guide.excess(best).mean()):.3f} where the guide leads: {np.exp(best).round(3).tolist()}")
        record["guide"] = dict(strengths=np.exp(best).round(4).tolist(), begins=np.asarray(guide.excess(begun)).round(4).tolist(), ends=np.asarray(guide.excess(best)).round(4).tolist())
    run = P.runner(eq, pb.p, pb.att, a.members, a.horizon, tuple(m for m in a.marks if m < a.horizon), a.imitation, a.batch)
    for led in a.led:
        c, record[led] = P.learn(run, law, on, np.asarray(pb.learn), np.random.default_rng(a.seed), a.generations, a.episodes, a.members, a.sigma, a.least,
                                 guide=guide if led == "yes" else None, legal=eq.legal, key=jax.random.key(a.seed), say=say)
        text = "+".join(f"{names[i]}={c[i]:.4g}" for i in np.flatnonzero(c))
        say(f"{'led by the attractor' if led == 'yes' else 'alone'}: {text}")
        record[f"law_{led}"] = text
        json.dump(record, open(out / "population.json", "w"), indent=1)


if __name__ == "__main__":
    main()
