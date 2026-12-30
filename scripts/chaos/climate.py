"""Does an equation keep the air on the attractor? Free runs for months, read as a climate beside ERA5's own days.

    python scripts/chaos/climate.py --data data/era5 --errors runs/chaos/earth_errors/errors.npz \
        --equation runs/chaos/equation_globe/equation.json --out runs/chaos/climate

A forecast is judged while it can still follow the weather. After that only its climate can be judged, and an equation may win the
first and lose the second: a term that takes energy away or makes it shows only after weeks. Runs from days that nothing was learnt
from, one state a day, the first ``--skip`` days left out. For every model ``climate.json`` holds:

    wind, heat    [l] the eddies' (m != 0) kinetic energy of the turning wind and their available energy (cp T^2 / 2 T_ref) by total
                  wavenumber, mass-weighted, m^2/s^2; "zonal": the same of the zonal mean, in one number
    u             [layer, latitude] the zonal wind, m/s, mean over time and longitude
    region        the reward of the attractor's region for every part of the reward (1: as ERA5's own days)
    alive         the share of the runs that end as finite numbers in the bounds of the air

``ERA5`` is read from the same days of the year in the same way.
"""
import argparse
import copy
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import spherical_harmonic

from ncore.chaos import attractor as A
from ncore.chaos import equation as Q
from ncore.chaos import tasks
from ncore.chaos.attractor import blocks_of
from ncore.chaos.env import CorrectionEnv
from ncore.chaos.generate import Generator
from ncore.chaos.models.earth import GlobeOps
from ncore.chaos.spread import spread


def read(gen, flat):
    """The climate of the days ``flat`` ``[D, N]`` (states as ``Earth.flat`` gives them)."""
    K, l, m = len(gen.sigma), gen.wavenumber, np.tile(gen.mode_of, 3 * len(gen.sigma) + 1)
    e = ((np.asarray(flat, np.float64) * gen.weight) ** 2).mean(0)
    out = {}
    for name, of in (("wind", gen.part < K), ("heat", (gen.part >= 2 * K) & (gen.part < 3 * K))):
        out[name] = [float(e[of & (m != 0) & (l == i)].sum()) for i in range(1, int(l.max()) + 1)]
        out[name + "_zonal"] = float(e[of & (m == 0) & (l > 0)].sum())
    x = gen.unflat(jnp.asarray(np.asarray(flat, np.float64).mean(0), jnp.float32))
    u, _ = spherical_harmonic.vor_div_to_uv_nodal(gen.coords.horizontal, x.vorticity, x.divergence)
    out["u"] = (np.asarray(u).mean(1) / gen.ms).round(2).tolist()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--errors", required=True)
    ap.add_argument("--equation", help="equation.json of the search on the globe")
    ap.add_argument("--law", help='name=strength+name=strength, in the place of --equation, e.g. "z:renew.2=1.19"')
    ap.add_argument("--given", nargs="+", choices=("season", "physics"), default=["season"], help="what stands beside the primitive equations: P, P + N(x)")
    ap.add_argument("--what", nargs="+", choices=("given", "law", "flow"), default=["given", "law", "flow"])
    ap.add_argument("--depth", type=float, nargs=2, default=(0.0, 0.0), metavar=("z", "T"))
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--kin", action="store_true")
    ap.add_argument("--waves", type=float)
    ap.add_argument("--grow", type=float, help="random stresses grow as this power of the flow's own (WithEquation.settled)")
    ap.add_argument("--unseen", metavar="FILE", help="for a law with z:beyond.kept: the waves beyond the grid on days of the attractor (scripts/chaos/finer.py hidden)")
    ap.add_argument("--beyond", metavar="GRID", default="T31", help="the grid of the term z:beyond")
    ap.add_argument("--kept", type=float, default=0.77, help="with --unseen: the flow matching model keeps this share of the waves at the edge of the grid from day to day (Earth.renew)")
    ap.add_argument("--starts", type=int, default=6)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--skip", type=int, default=30)
    ap.add_argument("--share", type=float, default=0.8, help="the first part of the days, which was learnt from: the runs begin after it")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0, out = time.time(), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    task = tasks.make("earth", data=a.data, residual=a.errors)
    gen, p, att = task.model, task.p_model, A.sized(task.attractor)
    n, T = att.track.shape[0], a.days
    starts = np.linspace(int(a.share * n) + 2, n - T - 2, a.starts).astype(int)
    if a.law:
        law = {k: float(v) for k, v in (q.split("=") for q in a.law.split("+"))}
    elif a.equation:
        law = Q.recorded(json.load(open(a.equation)))
    else:
        law = {}
    say(f"{a.starts} runs of {T} days from {starts.tolist()}; the term: {law}")

    models = {}
    for given in a.given:
        core = copy.copy(gen)
        core.residual, core.given, core.physics = None, gen.residual, given == "physics"
        if a.unseen:
            core.hold(a.unseen)
        terms = tuple(v for v in Q.vocabulary(("z", "T"), second=False, births=True) if v.name in law) or Q.vocabulary(("z",), second=False)[:1]
        eq = Q.WithEquation(core, GlobeOps(core, a.every), terms, a.tau * core.day, a.every)
        eq.ops.births(a.depth, a.balanced, a.kin, a.waves, lambda: (jax.tree.map(lambda v: v[: starts[0] - 2], att.states), att.context[: starts[0] - 2]))
        if a.grow is not None:
            eq = eq.settled(jax.tree.map(lambda v: v[np.linspace(1, starts[0] - 3, 192).astype(int)], att.states), a.grow)
        P = "P" if given == "season" else "P + N(x)"
        if "given" in a.what:
            models[P] = (eq, np.zeros(len(terms), np.float32))
        if "law" in a.what and law:
            c = np.array([law[v.name] for v in terms], np.float32)
            models[P + " + eps(t) C"] = (eq.following(a.beyond) if law.get("z:beyond", 0.0) > 0.0 else eq, c)
    if "flow" in a.what:
        hidden = bool(a.unseen and gen.residual.follow)  # its errors were learnt from days that began with their own waves beyond the grid
        if hidden:
            gen.hold(a.unseen)
            gen.follow(gen.residual.follow, gen.residual.drain)
        models["flow matching model"] = (Generator(gen, a.kept if hidden else None), np.zeros(gen.n_terms, np.float32))

    env, flat = CorrectionEnv(gen, p), jax.jit(jax.vmap(gen.flat))
    own = np.stack([np.asarray(flat(jax.tree.map(lambda v: v[i + 1:i + T + 1], att.states))) for i in starts])  # noqa: B023
    kept = out / "climate.json"
    res = json.load(open(kept)) if kept.exists() else {}
    res["args"], res["starts"] = vars(a), starts.tolist()
    res["ERA5"] = read(gen, own[:, a.skip:].reshape(-1, own.shape[-1]))
    limit = 5.0 * np.sqrt(((own * gen.weight) ** 2).sum(-1).mean())
    pairs = None
    for name, (model, c) in models.items():
        paired = isinstance(model, Q.WithEquation)
        if paired and pairs is None:  # the same for all of them
            pairs = model.pairs(att.states, gen.day)

        def one(s, i, k):
            y = model.step(s, p._replace(context=att.context[i]), c, k)  # noqa: B023
            return y, gen.flat(y.x), env._blocks(att, y.x, None, s.x, i + 1)[1]  # noqa: B023

        day = spread(jax.vmap(one))
        s = jax.tree.map(lambda v: v[starts], pairs if paired else att.states)
        s = jax.vmap(model.wake)(jax.random.split(jax.random.key(2), len(starts)), s)
        ema, F, key, reg = {b: att.ema[b][starts] for b in blocks_of(att)}, [], jax.random.key(1), []
        for t in range(T):
            key, k = jax.random.split(key)
            s, f, b = day(s, jnp.asarray(starts + t), jax.random.split(k, len(starts)))
            F.append(np.asarray(f))
            ema = {q: ema[q] + (b[q] - ema[q]) / 8.0 for q in b}
            reg.append([np.asarray(jax.vmap(lambda e: A.region(att, q, e)[0])(ema[q])) for q in blocks_of(att)])  # noqa: B023
        F = np.stack(F, 1)  # [S, T, N]
        size = np.sqrt(((np.where(np.isfinite(F), F, 1e9) * gen.weight) ** 2).sum(-1))
        ok = (size < limit).all(1)
        slug = "".join(q if q.isalnum() else "_" for q in name)
        np.savez_compressed(out / f"states_{slug}.npz", starts=starts, flat=F.astype(np.float32))  # to be read again if the reading changes
        res[name] = {**(read(gen, F[ok, a.skip:].reshape(-1, F.shape[-1])) if ok.any() else {}), "alive": float(ok.mean()),
                     "region": dict(zip(blocks_of(att), np.array(reg)[a.skip:, :, ok].mean((0, 2)).round(3).tolist())) if ok.any() else {}}
        json.dump(res, open(kept, "w"), indent=1)
        r = res[name]
        if ok.any():
            by = lambda q: [round(sum(r[q][i - 1] for i in b) / sum(res["ERA5"][q][i - 1] for i in b), 2) for b in (range(1, 5), range(5, 11), range(11, 21))]  # noqa: E731, B023
            say(f"{name}: alive {ok.mean():.2f}; energy of the eddies beside ERA5's (l 1-4, 5-10, 11-20): wind {by('wind')}, heat {by('heat')}; regions {r['region']}")
        else:
            say(f"{name}: no run lived")


if __name__ == "__main__":
    main()
