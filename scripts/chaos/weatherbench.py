"""WeatherBench 2's scores for what was found, beside the published forecasts of the same days.

    python scripts/chaos/weatherbench.py published --out runs/chaos/weatherbench2/2020
    python scripts/chaos/weatherbench.py weather --data data/era5 --weather data/weather
    python scripts/chaos/weatherbench.py ours --out runs/chaos/weatherbench2/2020 --data data/era5 --starts-data data/era5_2020 --weather data/weather \\
        --errors runs/chaos/earth_errors/errors.npz --equation runs/chaos/equation_globe/equation.json
    python scripts/chaos/weatherbench.py table --out runs/chaos/weatherbench2/2020

``published`` reads the truth (ERA5), its climatology of 1990-2019 and the forecasts of the public store on the dates, and scores
ECMWF's high-resolution run (HRES), its ensemble (IFS ENS, 50 members), NeuralGCM's ensemble (50 members, 2020 only), persistence and
the climatology. ``weather`` fetches the fields that a state of our model is read as (z500, t2m, msl, 10 m wind) for the days of
``--data``, and ``ours`` runs the models of this repository from the same analyses. ``table`` prints every model's numbers and the
differences with their standard errors. All of them are scored against ERA5, as WeatherBench 2 does for the models that start from it;
ECMWF's runs start from their own analysis, which costs them something in the first day or two.

The year 2020 is WeatherBench 2's own; nothing here has learnt from it, and no choice of the loop is made by it. The loop's
turns are judged on dates of 2018-2019 (``--first 2018-01-05 --every 30``).
"""
import argparse
import concurrent.futures
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import bench  # noqa: E402
from ncore.chaos.era5 import WB2_64x32, Store  # noqa: E402

ROOT = "https://storage.googleapis.com/weatherbench2/datasets/"
STORES = {  # name: (store, first start, hours between two leads, leads in a chunk, where the members and the times stand)
    "ECMWF HRES": ("hres/2016-2022-0012-64x32_equiangular_conservative.zarr", dt.date(2016, 1, 1), 6, 1),
    "ECMWF ENS": ("ifs_ens/2018-2022-64x32_equiangular_conservative.zarr", dt.date(2018, 1, 1), 6, 1),
    "NeuralGCM ENS": ("neuralgcm_ens/2020-64x32_equiangular_conservative.zarr", dt.date(2020, 1, 1), 12, 2),
}
CLIMATE = "era5-hourly-climatology/1990-2019_6h_64x32_equiangular_conservative.zarr"


def dates(a):
    first = dt.date.fromisoformat(a.first)
    return [first + dt.timedelta(days=a.every * i) for i in range(a.count)]


def many(f, items, threads):
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        return list(ex.map(f, items))


def truth_and_climate(a, out, say):
    """``truth [E, H + 1, V, lon, lat]`` ERA5 at the leads 0..H of every date, ``climate`` of the same days, ``past [E, H + 1, V, lon, lat, N]`` the days of
    2010-2019 within ten days of it: an ensemble that knows the season and nothing else."""
    f = out / "truth.npz"
    if f.exists():
        d = np.load(f)
        return d["truth"], d["climate"], d["lat"]
    s, c = Store(WB2_64x32), Store(ROOT + CLIMATE)
    lev, clev = (s.level / 100).round().astype(int).tolist(), (c.level / 100).round().astype(int).tolist()
    D, H = dates(a), a.horizon
    truth, climate = (np.empty((len(D), H + 1, len(bench.NAMES), 64, 32), np.float32) for _ in range(2))

    def one(i):
        name, var, level, _ = bench.VARIABLES[i]
        z = c.meta[f"{var}/.zarray"]
        q = c._array(var, (0,) * len(z["shape"]))[0]  # 00 UTC: [366, (level), lon, lat]
        q = q if level is None else q[:, clev.index(level)]
        for e, d in enumerate(D):
            x = s.read(var, d, H + 1, 24, threads=4)
            truth[e, :, i] = x if level is None else x[:, lev.index(level)]
            climate[e, :, i] = q[[(d + dt.timedelta(days=h)).timetuple().tm_yday - 1 for h in range(H + 1)]]
        say(f"{name}: the truth and the climatology of {len(D)} dates")

    many(one, range(len(bench.NAMES)), 4)
    np.savez(f, truth=truth, climate=climate, lat=s.lat, dates=np.array([str(d) for d in D]))
    return truth, climate, s.lat


def record(per_date):
    """A list over the dates of lists over the leads of ``bench.measures`` as ``{measure: [E, H, V]}``."""
    return {k: np.array([[m[k] for m in row] for row in per_date], np.float64) for k in per_date[0][0]}


def published(a, out, say):
    truth, climate, lat = truth_and_climate(a, out, say)
    w, D, H = bench.area(lat), dates(a), a.horizon
    score = lambda members, e, h: bench.measures(members, truth[e, h], climate[e, h], w)  # noqa: E731
    np.savez(out / "persistence.npz", **record([[score(truth[e, :1], e, h) for h in range(1, H + 1)] for e in range(len(D))]))
    np.savez(out / "climatology.npz", **record([[score(climate[e, h][None], e, h) for h in range(1, H + 1)] for e in range(len(D))]))
    for name in a.of:
        path, first, step, per = STORES[name]
        s = Store(ROOT + path)
        lev = (s.level / 100).round().astype(int).tolist()
        have = [(i, v) for i, v in enumerate(bench.VARIABLES) if f"{v[1]}/.zarray" in s.meta]

        def one(job):
            e, h = job
            t, lead = 2 * (D[e] - first).days, 24 * h // step
            full = None
            for i, (_, var, level, _) in have:
                dims, z = s.meta[f"{var}/.zattrs"]["_ARRAY_DIMENSIONS"], s.meta[f"{var}/.zarray"]
                at = {"time": t, "prediction_timedelta": lead, "level": None if level is None else lev.index(level)}
                chunk = [at.get(d, 0) // n if d in at else 0 for d, n in zip(dims, z["chunks"])]
                x = s._array(var, tuple(chunk))
                x = x[tuple(at[d] % n if d in at else slice(None) for d, n in zip(dims, z["chunks"]))]
                x = x[None] if x.ndim == 2 else x
                full = np.full((len(x), len(bench.NAMES), 64, 32), np.nan, np.float32) if full is None else full
                full[:, i] = x
            return score(full, e, h)

        rows = many(one, [(e, h) for e in range(len(D)) for h in range(1, H + 1)], a.threads)
        np.savez(out / f"{name.replace(' ', '_')}.npz", **record([rows[e * H:(e + 1) * H] for e in range(len(D))]))
        say(f"{name}: {len(rows)} forecasts scored")


def weather(a, out, say):
    """``era_{z500,t2m,msl,u10,v10}.npy [days, lon, lat]`` of ERA5 for the days of ``--data`` (what the state's reading is learnt from)."""
    from ncore.chaos.models.earth import load
    old, meta = load(a.data)
    n, to, s = old["u"].shape[0], pathlib.Path(a.weather), Store(WB2_64x32)
    to.mkdir(parents=True, exist_ok=True)
    lev = (s.level / 100).round().astype(int).tolist()
    for name, var, level, _ in bench.VARIABLES:
        if name in ("t850", "u850", "v850"):  # these are in --data
            continue
        x = s.read(var, dt.date.fromisoformat(meta["start"]), n, 24, threads=a.threads)
        np.save(to / f"era_{name}.npy", x if level is None else x[:, lev.index(level)])
        say(f"{name}: {n} days")


def ours(a, out, say):
    """The models of this repository from the analyses of the dates, ``--members`` runs of each."""
    import copy

    import jax
    import jax.numpy as jnp

    from ncore.chaos import equation as Q
    from ncore.chaos.era5 import day_of_year
    from ncore.chaos.generate import Generator
    from ncore.chaos.models.earth import Earth, EarthParams, GlobeOps, load
    from ncore.chaos.residual import Residual
    from ncore.chaos.spread import parts, spread
    d = np.load(out / "truth.npz")
    truth, climate, lat, D, H, M = d["truth"], d["climate"], d["lat"], dates(a), a.horizon, a.members
    assert [str(v) for v in D] == d["dates"].tolist(), "the truth was read for other dates"
    w = bench.area(lat)
    (old, meta), res = load(a.data), Residual.load(a.errors)
    m = Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), old["zs"], layers=res.layers)
    m.alike = True
    angle = lambda doy: np.stack([np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)], -1).astype(np.float32)  # as ``era5.attractor_from``  # noqa: E731
    start0 = dt.date.fromisoformat(meta["start"])
    fine = None
    if res.mountains is not None and not a.fine:  # errors that were learnt over other mountains
        m.over(res.mountains)
    if a.fine:  # analyses that hold the waves beyond the grid as well, over the finer model's mountains
        from ncore.chaos.finer import fine_days, parted
        g = np.load(a.unseen)
        m._between(str(g["grid"]))
        m.over(m._lower(jnp.asarray(g["mountains"], jnp.float32)))
        m.hold(a.unseen)
        there = copy.copy(m)
        there.follow(str(g["grid"]))
        halves = jax.jit(lambda x: parted(there, x))
        there_on = lambda days: [jnp.concatenate(v) if isinstance(v[0], jax.Array) else jax.tree.map(lambda *u: jnp.concatenate(u), *v)  # noqa: E731
                                 for v in zip(*(halves(jnp.asarray(q)) for q in np.array_split(fine_days(a.fine, days)[1], max(1, len(days) // 64))))]
        fine = there_on([d.toordinal() for d in D])  # the waves that are seen, and those that are not, of every date
        if a.told:
            m.hold(a.unseen, a.told)
        elif not a.untold:
            m.begun = dict(h=fine[1], context=jnp.asarray(angle(np.array([d.timetuple().tm_yday for d in D]))))
        say(f"the hidden waves of {len(D)} dates are " + ("told by the days before" if a.told else "drawn from the attractor" if a.untold else "known"))
    # ---- the reading, on the years that the errors were learnt from
    cell = 180.0 / 64 if fine is not None else 0.0  # what the finer analyses are the means of
    read = bench.Reading(m, lat)
    broad = bench.Reading(m, lat, full=True, cell=cell) if a.column else None  # with the column of air
    wide = bench.Reading(there.beyond, lat, full=True, cell=cell) if a.column and fine is not None else None  # for the models that know the waves beyond the grid
    level = [int(round(v / 100)) for v in meta["level"]].index(850)
    era = {n: (np.load(pathlib.Path(a.weather) / f"era_{n}.npy", mmap_mode="r") if n not in ("t850", "u850", "v850") else None) for n in bench.NAMES}
    pick = lambda idx: np.stack([np.asarray(era[n][idx]) if era[n] is not None else np.asarray(old[{"t": "T", "u": "u", "v": "v"}[n[0]]][idx][:, level]) for n in bench.NAMES], 1)  # noqa: E731
    doy, cut = day_of_year(start0, old["u"].shape[0]), (dt.date(2018, 1, 1) - start0).days

    def taught(read, kept, words):
        """The reading from the file ``kept``, or learnt now and written there."""
        if kept.exists():
            read.load(kept)
            return say(words, json.load(open(kept.with_suffix(".json")))["floor"])
        idx, new = np.arange(0, cut, a.reading_every), np.arange(cut, old["u"].shape[0], 7)
        physical = jax.jit(lambda f: jax.lax.map(lambda q: read.physical(m.from_data(q)), f, batch_size=32))
        raws = lambda idx: np.concatenate([np.asarray(physical({k: jnp.asarray(np.asarray(old[k][j])) for k in ("u", "v", "T", "ps")})) for j in np.array_split(idx, max(1, len(idx) // 128))])  # noqa: E731
        if fine is not None:  # of the days that are there
            have = np.unique(np.concatenate([np.load(f)["day"] for f in pathlib.Path(a.fine).glob("block*.npz")])) - start0.toordinal()
            idx, new = have[(have >= 0) & (have < cut)][::max(1, a.reading_every // 2) if read.full is False else 1], have[(have >= cut) & (have < old["u"].shape[0])][::3]
            seen = jax.jit(lambda v: jax.lax.map(lambda q: read.physical(read.m.unflat(q)), v, batch_size=32))
            days = lambda q: fine_days(a.fine, q + start0.toordinal())[1] if read is wide else there_on(q + start0.toordinal())[0]  # noqa: E731
            raws = lambda i: np.concatenate([np.asarray(seen(jnp.asarray(days(q)))) for q in np.array_split(i, max(1, len(i) // 128))])  # noqa: E731
        read.fit(raws(idx), pick(idx), angle(doy[idx]), a.ridge if read.full else 1e-4)
        read.save(kept)
        y = np.asarray(jax.jit(jax.vmap(read.dress))(jnp.asarray(raws(new)), jnp.asarray(angle(doy[new]))))
        e = [bench.measures(y[i][None], pick(new)[i], np.zeros_like(y[i]), w)["mse"] for i in range(0, len(new), 4)]
        report = dict(floor=dict(zip(bench.NAMES, np.sqrt(np.mean(e, 0)).round(3).tolist())), days=len(idx))
        json.dump(report, open(kept.with_suffix(".json"), "w"))
        say(words, report["floor"])

    kept = pathlib.Path(a.reading or out / "reading.npz")
    ways = {"": read, "column": broad, "wide": wide}  # the readings, and the directories below OUT for their scores
    for way, words in (("", "an analysed state read as the weather has the RMSE"), ("column", "with a regression on the column"), ("wide", "and with the waves beyond the grid")):
        if ways[way] is not None:
            taught(ways[way], kept.with_name(f"{kept.stem}_{way}.npz") if way else kept, words)
    ways = [way for way, one in ways.items() if one is not None]
    unread = None  # what the reading of the finest state leaves open: (fields [J, V, lon, lat], contexts [J, 2]) on days of the years before the dates
    if wide is not None:
        days = np.unique(np.concatenate([np.load(f)["day"] for f in pathlib.Path(a.fine).glob("block*.npz")])) - start0.toordinal()
        days = days[(days >= 0) & (days < cut)][::3]
        dressed = jax.jit(lambda v, c: jax.lax.map(lambda q: wide(wide.m.unflat(q[0]), q[1]), (v, c), batch_size=32))
        left = [pick(q) - np.asarray(dressed(jnp.asarray(fine_days(a.fine, q + start0.toordinal())[1]), jnp.asarray(angle(doy[q])))) for q in np.array_split(days, max(1, len(days) // 128))]
        unread, ways = (jnp.asarray(np.concatenate(left), jnp.float32), jnp.asarray(angle(doy[days]))), ways + ["dressed"]
        say(f"what the grid does not know of the weather, from {len(days)} days:", dict(zip(bench.NAMES, np.sqrt((np.concatenate(left) ** 2 * w).mean((0, 2, 3))).round(3).tolist())))
    # ---- the states of the dates, with the slow part of the flow before them
    new, info = load(a.starts_data) if a.starts_data else (old, meta)
    first = dt.date.fromisoformat(info["start"])
    before = 15
    at = np.array([(v - first).days for v in D])
    assert at.min() >= before and at.max() < new["u"].shape[0], "the starting states do not cover the dates"
    days = np.unique((at[:, None] - np.arange(before + 1)).reshape(-1))
    f = jax.jit(lambda q: jax.lax.map(m.from_data, q, batch_size=32))
    states = f({k: jnp.asarray(np.asarray(new[k][days])) for k in ("u", "v", "T", "ps")})
    say(f"{len(days)} analysed states")

    def learnt():  # the days that the waves which stand still are learnt from
        i = np.arange(0, (dt.date(2018, 1, 1) - start0).days, 3)
        return f({k: jnp.asarray(np.asarray(old[k][i])) for k in ("u", "v", "T", "ps")}), jnp.asarray(angle(day_of_year(start0, i[-1] + 1)[i]))

    # ---- the models
    core, gen, bare, column = (copy.copy(m) for _ in range(4))
    core.residual, core.given, core.physics = None, res, False
    column.residual, column.given, column.physics = None, res, True  # P + N(x): also the errors that the state of the air foretells
    bare.residual, bare.given, bare.physics = None, None, False
    gen.residual = res
    if res.drain:  # errors that were learnt on the core without its filter belong to it
        for q in (core, column, gen):
            q.cut(res.drain, res.lives)
            if res.follow:
                q.follow(res.follow, res.drain)
    found = json.load(open(a.equation)) if a.equation else None
    law = {} if found is None else {**dict.fromkeys(found["terms"], 0.0), **Q.recorded(found)}
    terms = tuple(v for v in Q.vocabulary(("z", "T"), second=False, births=True) if v.name in law) or Q.vocabulary(("z",), second=False)[:1]
    laws = {"P + the season's errors": np.zeros(len(terms))}
    if found is not None:
        assert len(terms) == len(law), "the equation was found with another vocabulary"
        names = [v.name for v in terms]
        c = np.array([law[v] for v in names])
        if a.moving:  # the strengths of every interval of time, the last ones for the days after them
            e = found["epsilon"]["by interval"]
            c = np.repeat(c[None], H, 0)
            for v, factor in e["factor"].items():
                c[:, names.index(v)] *= np.asarray(factor)[np.searchsorted(e["marks"], np.arange(H), side="right") - 1]
        laws["P + eps(t) C (found)"] = c
        for q in a.law:  # further equations: name=term:strength,term:strength
            name, body = q.split("=")
            c = np.zeros(len(terms))
            for v in body.split(","):
                n, s = v.rsplit(":", 1)
                c[names.index(n)] = float(s)
            laws[name] = c
    order = np.searchsorted(days, at[:, None] - np.arange(before + 1)[::-1])  # [E, before + 1] in order of time
    yesterday = None  # what the day before every date has brought that nothing had foretold
    if a.yesterday:
        yesterday = jnp.asarray(res.yesterday(core, EarthParams(), states, angle(np.array([(first + dt.timedelta(days=int(v))).timetuple().tm_yday - 1 for v in days])), order[:, -1]), jnp.float32)
    begun = None  # what a finer grid's first days add to every date's
    if a.first_day:
        g = np.load(a.first_day)
        row = {int(v): i for i, v in enumerate(g["day"])}
        begun = g["add"][[row[v.toordinal()] for v in D]]  # [E, days, D]
        begun = jnp.asarray(np.concatenate([begun, np.zeros((len(D), H, begun.shape[-1]))], 1)[:, :H], jnp.float32)
    small = None  # what a finer grid's small waves foretell of that which the grid cannot hold, and how much of the chance this leaves
    if a.small:
        g = np.load(a.small)
        row = {int(v): i for i, v in enumerate(g["day"])}
        K = g["add"].shape[1]
        add = np.concatenate([g["add"][[row[v.toordinal()] for v in D]], np.zeros((len(D), H) + g["add"].shape[2:])], 1)[:, :H]
        small = jnp.asarray(add, jnp.float32), jnp.asarray(np.concatenate([g["left"], np.ones((H, g["left"].shape[1]))])[:H], jnp.float32)
        say(f"the small waves of the first {K} days; of the chance is left on the first:", dict(zip(bench.NAMES, g["left"][0].round(2).tolist())))
    year = angle(np.array([[(v + dt.timedelta(days=h)).timetuple().tm_yday - 1 for h in range(H + 1)] for v in D]))
    eps = float(a.eps)

    kept = lambda name: out / f"{name.replace(' ', '_').replace('/', '_')}.npz"  # noqa: E731

    def score(name, run, *c):  # the forecasts are [E, M, H, ways, V, lon, lat]
        if a.new and kept(name).exists():
            return
        t = time.time()
        y = run(*c)
        for i, way in reversed(list(enumerate(ways))):  # the first one last: its file says that all is done
            (out / way).mkdir(exist_ok=True)
            np.savez(out / way / kept(name).name, **record([[bench.measures(y[e, :, h, i], truth[e, h + 1], climate[e, h + 1], w) for h in range(H)] for e in range(len(D))]))
        say(f"{name}: {len(D)} dates x {M} members x {H} days in {time.time() - t:.0f}s")

    def forecasts(model, step, wake=None, follow=False):
        """``step(pair, params, key, c)``: all the members from all the dates. ``wake``: gives the pairs what the draws of the step remember. ``follow``: for equations with the term beyond."""
        of = (found or {}).get("args", {})
        eq = Q.WithEquation(model, GlobeOps(model, a.steps), terms, a.tau * model.day, a.steps)
        eq.ops.births(a.depth or of.get("depth", (0.0, 0.0)), a.balanced or bool(of.get("balanced")), a.kin or bool(of.get("kin")), of.get("waves") if a.waves is None else a.waves, learnt)
        grow = of.get("grow") if a.grow is None else a.grow
        if grow is not None:
            eq = eq.settled(jax.tree.map(lambda v: v[::5], learnt()[0]), grow)
        slow = jax.jit(jax.vmap(lambda i: jax.tree.map(lambda v: v[-1], eq.pairs(jax.tree.map(lambda v: v[i], states), model.day))))(jnp.asarray(order))
        if fine is not None:
            slow = slow._replace(x=jax.vmap(m.unflat)(fine[0]))
        if follow:
            eq = eq.following(a.beyond)
        if yesterday is not None:
            slow, eq.lasts = slow._replace(last=yesterday), res.memory
        P0 = EarthParams()

        def one(q, c):
            e, k = q
            pair = eq.perturb(jax.random.fold_in(k, 0), jax.tree.map(lambda v: v[e], slow), eps)
            if wake is not None:
                pair = wake(jax.random.fold_in(k, 10**7), pair)

            def go(s, h, c=c):
                c = c[h] if c.ndim == 2 else c
                s = step(eq, s, P0._replace(context=jnp.asarray(year)[e, h]), jax.random.fold_in(k, h + 1), c)
                if begun is not None:
                    s = s._replace(x=m.unflat(m.flat(s.x) + begun[e, h]))
                at = jnp.asarray(year)[e, h + 1]
                own = [q(s.x, at) for q in (read, broad) if q is not None]
                if wide is not None and (follow or wake is not None) and isinstance(s.hidden, tuple):  # the waves beyond the grid are there to be read, renewed by chance as the next step does it
                    hidden = there.renew(jax.random.fold_in(k, 10**8 + h), s.hidden[1], jnp.clip(c[eq.kept], 0.0, 1.0) if follow else a.kept, P0._replace(context=at))
                    own.append(wide(jax.tree.map(jnp.add, there.lift(s.x), hidden), at))
                    near = jnp.argsort(((unread[1] - at) ** 2).sum(-1))[jax.random.randint(jax.random.fold_in(k, 10**9 + h), (), 0, 60)]  # one of the days of the same time of the year
                    own.append(own[-1] + unread[0][near] if small is None else own[-1] + small[0][e, h] + small[1][h][:, None, None] * unread[0][near])
                elif wide is not None:
                    own += [own[-1]] * 2
                return s, jnp.stack(own)

            return jax.lax.scan(go, pair, jnp.arange(H))[1]

        N, each = len(D) * M, max(1, a.batch // parts())
        run = spread(lambda e, k, c: jax.lax.map(lambda q: one(q[:2], q[2]), (e, k, c), batch_size=each))
        who = jnp.repeat(jnp.arange(len(D)), M), jax.random.split(jax.random.key(a.seed), N)
        return lambda c: np.asarray(run(*who, jnp.repeat(jnp.asarray(c, jnp.float32)[None], N, 0))).reshape((len(D), M, H, len(ways), len(bench.NAMES), 64, 32))

    beyond = next((i for i, v in enumerate(terms) if v.name == "z:beyond"), None)
    for what, model in (("law", core), ("physics", column)):
        if what in a.what:
            runs = {}
            for name, c in laws.items():
                side = beyond is not None and bool(np.all(c[..., beyond] > 0))
                if side not in runs:
                    runs[side] = forecasts(model, lambda eq, s, p, k, c: eq.step(s, p, c, k), follow=side)
                score(name if what == "law" else name.replace("the season's errors", "N(x)").replace("P + eps", "P + N(x) + eps"), runs[side], c)
    if "flow" in a.what:
        flow = Generator(gen, a.kept if fine is not None and res.follow else None)
        score("flow matching model", forecasts(gen, lambda eq, s, p, k, c: flow.step(s, p, jnp.zeros(gen.n_terms), k), flow.wake), np.zeros(len(terms)))
    if "bare" in a.what:
        score("P alone (dry core)", forecasts(bare, lambda eq, s, p, k, c: eq.step(s, p, c, k)), np.zeros(len(terms)))


ORDER = ("climatology", "persistence", "P_alone_(dry_core)", "P_+_the_season's_errors", "P_+_eps(t)_C_(found)", "P_+_N(x)", "P_+_N(x)_+_eps(t)_C_(found)", "flow_matching_model", "NeuralGCM_ENS", "ECMWF_HRES", "ECMWF_ENS")


def table(a, out, say):
    rec = {f.stem: dict(np.load(f)) for f in sorted(out.glob("*.npz")) if f.stem not in ("truth", "reading")}
    names = [n for n in ORDER if n in rec] + [n for n in rec if n not in ORDER]
    head = {n: bench.headline(rec[n]) for n in names}
    leads = [d for d in (1, 3, 5, 7, 10) if d <= a.horizon]
    for key, digits in (("rmse", 2), ("rmse_many", 2), ("acc", 3), ("crps", 2), ("spread", 2)):
        for i, v in enumerate(bench.VARIABLES):
            print(f"\n{key} {v[0]}" + (f" ({v[3]})" if key in ("rmse", "rmse_many", "crps") else "") + "   day " + " ".join(f"{d:>8d}" for d in leads))
            for n in names:
                x = head[n][key][:, i]
                if np.isfinite(x).any() and not (key == "spread" and x.max() == 0):
                    print(f"  {n:34s}" + " ".join(f"{x[d - 1]:8.{digits}f}" for d in leads))
    base = a.beside
    if base in rec:
        for key in ("mse", "crps"):
            print(f"\n{'RMSE' if key == 'mse' else 'CRPS'} beside {base}, per cent +- standard error over the dates")
            for n in names:
                if n != base:
                    d, s = bench.beside(rec[n], rec[base], key)
                    print(f"  {n:34s}", {v: " ".join(f"{d[h - 1, i]:+.1f}+-{s[h - 1, i]:.1f}" for h in leads) for i, v in enumerate(bench.NAMES) if v in ("z500", "t850", "u850", "t2m")})
    json.dump({n: {k: np.where(np.isfinite(v), v, -999).round(4).tolist() for k, v in head[n].items()} for n in names} | {"variables": list(bench.NAMES), "leads": list(range(1, a.horizon + 1))},
              open(out / "scores.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("do", choices=("published", "weather", "ours", "table"))
    ap.add_argument("--out", default="runs/chaos/weatherbench2/2020")
    ap.add_argument("--first", default="2020-01-04", help="the first date (00 UTC)")
    ap.add_argument("--every", type=int, default=15, help="days between two dates")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--of", nargs="*", default=list(STORES), help="published: which forecasts")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--data", help="ours: ERA5 of the learning years (scripts/chaos/era5_fetch.py)")
    ap.add_argument("--starts-data", help="ours: ERA5 of the dates and the 15 days before them, if they are not in --data")
    ap.add_argument("--fine", metavar="DIR", help="ours: ERA5's days with the waves beyond the grid (scripts/chaos/finer.py states), the dates and days to learn the reading from; an equation with "
                    "beyond.kept then begins with the hidden waves that were there")
    ap.add_argument("--untold", action="store_true", help="ours, with --fine: no forecast is told the waves beyond the grid of its date: it begins with those of a day of the attractor at that time of the year")
    ap.add_argument("--told", metavar="FILE", help="ours, with --fine: the forecasts begin with the waves beyond the grid of this file, those that the seen waves of the days before tell of "
                    "(scripts/chaos/finer.py past)")
    ap.add_argument("--unseen", metavar="FILE", help="ours, with --fine: the waves beyond the grid on days of the attractor, and their mountains (scripts/chaos/finer.py hidden)")
    ap.add_argument("--beyond", metavar="GRID", default="T31", help="ours: the grid of the term beyond")
    ap.add_argument("--column", action="store_true", help="ours: read the forecasts in other ways too: every variable with a regression on its column of air "
                    "(scores in OUT/column), and with --fine also with the waves beyond the grid that a model carries (OUT/wide), and with these and, member by member, what the grid does not know of the weather (OUT/dressed)")
    ap.add_argument("--ridge", type=float, default=0.001, help="ours, with --column: how strongly the regressors are held back")
    ap.add_argument("--kept", type=float, default=0.77, help="ours, with --fine: the flow matching model keeps this share of the waves at the edge of the grid from day to day (Earth.renew)")
    ap.add_argument("--weather", help="ours: directory with era_{z500,t2m,msl,u10,v10}.npy for the days of --data, to learn the reading")
    ap.add_argument("--reading", help="ours: where the reading is kept")
    ap.add_argument("--reading-every", type=int, default=3)
    ap.add_argument("--errors", help="ours: the model's errors of a day (scripts/chaos/learn_errors.py)")
    ap.add_argument("--equation", help="ours: equation.json of scripts/chaos/find_equation.py globe")
    ap.add_argument("--depth", type=float, nargs=2, metavar=("z", "T"), help="ours: the depth of the random eddies (GlobeOps.eddies); if not given, that of the equation's own search")
    ap.add_argument("--balanced", action="store_true", help="ours: eddies take their balanced temperature and surface pressure along (GlobeOps.carry), also if the equation's own search did not")
    ap.add_argument("--kin", action="store_true", help="ours: newborn eddies are mixtures of the living ones (GlobeOps.born), also if the equation's own search did not")
    ap.add_argument("--law", nargs="*", default=[], help="ours: further equations, name=term:strength,term:strength")
    ap.add_argument("--what", nargs="*", default=["law", "physics", "flow", "bare"], help="ours: the equations with the season's errors given, the same with N(x) given, "
                    "the flow matching model, the dry core alone")
    ap.add_argument("--grow", type=float, help="ours: random stresses grow as this power of the flow's own (WithEquation.settled)")
    ap.add_argument("--waves", type=float, help="ours: newborn eddies are the living waves with new phases, alike at latitudes closer than this many degrees (GlobeOps.rephased)")
    ap.add_argument("--yesterday", action="store_true", help="ours: every forecast begins with the error that the day before its date has brought, as far as the errors remember (Residual.yesterday)")
    ap.add_argument("--moving", action="store_true", help="ours: the equation found with its strengths by interval of time, eps(t)")
    ap.add_argument("--small", metavar="FILE", help="ours: what small_day.py foretells of the weather that the grid cannot hold, {day [E], add [E, days, V, lon, lat], left [days, V]}; only in OUT/dressed (turn 79)")
    ap.add_argument("--first-day", metavar="FILE", help="ours: what the first day on a finer grid adds to the forecasts of the dates, {day [E] (ordinals), add [E, days, D]} (turns 64, 65)")
    ap.add_argument("--new", action="store_true", help="ours: leave out the models whose scores --out holds already")
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.05, help="ours: the size of the start's perturbation, as in the search")
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=4, help="ours: the core's time steps that the equation's terms are held for")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beside", default="P_+_the_season's_errors")
    a = ap.parse_args()
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    {"published": published, "weather": weather, "ours": ours, "table": table}[a.do](a, out, say)


if __name__ == "__main__":
    main()
