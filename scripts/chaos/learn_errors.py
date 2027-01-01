"""Learn what the model gets wrong in a day from the reanalysis (``ncore.chaos.residual``): the offline part of stage 2.

    python scripts/chaos/learn_errors.py --data data/era5 --more data/era5_1980 data/era5_1990 data/era5_2000 --out runs/chaos/earth_errors

The model is run for one day from every ``--every``-th analysed state of the first ``--share`` of the years and
compared with the next analysis. From these pairs come the season's part of the error, the part that the forecast
foretells (in patterns of the globe, in the column above every point and, with ``--wide``, from its neighbours) and the density of the rest (a Gaussian of
the globe, given its shape in the columns by flow matching). At last the deaths are read (``Residual.let_die``): the share of the
forecast's eddies that the truth turns out not to have. ``--more``: earlier years to learn from as well. The report gives the errors of the years after the share, which
are not learnt from. Writes ``errors.npz`` (what ``--errors`` of train.py reads) and ``report.json``.

    python scripts/chaos/learn_errors.py --data data/era5 --remember runs/chaos/earth_errors/errors.npz --first 1790 --every 4 --out runs/chaos/earth_errors_memory

reads for errors that are learnt already how much of a day's error is still there the next day (``Residual.remember``), from pairs of successive days after the
day ``--first``, which the nets have not learnt. In the same way ``--pace errors.npz`` lets the size of its draws go with the pace of the day
(``Residual.keep_pace``); both can be asked for at once.

    python scripts/chaos/learn_errors.py --data data/era5 --fade runs/chaos/earth_errors/errors.npz --first 1788 --every 1 --out runs/chaos/earth_errors_fade

reads from the same days what the given equations lose of a wave beside its death (``Residual.let_fade``).

    python scripts/chaos/learn_errors.py --data data/era5 --give-back runs/chaos/earth_errors/errors.npz --first 1788 --pairs data/pairs_daily.npz --out runs/chaos/earth_errors_once

takes out of what is foretold the life that the waves have borrowed there from the memory of the errors (``Residual.give_back``), from every day after ``--first``. ``--pairs``
keeps the forecasts of these days.

    python scripts/chaos/learn_errors.py --data data/era5 --come-back runs/chaos/earth_errors/errors.npz --runs runs/chaos/climate/states_*.npz --first 2922 --pairs data/pairs.npz --out runs/chaos/earth_errors_back

adds what the zonal mean lacks of its slow return to the usual state of the season (``Residual.come_back``): free runs of the equation (``climate.py``) beside the days of ``--pairs`` before ``--first``.

    python scripts/chaos/learn_errors.py --data data/era5 --edge runs/chaos/earth_errors_back/errors.npz --first 2922 --pairs data/pairs.npz --out runs/chaos/earth_errors_edge

adds what brings the zonal mean back from outside the attractor (``Residual.stay_inside``); its range is that of the days of ``--pairs`` before ``--first``.
"""
import argparse
import json
import os
import pathlib
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import tasks  # noqa: E402
from ncore.chaos.hourly import Hourly  # noqa: E402
from ncore.chaos.models.earth import TRACK_BANDS  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
from ncore.chaos.wide import Versions, Way, Wide, net_widen  # noqa: E402


def pairs(m, att, p, idx, batch: int = 32):
    """The model's forecasts for the day after each of the days ``idx`` and what came less the forecast, ``[n, D]``."""
    def one(i):
        x, y = (jax.tree.map(lambda s: s[j], att.states) for j in (i, i + 1))
        v = m.flat(m.step(x, p))
        return v, m.flat(y) - v

    f, X, R = jax.jit(jax.vmap(one)), [], []
    for k in range(0, len(idx), batch):
        ii = np.asarray(idx[k:k + batch])
        x, r = f(jnp.asarray(np.resize(ii, batch)))
        X.append(np.asarray(x)[: len(ii)])
        R.append(np.asarray(r)[: len(ii)])
    return np.concatenate(X), np.concatenate(R)


def density_test(m, res, X, left, context, draws: int = 8):
    """What is left of the unseen errors against ``draws`` of the learnt density and of its Gaussian, column by column: the
    energy score (in units of the Gaussian's), and for quintiles of the wind speed at 500 hPa at every place the
    ratio of the drawn to the seen mean square (1: the density knows where the weather makes the errors large)."""
    f32, k5 = lambda v: jnp.asarray(v, jnp.float32), int(np.argmin(np.abs(m.sigma - 0.5)))  # noqa: E731

    @jax.jit
    def one(x, e, c, key):
        col = m.column(m.unflat(x), c)
        g = jax.vmap(lambda q: m.to_grid(res._gauss(q)))(jax.random.split(key, draws))
        d = jax.vmap(lambda y: m.to_grid(m.from_grid(res.local.draw(y, col)) * res.level[res.wavenumber]))(g)
        w = jnp.sqrt(res.local.weight / m.area)
        truth = m.to_grid(e)

        def score(y):
            off = jnp.sqrt(((w * (y - truth)) ** 2).sum(1)).mean(0)
            apart = jnp.sqrt(((w * (y[:, None] - y[None])) ** 2).sum(2)).sum((0, 1)) / (draws * (draws - 1))
            return ((off - 0.5 * apart) * m.area).sum()

        K = len(m.sigma)
        speed = jnp.sqrt(col[:, k5] ** 2 + col[:, K + k5] ** 2)
        sq = lambda y: ((w * y) ** 2).sum(-2)  # noqa: E731
        return score(d), score(g), speed, sq(truth), sq(d).mean(0), sq(g).mean(0)

    s_flow, s_gauss, speed, seen, drawn, gauss = (np.stack(v) for v in zip(*[[np.asarray(q) for q in one(f32(X[i]), f32(left[i]), f32(context[i]), jax.random.key(i))]
                                                                            for i in range(len(X))]))
    rank = (speed[:, None] > np.quantile(speed, [0.2, 0.4, 0.6, 0.8], axis=0)[None]).sum(1)
    ratio = lambda y: [round(float((y * m.area * (rank == q)).sum() / (seen * m.area * (rank == q)).sum()), 3) for q in range(5)]  # noqa: E731
    d = s_flow / s_gauss - 1.0
    return dict(score_flow_over_gaussian=round(float((s_flow / s_gauss).mean()), 4), score_change_stderr=round(float(d.std() / np.sqrt(len(d))), 4),
                drawn_over_seen_by_wind=dict(flow=ratio(drawn), gaussian=ratio(gauss)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--more", nargs="*", default=[], help="directories with earlier years, in order of time, all of them learnt from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", type=float, default=0.8, help="the share of the years that is learnt from")
    ap.add_argument("--every", type=int, default=2, help="days between two pairs")
    ap.add_argument("--steps", type=int, default=4000, help="of the nets")
    ap.add_argument("--whole", action="store_true", help="one flow of the global patterns instead of the columns' mean and flow")
    ap.add_argument("--patterns", type=int, default=512, help="of the errors, that the Gaussian's draws are made of; more need more years")
    ap.add_argument("--state-patterns", type=int, default=256, help="of the forecast, that the global regression reads")
    ap.add_argument("--lam", type=float, nargs="+", default=[0.3], help="the penalty of the regression on the state's patterns; of several every variable and "
                    "wavenumber gets the best")
    ap.add_argument("--recent", type=int, default=0, help="the columns' nets learn from the last so many pairs (0: all)")
    ap.add_argument("--hold", type=float, default=0.15, help="the last share of the pairs that is looked at and not learnt")
    ap.add_argument("--way", metavar="ERRORS", help="learn beside the physics of this file what the way of the day foretells (``ncore.chaos.wide.Way``), from ``--pairs`` of days that follow each other; "
                    "``--first``: the first day to look at")
    ap.add_argument("--wide", type=int, metavar="STEPS", help="learn first what the neighbours of a place foretell (``ncore.chaos.wide``), its net with so many steps; 0: "
                    "the linear operator alone, or the net of --go-on as it is")
    ap.add_argument("--go-on", metavar="FILE", help="with --wide: an errors.npz whose net of the neighbours is learnt further")
    ap.add_argument("--rest", action="store_true", help="with --wide: the net learns only what the linear operator leaves")
    ap.add_argument("--net", type=int, nargs=2, metavar=("WIDTH", "BLOCKS"), default=[48, 4], help="with --wide: its channels and blocks; twice the channels of the net of --go-on: that one is made wider")
    ap.add_argument("--rate", type=float, default=1.5e-3, help="with --wide: the net's largest rate of learning")
    ap.add_argument("--immortal", action="store_true", help="leave out the deaths")
    ap.add_argument("--drain", type=float, default=0.0, help="above 0: the core without its filter, cut at the grid's last wavenumber, where the waves die at this share of the strain (Sphere.cut)")
    ap.add_argument("--lives", type=float, default=0.0, help="with --drain: how long the waves beyond the grid live on and act back, in units of the strain (Sphere.cut)")
    ap.add_argument("--follow", default="", metavar="GRID", help="with --drain: the finer grid (T31) on which the waves beyond the core's are followed during a day (Earth.follow)")
    ap.add_argument("--pairs", default="", help="a file for the pairs (X, R, idx): read if it is there, written if not")
    ap.add_argument("--remember", help="errors.npz: learn nothing but the memory of its draws")
    ap.add_argument("--pace", help="errors.npz: learn nothing but the pace of its draws")
    ap.add_argument("--own", help="errors.npz: learn nothing but the versions of the physics that --parts of the years teach, for the members of an ensemble; needs --pairs")
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--fade", help="errors.npz: learn nothing but what its given equations lose beside the deaths")
    ap.add_argument("--small", type=int, default=11, help="with --fade: only waves of this total wavenumber or more can die")
    ap.add_argument("--give-back", help="errors.npz: learn nothing but the life that its waves have borrowed from the memory of the errors")
    ap.add_argument("--come-back", help="errors.npz: learn nothing but the slow return of the zonal mean that free --runs of the equation lack; needs --pairs")
    ap.add_argument("--runs", nargs="+", default=[], metavar="FILE", help="with --come-back: the states that climate.py has written")
    ap.add_argument("--edge", help="errors.npz: learn nothing but the range of the zonal mean on the attractor, outside of which it is brought back; needs --pairs")
    ap.add_argument("--first", type=int, default=0, help="with --remember, --pace, --own, --fade, --give-back, --come-back and --edge: the first day that the nets have not learnt")
    a = ap.parse_args()
    if a.whole and a.wide is not None:
        ap.error("--wide goes with the columns, not with --whole")
    out, t0 = pathlib.Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    if a.edge:  # nor is the core needed here
        res, f = Residual.load(a.edge), np.load(a.pairs)
        K, days = res.layers, np.flatnonzero(f["idx"] < (a.first or np.inf))
        slow = (res.wide.zonal == 0) & (((res.part < K) & (res.wavenumber > 0)) | ((res.part >= 2 * K) & (res.part < 3 * K)))
        report = res.stay_inside(f["X"][days], f["context"][days], slow)
        say(f"the edge of the attractor for {int(slow.sum())} numbers of the zonal mean, from {len(days)} days: {report}")
        res.save(out / "errors.npz")
        json.dump(report, open(out / "edge.json", "w"), indent=1)
        return
    if a.come_back:  # the core is not needed
        res, f, runs = Residual.load(a.come_back), np.load(a.pairs), [np.load(v) for v in a.runs]
        runs = [(x, start + 1 + np.arange(len(x))) for v in runs for x, start in zip(v["flat"], v["starts"])]
        K, zonal = res.layers, res.wide.zonal == 0
        slow = zonal & (((res.part < K) & (res.wavenumber > 0)) | ((res.part >= 2 * K) & (res.part < 3 * K)))  # the wind (its vorticity) and the temperature
        report = res.come_back(f["X"], f["idx"], runs, slow, a.first or None)
        for q, r in report["returns"].items():
            say(f"part {q}: added to the return of the zonal mean, 1/day, for the globe's mean and n 1-2, 3-5, 6-10, 11 and more: {r}")
        res.save(out / "errors.npz")
        json.dump(report, open(out / "back.json", "w"), indent=1)
        return
    ready = bool(a.pairs) and os.path.exists(a.pairs)
    known = np.load(a.pairs) if ready else {}
    core = dict(drain=a.drain, lives=a.lives, follow=a.follow, layers=int(known["layers"]) if "layers" in known else 8)
    for made in (a.remember, a.pace, a.fade, a.give_back, a.own):  # errors that are learnt already know their core
        core = {k: getattr(Residual.load(made), k) for k in core} if made else core
    task = tasks.make("earth", data=a.data, **core, **(dict(days=400) if ready else {}))  # with the pairs at hand only the model is needed
    m, att = task.model, task.attractor
    K = len(m.sigma)
    kind, eddy = np.where(m.part < K, 0, np.where(m.part < 2 * K, 1, np.where(m.part < 3 * K, 2, 3))), np.tile(m.mode_of, 3 * K + 1) > 0  # vorticity, divergence, temperature, surface pressure
    stands = next((Residual.load(v).mountains for v in (a.remember, a.pace, a.fade, a.give_back, a.own) if v), None)
    if stands is not None:  # they are the errors of a core over other mountains
        if not ready:
            ap.error("these errors belong to a core over a finer grid's mountains: its own --pairs are needed")
        m.over(stands)
    if a.remember or a.pace or a.fade:
        res = Residual.load(a.remember or a.pace or a.fade)
        if ready:  # of the pairs that are there those of successive days
            f = np.load(a.pairs)
            X, R, context, row = f["X"], f["R"], f["context"], {int(v): j for j, v in enumerate(f["idx"])}
            i = np.array([v for v in row if a.first <= v < int(a.share * int(f["days"])) - 3 and (v + 1 in row or not a.remember)])
            of = [tuple(v[[row[int(j) + s] for j in i]] for v in (X, R, context)) for s in ((0, 1) if a.remember else (0,))]
        else:
            i = np.arange(a.first, int(a.share * att.track.shape[0]) - 3, a.every)
            of = [(*pairs(m, att, task.p_model, j), np.asarray(att.context)[j]) for j in ((i, i + 1) if a.remember else (i,))]
        report = dict(pairs=len(i))
        if a.remember:
            report.update(res.remember(*(res.by_chance(*q, m) for q in of), 2 * kind + eddy))
            for q, name in enumerate(("vorticity", "divergence", "temperature", "surface pressure")):
                say(f"of a day's error in the {name} is there the next day: zonal mean {report['remembers'][2 * q]} waves {report['remembers'][2 * q + 1]}")
        if a.pace:
            report.update(res.keep_pace(of[0][0], of[0][2], eddy))
            say(f"the energy of the draws goes with the pace of the day, which sways by {report['pace_sd']} of its mean")
        if a.fade:
            report.update(res.let_fade(*of[0], m, eddy, kind, a.small))
            for q, name in enumerate(("vorticity", "divergence", "temperature", "surface pressure")):
                say(f"the waves' {name} loses in a day beside the deaths, by wavenumber: {report['fades'][q][1:]}")
        res.save(out / "errors.npz")
        json.dump(report, open(out / ("memory.json" if a.remember else "pace.json" if a.pace else "fade.json"), "w"), indent=1)
        return
    if a.give_back:
        res = Residual.load(a.give_back)
        if ready:
            f = np.load(a.pairs)
            X, R, i, context = f["X"], f["R"], f["idx"], f["context"]
        else:
            i = np.arange(a.first, int(a.share * att.track.shape[0]) - 3)
            (X, R), context = pairs(m, att, task.p_model, i), np.asarray(att.context)[i]
            if a.pairs:
                np.savez(a.pairs, X=X, R=R, idx=i, context=context)
        assert (np.diff(i) == 1).all(), "the days have to follow each other"
        report = dict(pairs=len(i) - 1, **res.give_back(X, R, context, m, 2 * kind + eddy))
        for q, name in enumerate(("vorticity", "divergence", "temperature", "surface pressure")):
            for j, part in enumerate(("zonal mean", "waves")):
                say(f"{name}, {part}: of a day's error is there the next day {report['remembers'][2 * q + j][1:]}; borrowed in a day {report['borrowed'][2 * q + j][1:]}")
        res.save(out / "errors.npz")
        json.dump(report, open(out / "once.json", "w"), indent=1)
        return
    if a.own:
        res, f = Residual.load(a.own), np.load(a.pairs)
        X, R, idx, context, cut = f["X"], f["R"], f["idx"], f["context"], int(a.share * int(f["days"]))
        learnt, looked, unseen = np.flatnonzero(idx < a.first), np.flatnonzero((idx >= a.first) & (idx < cut)), np.flatnonzero(idx >= cut)
        res.own = Versions.learn(m, X, R, context, np.array_split(learnt, a.parts), looked)
        spare = jax.jit(lambda x, c: jax.lax.map(lambda q: res.own(q[0], q[1], q[2]), (x, c, jax.random.normal(jax.random.key(0), (len(x), a.parts))), batch_size=8))
        apart = np.asarray(spare(jnp.asarray(X[unseen]), jnp.asarray(context[unseen])))
        season, mean, _, _ = res.parts(X[unseen], R[unseen], context[unseen], m)
        by = lambda v: np.bincount(res.scale, ((v * res.weight) ** 2).mean(0), minlength=res.n_scales)  # noqa: E731
        report = dict(parts=[len(v) for v in np.array_split(learnt, a.parts)], unseen=len(unseen), apart_energy=by(apart).round(4).tolist(),
                      apart_over_left=(by(apart) / by(R[unseen] - season - mean)).round(4).tolist())
        say("the members' physics differ on unseen days by the share of the energy that none of them foretells (large, middle, small scales):", report["apart_over_left"])
        res.save(out / "errors.npz")
        json.dump(report, open(out / "own.json", "w"), indent=1)
        return
    if a.way:
        res, f = Residual.load(a.way), np.load(a.pairs)
        idx, cut = f["idx"], int(a.share * int(f["days"]))
        now = np.flatnonzero(np.isin(idx - 1, idx))  # the days that follow one of the pairs: they began where that one came to
        before = np.searchsorted(idx, idx[now] - 1)
        X, R = f["X"], f["R"]
        began, X, R, idx, context = X[before] + R[before], X[now], R[now], idx[now], f["context"][now]
        learnt, looked, unseen = np.flatnonzero(idx < a.first), np.flatnonzero((idx >= a.first) & (idx < cut)), np.flatnonzero(idx >= cut)
        season, mean, _, _ = res.parts(X, R, context, m)
        left = (R - season - mean).astype(np.float32)
        res.way = Way.learn(m, X, began, left, context, learnt, looked, log=say)
        told = np.asarray(jax.jit(lambda *v: jax.lax.map(lambda q: res.way(*q), v, batch_size=32))(*(jnp.asarray(v[unseen], jnp.float32) for v in (X, began, context))))
        by = lambda v: np.bincount(res.scale, ((v * res.weight) ** 2).mean(0), minlength=res.n_scales)  # noqa: E731
        was, now_, whole = by(left[unseen]), by(left[unseen] - told), by(R[unseen] - season[unseen])
        report = dict(learnt=len(learnt), looked=len(looked), unseen=len(unseen), takes_off_what_was_left=(1.0 - now_ / was).round(4).tolist(), of_the_whole=round(float((was - now_).sum() / whole.sum()), 4))
        say("on unseen days the way of the day takes off so much of what N(x) leaves (large, middle, small scales):", report["takes_off_what_was_left"], "; of the whole error beyond its season", report["of_the_whole"])
        res.save(out / "errors.npz")
        json.dump(report, open(out / "way.json", "w"), indent=1)
        return
    if ready:
        f = np.load(a.pairs)
        idx, X, R, context, n = f["idx"], f["X"], f["R"], f["context"], int(f["days"])
        cut = int(a.share * n)
        of = {k: f[k].item() if k in f.files else type(v)() for k, v in core.items()}
        assert of["follow"] == core["follow"] and all(abs(of[k] - core[k]) < 1e-6 for k in ("drain", "lives")), f"these pairs are of another core: {of}"
        if "mountains" in f.files:  # what a finer grid knows more (scripts/chaos/finer.py): the core stood on its mountains
            m.over(f["mountains"])
    else:
        n = att.track.shape[0]
        cut = int(a.share * n)
        idx = np.concatenate([np.arange(2, cut - 2, a.every), np.arange(cut + 2, n - 2, 3)])
        X, R = pairs(m, att, task.p_model, idx)
        context = np.asarray(att.context)[idx]
        before = []
        for d in a.more:  # the bank of ten years at a time
            far = tasks.make("earth", data=d, **core)
            i = np.arange(2, far.attractor.track.shape[0] - 2, a.every)
            before.append((*pairs(m, far.attractor, far.p_model, i), np.asarray(far.attractor.context)[i], i - 10**6))
            say(d, len(i), "pairs")
        X, R, context, idx = (np.concatenate(v) for v in zip(*before, (X, R, context, idx)))
        if a.pairs:
            np.savez(a.pairs, X=X, R=R, idx=idx, context=context, days=n, **core)
    m_learn = int((idx < cut - 1).sum())  # the pairs are in order of time: these first, then the unseen years
    learn, unseen = slice(0, m_learn), slice(m_learn, None)
    say(m_learn, "pairs to learn from,", len(idx) - m_learn, "of the unseen years")
    res, wide, report = Residual(m, TRACK_BANDS), None, {}
    res.drain, res.lives, res.follow, res.mountains = core["drain"], core["lives"], core["follow"], m.oro if ready and "mountains" in f.files else None
    res.hourly = Hourly.load(f) if ready else None  # the physics of the hour that the core of these pairs had
    if a.wide is not None:
        near, last, kept = Wide(m.zonal, m.weight), int(m_learn * (1.0 - a.hold)), out / "neighbours.pkl"
        if kept.exists():  # an earlier start of the same learning came this far
            near, told, report["neighbours"] = pickle.load(open(kept, "rb"))
            say("the neighbours' part as kept in", kept)
        else:
            begin = Residual.load(a.go_on).wide.net if a.go_on else None
            if begin is not None and a.wide and a.net[0] == 2 * begin["first"][1].shape[0]:
                begin = net_widen(begin, jax.random.key(2), a.net[1])
                say("the net of --go-on made twice as wide, with", len(begin["blocks"]), "blocks")
            told, report["neighbours"] = near.fit(m, X[learn], R[learn], context[learn], np.arange(last), np.arange(last, m_learn), jax.random.key(1), log=say, steps=a.wide, lr=a.rate,
                                                  begin=begin, rest=a.rest, width=a.net[0], blocks=a.net[1])
            pickle.dump((near, told, report["neighbours"]), open(kept, "wb"), protocol=4)
        wide = (near, told)
    report.update(res.fit(X[learn], R[learn], context[learn], jax.random.key(0), None if a.whole else m, patterns=a.patterns, state_patterns=a.state_patterns, lam=a.lam, hold=a.hold,
                          recent=a.recent or None, steps=a.steps, columns=dict(steps=a.steps), wide=wide, log=say))
    if not a.immortal:
        held = slice(report["learnt"], m_learn)  # the pairs that were only looked at
        if wide is not None:
            report["deaths_foretold"] = res.find_deaths(X[held], context[held], m, eddy, kind)
        report["deaths"] = res.let_die(X[held], R[held], context[held], m, eddy, kind)
    # the years that were not learnt: the energy of a day's error by scale (m2/s2), and the share each part takes off
    r, w = R[unseen], res.weight
    season, mean, y, _ = res.parts(X[unseen], r, context[unseen], m)
    left = r - season - mean
    tot = lambda v: np.bincount(res.scale, ((v * w) ** 2).mean(0), minlength=res.n_scales).round(3).tolist()  # noqa: E731
    share = lambda v: (1.0 - np.array(tot(v)) / np.array(tot(r))).round(3).tolist()  # noqa: E731
    report["unseen_years"] = dict(pairs=len(X) - m_learn, error_energy=tot(r), left_energy=tot(left), taken_off_by_season=share(r - season),
                                  taken_off_by_season_and_state=share(left), size_of_the_rest_foretold_over_seen=round(float(np.sqrt(1.0 / (y**2).mean())), 3))
    if res.local is not None:  # the density of the column's error, against the Gaussian it starts from
        report["unseen_years"].update(density_test(m, res, X[unseen], left, context[unseen]))
    report["relative_error_by_wavenumber"] = np.asarray(res.relative).round(3).tolist()
    say(json.dumps(report["unseen_years"]))
    say("relative error by wavenumber", report["relative_error_by_wavenumber"])
    res.save(out / "errors.npz")
    (out / "neighbours.pkl").unlink(missing_ok=True)
    json.dump(report, open(out / "report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
