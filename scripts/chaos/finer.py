"""Days of the primitive equations on a grid twice as fine, begun from ERA5: the truth of a world in which nothing is missing but the hidden eddies (``ncore.chaos.finer``).

    python scripts/chaos/finer.py days --from 2010-01-01 --to 2017-12-31 --stride 4 --begin 0 --out data/finer_a.npz
    python scripts/chaos/finer.py paths --from 2018-01-01 --to 2019-12-20 --starts 48 --horizon 5 --out data/finer_paths.npz
    python scripts/chaos/finer.py join data/finer_a.npz .. data/finer_paths.npz --data data/era5 --out data/finer.npz --pairs data/finer_pairs.npz --drain 0.7

``days``: from every day of every ``--stride``-th block of ten days (the blocks are those in which WeatherBench 2 stores ERA5 at 128 x 64) one day at T42. ``paths``: from ``--starts`` days
spread over the time ``--horizon`` days at T42. Of all states the waves of T21 are kept. A day at T42 takes 2 to 4 s on four cores; two or three runs side by side with other ``--begin`` use them best.
``join`` puts the parts together in the rows of the bank of ERA5's days, the file that ``find_equation.py globe --finer`` reads, and with ``--pairs`` makes the pairs from which ``learn_errors.py --pairs``
teaches flow matching what the finer grid knows more than the coarse core with the deaths ``--drain``.
``forecasts`` makes the day-long forecasts from ERA5's own hidden waves, and ``far`` learns from them what is wrong with these waves after a day (turns 46 and 56 of docs/chaos_loop.md).
"""
import argparse
import concurrent.futures
import datetime as dt
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos.era5 import Store  # noqa: E402
from ncore.chaos.finer import Finer, parted, season, told  # noqa: E402
from ncore.chaos.hourly import Hourly  # noqa: E402
from ncore.chaos.models.earth import EarthParams  # noqa: E402
from ncore.chaos.residual import Residual  # noqa: E402
from ncore.chaos.wide import Far  # noqa: E402

FINE = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2022-6h-128x64_equiangular_conservative.zarr"
FIELDS = {"u": "u_component_of_wind", "v": "v_component_of_wind", "T": "temperature", "ps": "surface_pressure"}


class Blocks:
    """ERA5 by the blocks of its store, one block ahead of its use."""

    def __init__(self, url, cache):
        self.s = Store(url, cache=cache)
        self.steps = self.s.meta[FIELDS["T"] + "/.zarray"]["chunks"][0]
        self.per_day = 4
        self.days = self.steps // self.per_day

    def between(self, first, last):
        """The numbers of the whole blocks between two days."""
        a, b = (self.s.index(dt.date.fromisoformat(v)) for v in (first, last))
        return np.arange(-(-a // self.steps), (b + 1) // self.steps)

    def read(self, c, n=None):
        cut = slice(None, None if n is None else n * self.per_day, self.per_day)
        return {k: self.s._array(v, (int(c),) + (0,) * (len(self.s.meta[v + "/.zarray"]["shape"]) - 1))[cut].astype(np.float32) for k, v in FIELDS.items()}

    def each(self, blocks, n=None):
        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            ahead = ex.submit(self.read, blocks[0], n)
            for i, c in enumerate(blocks):
                f = ahead.result()
                ahead = ex.submit(self.read, blocks[i + 1], n) if i + 1 < len(blocks) else None
                yield (self.s.t0 + dt.timedelta(days=int(self.days * c))).date().toordinal(), f


def twin(era, layers: int = 8):
    return Finer(era.s.level, era.s.lat, era.s._array("geopotential_at_surface", (0, 0)), layers=layers)


def run(a, say):
    era = Blocks(a.url, a.cache)
    two = twin(era, a.layers)
    blocks, out = era.between(a.first, a.last), []
    if a.what == "days":
        blocks = blocks[a.begin::a.stride]
    else:
        blocks = blocks[np.unique(np.linspace(0, len(blocks) - 1, a.starts).astype(int))]
    keep = lambda: np.savez(a.out, what=a.what, **{k: np.stack([o[k] for o in out]) for k in out[0]})  # noqa: E731
    for i, (day, f) in enumerate(era.each(blocks, 1 if a.what == "paths" else None)):
        at = lambda d: {k: jnp.asarray(v[d]) for k, v in f.items()}  # noqa: B023, E731
        if a.what == "days":
            for d in range(era.days):
                _, now, after, _ = two.day(two.begin(at(d)))
                out.append(dict(day=day + d, now=np.asarray(now), after=np.asarray(after)))
        else:
            x, path = two.begin(at(0)), []
            for d in range(a.horizon):
                x, now, after, _ = two.day(x)
                path += [np.asarray(now)] * (d == 0) + [np.asarray(after)]
            out.append(dict(day=day, path=np.stack(path)))
        if i % 10 == 9 or i + 1 == len(blocks):
            keep()
            say(f"{len(out)} {a.what}, {i + 1} of {len(blocks)} blocks; finite: {all(np.isfinite(o['after' if a.what == 'days' else 'path']).all() for o in out[-100:])}")


def keep_hidden(file, grid, mountains, days, hidden):
    """Writes the waves beyond the coarse grid of these days (states) in the form that ``Earth.hold`` reads."""
    np.savez(file, grid=grid, mountains=np.asarray(mountains), day=np.asarray(days), context=season(days),
             **{k: np.stack([np.asarray(getattr(h, k)) for h in hidden]) for k in ("vorticity", "divergence", "temperature_variation", "log_surface_pressure")})


def hidden(a, say):
    """What days of ERA5 hold on the waves that the coarse grid cannot hold and ``--grid`` can. A forecast from the coarse grid's waves alone does not know them; it can begin with those of another day."""
    era = Blocks(a.url, a.cache)
    two = twin(era, a.layers)
    low, first, out = two.low, dt.date.fromisoformat(a.first).toordinal(), []
    c = low._between(a.grid).horizontal
    (A, B), high = c.modal_shape, two.high.coords.horizontal.modal_shape
    if A > high[0] or B > high[1]:
        raise ValueError("the finer grid holds less than that")
    kept = jnp.asarray((np.abs(np.asarray(c.modal_axes[0]))[:, None] <= B - 2) & (np.arange(B)[None] <= B - 2), jnp.float32)
    f = jax.jit(lambda x: jax.tree.map(lambda v: v[..., :A, :B] * kept - low._raise(low._lower(v)), x))
    blocks = era.between(a.first, a.last)[a.begin::a.stride]
    for day, g in era.each(blocks):
        for d in range(0, era.days, a.apart):
            out.append((day + d, jax.tree.map(np.asarray, f(two.begin({k: jnp.asarray(v[d]) for k, v in g.items()})))))
        if len(out) % 20 < era.days // a.apart:
            say(f"{len(out)} days")
    days = np.array([d for d, _ in out])
    keep_hidden(a.out, a.grid, np.asarray(two.high.oro)[..., :A, :B] * np.asarray(kept), days, [h for _, h in out])
    say(f"the waves of {len(days)} days from {dt.date.fromordinal(int(days.min()))} to {dt.date.fromordinal(int(days.max()))} that {a.grid} holds and the coarse grid does not (bank row 0 is {a.bank}, day {first})")


def states(a, say):
    """Days of ERA5 with the waves that the coarse grid cannot hold: the numbers of the core on ``--grid`` that ``Earth.follow`` runs, block by block into the directory ``--out``."""
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    era = Blocks(a.url, a.cache)
    low = twin(era, a.layers)
    two, low = low, low.low
    low.follow(a.grid, a.drain)
    fine = low.beyond
    A, B = fine.coords.horizontal.modal_shape
    f = jax.jit(lambda x: fine.flat(jax.tree.map(lambda v: v[..., :A, :B], x)))
    todo = [c for c in era.between(a.first, a.last)[a.begin::a.stride] if not (out / f"block{c:05d}.npz").exists()]
    say(f"{len(todo)} blocks of {era.days} days")
    for i, (day, g) in enumerate(era.each(todo)):
        x = np.stack([np.asarray(f(two.begin({k: jnp.asarray(v[d]) for k, v in g.items()}))) for d in range(era.days)])
        part = out / f"part{todo[i]:05d}.npz"
        np.savez(part, day=day + np.arange(era.days), x=x)
        part.rename(out / f"block{todo[i]:05d}.npz")
        if i % 20 == 19 or i + 1 == len(todo):
            say(f"{i + 1} of {len(todo)} blocks; finite: {bool(np.isfinite(x).all())}")


def analysed(a, say):
    """ERA5 itself in the form of ``join``: from the blocks of ``states`` the days on the coarse grid, over the finer model's mountains, with the days that came after them; from ``--from`` on every
    block is a path as well, and what its first day holds beyond the grid is kept in ``--unseen``, from which every run then begins with the waves that were there (Earth.hold)."""
    low = twin(Blocks(a.url, a.cache), a.layers).low
    low.hold(a.parts[1])  # the mountains of the hidden scales
    low.follow(a.grid, a.drain)
    first, learn = dt.date.fromisoformat(a.bank).toordinal(), dt.date.fromisoformat(a.first).toordinal()
    rows, now, after, starts, paths, hidden, begun = [], [], [], [], [], [], []
    cut = jax.jit(lambda x: parted(low, x))
    for f in sorted(pathlib.Path(a.parts[0]).glob("block*.npz")):
        day = np.load(f)["day"]
        if day[0] < first + 2 or day[-1] > first + a.bank_days - 3:
            continue
        x, h = cut(jnp.asarray(np.load(f)["x"]))
        x = np.asarray(x)
        rows.append(day[:-1] - first), now.append(x[:-1]), after.append(x[1:])
        if day[0] >= learn:
            starts.append(day[0] - first), paths.append(x[: a.horizon + 1]), begun.append(day[0]), hidden.append(jax.tree.map(lambda v: np.asarray(v[0]), h))
    np.savez(a.out, rows=np.concatenate(rows), now=np.concatenate(now), after=np.concatenate(after), starts=np.array(starts), paths=np.stack(paths), mountains=np.asarray(low.oro))
    keep_hidden(a.unseen, a.grid, low.beyond.oro, begun, hidden)
    say(f"{sum(map(len, rows))} pairs of ERA5's days, {len(starts)} paths of {a.horizon} days with what was beyond the grid at their beginning")


def forecasts(a, say):
    """What the core that follows the waves beyond its grid makes of a day of ERA5 when it is given the hidden waves that were there. From the blocks of ``states``, block by block into the
    directory ``--out``, so that several runs can share them (``--stride``, ``--begin``). When every block is there, ``--pairs`` joins them on the waves of the coarse grid, the forecasts and what
    ERA5 had instead, for ``learn_errors.py --pairs --follow``."""
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    low = twin(Blocks(a.url, a.cache), a.layers).low
    low.hold(a.parts[1])
    low.follow(a.grid, a.drain)
    low.interrupted = None if a.hourly is None else Hourly.load(np.load(a.hourly))
    fine, files = low.beyond, sorted(pathlib.Path(a.parts[0]).glob("block*.npz"))
    f = jax.jit(jax.vmap(lambda v, c: fine.flat(low.march(fine.unflat(v), EarthParams(context=c), None, low.substeps))))
    todo = [q for q in files[a.begin::a.stride] if not (out / q.name).exists()]
    for i, q in enumerate(todo):
        g = np.load(q)
        context = season(g["day"][:-1])
        part = out / f"part{a.begin}.npz"
        np.savez(part, day=g["day"][:-1], context=context, X=np.asarray(f(jnp.asarray(g["x"][:-1]), jnp.asarray(context))))
        part.rename(out / q.name)
        if i % 10 == 9 or i + 1 == len(todo):
            say(f"{i + 1} of {len(todo)} blocks")
    if not a.pairs or not all((out / q.name).exists() for q in files):
        return
    at = np.asarray(low.flat(low.resolved(fine.unflat(jnp.arange(fine.weight.shape[0], dtype=jnp.float32))))).round().astype(int)  # where the finer core keeps the coarse one's numbers
    first, X, R, context, idx = dt.date.fromisoformat(a.bank).toordinal(), [], [], [], []
    for q in files:
        g, x = np.load(out / q.name), np.load(q)["x"][1:, at]
        X.append(g["X"][:, at]), R.append(x - X[-1]), context.append(g["context"]), idx.append(g["day"] - first)
    X, R, context, idx = (np.concatenate(v) for v in (X, R, context, idx))
    good = np.isfinite(X).all(1) & np.isfinite(R).all(1) & ((idx < 0) | (idx <= a.bank_days - 3))
    o = np.flatnonzero(good)[np.argsort(idx[good], kind="stable")]
    np.savez(a.pairs, X=X[o], R=R[o], idx=idx[o], context=context[o], days=a.bank_days, drain=a.drain, lives=0.0, follow=a.grid, mountains=np.asarray(low.oro), layers=a.layers,
             **({} if low.hourly is None else low.hourly.arrays()))
    say(f"{len(o)} pairs of {len(idx)}")


def far(a, say):
    """What the core of ``forecasts`` does wrong in a day on the waves beyond the coarse grid, learnt from its blocks (the second directory) and those of ``states`` (the first) before ``--to``
    and written to ``--out`` beside the learnt errors ``--errors``, which are those of the same core."""
    low = twin(Blocks(a.url, a.cache), a.layers).low
    low.hold(a.parts[1])
    low.follow(a.grid, a.drain)
    fine, files = low.beyond, sorted(pathlib.Path(a.parts[2]).glob("block*.npz"))
    of = np.concatenate([[(i, j) for j in range(len(np.load(q)["day"]))] for i, q in enumerate(files)])  # block and place of every forecast
    day = np.concatenate([np.load(q)["day"] for q in files])
    o = np.argsort(day, kind="stable")
    to = np.empty(len(o), int)
    to[o] = np.arange(len(o))  # into their order of time at once: with many layers the memory holds these arrays once and not twice
    day, X, R, context = day[o], *(np.empty((len(o), fine.weight.shape[0]), np.float32) for _ in range(2)), np.empty((len(o), 2), np.float32)
    for i, q in enumerate(files):
        g, at = np.load(q), to[of[:, 0] == i]
        X[at], context[at] = g["X"], g["context"]
        R[at] = np.load(pathlib.Path(a.parts[0]) / q.name)["x"][1:] - X[at]
    ok = np.array([np.isfinite(x).all() and np.isfinite(r).all() for x, r in zip(X, R)])
    if not ok.all():
        X, R, context, day = X[ok], R[ok], context[ok], day[ok]
    out = np.ones(X.shape[1], bool)
    out[np.asarray(low.flat(low.resolved(fine.unflat(jnp.arange(len(out), dtype=jnp.float32))))).round().astype(int)] = False
    n = int((day < dt.date.fromisoformat(a.last).toordinal()).sum())  # the days after are looked at by nobody but the report below
    k = int(0.9 * n)
    say(f"{k} days to learn from, {n - k} to look at, {len(day) - n} unseen; {out.sum()} of {len(out)} numbers beyond the grid")
    errors = Residual.load(a.errors)
    if (errors.follow, round(errors.drain, 6)) != (a.grid, round(a.drain, 6)):
        raise SystemExit(f"the errors {a.errors} are of another core ({errors.follow}, {errors.drain})")
    errors.far = Far.learn(fine, out, X[:n], R[:n], context[:n], np.arange(k), np.arange(k, n), log=say)
    if n < len(day):
        made = np.asarray(jax.jit(lambda v, c: jax.lax.map(lambda q: errors.far(*q), (v, c), batch_size=32))(jnp.asarray(X[n:]), jnp.asarray(context[n:])))
        kind, l, w = np.minimum(np.asarray(fine.part) // (int(np.asarray(fine.part).max()) // 3), 3), np.asarray(fine.wavenumber), np.asarray(fine.weight)
        for name, v in (("vorticity", 0), ("divergence", 1), ("temperature", 2), ("surface pressure", 3)):
            left = [round(float((((R[n:] - made) * w)[:, i] ** 2).sum() / ((R[n:] * w)[:, i] ** 2).sum()), 3) for i in (out & (kind == v) & (l >= a) & (l <= b) for a, b in ((22, 25), (26, 30)))]
            say(f"{name}: share of the error left on the unseen days, n 22-25 and 26-30", *left)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    errors.save(a.out)
    say(a.out)


def past(a, say):
    """Paths of the finer grid (``paths`` with a longer --horizon) whose first ``--past`` days are looked at only: what they tell of the waves beyond the coarse grid (``ncore.chaos.finer.told``) is
    written to ``--unseen``, as what the day held with which a run begins, and the rest of the paths to ``--out``, for ``join``."""
    low = twin(Blocks(a.url, a.cache), a.layers).low
    low.hold(a.parts[1])
    low.follow(a.grid, a.drain)
    g, K = np.load(a.parts[0]), a.past
    seasons = season(g["day"][:, None] + np.arange(K))
    f = jax.jit(jax.vmap(lambda v, c, k: told(low, v, c, low.draw(k, EarthParams(context=c[0])))))
    out, keys = [], jax.random.split(jax.random.key(a.begin), len(g["day"]))
    for i in range(0, len(keys), 4):
        h = f(jnp.asarray(g["path"][i:i + 4, :K]), jnp.asarray(seasons[i:i + 4]), keys[i:i + 4])
        out += [jax.tree.map(lambda v: np.asarray(v[j]), h) for j in range(len(seasons[i:i + 4]))]  # noqa: B023
        say(f"{len(out)} of {len(keys)} pasts of {K} days")
    keep_hidden(a.unseen, a.grid, low.beyond.oro, g["day"] + K, out)
    np.savez(a.out, what="paths", day=g["day"] + K, path=g["path"][:, K:])


def join(a, say):
    """The parts as one file in the rows of the bank, and the pairs for ``learn_errors.py``."""
    from ncore.chaos import tasks
    t = tasks.make("earth", data=a.data, drain=max(a.drain, 1e-9))
    m, att, p, n = t.model, t.attractor, t.p_model, t.attractor.track.shape[0]
    m.over(twin(Blocks(a.url, a.cache), a.layers).low.oro)
    if a.follow:
        m.follow(a.follow, a.drain)
    first = dt.date.fromisoformat(a.bank).toordinal()
    parts = [np.load(f) for f in a.parts]
    day, now, after = [], [], []
    for f in parts:
        if "path" in f.files:  # the first day of a path is a pair as well
            day.append(f["day"]), now.append(f["path"][:, 0]), after.append(f["path"][:, 1])
        else:
            day.append(f["day"]), now.append(f["now"]), after.append(f["after"])
    day, now, after = (np.concatenate(v) for v in (day, now, after))
    i = np.unique(day, return_index=True)[1]
    rows = day[i] - first
    i = i[(rows > 1) & (rows < n - 2)]
    rows, now, after = day[i] - first, now[i], after[i]
    paths = [f for f in parts if "path" in f.files]
    starts, path = (np.concatenate([f[k] for f in paths]) for k in ("day", "path"))
    np.savez(a.out, rows=rows, now=now, after=after, starts=starts - first, paths=path, mountains=np.asarray(m.oro))
    w = m.weight
    size = lambda v: float(((v * w) ** 2).sum(-1).mean())  # noqa: E731
    own = np.asarray(jax.vmap(m.flat)(jax.tree.map(lambda s: s[jnp.asarray(rows)], att.states)))
    say(f"{len(rows)} days, rows {rows[0]} to {rows[-1]} of {n}, {len(starts)} paths of {path.shape[1] - 1} days; the bank's states of these rows differ from them by "
        f"{size(now - own) / size(own - own.mean(0)):.3f} of their energy (of the next rows by {size(now[1:] - own[:-1]) / size(own - own.mean(0)):.3f})")
    if a.pairs:
        f = jax.jit(jax.vmap(lambda x: m.flat(m.step(m.unflat(x), p))))
        x = np.concatenate([np.asarray(f(jnp.asarray(np.resize(now[k:k + 16], (16, now.shape[1])))))[: len(now[k:k + 16])] for k in range(0, len(now), 16)])
        np.savez(a.pairs, X=x, R=after - x, idx=rows, context=np.asarray(att.context)[rows], days=n, drain=a.drain, lives=0.0, follow=a.follow, mountains=np.asarray(m.oro))
        say(f"what the finer grid knows more in a day than the coarse core {'that follows the waves beyond it on ' + a.follow if a.follow else f'with the deaths {a.drain}'}: {size(after - x):.2f} m2/s2, of a day's change of {size(after - now):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("days", "paths", "hidden", "states", "analysed", "forecasts", "far", "past", "join"))
    ap.add_argument("parts", nargs="*", help="join: the files of days and paths; analysed, forecasts: the directory of states and the file of hidden; far: the directory of states, the file of hidden and the directory of forecasts; past: the file of paths and the file of hidden")
    ap.add_argument("--errors", metavar="FILE", help="far: the learnt errors (scripts/chaos/learn_errors.py) that get what is learnt here")
    ap.add_argument("--layers", type=int, default=8, help="of the core, alike for every file that belongs together")
    ap.add_argument("--past", type=int, default=4, help="past: how many days before the start are known")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="first", default="2010-01-01")
    ap.add_argument("--to", dest="last", default="2019-12-20")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--grid", default="T31", help="hidden: the finer grid, that of Earth.follow")
    ap.add_argument("--apart", type=int, default=5, help="hidden: so many days between two of a block")
    ap.add_argument("--starts", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--url", default=FINE)
    ap.add_argument("--cache", default="data/era5_fine", help="where the store's small files are kept")
    ap.add_argument("--data", help="join: the bank of ERA5's days (scripts/chaos/era5_fetch.py)")
    ap.add_argument("--bank", default="2010-01-02", help="join: the day of the bank's first state")
    ap.add_argument("--bank-days", type=int, default=3651, help="analysed: how many days the bank has")
    ap.add_argument("--unseen", help="analysed, past: where the hidden waves of the paths' first days are written")
    ap.add_argument("--pairs", help="join, forecasts: also write the pairs that flow matching learns from")
    ap.add_argument("--drain", type=float, default=0.7)
    ap.add_argument("--hourly", metavar="FILE", help="forecasts: a core to which this physics is added every hour (scripts/chaos/hourly.py)")
    ap.add_argument("--follow", metavar="GRID", default="", help="join: the pairs are of the core that follows the waves beyond its grid on this finer one (Earth.follow)")
    a, t0 = ap.parse_args(), time.time()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    {"join": join, "hidden": hidden, "states": states, "analysed": analysed, "forecasts": forecasts, "far": far, "past": past}.get(a.what, run)(a, say)


if __name__ == "__main__":
    main()
