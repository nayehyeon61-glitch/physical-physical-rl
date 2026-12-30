"""Days of the primitive equations on a grid twice as fine, begun from ERA5: the truth of a world in which nothing is missing but the hidden eddies (``ncore.chaos.finer``).

    python scripts/chaos/finer.py days --from 2010-01-01 --to 2017-12-31 --stride 4 --begin 0 --out data/finer_a.npz
    python scripts/chaos/finer.py paths --from 2018-01-01 --to 2019-12-20 --starts 48 --horizon 5 --out data/finer_paths.npz
    python scripts/chaos/finer.py join data/finer_a.npz .. data/finer_paths.npz --data data/era5 --out data/finer.npz --pairs data/finer_pairs.npz --drain 0.7

``days``: from every day of every ``--stride``-th block of ten days (the blocks are those in which WeatherBench 2 stores ERA5 at 128 x 64) one day at T42. ``paths``: from ``--starts`` days
spread over the time ``--horizon`` days at T42. Of all states the waves of T21 are kept. A day at T42 takes 2 to 4 s on four cores; two or three runs side by side with other ``--begin`` use them best.
``join`` puts the parts together in the rows of the bank of ERA5's days, the file that ``find_equation.py globe --finer`` reads, and with ``--pairs`` makes the pairs from which ``learn_errors.py --pairs``
teaches flow matching what the finer grid knows more than the coarse core with the deaths ``--drain``.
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
from ncore.chaos.finer import Finer, parted  # noqa: E402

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


def twin(era):
    return Finer(era.s.level, era.s.lat, era.s._array("geopotential_at_surface", (0, 0)))


def run(a, say):
    era = Blocks(a.url, a.cache)
    two = twin(era)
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


def hidden(a, say):
    """What days of ERA5 hold on the waves that the coarse grid cannot hold and ``--grid`` can. A forecast from the coarse grid's waves alone does not know them; it can begin with those of another day."""
    era = Blocks(a.url, a.cache)
    two = twin(era)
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
    year = 2.0 * np.pi * np.array([dt.date.fromordinal(int(d)).timetuple().tm_yday for d in days]) / 365.0
    np.savez(a.out, grid=a.grid, mountains=np.asarray(two.high.oro)[..., :A, :B] * np.asarray(kept), day=days, context=np.stack([np.sin(year), np.cos(year)], -1).astype(np.float32),
             **{k: np.stack([getattr(h, k) for _, h in out]) for k in ("vorticity", "divergence", "temperature_variation", "log_surface_pressure")})
    say(f"the waves of {len(days)} days from {dt.date.fromordinal(int(days.min()))} to {dt.date.fromordinal(int(days.max()))} that {a.grid} holds and the coarse grid does not (bank row 0 is {a.bank}, day {first})")


def states(a, say):
    """Days of ERA5 with the waves that the coarse grid cannot hold: the numbers of the core on ``--grid`` that ``Earth.follow`` runs, block by block into the directory ``--out``."""
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    era = Blocks(a.url, a.cache)
    low = twin(era)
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
    low = twin(Blocks(a.url, a.cache)).low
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
    year = 2.0 * np.pi * np.array([dt.date.fromordinal(int(d)).timetuple().tm_yday for d in begun]) / 365.0
    np.savez(a.unseen, grid=a.grid, day=np.array(begun), mountains=np.asarray(low.beyond.oro), context=np.stack([np.sin(year), np.cos(year)], -1).astype(np.float32),
             **{k: np.stack([getattr(h, k) for h in hidden]) for k in ("vorticity", "divergence", "temperature_variation", "log_surface_pressure")})
    say(f"{sum(map(len, rows))} pairs of ERA5's days, {len(starts)} paths of {a.horizon} days with what was beyond the grid at their beginning")


def join(a, say):
    """The parts as one file in the rows of the bank, and the pairs for ``learn_errors.py``."""
    from ncore.chaos import tasks
    t = tasks.make("earth", data=a.data, drain=max(a.drain, 1e-9))
    m, att, p, n = t.model, t.attractor, t.p_model, t.attractor.track.shape[0]
    m.over(twin(Blocks(a.url, a.cache)).low.oro)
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
    ap.add_argument("what", choices=("days", "paths", "hidden", "states", "analysed", "join"))
    ap.add_argument("parts", nargs="*", help="join: the files of days and paths; analysed: the directory of states and the file of hidden")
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
    ap.add_argument("--unseen", help="analysed: where the hidden waves of the paths' first days are written")
    ap.add_argument("--pairs", help="join: also write the pairs that flow matching learns from")
    ap.add_argument("--drain", type=float, default=0.7)
    ap.add_argument("--follow", metavar="GRID", default="", help="join: the pairs are of the core that follows the waves beyond its grid on this finer one (Earth.follow)")
    a, t0 = ap.parse_args(), time.time()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    {"join": join, "hidden": hidden, "states": states, "analysed": analysed}.get(a.what, run)(a, say)


if __name__ == "__main__":
    main()
