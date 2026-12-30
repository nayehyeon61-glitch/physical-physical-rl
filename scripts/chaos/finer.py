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
from ncore.chaos.finer import Finer  # noqa: E402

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


def join(a, say):
    """The parts as one file in the rows of the bank, and the pairs for ``learn_errors.py``."""
    from ncore.chaos import tasks
    t = tasks.make("earth", data=a.data, drain=max(a.drain, 1e-9))
    m, att, p, n = t.model, t.attractor, t.p_model, t.attractor.track.shape[0]
    m.over(twin(Blocks(a.url, a.cache)).low.oro)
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
        np.savez(a.pairs, X=x, R=after - x, idx=rows, context=np.asarray(att.context)[rows], days=n, drain=a.drain, lives=0.0, mountains=np.asarray(m.oro))
        say(f"what the finer grid knows more in a day than the coarse core with the deaths {a.drain}: {size(after - x):.2f} m2/s2, of a day's change of {size(after - now):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("days", "paths", "join"))
    ap.add_argument("parts", nargs="*", help="join: the files of the other two")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="first", default="2010-01-01")
    ap.add_argument("--to", dest="last", default="2019-12-20")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--starts", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--url", default=FINE)
    ap.add_argument("--cache", default="data/era5_fine", help="where the store's small files are kept")
    ap.add_argument("--data", help="join: the bank of ERA5's days (scripts/chaos/era5_fetch.py)")
    ap.add_argument("--bank", default="2010-01-02", help="join: the day of the bank's first state")
    ap.add_argument("--pairs", help="join: also write the pairs that flow matching learns from")
    ap.add_argument("--drain", type=float, default=0.7)
    a, t0 = ap.parse_args(), time.time()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    say = lambda *v: print(f"{time.time() - t0:6.0f}s", *v, flush=True)  # noqa: E731
    (join if a.what == "join" else run)(a, say)


if __name__ == "__main__":
    main()
