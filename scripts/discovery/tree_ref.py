"""ERA5's long-run statistics for the small tree (12-24): what days 21-40 after a start day look like, from the same calendar days of other years.
Also defines the start days, the fields and the statistics, for tree_small.py (numpy or jax arrays)."""
import datetime as dt, os, sys, time, numpy as np  # noqa: E401
from ncore.discovery import periods
F = (("t", 850), ("t", 500), ("t", 300), ("u", 850), ("u", 300), ("v", 850), ("v", 300), ("z", 500)); PAIRS = (21, 25, 29, 33, 37); OFF = sorted({p + i for p in PAIRS for i in (0, 1)})
LEVS = [50, 100, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]; YEARS = (1996, 1998, 2000, 2002, 2004, 2006, 2008, 2010)
LAT = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(64)[0])); LON = np.arange(128) * 360 / 128; w = np.cos(np.radians(LAT))
BAND = np.stack([((LAT >= a) & (LAT < a + 15)) * w for a in range(-90, 90, 15)], 1); BAND = (BAND / BAND.sum(0)).astype(np.float32)
REG = np.stack([((LAT > a) & (LAT < b)) * w for a, b in ((30, 65), (-65, -30), (-20, 20))], 1); REG = (REG / REG.sum(0)).astype(np.float32)
last = lambda d: min(d, dt.date(d.year, 12, 30) - dt.timedelta(40))  # noqa: E731
FIT = [last(dt.date.fromisoformat(d)) for d in periods.dates_over([2008, 2009, 2010], 8)]; HELD = [last(dt.date.fromisoformat(d)) for y in (2016, 2017) for d in periods.dates_over([y], 12)]
N_MEAN = 60


def stats(x, xp=np):  # [10 days (5 pairs), F, lon, lat] -> 60 of the mean state (the attractor's place), then the variability (its motion)
    z = x.mean((0, 2)); mean = (z[:5] @ BAND).reshape(-1); e = x - x.mean(2, keepdims=True); P = xp.abs(xp.fft.rfft(e, axis=2)) ** 2 / x.shape[2] ** 2
    sp = [xp.log(xp.stack([(P[:, i, a:b].sum(1) @ REG[:, :2]).mean(0) for a, b in ((1, 4), (4, 9), (9, 21))]) + 1e-12).reshape(-1) for i in (1, 5, 6, 7)]
    ch = [.5 * xp.log((((x[1::2, i] - x[0::2, i]) ** 2).mean(1) @ REG).mean(0)) for i in (0, 4, 5, 7)]
    fl = [((e[:, a] * e[:, b]).mean(1) @ REG[:, :2]).mean(0) for a, b in ((5, 0), (6, 4))]; return xp.concatenate([mean, *sp, *ch, *fl])


def day(d):
    a = np.load(os.path.join(os.environ["NCORE_SIX"], f"{d.year}.npy"), mmap_mode="r"); i = 4 * (d - dt.date(d.year, 1, 1)).days + 2
    x = np.stack([a[i, 12 * "zqtuv".index(v) + LEVS.index(l), 1:-1] for v, l in F]).astype(np.float64); s = np.load(os.path.join(os.environ["NCORE_DATA"], "static.npz")); la, lo = s["lat"], s["lon"]
    f = np.apply_along_axis(lambda c: np.interp(np.clip(LAT, la[0], la[-1]), la, c), -2, x); return np.swapaxes(np.apply_along_axis(lambda r: np.interp(LON, lo, r, period=360.), -1, f), -1, -2)


def window(a):
    y, d = a; b = dt.date(y, d.month, min(d.day, 28)); return stats(np.stack([day(b + dt.timedelta(k)) for k in OFF]))


if __name__ == "__main__":
    from multiprocessing import Pool
    t0 = time.time(); J = [(y, d) for d in FIT + HELD for y in YEARS]; T = [(d.year, d) for d in FIT + HELD]
    with Pool(24) as p: r = np.stack(p.map(window, J + T, chunksize=2))
    ref = r[:len(J)].reshape(len(FIT + HELD), len(YEARS), -1); np.savez("runs/tree/ref.npz", ref=ref, true=r[len(J):], days=np.array([str(d) for d in FIT + HELD])); print(ref.shape, np.isfinite(r).all(), f"{time.time()-t0:.0f} s")
