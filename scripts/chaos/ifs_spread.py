"""How fast the density of a real forecast spreads, scale by scale: the 50 members of ECMWF's ensemble (IFS ENS, from the
public WeatherBench 2 store, on the reanalysis' own 64 x 32 grid), read as the task ``earth`` reads its short-term
attractor (the meridional wind at 500 hPa and the temperature at 850 hPa as spherical-harmonic coefficients, sorted in
the scales of ``models.earth.TRACK_BANDS``).

    python scripts/chaos/ifs_spread.py --data data/era5 --chunks 30 --out runs/chaos/ifs_spread

Two uses. The distance between two members from 6 hours on gives the growth rate of the error in every scale, which a
record of a few decades cannot give for the small scales (``era5.analog_growth``: their analogues start near
saturation). And the scores of the best operational ensemble against the same truth say what the ensemble of
``env.EnsembleEnv`` can hope for. All numbers are in units of the distance between two unrelated states of a season.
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
from ncore.chaos.era5 import Store  # noqa: E402

IFS_ENS = "https://storage.googleapis.com/weatherbench2/datasets/ifs_ens/2018-2022-64x32_equiangular_conservative.zarr"
FIRST = dt.date(2018, 1, 1)  # of the ensembles, which start every 12 hours
LEVELS = {"v_component_of_wind": 0, "temperature": 2}  # 500 and 850 hPa of the levels (500, 700, 850)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the directory written by era5_fetch.py (daily, 00 UTC)")
    ap.add_argument("--chunks", type=int, default=30, help="pairs of consecutive days the ensembles start from, spread over the years")
    ap.add_argument("--until", default="2019-12-15", help="the last start: the data must reach 15 days further")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp

    from ncore.chaos import tasks
    from ncore.chaos.env import energy_score
    from ncore.chaos.models.earth import load
    fields, meta = load(a.data)
    m = tasks.make("earth", data=a.data, days=800).model  # for its rows and its truncation
    start, n = dt.date.fromisoformat(meta["start"]), meta["days"]
    hz, lev = m.coords.horizontal, np.asarray(meta["level"])
    nodes = hz.nodal_shape[0] * len(meta["lat"])
    basis = jnp.eye(nodes, dtype=jnp.float32).reshape(nodes, hz.nodal_shape[0], len(meta["lat"])) @ m.L
    M = np.asarray(jax.jit(lambda e: jax.lax.map(lambda x: hz.to_modal(x).reshape(-1)[m.keep], e, batch_size=256))(basis))  # [nodes, coefficients]
    coef = lambda x: np.asarray(x, np.float32).reshape(x.shape[:-2] + (nodes,)) @ M  # noqa: E731
    truth = [coef(fields["v"][:, int(np.argmin(np.abs(lev - 5.0e4)))]), coef(fields["T"][:, int(np.argmin(np.abs(lev - 8.5e4)))])]
    # the unit of each map: the spread of the anomalies from the seasons' march, as the bank of the task has it
    doy = np.array([(start + dt.timedelta(int(i))).timetuple().tm_yday - 1 for i in range(n)]) % 365
    H = np.stack([f(2 * np.pi * k * doy / 365) for k in range(1, 4) for f in (np.sin, np.cos)] + [np.ones(n)], -1)
    sd = [float(np.sqrt(((x - H @ np.linalg.lstsq(H, x, rcond=None)[0]) ** 2).mean() * x.shape[1])) / np.sqrt(x.shape[1]) for x in truth]
    truth = np.concatenate([x / s for x, s in zip(truth, sd)], -1)
    band = jnp.asarray(m.band, jnp.float32)
    # two unrelated states of a season, scale by scale
    rng = np.random.default_rng(0)
    i = rng.integers(0, n, 6000)
    j = (i + 365 * rng.integers(1, n // 365, 6000) + rng.integers(-15, 16, 6000)) % n
    ok = np.abs(i - j) > 180
    size = np.sqrt((((truth[i[ok]] - truth[j[ok]]) ** 2).mean(0) @ m.band.T) / truth.shape[1])
    # the ensembles
    store = Store.__new__(Store)
    store.root, store.cache = IFS_ENS, None
    store.meta = json.loads(store._get(".zmetadata"))["metadata"]
    leads = np.array([0, 6, 12, 24, 36, 48, 72, 96, 120, 168, 216, 264, 360])
    last = (dt.date.fromisoformat(a.until) - FIRST).days // 2
    chunks = np.unique(np.linspace(0, last, a.chunks).astype(int))

    def read(job):
        c, h = job
        v, T = (coef(store._array(name, (int(c), 0, int(h) // 6, 0, 0, 0))[::2, :, 0, k]) / s for (name, k), s in zip(LEVELS.items(), sd))
        return job, np.concatenate([v, T], -1)  # [2 starts at 00 UTC, 50, D]

    t0, got = time.time(), {}
    score = jax.jit(jax.vmap(lambda t, y: (*energy_score(t, y, band), energy_score(t.mean(0, keepdims=True), y, band)[1])))
    with concurrent.futures.ThreadPoolExecutor(a.threads) as ex:
        for (c, h), t in ex.map(read, [(c, h) for h in leads for c in chunks]):
            day = (FIRST - start).days + 2 * c + np.arange(2) + h // 24
            y = truth[day] if h % 24 == 0 else np.full((2, truth.shape[1]), np.nan, np.float32)
            got[c, h] = [np.asarray(v) for v in score(jnp.asarray(t), jnp.asarray(y))]
    curve = {k: np.array([[got[c, h][q] for c in chunks] for h in leads]) for q, k in enumerate(("score", "error", "between", "error_of_mean"))}  # [lead, chunk, 2, B]
    rms = lambda x: np.sqrt((x**2).mean((1, 2))) / size  # noqa: E731
    between, err, err_mean = rms(curve["between"]), rms(curve["error"]), rms(curve["error_of_mean"])  # [lead, B]
    spread = between / np.sqrt(2.0)
    # Lorenz's law dE/dt = a E (1 - E) for the distance of two members: the slope of log(E / (1 - E)) over the lead
    y, days = np.clip(between, 1e-4, 0.98), leads / 24.0
    rate, window = [], []
    for b in range(y.shape[1]):
        use = (days >= 0.5) & (y[:, b] < 0.7)
        rate.append(float(np.polyfit(days[use], np.log(y[use, b] / (1 - y[use, b])), 1)[0]))
        window.append([float(days[use][0]), float(days[use][-1])])
    half = [float(np.interp(np.sqrt(0.5), between[:, b], days)) for b in range(y.shape[1])]  # half of the variance is lost
    rec = {"starts": int(2 * len(chunks)), "members": 50, "leads_days": days.tolist(), "size": size.tolist(), "map_units": sd,
           "distance_of_two_members": between.round(4).tolist(), "error_of_a_member": err.round(4).tolist(), "error_of_the_mean": err_mean.round(4).tolist(),
           "score": (curve["score"].mean((1, 2)) / size).round(4).tolist(), "spread_over_error": (spread / err_mean).round(3).tolist(),
           "growth_rate_per_day": np.round(rate, 3).tolist(), "fitted_over_days": window, "half_of_the_variance_lost_after_days": np.round(half, 2).tolist()}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(out / "ifs_spread.json", "w"), indent=1)
    print(f"{2 * len(chunks)} ensembles in {time.time() - t0:.0f}s")
    for q in ("distance_of_two_members", "error_of_the_mean", "spread_over_error", "score"):
        print(q)
        for d, row in zip(days, rec[q]):
            print(f"  {d:5.2f} d ", row)
    print("growth rate per day", rec["growth_rate_per_day"], "fitted over", window, " half of the variance lost after", rec["half_of_the_variance_lost_after_days"], "days")


if __name__ == "__main__":
    main()
