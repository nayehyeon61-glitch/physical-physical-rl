"""How fast the density of a real forecast spreads, scale by scale: the 50 members of ECMWF's ensemble (IFS ENS, from the
public WeatherBench 2 store, on the reanalysis' own 64 x 32 grid), read as the task ``earth`` reads its short-term
attractor (the meridional wind at 500 hPa and the temperature at 850 hPa as spherical-harmonic coefficients, sorted in
the scales of ``models.earth.TRACK_BANDS``).

    python scripts/chaos/ifs_spread.py --data data/era5 --chunks 30 --out runs/chaos/ifs_spread
    python scripts/chaos/ifs_spread.py --data data/era5 --chunks 30 --out runs/chaos/ifs_spread --of neuralgcm

``--of neuralgcm`` reads the 50 members of NeuralGCM's stochastic model for 2020 instead (Kochkov et al. 2024), a second judge of how
fast an equation's ensemble should spread; only the distance between its members, for the data here end before 2020.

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
NEURALGCM_ENS = "https://storage.googleapis.com/weatherbench2/datasets/neuralgcm_ens/2020-64x32_equiangular_conservative.zarr"
LEVELS = {"v_component_of_wind": 0, "temperature": 2}  # 500 and 850 hPa of the levels (500, 700, 850)


def growth(between, days):
    """Lorenz's law dE/dt = a E (1 - E) for the distance of two members ``[lead, scale]`` in units of the climate: the slope of
    log(E / (1 - E)) over the lead by scale, the days it was read from, and when half of the variance is lost."""
    y, rate, window = np.clip(between, 1e-4, 0.98), [], []
    for b in range(y.shape[1]):
        use = (days >= 0.5) & (y[:, b] < 0.7)
        rate.append(float(np.polyfit(days[use], np.log(y[use, b] / (1 - y[use, b])), 1)[0]))
        window.append([float(days[use][0]), float(days[use][-1])])
    return rate, window, [float(np.interp(np.sqrt(0.5), between[:, b], days)) for b in range(y.shape[1])]


def constant(between, days, edges=(0.5, 1, 2, 4, 7, 11, 15)):
    """Does a chaos term of constant strength give this curve? dV/dt = 2 alpha V (1 - sqrt V) + S (1 - V) for the variance V = E^2 of the
    difference of two members: alpha the growth by chaos, S what a noise newly makes (Dalcher & Kalnay 1987 with Lorenz's
    saturation). Both are fitted to the curve by scale; beside them the rate a(t) of dE/dt = a E (1 - E) from interval to interval, as
    it is and as the constant law has it. A rate that falls with the lead is no sign of a strength that does: the same
    noise is large beside a small difference and small beside a large one."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import least_squares
    use, logit, edges, out = days >= 0.5, (lambda e: np.log(e / (1 - e))), np.array(edges, float), []
    t = days[use]
    for y in np.asarray(between)[use].T:
        def curve(q):
            a, S, V0 = np.exp(q)
            return np.sqrt(np.clip(solve_ivp(lambda _, V: 2 * a * V * (1 - np.sqrt(np.clip(V, 0, 1))) + S * (1 - V), (t[0], t[-1]), [V0], t_eval=t, rtol=1e-8, atol=1e-10).y[0], 1e-9, 0.999999))
        fit = least_squares(lambda q: np.log(curve(q) / y), [np.log(0.4), np.log(1e-3), 2 * np.log(y[0])])
        rate = lambda e: (np.diff(logit(np.interp(edges, t, e))) / np.diff(edges)).round(3).tolist()  # noqa: E731
        out.append(dict(growth=round(float(np.exp(fit.x[0])), 4), noise=round(float(np.exp(fit.x[1])), 5), rms_of_log=round(float(np.sqrt((fit.fun**2).mean())), 4),
                        rate=rate(y), rate_if_constant=rate(curve(fit.x))))
    return dict(edges=edges.tolist(), by_scale=out)


def neuralgcm(a, store, coef, sd, band, size):
    """The distance between the members of NeuralGCM's ensembles, 4 starts to a chunk, every 12 hours to 15 days."""
    level = {500: None, 850: None}
    P = store._array("level", (0,)).tolist()
    level = {k: P.index(k) for k in level}
    chunks = np.unique(np.linspace(0, 732 // 4 - 1, a.chunks).astype(int))
    rng = np.random.default_rng(1)
    i, j = np.triu_indices(50, 1)
    few = rng.choice(len(i), 200, replace=False)
    i, j, days = i[few], j[few], np.arange(32) / 2.0
    band = np.asarray(band)

    def read(job):
        c, h = job
        v, T = (coef(store._array(name, (0, int(c), int(h), level[k], 0, 0))[:, :, :, 0]) / s for name, k, s in zip(("v_component_of_wind", "temperature"), (500, 850), sd))
        x = np.concatenate([v, T], -1)  # [50, 4 starts, 2 leads, D]
        apart = lambda q: np.sqrt((x[i, :, q] - x[j, :, q]) ** 2 @ band.T / band.shape[1]).mean(0)  # noqa: E731  the mean over the pairs of a start, as ``energy_score``
        return job, np.stack([(apart(q) ** 2).mean(0) for q in range(2)])

    t0, got = time.time(), {}
    with concurrent.futures.ThreadPoolExecutor(a.threads) as ex:
        for job, e in ex.map(read, [(c, h) for h in range(16) for c in chunks]):
            got[job] = e
    between = np.sqrt(np.concatenate([np.mean([got[c, h] for c in chunks], 0) for h in range(16)])) / size
    rate, window, half = growth(between, days)
    rec = {"starts": int(4 * len(chunks)), "members": 50, "leads_days": days.tolist(), "distance_of_two_members": between.round(4).tolist(),
           "growth_rate_per_day": np.round(rate, 3).tolist(), "fitted_over_days": window, "half_of_the_variance_lost_after_days": np.round(half, 2).tolist()}
    rec["constant_strength"] = constant(between, days)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(out / "neuralgcm_spread.json", "w"), indent=1)
    print(f"{4 * len(chunks)} ensembles in {time.time() - t0:.0f}s")
    for d, row in zip(days, rec["distance_of_two_members"]):
        print(f"  {d:5.2f} d ", row)
    print("growth rate per day", rec["growth_rate_per_day"], "fitted over", window, " half of the variance lost after", rec["half_of_the_variance_lost_after_days"], "days")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the directory written by era5_fetch.py (daily, 00 UTC)")
    ap.add_argument("--chunks", type=int, default=30, help="pairs of consecutive days the ensembles start from, spread over the years")
    ap.add_argument("--until", default="2019-12-15", help="the last start: the data must reach 15 days further")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--of", choices=("ifs", "neuralgcm"), default="ifs")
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
    store.root, store.cache = IFS_ENS if a.of == "ifs" else NEURALGCM_ENS, None
    store.meta = json.loads(store._get(".zmetadata"))["metadata"]
    leads = np.array([0, 6, 12, 24, 36, 48, 72, 96, 120, 168, 216, 264, 360])
    last = (dt.date.fromisoformat(a.until) - FIRST).days // 2
    chunks = np.unique(np.linspace(0, last, a.chunks).astype(int))

    def read(job):
        c, h = job
        v, T = (coef(store._array(name, (int(c), 0, int(h) // 6, 0, 0, 0))[::2, :, 0, k]) / s for (name, k), s in zip(LEVELS.items(), sd))
        return job, np.concatenate([v, T], -1)  # [2 starts at 00 UTC, 50, D]

    if a.of == "neuralgcm":
        return neuralgcm(a, store, coef, sd, band, size)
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
    days = leads / 24.0
    rate, window, half = growth(between, days)
    rec = {"starts": int(2 * len(chunks)), "members": 50, "leads_days": days.tolist(), "size": size.tolist(), "map_units": sd,
           "distance_of_two_members": between.round(4).tolist(), "error_of_a_member": err.round(4).tolist(), "error_of_the_mean": err_mean.round(4).tolist(),
           "score": (curve["score"].mean((1, 2)) / size).round(4).tolist(), "spread_over_error": (spread / err_mean).round(3).tolist(),
           "growth_rate_per_day": np.round(rate, 3).tolist(), "fitted_over_days": window, "half_of_the_variance_lost_after_days": np.round(half, 2).tolist(),
           "constant_strength": constant(between, days)}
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
