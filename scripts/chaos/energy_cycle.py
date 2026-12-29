"""The energy cycle, the heating and the overturning of free runs beside ERA5's: what the sun puts into the zonal available potential
energy, what the eddies take on from there to their own kinetic energy and to the jets, and the entropy that the heating takes out.

    python scripts/chaos/energy_cycle.py --data data/era5 --out runs/chaos/climate/cycle.json "P + N(x)=<states_*.npz of climate.py>" ...

Every free run is read as the reward reads it (``era5.Globe``), and ERA5 as the model's state on the same days. Prints W/m^2 (energies in
1e5 J/m^2, the entropy in mW/m^2/K) and the zonal-mean heating by latitude and layer where it differs most."""
import argparse
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import tasks  # noqa: E402

FLOWS = ("G_ZA", "C_ZA_EA", "C_EA_EK", "C_EK_ZK", "C_ZA_ZK", "C_TOPO")
STOCKS = ("E_ZA", "E_EA", "E_EK", "E_ZK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="name=states.npz")
    ap.add_argument("--data", required=True)
    ap.add_argument("--skip", type=int, default=30, help="days at the start of every run that do not count")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    task = tasks.make("earth", data=a.data)
    m, att, globe = task.model, task.attractor, task.model.globe
    zm = lambda x: x.mean(-2)  # noqa: E731

    @jax.jit
    def read(before, now):
        def one(q):
            f0, f = m.read(m.unflat(q[0])), m.read(m.unflat(q[1]))
            e = globe.energy_cycle(f, f0)
            return {**{k: e[k] * globe.mass for k in FLOWS + STOCKS + ("S_HEAT",)}, "Q": globe.heating(f, f0) * 86400.0, "v": zm(f["v"]), "w": zm(f["w"]), "T": zm(f["T"]), "u": zm(f["u"])}
        return jax.lax.map(one, (before, now), batch_size=32)

    def mean(F):  # [S, T, N] of consecutive days -> the means, and by start
        by = [{k: np.asarray(v).mean(0) for k, v in read(jnp.asarray(s[a.skip - 1:-1]), jnp.asarray(s[a.skip:])).items()} for s in F]
        return {k: np.mean([b[k] for b in by], 0) for k in by[0]}, {k: np.std([b[k] for b in by], 0, ddof=1) / np.sqrt(len(by)) for k in by[0]}

    flat, res = jax.jit(jax.vmap(m.flat)), {}
    for q in a.runs:
        name, path = q.rsplit("=", 1)
        z = np.load(path)
        F, starts = z["flat"], z["starts"]
        if "ERA5" not in res:
            res["ERA5"] = mean(np.stack([np.asarray(flat(jax.tree.map(lambda v: v[i + 1:i + F.shape[1] + 1], att.states))) for i in starts]))  # noqa: B023
        res[name] = mean(F)
    unit = {**dict.fromkeys(FLOWS, 1.0), **dict.fromkeys(STOCKS, 1e-5), "S_HEAT": 1e3}
    print(f"{time.time() - t0:.0f}s  W/m2, 1e5 J/m2, mW/m2/K; the standard error of the {len(starts)} runs behind it")
    for k, c in unit.items():
        print(f"{k:8s} " + "   ".join(f"{n}: {c * r[0][k]:6.2f} +- {c * r[1][k]:4.2f}" for n, r in res.items()))
    lat, p = np.degrees(globe.lat), np.asarray(globe.p) / 100.0
    band = [("90S-60S", lat < -60), ("60S-30S", (lat >= -60) & (lat < -30)), ("30S-10S", (lat >= -30) & (lat < -10)), ("10S-10N", np.abs(lat) <= 10), ("10N-30N", (lat > 10) & (lat <= 30)),
            ("30N-60N", (lat > 30) & (lat <= 60)), ("60N-90N", lat > 60)]
    w = np.cos(np.radians(lat))
    for k, what, c in (("Q", "zonal-mean heating, K/day", 1.0), ("w", "zonal-mean vertical motion omega, hPa/day", 864.0), ("T", "zonal-mean temperature, K", 1.0)):
        print(what, "(levels", p.round(0).tolist(), "hPa)")
        for n, r in res.items():
            print(f"   {n}")
            for title, s in band:
                v = c * (r[0][k][:, s] * w[s]).sum(-1) / w[s].sum()
                print(f"      {title:8s} " + " ".join(f"{x:7.2f}" for x in (v if n == "ERA5" else v - c * (res['ERA5'][0][k][:, s] * w[s]).sum(-1) / w[s].sum())) + ("" if n == "ERA5" else "   (minus ERA5)"))
    if a.out:
        json.dump({n: {k: {"mean": (unit[k] * r[0][k]).tolist(), "se": (unit[k] * r[1][k]).tolist()} for k in unit} for n, r in res.items()}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
