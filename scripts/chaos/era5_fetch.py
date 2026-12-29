"""Fetch daily ERA5 fields for the stage-2 task ``earth`` from a public zarr store (WeatherBench 2 on Google Cloud).

    python scripts/chaos/era5_fetch.py --out data/era5 --start 2010-01-01 --years 10

Writes ``u.npy v.npy T.npy w.npy`` (``[day, level, lon, lat]``, float32), ``ps.npy`` (``[day, lon, lat]``), ``zs.npy``
(``[lon, lat]``, the surface's geopotential) and ``meta.json`` (the first day, the levels in Pa, the latitudes in
radians) into ``--out``: what ``ncore.chaos.models.earth.make_task`` reads. Ten years at 64 x 32 points and 13 levels
are 1.6 GB and take about a minute.
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos.era5 import WB2_64x32, Store  # noqa: E402

NAMES = (("geopotential_at_surface", "zs"), ("surface_pressure", "ps"), ("temperature", "T"), ("u_component_of_wind", "u"),
         ("v_component_of_wind", "v"), ("vertical_velocity", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--years", type=float, default=10.0)
    ap.add_argument("--store", default=WB2_64x32)
    ap.add_argument("--hour-step", type=int, default=24, help="hours between two states (the task's step)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store, start = Store(a.store, cache=str(out / "cache")), dt.date.fromisoformat(a.start)
    days = (dt.date(start.year + int(a.years), start.month, start.day) - start).days if float(a.years).is_integer() else int(a.years * 365.25)
    for var, name in NAMES:
        t0 = time.time()
        x = store.read(var, start, days, a.hour_step)
        if not np.isfinite(x).all():
            raise SystemExit(f"{var} has values that are not finite in this store")
        np.save(out / f"{name}.npy", x)
        print(f"{name:3s} {x.shape} in {time.time() - t0:.0f}s", flush=True)
    json.dump({"start": a.start, "days": days, "every_hours": a.hour_step, "source": a.store, "level": store.level.tolist(), "lat": store.lat.tolist()},
              open(out / "meta.json", "w"))


if __name__ == "__main__":
    main()
