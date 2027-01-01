"""The law of the rain that the grid does not see, learnt from ERA5 (``ncore.chaos.rain``): what the term birth.heat of the equation needs.

  python scripts/chaos/rain.py --data DIR            the rain of every day of DIR (fetched once, rain.npy) -> DIR/rain_law.npz

DIR holds the fields that ``scripts/chaos/era5_fetch.py`` wrote, one state a day at 00 UTC; the rain of a day is that of the 24 hours after it.
"""
import argparse
import datetime as dt
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos import era5, rain
from ncore.chaos.models import earth
from ncore.chaos.residual import harmonics


def fallen(data, meta):
    """``[day, lon, lat]`` mm in the 24 hours after every state, on the reanalysis' rows."""
    file = os.path.join(data, "rain.npy")
    if not os.path.exists(file):
        store = era5.Store(era5.WB2_64x32, cache=os.path.join(data, "cache"))
        np.save(file, store.read("total_precipitation_24hr", dt.date.fromisoformat(meta["start"]) + dt.timedelta(days=1), int(meta["days"]), 24).astype(np.float32))
    return np.load(file, mmap_mode="r")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--learn", type=int, default=2920, help="only the first so many days teach it (the later ones are for the tests)")
    ap.add_argument("--grid", default="T21")
    ap.add_argument("--layers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    fields, meta = earth.load(a.data)
    m = earth.Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), fields["zs"], a.grid, a.layers, by_scale=False)
    n = min(a.learn, fields["u"].shape[0])
    fell = np.maximum(np.asarray(fallen(a.data, meta)[:n], np.float64) * 1000.0 @ np.asarray(m.L, np.float64), 0.0)
    up = jax.jit(lambda days: jax.lax.map(lambda f: m.condensing(m.from_data(f)), days, batch_size=16))
    ascent = np.concatenate([np.asarray(up({k: jnp.asarray(fields[k][s:min(s + 64, n)]) for k in ("u", "v", "T", "ps")})) for s in range(0, n, 64)])
    year = 2.0 * np.pi * era5.day_of_year(dt.date.fromisoformat(meta["start"]), n) / 365.0
    year = np.asarray(harmonics(np.stack([np.sin(year), np.cos(year)], -1)))
    law, told = rain.learn(m.coords.horizontal, fell, year, ascent, rain.profile(m.sigma, m.dsig))
    rain.save(os.path.join(a.data, "rain_law.npz"), law)
    lat, show = np.degrees(np.asarray(m.lat)), lambda v, d=2: np.round(np.asarray(v), d)[::3]
    print(f"{n} days, {time.time() - t0:.0f} s; rain of a day {fell.mean((0, 1)) @ np.asarray(m.w_lat) / np.sum(m.w_lat):.2f} mm")
    print("latitude               ", show(lat, 0))
    print("a (season's rain)      ", show(law.of_season))
    print("b (mean ascent)        ", show(law.of_ascent))
    print("known beside the season", show(told["known"]))
    print("size of the chance     ", show(law.size), "before the truncation", show(told["raw"]))
    print(f"the model's waves carry {told['kept']:.2f} of the chance's variance; its shares by total wavenumber", np.round(told["spectrum"], 3))


if __name__ == "__main__":
    main()
