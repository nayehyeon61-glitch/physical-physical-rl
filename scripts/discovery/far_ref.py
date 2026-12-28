"""ERA5's statistics 101-118 days after four of the other start days (the season the long check of rl_parts_lead.py ends in), same days of the eight reference years -> runs/split/ref_far.npz"""
import datetime as dt, os, sys, numpy as np  # noqa: E401
sys.path.insert(0, "scripts/discovery"); import tree_ref as TR  # noqa: E402
from ncore.discovery import periods
from multiprocessing import Pool
SEL = [TR.last(dt.date.fromisoformat(str(d))) for y in (2005, 2007) for d in periods.dates_over([y], 4)][::2]
if __name__ == "__main__":
    with Pool(16) as p: r = np.stack(p.map(TR.window, [(y, d + dt.timedelta(80)) for d in SEL for y in TR.YEARS], chunksize=2))
    np.savez("runs/split/ref_far.npz", ref=r.reshape(4, 8, -1), days=np.array([str(d) for d in SEL])); print(r.shape, np.isfinite(r).all(), SEL)
