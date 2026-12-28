"""ERA5's long-run statistics for the start days on which the last equation is chosen (2005, 2007) -> runs/split/ref_sel.npz"""
import datetime as dt, sys, time, numpy as np  # noqa: E401
sys.path.insert(0, "scripts/discovery"); import tree_ref as TR  # noqa: E402
from ncore.discovery import periods
if __name__ == "__main__":
    from multiprocessing import Pool
    t0 = time.time(); D = [TR.last(dt.date.fromisoformat(str(d))) for y in (2005, 2007) for d in periods.dates_over([y], 4)]
    with Pool(24) as p: r = np.stack(p.map(TR.window, [(y, d) for d in D for y in TR.YEARS], chunksize=1))
    np.savez("runs/split/ref_sel.npz", ref=r.reshape(len(D), len(TR.YEARS), -1), days=np.array([str(d) for d in D])); print(r.shape, np.isfinite(r).all(), f"{time.time()-t0:.0f} s")
