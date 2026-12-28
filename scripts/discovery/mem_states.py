"""ERA5 every 6 h for 4 days from 24 start times of 2008-11, as model states (for the memory of the eddies, memory_form.py). The same way as eps_states.pkl, but long enough for a memory of days.
usage: mem_states.py shard nshards"""
import sys; I, N = int(sys.argv[1]), int(sys.argv[2]); sys.argv = sys.argv[:1]  # noqa: E401,E702
exec(open("scripts/discovery/rl_eq.py").read().split("FITD, HELD = TR.FIT")[0])
H = [12]; keep = {}


def rd(day): keep["r"] = R._on_model_surface({v: R._grid(x) for v, x in R._raw(day.year, (day - dt.date(day.year, 1, 1)).days, H[0]).items()}); return keep["r"]


R._read, R._clim = rd, lambda d: keep["r"]; out = []; t0 = time.time()
for j, d in enumerate([dt.date.fromisoformat(str(x)) for x in periods.dates_over([2008, 2009, 2010, 2011], 24)]):
    if j % N != I: continue
    T0 = dt.datetime(d.year, d.month, min(d.day, 27), 6 * (j % 4)); T0 = min(T0, dt.datetime(d.year, 12, 26)); q = []
    for i in range(17): tt = T0 + dt.timedelta(hours=6 * i); H[0] = tt.hour; q.append((jax.tree.map(np.asarray, R._state(tt.date())[0]), float(tt.timetuple().tm_yday), float(tt.hour)))
    out.append((j, q)); print(j, T0, f"{time.time()-t0:.0f} s", flush=True)
pickle.dump(out, open(f"runs/memform/states_{I}.pkl", "wb")); print("DONE", len(out))
