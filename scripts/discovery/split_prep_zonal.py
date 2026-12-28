"""ZONAL-MEAN part of split_prep.py (12-27, the user: W = main stream + eddies): the same steps, terms and pairs, every term and the miss replaced by their zonal mean. Eddy part = whole - this.
Consecutive 6 h steps x_t -> x_t+1 -> x_t+2 on ERA5 (12-24): r_t = what the bare core misses in a step, dr = r_t+1 - r_t = how that law moves in time (the variational form).
Every term under every condition (21 x 96) against r and against dr, all pairs. usage: split_prep.py out=t mode=cuts | role=fit|sel|val [n=64]"""
src = open("scripts/discovery/rl_eq.py").read().split("FITD, HELD = TR.FIT")[0]; exec(src); exec(open("scripts/discovery/split_lib.py").read())
P = pickle.load(open(OUT + "prep.pkl", "rb")); SC = {k: jnp.asarray(1 / v, jnp.float32) for k, v in P["scale"].items()}; NF = 21 * NM * NB; il = jnp.array([list(R.lev).index(l) for l in LVP]); H = [12]
R._read = lambda day: R._on_model_surface({v: R._grid(x) for v, x in R._raw(day.year, (day - dt.date(day.year, 1, 1)).days, H[0]).items()}); R._clim = lambda day: R.last
_rd = R._read
def _keep(day): R.last = _rd(day); return R.last  # noqa: E302
R._read = _keep
def at(t): H[0] = t.hour; s = R._state(t.date())[0]; r = R.last; return s, np.stack([r[v][list(R.lev).index(l)] for v in "tuv" for l in LVP]).astype(np.float32), float(t.timetuple().tm_yday), float(t.hour)  # noqa: E302
if MODE == "cuts":
    xs = []; f = jax.jit(lambda s: condvars(s, pieces(s)[0]))
    for k, d in enumerate(map(dt.date.fromisoformat, periods.dates_over([2008, 2009, 2010, 2011], 16))): xs.append(np.asarray(f(at(dt.datetime(d.year, d.month, d.day, 6 * (k % 4)))[0]))[:, :, :, np.abs(R.lat) < 70])
    x = np.stack(xs); np.savez(CUTS, cuts=np.quantile(x.transpose(1, 2, 0, 3, 4).reshape(5, L, -1), [1 / 3, 2 / 3], axis=-1).astype(np.float32)); print("cuts", f"{time.time()-t0:.0f} s"); sys.exit()
cuts = jnp.asarray(np.load(CUTS)["cuts"]); role = a["role"]; n = int(a.get("n", 64)); YR = {"fit": [2008, 2009, 2010, 2011], "sel": [2005, 2006, 2007], "val": [2016, 2017]}[role]; NST = 5
W = jnp.asarray(np.cos(np.radians(R.lat)) * (np.abs(R.lat) < 70), jnp.float32); W = W / (W.sum() * 128); mass = jnp.asarray(R.dsig * 1e5 / 9.81, jnp.float32); wa = jnp.asarray(np.cos(np.radians(R.lat)), jnp.float32); wa = wa / (wa.sum() * 128)
step = ti.step_with_filters(ti.imex_rk_sil3(R.eq, R.dt), R.filters)
COMP = {"T": [(7, 0), (1, 0), (0, 0), (0, 8), (5, 5), (1, 1), (2, 1), (4, 5)], "U": [(0, 0), (0, 4), (1, 1), (5, 8), (7, 5), (5, 1), (0, 1), (6, 4)]}  # the eight terms of split_check, for the step-by-step look
print({t: [(MU[m], BO[t][b]) for m, b in c] for t, c in COMP.items()})


@jax.jit
def one(s, an0, an1, doy, hour):  # features [NF, (2,) 6, pts] with the weight in, and the core's miss over 6 h
    post = lambda s: (lambda u, v, T, sp: (lambda o: jnp.concatenate([o["t"][il], o["u"][il], o["v"][il]]))(R.onp({"t": T / R.k["K"], "u": u / R.k["ms"], "v": v / R.k["ms"]}, sp)))(*sh.vor_div_to_uv_nodal(hz, s.vorticity, s.divergence), hz.to_nodal(s.temperature_variation) + R.ref[:, None, None], jnp.exp(hz.to_nodal(s.log_surface_pressure)))  # noqa: E731
    e6 = jax.lax.scan(lambda s, _: (step(s), None), s, None, length=R.steps_per_day // 4)[0]; r = (an1 - (post(e6) + an0 - post(s))) / 21600.
    m, bt, bu = pieces(s); mem = members(condvars(s, m), sun_6h(doy, hour), cuts); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure)); p = lambda x: R.onp({"x": x}, sp)["x"][il]; v = jax.vmap; w = jnp.sqrt(W)  # noqa: E731
    ms, ts, us = m * SC["m"][:, None, None, None], bt * SC["T"][:, None, None, None], bu * SC["U"][:, None, None, None, None]; pm, pt, pu, pc = v(p)(ms), v(p)(ts), v(v(p))(us), v(p)(mem)
    fT = jnp.einsum("klxy,mlxy,blxy->lkmbxy", pc, pm, pt * w).reshape(6, NF, -1); fU = jnp.einsum("klxy,mlxy,bclxy->lkmbcxy", pc, pm, pu * w).reshape(6, NF, -1)
    eT = (r[:6] * w).reshape(6, -1); eU = jnp.stack([r[6:12], r[12:]], 1) * w; pw = wa * sp[0] / R.k["Pa"] / 1e5
    heat = jnp.einsum("kmbly,y,l->kmbl", jnp.einsum("klxy,mlxy,blxy->kmbly", mem, ms, ts) / 128, pw.sum(0), mass) * 1004.6; work = jnp.einsum("kmbcly,cly,l->kmbl", jnp.einsum("klxy,mlxy,bclxy->kmbcly", mem, ms, us) / 128, (bu[0] * pw).sum(-2), mass)
    zm = lambda f: f.reshape(*f.shape[:-1], -1, 128, 64).sum(-2).reshape(*f.shape[:-1], -1) / 128 ** .5  # the squared length of the zonal mean  # noqa: E731
    return {"T": (zm(fT), zm(eT)), "U": (zm(fU), zm(eU.reshape(6, -1)))}, heat, work


@jax.jit
def gram(o): return {t: (f @ f.transpose(0, 2, 1), jnp.einsum("lap,lp->la", f, e), (e ** 2).sum(1)) for t, (f, e) in o.items()}


ci = {t: jnp.array([k * NM * NB + m * NB + b for k in range(21) for m, b in COMP[t]]) for t in "TU"}; small = jax.jit(lambda o: gram({t: (f[:, ci[t]], e) for t, (f, e) in o.items()})); sub = jax.jit(lambda x, y: jax.tree.map(jnp.subtract, x, y))
A = D = None; hw = 0; cr, cd, meta = [], [], []; ds = [dt.date.fromisoformat(str(x)) for x in periods.dates_over(YR, n)]; q = 0; add = jax.jit(lambda x, y: jax.tree.map(jnp.add, x, y))
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
for j, d in enumerate(ds):
    d = min(d, dt.date(d.year, 12, 28)); T0 = dt.datetime(d.year, d.month, d.day, 6 * (j % 4)); X = [at(T0 + dt.timedelta(hours=6 * i)) for i in range(NST + 1)]; old = None
    for i in range(NST):
        o, h, w_ = one(X[i][0], jnp.asarray(X[i][1]), jnp.asarray(X[i + 1][1]), X[i][2], X[i][3]); g = gram(o); A = g if A is None else add(A, g); hw = (np.asarray(h) + (hw[0] if q else 0), np.asarray(w_) + (hw[1] if q else 0)); q += 1; cr.append(jax.tree.map(np.asarray, small(o))); meta.append((j, i, X[i][3]))
        if old is not None: dd = sub(o, old); g = gram(dd); D = g if D is None else add(D, g); cd.append(jax.tree.map(np.asarray, small(dd)))
        old = o
    if j in (0, 3, n // 2): print(j, f"{time.time()-t0:.0f} s", {t: np.round(np.sqrt(np.asarray(A[t][2]) / q) * 86400, 2).tolist() for t in "TU"}, flush=True)
f = lambda G, c: {t: tuple(np.asarray(x, np.float32) / c for x in G[t]) for t in "TU"}  # noqa: E731
pickle.dump({"r": f(A, q), "d": f(D, len(cd)), "heat": hw[0] / q, "work": hw[1] / q, "cr": cr, "cd": cd, "meta": meta, "comp": COMP}, open(f"runs/split/prepz_{role}.pkl", "wb"), protocol=4); print(role, q, "steps", len(cd), "pairs", f"{time.time()-t0:.0f} s, finite", bool(np.isfinite(np.asarray(A["T"][0])).all()))
