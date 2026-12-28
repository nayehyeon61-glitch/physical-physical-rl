"""Consecutive 6 h steps x_t -> x_t+1 -> x_t+2 on ERA5 (12-24): r_t = what the bare core misses in a step, dr = r_t+1 - r_t = how that law moves in time (the variational form).
Every term under every condition (21 x 96) against r and against dr, all pairs. usage: split_prep.py out=t mode=cuts | role=fit|sel|val [n=64]"""
src = open("scripts/discovery/rl_eq.py").read().split("FITD, HELD = TR.FIT")[0]; exec(src); exec(open("scripts/discovery/split_lib_season.py").read())
P = pickle.load(open(OUT + "prep.pkl", "rb")); SC = {k: jnp.asarray(1 / v, jnp.float32) for k, v in P["scale"].items()}; NF = 24 * NM * NB; il = jnp.array([list(R.lev).index(l) for l in LVP]); H = [12]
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
PART, NP = map(int, a["part"].split("/"))


@jax.jit
def one(s, an0, an1, doy, hour):  # as in split_prep.py, 24 classes; the whole and the zonal mean together
    post = lambda s: (lambda u, v, T, sp: (lambda o: jnp.concatenate([o["t"][il], o["u"][il], o["v"][il]]))(R.onp({"t": T / R.k["K"], "u": u / R.k["ms"], "v": v / R.k["ms"]}, sp)))(*sh.vor_div_to_uv_nodal(hz, s.vorticity, s.divergence), hz.to_nodal(s.temperature_variation) + R.ref[:, None, None], jnp.exp(hz.to_nodal(s.log_surface_pressure)))  # noqa: E731
    e6 = jax.lax.scan(lambda s, _: (step(s), None), s, None, length=R.steps_per_day // 4)[0]; r = (an1 - (post(e6) + an0 - post(s))) / 21600.
    m, bt, bu = pieces(s); mem = members(condvars(s, m), sun_6h(doy, hour), cuts); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure)); p = lambda x: R.onp({"x": x}, sp)["x"][il]; v = jax.vmap; w = jnp.sqrt(W)  # noqa: E731
    ms, ts, us = m * SC["m"][:, None, None, None], bt * SC["T"][:, None, None, None], bu * SC["U"][:, None, None, None, None]; pm, pt, pu, pc = v(p)(ms), v(p)(ts), v(v(p))(us), v(p)(mem)
    fT = jnp.einsum("klxy,mlxy,blxy->lkmbxy", pc, pm, pt * w).reshape(6, NF, -1); fU = jnp.einsum("klxy,mlxy,bclxy->lkmbcxy", pc, pm, pu * w).reshape(6, NF, -1); eT = (r[:6] * w).reshape(6, -1); eU = (jnp.stack([r[6:12], r[12:]], 1) * w).reshape(6, -1); pw = wa * sp[0] / R.k["Pa"] / 1e5
    hy, wy = jnp.einsum("klxy,mlxy,blxy,xy->kmbl", mem, ms, ts, pw), jnp.einsum("klxy,mlxy,bclxy,clxy,xy->kmbl", mem, ms, us, bu[0], pw); hm, wm = jnp.einsum("klxy,mlxy,blxy,y->kmbl", mem, ms, ts, pw.sum(0)) / 128, jnp.einsum("klxy,mlxy,bclxy,cly->kmbl", mem, ms, us, (bu[0] * pw).sum(-2)) / 128
    return {"T": (fT, eT), "U": (fU, eU)}, (hy * mass * 1004.6, wy * mass, hm * mass * 1004.6, wm * mass)


zm = lambda f: f.reshape(*f.shape[:-1], -1, 128, 64).sum(-2).reshape(*f.shape[:-1], -1) / 128 ** .5  # noqa: E731
gram = jax.jit(lambda o: {(t, z): (f @ f.transpose(0, 2, 1), jnp.einsum("lap,lp->la", f, e), (e ** 2).sum(1)) for t, (f, e) in ((t, x) for t, x in o.items()) for z, f, e in ((0, f, e), (1, zm(f), zm(e)))}); sub = jax.jit(lambda x, y: jax.tree.map(jnp.subtract, x, y))
A, D, hw, q, qd = None, None, 0, 0, 0; add = lambda x, y: {k: [np.asarray(v, np.float64) for v in y[k]] if x is None else [u + np.asarray(v) for u, v in zip(x[k], y[k])] for k in y}  # noqa: E731
for j, d in enumerate([dt.date.fromisoformat(str(x)) for x in periods.dates_over(YR, n)]):
    if j % NP != PART: continue
    d = min(d, dt.date(d.year, 12, 28)); T0 = dt.datetime(d.year, d.month, d.day, 6 * (j % 4)); X = [at(T0 + dt.timedelta(hours=6 * i)) for i in range(NST + 1)]; old = None
    for i in range(NST):
        o, h = one(X[i][0], jnp.asarray(X[i][1]), jnp.asarray(X[i + 1][1]), X[i][2], X[i][3]); A = add(A, gram(o)); hw = [np.asarray(x, np.float64) + (hw[k] if q else 0) for k, x in enumerate(h)]; q += 1
        if old is not None: D = add(D, gram(sub(o, old))); qd += 1
        old = o
    print(j, f"{time.time()-t0:.0f} s", flush=True)
pickle.dump((A, D, hw, q, qd), open(f"runs/split/season_{role}_{PART}.pkl", "wb"), protocol=4); print("DONE", role, PART, q, qd)
