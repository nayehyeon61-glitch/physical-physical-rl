"""rl_full.py with the equation in two parts, main stream and eddies, and the reward by case (12-27, the user): see parts_split_lead.py; reward by lead as well. Starts from every equation tried so far, runs/rl_full/full.pkl included.
eps acts on the eddies only. needs runs/split/ref_far.npz (far_ref.py). With the season as a condition and the heat budget (12-27). usage: rl_parts_season.py out=parts hours=48 [cycles rounds mem test=1]; resumes from runs/rl_parts/<out>.pkl; stops after a cycle if runs/rl_parts/STOP exists"""
import sys; sys.argv += ["arm=rl", "splits=1"]  # noqa: E401,E702
SRC = open("scripts/discovery/parts_split_season.py").read(); exec(SRC.split("rng = np.random.default_rng(SEED); root")[0]); exec("def gain_line" + SRC.split("def gain_line")[1].split("for rnd in range(ROUNDS):")[0]); import dataclasses, glob  # noqa: E401,E402
LOOP = "for rnd in range(ROUNDS):" + SRC.split("for rnd in range(ROUNDS):")[1].split("top = sorted(")[0]
assert LOOP.count("24. / (24 + len(EDGE))") == 1 and LOOP.count("range(ROUNDS)") == 1 and LOOP.count("    idn = {id(n)") == 1
LOOP = LOOP.replace("24. / (24 + len(EDGE))", "max(.1, 24. / (24 + len(EDGE)))").replace("range(ROUNDS)", "range(RND, RND + NR)").replace("or rnd == ROUNDS - 1", "or False"); LOOP = LOOP[:LOOP.index("    idn = {id(n)")]  # the guide keeps a tenth of the word; saved once a cycle
OUT = "runs/rl_parts/"; HOURS, CYC, NR, M, TEST = float(a.get("hours", 48)), int(a.get("cycles", 999)), int(a.get("rounds", 10)), int(a.get("mem", 4)), int(a.get("test", 0)); NAME = a.get("out", "full"); STATE = f"{OUT}{NAME}.pkl"
key = lambda e: repr(sorted((k, c) for k, c, _ in e)); say = lambda *x: print(*x, flush=True)  # noqa: E731
# ---- eps: up to three terms, each a direction f (Adv or Rot of a potential of the present state), a condition, mean and width per class, memory
NE = 3; FN = [f"{o}({d})" for o in ("Adv", "Rot") for d in DI]; DE = (1, 3, 5, 7, 10, 14, 20); SHORT, LATE = [0, 1, 2], [3, 4, 5, 6]; NTH = 7; LO, HI = np.array([-.3] * 3 + [np.log(.003)] * 3 + [np.log(.1)]), np.array([.3] * 3 + [np.log(.3)] * 3 + [np.log(8.)])
ll = jnp.asarray(hz.modal_axes[1]); LOW = jnp.asarray(hz.mask) * (ll <= 8) * (ll > 0); WN = jnp.asarray(np.cos(np.radians(np.asarray(R.lat))) / np.cos(np.radians(np.asarray(R.lat))).mean(), jnp.float32)
SF = {t: jnp.asarray([0. if t == "T" and b == 10 else SC0[t][8] / SC0[t][b] for b in range(2, 12)], jnp.float32) for t in "TU"}  # every f as strong as the wind's own advection Rot(Psi); Rot(T, T) = 0


def noise(k): z = jax.random.normal(k, (NE, *hz.modal_shape)) * LOW; n = jax.vmap(hz.to_nodal)(z); return z / jnp.sqrt((n ** 2 * WN).mean((-2, -1), keepdims=True) + 1e-20)


def earr(eps):  # [(split, f, theta, moved)] -> arrays
    E = dict(on=np.zeros(NE, np.float32), s=np.zeros(NE, np.int32), f=np.zeros(NE, np.int32), mv=np.zeros(NE, np.float32), m=np.zeros((NE, 3), np.float32), sd=np.zeros((NE, 3), np.float32), tau=np.ones(NE, np.float32))
    for i, (s, f, th, mv) in enumerate(eps): E["on"][i], E["s"][i], E["f"][i], E["mv"][i], E["m"][i], E["sd"][i], E["tau"][i] = 1, s, f, mv, th[:3], np.exp(th[3:6]), np.exp(th[6])
    return E


def along(s, f, mv):  # u_f of temperature [L, x, y] and wind [2, L, x, y], eddy part; moved: the direction is taken from the other side of the earth, so it knows nothing of the state here
    c = R._flow_ctx(s, R._features(s, 0., 0.)); g = lambda x: jnp.stack(hz.cos_lat_grad(hz.to_modal(x))); g = lambda x: jnp.stack([hz.to_nodal(y) for y in hz.cos_lat_grad(hz.to_modal(x))]); k2 = hz.sec2_lat * R.k["m"] ** 2  # noqa: E731
    G = jnp.stack([g(c[d]) for d in DI]); gT = G[3]; gU = [g(c["u"] * EA[i] + c["v"] * NO[i]) for i in range(3)]; out = []
    for i in range(f.shape[0]):
        p = G[f[i] % 5]; p = jnp.where(mv[i] > 0, jnp.roll(p, 64, -2), p); o = lambda x: jnp.where(f[i] < 5, p[0] * x[0] + p[1] * x[1], p[0] * x[1] - p[1] * x[0]) * k2; q = [o(x) for x in gU]  # noqa: E731,B023
        out.append(tuple(x - zm(x) for x in (o(gT) * SF["T"][f[i]], jnp.stack([sum(x * e[j] for j, x in enumerate(q)) for e in (EA, NO)]) * SF["U"][f[i]])))
    return out


def etend(s, E, zn, sun):  # zn [NE, x, y]
    mem = members(condvars(s, pieces(s)[0]), sun, cuts).reshape(8, 3, L, 128, 64); mem = jnp.concatenate([jnp.full((1, 3, L, 128, 64), 1 / 3, mem.dtype), mem]); dT = dU = 0
    for i, (t, u) in enumerate(along(s, E["f"], E["mv"])): e = E["on"][i] * jnp.einsum("klxy,kxy->lxy", mem[E["s"][i]], E["m"][i][:, None, None] + E["sd"][i][:, None, None] * zn[i]); dT = dT + e * t; dU = dU + e * u
    dU = dU * R.k["ms"] * R.k["s_inv"]; vor, div = sh.uv_nodal_to_vor_div_modal(hz, dU[0], dU[1]); return pe.State(vorticity=vor, divergence=div, temperature_variation=hz.to_modal(dT * R.k["Ks"]), log_surface_pressure=0 * s.log_surface_pressure, tracers={"specific_humidity": 0 * s.tracers["specific_humidity"]})


def erun(days, first):
    n = R.steps_per_day

    def one(c, A, E, sh_, doy):
        def quarter(c, j):
            s, z, key = c; key, k = jax.random.split(key); r = jnp.exp(-.25 / E["tau"])[:, None, None]; zn = jax.vmap(hz.to_nodal)(z)

            def step(s, i):
                sun = sun_now(doy, 12. + (first * n + j * (n // 4) + i + .5) * 24. / n)

                class Term(ti.ExplicitODE):
                    def explicit_terms(self, state): return jax.tree.map(jnp.add, tend(state, A, sun), etend(state, E, zn, sun))
                return ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters)(s), None
            s = jax.lax.scan(step, s, jnp.arange(n // 4))[0]; return (s, r * z + jnp.sqrt(1 - r * r) * noise(k), key), None

        def day(c, d): c = jax.lax.scan(quarter, c, 4 * d + jnp.arange(4))[0]; return c, R._post(c[0]) + sh_
        return jax.lax.scan(day, c, jnp.arange(days))
    return one


@jax.jit
@jax.vmap
def e20(s, k, A, E, sh_, doy):
    k, k1, k2 = jax.random.split(k, 3); s = dataclasses.replace(s, temperature_variation=s.temperature_variation + hz.to_modal(.1 * R.k["K"] * jax.random.normal(k1, (L, *hz.nodal_shape)))); c, o = erun(20, 0)((s, noise(k2), k), A, E, sh_, doy); return c, o[jnp.array(DE) - 1]


@jax.jit
@jax.vmap
def e40(c, A, E, sh_, doy): o = erun(20, 20)(c, A, E, sh_, doy)[1]; return TR.stats(o[jnp.array(TR.OFF) - 21], jnp)


FAR = np.arange(0, 8, 2); ZF = np.load("runs/split/ref_far.npz"); assert [str(d) for d in ZF["days"]] == [str(SELD[i]) for i in FAR]; MUF = ZF["ref"].mean(1); BF = 16; FAR0 = {}


@jax.jit
@jax.vmap
def go120(s, A, sh_, doy): s, a_ = runner(100, 0)(s, A, sh_, doy); o = runner(18, 100)(s, A, sh_, doy)[1]; return TR.stats(o[jnp.array(TR.OFF) - 21], jnp), jnp.isfinite(a_).all() & jnp.isfinite(o).all()


def far(eqs):  # days 101-118 from four of the other start days, against ERA5's statistics of that season: (finite, mean state, motion), errors as in days 21-40
    ix = IDX["sel"][FAR]; co = [coef(e) for e in eqs]; flat = [(k, j) for k in range(len(eqs)) for j in range(4)]; got = []
    for s in range(0, len(flat), BF): c = flat[s:s + BF]; pad = c + [c[-1]] * (BF - len(c)); i = np.array([ix[x[1]] for x in pad]); r = go120(take(X, i), stackA([co[x[0]] for x in pad]), jnp.asarray(SH[i], jnp.float32), jnp.asarray(DOY[i])); got += [(np.asarray(r[0])[j], bool(r[1][j])) for j in range(len(c))]
    NSIM[0] += len(flat) * 118; out = []
    for k in range(len(eqs)): g = got[4 * k:4 * k + 4]; z = np.clip((np.stack([x[0] for x in g]) - MUF) / SD, -20, 20); out.append((all(x[1] for x in g) and np.isfinite(z).all(), np.abs(z[:, :nm]).mean() / FL[0], np.abs(z[:, nm:]).mean() / FL[1]))
    return out


def repay():  # every reward anew, the untested ones with the expected loss
    NODES[0]["far"] = 0.; q = [n["far"] for n in NODES[1:] if n.get("full") and "far" in n]; FE[0] = float(np.median(q)) if len(q) >= 3 else 0.
    for n in NODES:
        if n.get("full"): n["JR"] = total(n)


def far_check(ns, rs):  # what days 101-118 lose against days 21-40, both measured by the bare core's; more than .1 is taken off the reward
    if not FAR0: _, FAR0["m"], FAR0["v"] = far([()])[0]; say(f"   bare core, days 101-118: mean state {FAR0['m']:.1f} variability {FAR0['v']:.1f}")
    for n, r, (ok, m, v) in zip(ns, rs, far([n["eq"] for n in ns])):
        n["farm"], n["farv"] = float(m / FAR0["m"]), float(v / FAR0["v"])
        if not ok: n.update(J=2., JR=2., full=False, tried=True); say(f"   out, does not last 118 days: {short(n['eq'])}"); continue
        n["far"] = .25 * max(0., n["farm"] + n["farv"] - r["rm"] - r["rv"] - .1); say(f"   days 101-118 of the bare core's error: mean state {n['farm']:.2f} (days 21-40 {r['rm']:.2f}), motion {n['farv']:.2f} ({r['rv']:.2f}), taken off {n['far']:.3f} | J {n['J']:.3f}, {len(n['eq'])} terms")


YE = {}


def ensemble(eq, epss, on, seed, long=False):  # every eps set: same start days, same first errors, same random numbers -> CRPS [set, start, lead], long score [set]
    idx = IDX[on]; n = len(idx); A = coef(eq)
    if on not in YE: YE[on] = np.stack([np.stack([TR.day(ALLD[i] + dt.timedelta(k)) for k in DE]) for i in idx]).astype(np.float32)
    flat = [(q, i, j) for q in range(len(epss)) for j in range(M) for i in range(n)]; Es = [earr(e) for e in epss]; f, st = [], []; ks = jax.random.split(jax.random.key(seed), M * n)
    for s in range(0, len(flat), B):
        c = flat[s:s + B]; pad = c + [c[-1]] * (B - len(c)); i = np.array([idx[x[1]] for x in pad]); arg = (stackA([A] * B), stackA([Es[x[0]] for x in pad]), jnp.asarray(SH[i], jnp.float32), jnp.asarray(DOY[i])); c2, o = e20(take(X, i), ks[np.array([x[2] * n + x[1] for x in pad])], *arg); f.append(np.asarray(o)[:len(c)])
        if long: st.append(np.asarray(e40(c2, *arg))[:len(c)])
    NSIM[0] += len(flat) * (40 if long else 20); f = np.concatenate(f).reshape(len(epss), M, n, len(DE), 8, 128, 64); y = YE[on]; W = np.asarray(W2); out = np.zeros((len(epss), n, len(DE), 8))
    for q in range(len(epss)): x = f[q]; pair = sum(np.abs(x[i] - x[j]) for i in range(M) for j in range(i)) / (M * (M - 1)); out[q] = ((np.abs(x - y).mean(0) - pair) * W).mean((-2, -1))
    lg = None
    if long: zs = (np.concatenate(st).reshape(len(epss), M, n, -1).mean(1) - MUR[idx]) / SD; b = BASE[on]; lg = np.array([.5 * np.abs(np.clip(z[:, :nm], -20, 20)).mean() / FL[0] / b["mean"] + .5 * np.abs(np.clip(z[:, nm:], -20, 20)).mean() / FL[1] / b["var"] if np.isfinite(z).all() else 9. for z in zs])
    return out, lg


gains = lambda new, ref: (lambda g: np.stack([g[:, SHORT].mean(1), g[:, LATE].mean(1)], 1))(np.nan_to_num((1 - new / ref).mean(-1), nan=-1.))  # [start, (days 1-5, days 7-20)] by part of the reference's CRPS  # noqa: E731
zsc = lambda g: g.mean(0) / (g.std(0, ddof=1) / len(g) ** .5 + 1e-9)  # noqa: E731
# ---- the compass per condition: consecutive steps of ERA5, what the standing equation still misses
if not os.path.exists("runs/split/eps_states.pkl"):
    H = [12]; keep = {}; old = (R._read, R._clim)

    def rd(day): keep["r"] = R._on_model_surface({v: R._grid(x) for v, x in R._raw(day.year, (day - dt.date(day.year, 1, 1)).days, H[0]).items()}); return keep["r"]
    R._read, R._clim = rd, lambda d: keep["r"]; q = []
    for j, d in enumerate([dt.date.fromisoformat(str(x)) for x in periods.dates_over([2008, 2009, 2010, 2011], 24)]):
        T0 = dt.datetime(d.year, d.month, min(d.day, 27), 6 * (j % 4))
        for i in range(5): tt = T0 + dt.timedelta(hours=6 * i); H[0] = tt.hour; s = R._state(tt.date())[0]; q.append((jax.tree.map(np.asarray, s), np.stack([keep["r"][v][list(R.lev).index(l)] for v in "tuv" for l in LVP]).astype(np.float32), float(tt.timetuple().tm_yday), float(tt.hour)))
    R._read, R._clim = old; pickle.dump(q, open("runs/split/eps_states.pkl", "wb"))
ES = pickle.load(open("runs/split/eps_states.pkl", "rb")); il6 = jnp.array([list(R.lev).index(l) for l in LVP]); la = np.asarray(R.lat); PAT = jnp.asarray(np.stack([((la >= p) & (la < p + 35))[None, :] * (np.arange(128) // 16 == q)[:, None] * np.cos(np.radians(la)) for p in (-70, -35, 0, 35) for q in range(8)]), jnp.float32); PAT = PAT / PAT.sum((1, 2), keepdims=True)


@jax.jit
def miss(s, an0, an1, A, doy, hour):  # the step with the equation in, against ERA5; then the miss laid along every f, by class and patch
    n = R.steps_per_day
    p3 = lambda s: (lambda uv, sp: (lambda o: jnp.stack([o["t"][il6], o["u"][il6], o["v"][il6]]))(R.onp({"t": (hz.to_nodal(s.temperature_variation) + R.ref[:, None, None]) / R.k["K"], "u": uv[0] / R.k["ms"], "v": uv[1] / R.k["ms"]}, sp)))(sh.vor_div_to_uv_nodal(hz, s.vorticity, s.divergence), jnp.exp(hz.to_nodal(s.log_surface_pressure)))  # noqa: E731

    def step(s, i):
        sun = sun_now(doy, hour + (i + .5) * 24. / n)

        class Term(ti.ExplicitODE):
            def explicit_terms(self, state): return tend(state, A, sun)
        return ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters)(s), None
    e = jax.lax.scan(step, s, jnp.arange(n // 4))[0]; r = ((an1 - an0).reshape(3, 6, 128, 64) - (p3(e) - p3(s))) / 21600.; sp = jnp.exp(hz.to_nodal(s.log_surface_pressure)); on = lambda x: R.onp({"x": x}, sp)["x"][il6]  # noqa: E731
    mem = jax.vmap(on)(members(condvars(s, pieces(s)[0]), sun_6h(doy, hour), cuts)); F = [jnp.stack([jnp.concatenate([on(t)[None], jax.vmap(on)(u)]) for t, u in along(s, jnp.arange(10), jnp.full(10, mv))]) for mv in (0., 1.)]; return r, jnp.stack(F), mem  # F [2, 10, 3, 6, x, y]


@jax.jit
def lay(r, F, mem, sig): r = r / sig; F = F / sig; return jnp.einsum("vclxy,mfclxy,klxy,pxy->mfkp", r[None], F, mem, PAT), jnp.einsum("mfclxy,klxy,pxy->mfkp", F ** 2, mem, PAT), jnp.einsum("clxy,pxy->", r ** 2, PAT)


def compass(eq, ntop=0):
    A = jax.tree.map(jnp.asarray, coef(eq)); nx = [k for k in range(len(ES)) if k % 5 < 4]; sig = 0.; res = []
    for k in nx[::7]: r = miss(jax.tree.map(jnp.asarray, ES[k][0]), ES[k][1], ES[k + 1][1], A, ES[k][2], ES[k][3])[0]; sig = sig + (r ** 2 * PAT.mean(0) * 32).mean((2, 3)) / len(nx[::7])
    sig = jnp.sqrt(sig)[..., None, None]
    for k in nx: res.append([np.asarray(x) for x in lay(*miss(jax.tree.map(jnp.asarray, ES[k][0]), ES[k][1], ES[k + 1][1], A, ES[k][2], ES[k][3]), sig)])
    b = np.stack([x[0] for x in res]); G = np.stack([x[1] for x in res]); e = np.mean([x[2] for x in res]) / 32 * 32; out = {}  # [step, moved, f, class, patch]
    for s in range(9):
        c = [0, 1, 2] if s == 0 else cl(s); bs, Gs = b[:, :, :, c], G[:, :, :, c]
        if s == 0: bs, Gs = bs.sum(3, keepdims=True), Gs.sum(3, keepdims=True)
        m = bs.sum((0, 4)) / Gs.sum((0, 4)); d = bs - m[None, ..., None] * Gs; v = (d ** 2).mean((0, 4)); g2 = (Gs ** 2).mean((0, 4)); w = d.reshape(-1, 4, *d.shape[1:]); c1 = (w[:, :-1] * w[:, 1:]).mean((0, 1, 5)); ex = v[0] - v[1] * g2[0] / g2[1]; s2 = np.maximum(ex, 0) / g2[0]; ce = (c1[0] - c1[1] * g2[0] / g2[1]).sum(-1) / np.maximum(ex.sum(-1), 1e-12)
        tau = np.where(ex.sum(-1) > 0, -.25 / np.log(np.clip(ce, .1, .95)), .5); gain = (np.maximum(ex, 0) / Gs[:, 0].mean((0, 3)) + np.maximum(m[0] ** 2 - m[1] ** 2, 0) * Gs[:, 0].mean((0, 3))).sum(-1) * 32 / e
        for f in range(10): x = np.concatenate([np.broadcast_to(m[0, f], 3), np.log(np.broadcast_to(np.sqrt(s2[f]), 3) + 1e-4), [np.log(tau[f])]]); out[s, f] = (float(gain[f]), np.clip(x, LO + 1e-3, HI - 1e-3))
    return out


def climb(TH, X_, F_, sig):  # the critic: a ridge quadratic on what was tried for this direction and condition
    x, y = np.stack(X_), np.array(F_); mu, sd = x.mean(0), x.std(0) + 1e-6; ph = lambda z: np.concatenate([np.ones((len(z), 1)), z, z * z], 1); q = ph((x - mu) / sd); w = np.linalg.solve(q.T @ q + 1. * np.eye(q.shape[1]), q.T @ (y - np.median(y))); z0 = (TH - mu) / sd; z = z0.copy(); r = 1.5 * sig / sd  # noqa: E731
    for _ in range(30): g = w[1:1 + NTH] + 2 * w[1 + NTH:] * z; z = np.clip(z + .1 * g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9), z0 - r, z0 + r)
    return z * sd + mu


show = lambda e: f"eps[{'all' if e[0] == 0 else SPLIT[e[0]-1]}]·{FN[e[1]]} mean " + "/".join(f"{x:+.3f}" for x in e[2][:3]) + " width " + "/".join(f"{x:.3f}" for x in np.exp(e[2][3:6])) + f" memory {np.exp(e[2][6]):.1f} d"  # noqa: E731
# ---- start: a saved state, or everything the first arms have tried (same start days, same truth, same score)
simulate([()], "sel"); b0 = simulate([()])[0]; T00 = time.time()
if os.path.exists(STATE):
    q = pickle.load(open(STATE, "rb")); NODES, EDGE, log, ARMS, ACC, RND, CY, USED, HIST, rng = (q[k] for k in ("nodes", "edge", "log", "arms", "acc", "rnd", "cy", "used", "hist", "rng")); q["kinds"] = [tuple(k) for k in q["kinds"]]; O = len(q["kinds"]) // 3
    if O != NK0:  # a state from before the season: the same terms under their new numbers, an empty column for the new condition
        assert O == 1536 and q["kinds"][:O] == KIND[:O]; mv_ = lambda e: tuple((k // O * NK0 + k % O, c, l) for k, c, l in e); f0_ = 108; i2 = f0_ + 8 + NM + 2 * NB + 5 + 8  # noqa: E731
        for n in NODES: n["eq"] = mv_(n["eq"]); n["up"] = tuple(k // O * NK0 + k % O for k in n["up"])
        EDGE = [(p, c, np.insert(f, (f0_ + 8, i2), 0.)) for p, c, f in EDGE]; assert all(len(f) == f2_ + 13 for _, _, f in EDGE); say("the state is from before the season: carried over")
    SEEN = {key(n["eq"]): n for n in NODES}; NSIM[0] = q["nsim"]; say(f"resumed: cycle {CY}, {len(NODES)} equations")
else:
    rng = np.random.default_rng(SEED); b0.update(par=None, kids=0, up=()); NODES, SEEN, EDGE, log, ARMS, ACC, RND, CY, USED, HIST = [b0], {key(()): b0}, [], [], {}, [], 0, 0, 0., []
    for p in (sorted(glob.glob("runs/rl_split/rl_cond_0.pkl")) if a.get("few") else sorted(glob.glob("runs/rl_split/*_[0-9].pkl")) + glob.glob("runs/rl_full/full.pkl")):
        q = pickle.load(open(p, "rb")); nd = q["nodes"]; assert [tuple(k) for k in q["kinds"]] == KIND[:len(q["kinds"])]; mp = {0: b0}; new = 0
        for n in nd:
            if n.get("full"): n["rm"], n["rv"], n["gr"] = n["mean"] / b0["mean"], n["var"] / b0["var"], np.nan
        for i, n in enumerate(nd):
            if i == 0: continue
            if key(n["eq"]) in SEEN: mp[i] = SEEN[key(n["eq"])]; continue
            par = mp[n["par"]]; n["par"] = par; n["kids"] = 0; par["kids"] += 1; mp[i] = SEEN[key(n["eq"])] = n; NODES.append(n); new += 1
        say(f"  {p}: {new} new equations, lowest J {min(n['J'] for n in nd):.3f}")
    ac = {}
    for n in NODES[1:]:  # the features of the edges, found again
        p = n["par"]
        if id(p) not in ac: x = actions(p["eq"], (0,)); ac[id(p)] = ({key(q[0]): q for q in x})
        q = ac[id(p)].get(key(n["eq"]))
        if q is not None and "rm" in p: EDGE.append((p, n, feats(p, [q])[0]))
    say(f"tree: {len(NODES)} equations, {len(EDGE)} edges to learn from, {time.time()-T00:.0f} s")
ACT = {}


def save():
    idn = {id(n): i for i, n in enumerate(NODES)}; nd = [{k: v for k, v in n.items() if k != "par"} | {"par": idn.get(id(n["par"]))} for n in NODES]; q = dict(nodes=nd, edge=[(idn[id(p)], idn[id(c)], f) for p, c, f in EDGE], log=log, arms=ARMS, acc=ACC, rnd=RND, cy=CY, used=USED, hist=HIST, rng=rng, nsim=NSIM[0], kinds=KIND)
    pickle.dump(q, open(STATE + ".new", "wb")); os.replace(STATE + ".new", STATE)


if EDGE and isinstance(EDGE[0][0], int):
    for n in NODES: n["par"] = NODES[n["par"]] if n["par"] is not None else None
    EDGE = [(NODES[i], NODES[j], f) for i, j, f in EDGE]
repay()  # a tree saved before the reward by lead: the same runs, paid anew
top_node = lambda: min([n for n in NODES if n.get("full") and "farm" in n] or [n for n in NODES if n.get("full")], key=lambda n: n["JR"])  # noqa: E731
while CY < CYC and USED < HOURS * 3600 and not os.path.exists(OUT + "STOP"):
    tc = time.time(); say(f"\n==== cycle {CY + 1} ({USED/3600:.1f} h so far, {dt.datetime.now():%m-%d %H:%M})")
    if len(EDGE) > 4000: EDGE = [EDGE[i] for i in np.sort(rng.permutation(len(EDGE))[:4000])]
    if len(ACT) > 60: ACT = {}
    exec(LOOP); RND += NR; save()  # saved here too: a crash later in the cycle must not cost the rounds
    for _ in range(4):  # the head of the tree has to stand on other start days as well
        t = [n for n in sorted((n for n in NODES if n.get("full")), key=lambda n: n["JR"])[:3] if "other" not in n or "farm" not in n]
        if not t: break
        rs = simulate([n["eq"] for n in t], "sel")
        for n, r in zip(t, rs):
            n["other"] = r["J"]
            if r.get("full") and not np.isfinite(n.get("gr", np.nan)): n["gr"] = r["gr"]; n["JR"] = float(total(n))
            if not r.get("full"): n.update(J=2., JR=2., full=False, tried=True); say(f"   out, blows up on other start days: {short(n['eq'])}")
        q = [(n, r) for n, r in zip(t, rs) if n.get("full")]
        if q: far_check(*zip(*q)); repay()
    n0 = top_node(); eq = n0["eq"]; tf = time.time() - tc; say(f"F: reward {n0['JR']:.3f}, J {n0['J']:.3f}, other days {n0.get('other', np.nan):.3f}, {len(eq)} terms (whole / mean / eddy {[sum(part(k) == p for k, _, _ in eq) for p in range(3)]}), {line(n0)}, {tf:.0f} s\n   {short(eq)}")
    # ---- eps on the best equation
    t1 = time.time(); cp = compass(eq); mx = max(v[0] for v in cp.values()) + 1e-12; have = {(e[0], e[1]) for e in ACC}; u = {}
    for k, (w, _) in cp.items(): r = ARMS.get(k, {"r": []})["r"]; u[k] = (.01 * w / mx + sum(r)) / (1 + len(r)) + rng.normal() * .004 / (1 + len(r)) ** .5 - 9 * (k in have or w <= 0)
    say("compass, share of the step's miss that one eps per patch would take beyond the moved f, %:", ", ".join(f"{'all' if k[0] == 0 else SPLIT[k[0]-1]}·{FN[k[1]]} {100*cp[k][0]:.2f}" for k in sorted(cp, key=lambda k: -cp[k][0])[:5]))
    k = max(u, key=u.get); arm = ARMS.setdefault(k, {"r": [], "X": [], "F": []}); mu = arm.get("mu", cp[k][1]).copy(); sg = np.array([.04] * 3 + [.6] * 3 + [.6]); arm["X"], arm["F"] = arm["X"][-48:], arm["F"][-48:]; stand = ACC if len(ACC) < NE else sorted(ACC, key=lambda e: -e[4])[:NE - 1]; stand = [e[:4] for e in stand]
    for g in range(1 if TEST else 3):
        th = mu + sg * rng.normal(size=(7, NTH)); th[0] = mu
        if len(arm["X"]) >= 14: th[4:] = climb(th[4:], arm["X"], arm["F"], sg)
        th = np.clip(th, LO, HI); cr, _ = ensemble(eq, [stand] + [stand + [(*k, x, 0.)] for x in th], "fit", int(rng.integers(1 << 30))); gn = np.stack([gains(c, cr[0]).mean(0) for c in cr[1:]]); fit = gn.min(1) + .1 * gn.mean(1)
        arm["X"] += list(th); arm["F"] += list(np.clip(fit, -.5, 1)); el = th[np.argsort(-fit)[:3]]; sg = np.sqrt(((el - mu) ** 2).mean(0) + (.3 * .6 ** g * sg) ** 2); mu = np.clip(el.mean(0), LO, HI); say(f"   {show((*k, mu, 0.))} | best of the seven: days 1-5 {100*gn[fit.argmax(), 0]:+.1f} %, days 7-20 {100*gn[fit.argmax(), 1]:+.1f} %")
    arm["mu"] = mu; new = (*k, mu, 0.); old = [e[:4] for e in ACC]; cr, lg = ensemble(eq, [[], old, stand + [new], stand + [(*k, mu, 1.)]], "sel", int(rng.integers(1 << 30)), long=True); g0, g1, g2 = gains(cr[2], cr[0]), gains(cr[2], cr[1]), gains(cr[2], cr[3])
    ok = bool((g1.mean(0) > 0).all() and (zsc(g1) >= 2).all() and zsc(g2)[0] >= 2 and g2.mean(0)[1] > 0 and lg[2] <= 1.02 * lg[1]); arm["r"].append(float(np.clip(g2.mean(0).min(), -.05, .05)))
    f2 = lambda g: f"{100*g.mean(0)[0]:+.2f} % (z {zsc(g)[0]:.1f}), days 7-20 {100*g.mean(0)[1]:+.2f} % (z {zsc(g)[1]:.1f})"  # noqa: E731
    say(f"   other start days: over the standing one, days 1-5 {f2(g1)} | over the moved f {f2(g2)} | days 21-40: none {lg[0]:.3f}, standing {lg[1]:.3f}, new {lg[2]:.3f} -> {'TAKEN' if ok else 'not taken'}")
    if ACC and gains(cr[1], cr[0]).mean() <= 0: ACC = sorted(ACC, key=lambda e: -e[4])[:-1]; say("   the standing eps no longer pays with this equation: its weakest part is dropped")
    elif ok: ACC = [(*e, 0.) if len(e) == 4 else e for e in (sorted(ACC, key=lambda e: -e[4])[:NE - 1] if len(ACC) == NE else ACC)] + [(*new, float(g1.mean()))]
    CY += 1; USED += time.time() - tc; h = {"cycle": CY, "hours": USED / 3600, "J": n0["J"], "JR": n0["JR"], "other": n0.get("other"), "eq": eq, "eps": list(ACC), "arm": k, "gain": g1.mean(0).tolist(), "over_moved": g2.mean(0).tolist(), "taken": ok, "long": lg.tolist(), "n": len(NODES)}; HIST.append(h)
    if CY % 8 == 0 or TEST:
        if "new" not in BASE: simulate([()], "new")
        r = simulate([eq], "new")[0]; h["new"] = r["J"]; say("MILESTONE, new years 2016-17 (report only):", line(r)); say("   " + "\n   ".join(text(eq)))
        if ACC: cr, lg = ensemble(eq, [[], [e[:4] for e in ACC]], "new", 1, long=True); g = gains(cr[1], cr[0]); say(f"   with eps against without: days 1-5 {f2(g)}, days 21-40 {lg[1]:.3f} against {lg[0]:.3f}")
    say(f"eps standing: {[show(e) for e in ACC] or 'none'} | {time.time()-t1:.0f} s, cycle {time.time()-tc:.0f} s, {NSIM[0]} simulated days"); save()
json.dump([{k: v for k, v in h.items() if k not in ("eq", "eps")} | {"eq": text(h["eq"]), "eps": [show(e) for e in h["eps"]]} for h in HIST], open(f"{OUT}{NAME}.json", "w"), default=float, indent=1); say("DONE")
