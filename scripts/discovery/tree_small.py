"""A small tree of equation sets, no learned writer yet (12-24, the user: a tree of equations under long-run conditions). A node = the bare core + a strength
(0, .5, 1, 2 x the fitted size) for each term of a small library; an edge changes one strength. Judged by the weather to day 10 AND the statistics of days 21-40.
  1  does the order at 1, 3, 10 days foretell the order at 40?      2  does the tree find sets with less drift than random and greedy, same number of runs?
All sets run through ONE compiled function (strengths are inputs). usage: tree_small.py [smoke]"""
import dataclasses, datetime as dt, json, os, sys, time, numpy as np  # noqa: E401
sys.path.insert(0, "scripts/discovery"); import tree_ref as TR  # noqa: E402
from ncore.discovery import grammar as G
from ncore.discovery.dino_reward import DinoReward
t0 = time.time(); SM = "smoke" in sys.argv; os.environ["NCORE_FIT_YEARS"] = "2016"; os.environ["NCORE_CLIM_YEARS"] = "2001 2004 2007 2010"


class Core(DinoReward):
    exact = False

    def _clim(self, d):
        if not self.exact: return self._read(d)
        r = [self._raw(y, max(0, min(364, (d - dt.date(d.year, 1, 1)).days + k))) for y in (2001, 2004, 2007, 2010) for k in (-12, -4, 4, 12)]; return self._on_model_surface({v: self._grid(np.mean([x[v] for x in r], 0)) for v in r[0]})

    def _post(self, s):
        m, k, hz = self.m, self.k, self.coords.horizontal; jnp, pe = m["jax"].numpy, m["pe"]
        T = hz.to_nodal(s.temperature_variation) + self.ref[:, None, None]; q = hz.to_nodal(s.tracers["specific_humidity"]); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure))
        gz = pe.get_geopotential_on_sigma(T, q, nodal_orography=hz.to_nodal(self.oro), sigma=self.coords.vertical, gravity_acceleration=self.ps.gravity_acceleration, ideal_gas_constant=self.ps.ideal_gas_constant, water_vapor_gas_constant=self.ps.water_vapor_gas_constant)
        u, v = m["sh"].vor_div_to_uv_nodal(hz, s.vorticity, s.divergence)
        on = m["vi"].interp_sigma_to_pressure({"t": T / k["K"], "z": gz / k["gz"], "u": u / k["ms"], "v": v / k["ms"]}, self.pc, self.coords.vertical, sp, m["vi"].vectorize_vertical_interpolation(m["vi"].linear_interp_with_linear_extrap))
        return jnp.stack([on[v][list(self.lev).index(l)] for v, l in TR.F])


R = Core(os.environ["NCORE_DATA"], n_dates=1, days=1, grid="T42", layers=13, fields=TR.F, log=lambda *_: None); R.exact = True; jax, jnp, ti = R.m["jax"], R.m["jax"].numpy, R.m["ti"]; assert np.allclose(R.lat, TR.LAT, atol=1e-4) and np.allclose(R.lon, TR.LON)
C = json.load(open("runs/chaos_toy/core_coef_6h.json")); o_ = np.argsort(C["levels"]); prof = lambda n: np.interp(R.sig * 1000, np.array(C["levels"], float)[o_], np.array(C[n])[o_]).astype(np.float32)  # noqa: E731
P = lambda e: G.parse(G.from_text(e)); one = np.ones(13, np.float32); trop = np.clip((R.sig - .1) / .15, 0, 1).astype(np.float32); D86 = 86400.  # noqa: E731
RISE = "Mul(cz, Mul(q, Div(Sub(Sqrt(Sq(omega_p)), omega_p), Add(one, one))))"
LIB = {"drag": ("Mul(cz, U)", prof("P drag u")), "smooth U": ("Mul(cz, Lap(U))", np.maximum(prof("P smooth u"), 0)), "condensation": (RISE, prof("P rising x q"), "latent"), "smooth T": ("Mul(cz, Lap(T))", np.maximum(prof("P smooth T"), 0)),
       "q heating": ("Mul(cz, q)", prof("P q")), "cooling": ("Mul(cz, one)", -.25 / D86 * trop), "T contrast": ("Mul(cz, Sub(T, T0))", one / (80 * D86)), "Rot(Ke,U)": ("Mul(cz, Rot(Ke, U))", one), "Adv(Ke,U)": ("Mul(cz, Adv(Ke, U))", one), "relax to clim": ("Mul(cz, Ta)", -one / (20 * D86))}
NAMES = list(LIB); K = len(NAMES); FREE = K - 1; LV = (0., .5, 1., 2.)  # the last term knows ERA5's climatology: a yardstick, never offered to a search
FITD, HELD = (TR.FIT[:2], TR.HELD[:2]) if SM else (TR.FIT, TR.HELD); ALLD = FITD + HELD; B = 64
S = [R._state(d) for d in ALLD]; st = lambda v: jax.tree.map(lambda *x: jnp.stack(x), *v); X, TB, LB = st([s[0] for s in S]), jnp.stack([s[1] for s in S]), jnp.stack([s[2] for s in S])  # noqa: E731
SH = np.stack([TR.day(d) for d in ALLD]) - R._fields0(X); DS = (1, 3, 5, 10); Y = np.stack([np.stack([TR.day(d + dt.timedelta(k)) for k in DS]) for d in ALLD])
for n in ("Rot(Ke,U)", "Adv(Ke,U)"):  # a tenth of the wind's own advection of itself, rms
    f = lambda e: float(np.sqrt(np.mean([np.mean(np.asarray(R.coords.horizontal.to_nodal(R.tendencies([(P(e), jnp.ones(13))], jax.tree.map(lambda x: x[i], X), TB[i], LB[i]).vorticity[2:])) ** 2) for i in range(2)])))  # noqa: E731
    LIB[n] = (LIB[n][0], one * .1 * f("Mul(cz, Rot(Psi, U))") / f(LIB[n][0]))
TM = [(P(v[0]), jnp.asarray(v[1]), *v[2:]) for v in LIB.values()]; W = jnp.asarray(TR.w / TR.w.mean(), jnp.float32); KEEP = np.array(DS) - 1; OFF = np.array(TR.OFF) - 1


@jax.jit
@jax.vmap
def go(s, tb, lb, sh, y, amp):
    class Term(ti.ExplicitODE):
        def explicit_terms(self, state): return R.tendencies([(n, c * amp[i], *k) for i, (n, c, *k) in enumerate(TM)], state, tb, lb)
    step = ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters)
    o = ti.trajectory_from_step(step, outer_steps=40, inner_steps=R.steps_per_day, post_process_fn=R._post)(s)[1] + sh
    return ((o[KEEP] - y) ** 2 * W).mean((-2, -1)), TR.stats(o[OFF], jnp), jnp.isfinite(o).all((1, 2, 3)).sum(), (o[:, 1] * W).mean((-2, -1))


z = np.load("runs/tree/ref.npz"); ix = [list(z["days"]).index(str(d)) for d in ALLD]; REF = z["ref"][ix]; MU, SD = REF.mean(1), REF.std(1, ddof=1); SD = np.sqrt((SD ** 2).mean(0, keepdims=True)); nm = TR.N_MEAN; TRUE = z["true"][ix]
dist = lambda s, i: (lambda a: (a[:, :nm].mean(), a[:, nm:].mean()))(np.minimum(np.abs(s - MU[i]) / SD, 20))  # mean state, variability: in ERA5's year-to-year spread  # noqa: E731
loo = np.mean([[(lambda a: (a[:, :nm].mean(), a[:, nm:].mean()))(np.abs(REF[:, j] - np.delete(REF, j, 1).mean(1)) / SD)] for j in range(REF.shape[1])], (0, 1))
import pickle  # noqa: E402
CF = "runs/tree/cache_%s.pkl" % ("smoke" if SM else "small"); CACHE, RUNS = (pickle.load(open(CF, "rb")) if os.path.exists(CF) else {}), [0]


def evaluate(sets, held=False):  # -> records; sets: tuples of K strengths
    idx = np.arange(len(FITD), len(ALLD)) if held else np.arange(len(FITD)); todo = [s for s in dict.fromkeys(sets) if (s, held) not in CACHE]; flat = [(s, i) for s in todo for i in idx]; out = []
    for a in range(0, len(flat), B):
        c = flat[a:a + B]; n = len(c); c = c + [c[-1]] * (B - n); i = np.array([x[1] for x in c]); r = go(jax.tree.map(lambda v: v[i], X), TB[i], LB[i], jnp.asarray(SH[i], jnp.float32), jnp.asarray(Y[i], jnp.float32), jnp.asarray([x[0] for x in c], jnp.float32)); out += [tuple(np.asarray(v)[j] for v in r) for j in range(n)]
    for k, s in enumerate(todo):
        r = out[k * len(idx):(k + 1) * len(idx)]; ok = min(int(x[2]) for x in r); e = np.stack([x[0] for x in r]).mean(0); fin = ok == 40; dm, dv = dist(np.stack([x[1] for x in r]), idx) if fin else (np.nan, np.nan); dr = np.stack([x[3] for x in r])
        CACHE[s, held] = {"amp": s, "finite": ok, "mse": e, "mean": dm / loo[0], "var": dv / loo[1], "drift": float((dr[:, 20:] - dr[:, :1]).mean()) if fin else np.nan}; RUNS[0] += len(idx)
    base = CACHE[(0.,) * K, held] if (((0.,) * K, held) in CACHE) else evaluate([(0.,) * K], held)[0]
    for s in todo:
        c = CACHE[s, held]; c["w"] = [float((c["mse"][d] / base["mse"][d]).mean()) if c["finite"] >= DS[d] and np.isfinite(c["mse"][d]).all() else np.nan for d in range(4)]
        c["long"] = .5 * (c["mean"] / base["mean"] + c["var"] / base["var"]); c["J"] = .5 * np.mean(c["w"]) + .5 * c["long"]; c["J"] = float(min(c["J"], 2.)) if np.isfinite(c["J"]) else 2. + (40 - c["finite"]) / 40
    if todo: pickle.dump(CACHE, open(CF + ".new", "wb")); os.replace(CF + ".new", CF); print(f"    {len(CACHE)} sets, {time.time()-t0:.0f} s", flush=True)
    return [CACHE[s, held] for s in sets]


ROOT = (0.,) * K; mk = lambda **k: tuple(float(k.get(n.replace(" ", "_"), 0.)) for n in NAMES); show = lambda s: " + ".join(f"{a:g}·{n}" for a, n in zip(s, NAMES) if a) or "bare"  # noqa: E731
line = lambda c: f"J {c['J']:.3f} | error d1 {c['w'][0]:.2f} d3 {c['w'][1]:.2f} d5 {c['w'][2]:.2f} d10 {c['w'][3]:.2f} | d21-40 mean state {c['mean']:.1f} variability {c['var']:.1f} | T500 drift {c['drift']:+.1f} K | finite {c['finite']} d"  # noqa: E731


def rand_search(rng, n):
    out = [];
    while len(out) < n:
        s = tuple(float(rng.choice(LV[1:])) if rng.random() < .35 else 0. for _ in range(FREE)) + (0.,)
        if s not in out: out.append(s)
    return evaluate(out)


def greedy(n):
    cur, out = evaluate([ROOT])[0], []
    while True:
        c = [cur["amp"][:k] + (1.,) + cur["amp"][k + 1:] for k in range(FREE) if cur["amp"][k] == 0]
        if len(out) + len(c) > n or not c: return out
        r = evaluate(c); out += r; b = min(r, key=lambda q: q["J"])
        if b["J"] >= cur["J"]: return out
        cur = b


def tree(rng, n, batch=8):  # best-first with exploration: what a change of one strength did anywhere in the tree is shared; the best result below a node goes back up to it
    N = {ROOT: {"J": evaluate([ROOT])[0]["J"], "best": 0., "par": None, "kids": 0}}; N[ROOT]["best"] = N[ROOT]["J"]; D, out = {}, []
    while len(out) < n:
        pick = []
        for _ in range(min(batch, n - len(out))):
            th = {(k, l): rng.normal(*(lambda d: (sum(d) / (len(d) + 1), .12 / (len(d) + 1) ** .5))(D.get((k, l), []))) for k in range(FREE) for l in LV}; best = None
            for s, v in N.items():
                if v["J"] >= 2: continue
                u = .5 * v["J"] + .5 * v["best"] - .08 / (1 + v["kids"]) ** .5
                for (k, l), d in th.items():
                    c = s[:k] + (l,) + s[k + 1:]
                    if l != s[k] and c not in N and c not in [p[0] for p in pick] and (best is None or u + d < best[0]): best = (u + d, c, s, (k, l))
            pick.append(best[1:]); N[best[2]]["kids"] += 1
        for r, (c, p, a) in zip(evaluate([x[0] for x in pick]), pick):
            N[c] = {"J": r["J"], "best": r["J"], "par": p, "kids": 0}; D.setdefault(a, []).append(float(np.clip(r["J"] - N[p]["J"], -.5, .5))); out.append(r)
            while p is not None: N[p]["best"] = min(N[p]["best"], r["J"]); p = N[p]["par"]
    return out, N


print(f"ready {time.time()-t0:.0f} s; {len(FITD)} start days for the search, {len(HELD)} held out; a year of ERA5 against the others scores 1 in both statistics (raw {loo.round(2)})", flush=True)
b = evaluate([ROOT])[0]; print(f"bare  {line(b)}  ({time.time()-t0:.0f} s)", flush=True); n = 8 if SM else 48; t1 = time.time(); seeds = 1 if SM else 3
got = {"random": [rand_search(np.random.default_rng(s), n) for s in range(seeds)]}; print(f"random done {time.time()-t0:.0f} s, {(time.time()-t1)/max(RUNS[0], 1):.2f} s a 40-day run", flush=True)
got["greedy"] = [greedy(n)]; print(f"greedy done {time.time()-t0:.0f} s", flush=True); trees = [tree(np.random.default_rng(100 + s), n) for s in range(seeds)]; got["tree"] = [t[0] for t in trees]; print(f"tree done {time.time()-t0:.0f} s", flush=True)
rk = lambda a: np.argsort(np.argsort(a)).astype(float); sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])  # noqa: E731
print("\n1. SHORT against LONG, Spearman over the sets that stay finite"); pools = {"random sets": [r for s in got["random"] for r in s], "sets the trees tried": [r for s in got["tree"] for r in s]}
for lab, p in pools.items():
    p = list({r["amp"]: r for r in p}.values()); f = [r for r in p if r["finite"] == 40]; print(f"  {lab}: {len(f)} of {len(p)} finite to day 40; {sum(r['finite'] >= 10 for r in p)} to day 10")
    if len(f) < 6: continue
    for d, k in enumerate(DS): L = np.array([r["long"] for r in f]); q = np.array([r["w"][d] for r in f]); m = max(1, len(f) // 5); top = set(np.argsort(L)[:m]); print(f"    day {k:<2d} error vs days 21-40: {sp(q, L):+.2f} (mean state {sp(q, [r['mean'] for r in f]):+.2f}, variability {sp(q, [r['var'] for r in f]):+.2f}); of the long run's best fifth, kept by the best half at day {k}: {len(top & set(np.argsort(q)[:len(f)//2]))}/{m}")
print(f"\n2. SEARCH, best J after 16 / 32 / {n} sets (search days)")
for lab, g in got.items(): print(f"  {lab:7s}", [[round(min(r["J"] for r in s[:c]), 3) for c in (16, 32, n)] for s in g if s])
win = {f"{lab} {i}": min(s, key=lambda r: r["J"])["amp"] for lab, g in got.items() for i, s in enumerate(g) if s}; ev = list({r["amp"]: r for p in pools.values() for r in p}.values())
for d, k in ((0, 1), (1, 3), (3, 10)): win[f"best at day {k} only"] = min((r for r in ev if np.isfinite(r["w"][d])), key=lambda r: r["w"][d])["amp"]
F4 = dict(drag=1, smooth_U=1, condensation=1, smooth_T=1); win |= {"4 terms": mk(**F4), "4 terms + clim (yardstick)": mk(**F4, relax_to_clim=1), "bare": ROOT}; print(f"\nHELD-OUT start days 2016-17 ({len(HELD)})"); h = evaluate(list(win.values()), True)
td = dist(TRUE[len(FITD):], np.arange(len(FITD), len(ALLD))); print(f"  ERA5 itself: mean state {td[0]/loo[0]:.1f} variability {td[1]/loo[1]:.1f}")
for (lab, s), r in zip(win.items(), h): print(f"  {lab:27s}{line(r)}\n{'':10s}{show(s)}")
print("\nthe way to the best set of each tree (J on the search days)")
for i, (g, N) in enumerate(trees):
    s, way = min(N, key=lambda q: N[q]["J"]), []
    while s is not None: way.append(f"{N[s]['J']:.3f} {show(s)}"); s = N[s]["par"]
    print(f"  tree {i}: " + "\n     -> ".join(way[::-1]))
json.dump({"names": NAMES, "records": [{**r, "mse": r["mse"].tolist(), "held": k[1]} for k, r in CACHE.items()], "searches": {k: [[r["amp"] for r in s] for s in g] for k, g in got.items()}, "win": win}, open("runs/tree/%s.json" % ("smoke" if SM else "small"), "w")); print(f"{time.time()-t0:.0f} s, {RUNS[0]} runs of 40 days")
