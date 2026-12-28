"""Reinforcement learning of the EQUATION inside the bare primitive-equation core (12-24, the user: three parts and the long-run condition).
A term = strength profile(level) x multiplier(state) x body: 2 targets (wind, temperature) x 8 multipliers x 12 bodies, Adv / Rot = eps-free u_f. All equations are
one coefficient tensor of ONE compiled run. (1) every term is a physical tendency in SI units, condensation takes its water; (2) it is laid against the real 6 h error
of the core (guide, ERA5) and against the budgets (gate); (3) reward: weather to day 10 and the statistics of days 21-40 against ERA5.
State = the standing equation and what its long run got wrong; action = add a term, change its strength, take it out; value = an ensemble of small networks on every edge
tried so far, the credit of an edge includes the best that grew from it (the tree). usage: rl_eq.py out=NAME arm=rl|guide|random seed=0 rounds=24 | mode=prep | mode=test"""
import datetime as dt, json, os, pickle, sys, time, numpy as np  # noqa: E401
sys.path.insert(0, "scripts/discovery"); import tree_ref as TR  # noqa: E402
from ncore.discovery import periods
from ncore.discovery.dino_reward import DinoReward
t0 = time.time(); a = dict(x.split("=") for x in sys.argv[1:]); MODE, ARM, SEED, ROUNDS, NAME = a.get("mode", "run"), a.get("arm", "rl"), int(a.get("seed", 0)), int(a.get("rounds", 24)), a.get("out", "t"); os.environ["NCORE_FIT_YEARS"] = "2016"; OUT = "runs/rl_eq/"
MU = ["one", "q", "q*rise", "rise", "sink", "speed", "|vort|", "stab"]; DI = ["Ke", "Psi", "Chi", "T", "q"]; BO = {"U": ["U", "Lap(U)"] + [f"{o}({d},U)" for o in ("Adv", "Rot") for d in DI], "T": ["one", "T-T0"] + [f"{o}({d},T)" for o in ("Adv", "Rot") for d in DI]}
BO["T"][BO["T"].index("Rot(T,T)")] = "Lap(T)"; NM, NB = 8, 12; KIND = [(t, m, b) for t in "UT" for m in range(NM) for b in range(NB)]; NK = len(KIND); D86 = 86400.; LVP = (925, 850, 700, 500, 300, 200)
GR = {"one": "one", "q": "q", "rise": "Div(Sub(Sqrt(Sq(omega_p)), omega_p), Add(one, one))", "sink": "Div(Add(Sqrt(Sq(omega_p)), omega_p), Add(one, one))", "speed": "Sqrt(Ke)", "|vort|": "Sqrt(Sq(Z))", "stab": "Div(Sub(Div(Mul(Div(one, one), T), one), Tz), T)"}
WET = {KIND.index(("T", m, 0)) for m in (2, 3)}; DIFF = {k for k, (t, m, b) in enumerate(KIND) if BO[t][b].startswith("Lap")}  # condensation heats, diffusion smooths: never the other sign


class Core(DinoReward):
    def _clim(self, d): return self._read(d)

    def _post(self, s):
        m, k, hz = self.m, self.k, self.coords.horizontal; jnp, pe = m["jax"].numpy, m["pe"]
        T = hz.to_nodal(s.temperature_variation) + self.ref[:, None, None]; q = hz.to_nodal(s.tracers["specific_humidity"]); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure))
        gz = pe.get_geopotential_on_sigma(T, q, nodal_orography=hz.to_nodal(self.oro), sigma=self.coords.vertical, gravity_acceleration=self.ps.gravity_acceleration, ideal_gas_constant=self.ps.ideal_gas_constant, water_vapor_gas_constant=self.ps.water_vapor_gas_constant)
        u, v = m["sh"].vor_div_to_uv_nodal(hz, s.vorticity, s.divergence); on = self.onp({"t": T / k["K"], "z": gz / k["gz"], "u": u / k["ms"], "v": v / k["ms"]}, sp); return jnp.stack([on[v][list(self.lev).index(l)] for v, l in TR.F])

    def onp(self, d, sp): vi = self.m["vi"]; return vi.interp_sigma_to_pressure(d, self.pc, self.coords.vertical, sp, vi.vectorize_vertical_interpolation(vi.linear_interp_with_linear_extrap))


R = Core(os.environ["NCORE_DATA"], n_dates=1, days=1, grid="T42", layers=13, fields=TR.F, log=lambda *_: None); jax, jnp, ti, hz, sh, pe = R.m["jax"], R.m["jax"].numpy, R.m["ti"], R.coords.horizontal, R.m["sh"], R.m["pe"]; L = 13; EA, NO = R._axes()


def pieces(s):  # SI: multipliers [8, L, x, y], temperature bodies [12, L, x, y], wind bodies [12, 2, L, x, y]
    c = R._flow_ctx(s, R._features(s, 0., 0.)); w = c["omega_p"]; q = c["q"]; rise, sink = jnp.maximum(-w, 0), jnp.maximum(w, 0)
    m = jnp.stack([jnp.ones_like(q), q, q * rise, rise, sink, jnp.sqrt(c["Ke"] + 1e-6), jnp.abs(c["Z"]), 1 - c["Tz"] / (.2857 * c["T"])])
    g = lambda f: [hz.to_nodal(x) for x in hz.cos_lat_grad(hz.to_modal(f))]; lap = lambda f: hz.to_nodal(hz.laplacian(hz.to_modal(f))) * R.k["m"] ** 2; k2 = hz.sec2_lat * R.k["m"] ** 2  # noqa: E731
    G = [g(c[d]) for d in DI]; gT = G[3]; adv = lambda p, x: (p[0] * x[0] + p[1] * x[1]) * k2; rot = lambda p, x: (p[0] * x[1] - p[1] * x[0]) * k2  # noqa: E731
    bt = [jnp.ones_like(q), c["T"] - 273.15] + [adv(p, gT) for p in G] + [rot(p, gT) if i != 3 else lap(c["T"]) for i, p in enumerate(G)]; U3 = [c["u"] * EA[i] + c["v"] * NO[i] for i in range(3)]; gU = [g(x) for x in U3]
    back = lambda xs: jnp.stack([sum(x * e[i] for i, x in enumerate(xs)) for e in (EA, NO)]); bu = [jnp.stack([c["u"], c["v"]]), back([lap(x) for x in U3])] + [back([o(p, x) for x in gU]) for o in (adv, rot) for p in G]  # noqa: E731
    return m, jnp.stack(bt), jnp.stack(bu)


FITD, HELD = TR.FIT, TR.HELD; PREP = OUT + "prep.pkl"
if MODE == "prep" or not os.path.exists(PREP):  # part 2: every kind of term against the core's real 6 h error, all pairs at once, so that a fit beside any standing equation is algebra
    Z = np.load("runs/chaos_toy/core_day1.npz"); days = [dt.date.fromisoformat(d) for d in Z["days"]]; role = Z["role"]; ix = {v: [int(np.flatnonzero((Z["var"] == v) & (Z["lev"] == l))[0]) for l in LVP] for v in "tuv"}; E = ((Z["an6"] - Z["f6"]) / 21600.).astype(np.float32)
    W = jnp.asarray(np.cos(np.radians(R.lat)) * (np.abs(R.lat) < 70), jnp.float32); W = W / (W.sum() * 128); il = [list(R.lev).index(l) for l in LVP]
    mass = jnp.asarray(R.dsig * 1e5 / 9.81, jnp.float32); wa = jnp.asarray(np.cos(np.radians(R.lat)), jnp.float32); wa = wa / (wa.sum() * 128)

    @jax.jit
    def terms(s):
        m, bt, bu = pieces(s); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure)); p = lambda x: R.onp({"x": x}, sp)["x"][jnp.array(il)]; v = jax.vmap  # noqa: E731
        mp = v(p)(m); tp, up = v(p)(bt), v(v(p))(bu); return mp, tp, up, m, bt, bu, sp / R.k["Pa"]
    S0 = [R._state(d)[0] for d in days[:4]]; r = [terms(s) for s in S0]; sc = {"m": np.sqrt(np.mean([np.mean(np.asarray(x[3]) ** 2, (1, 2, 3), dtype=np.float64) for x in r], 0)), "T": np.sqrt(np.mean([np.mean(np.asarray(x[4], np.float64) ** 2, (1, 2, 3)) for x in r], 0)), "U": np.sqrt(np.mean([np.mean(np.asarray(x[5], np.float64) ** 2, (1, 2, 3, 4)) for x in r], 0))}

    @jax.jit
    def acc(s, eT, eU):
        mp, tp, up, m, bt, bu, sp = terms(s); mp, tp, up = mp / jnp.asarray(sc["m"], jnp.float32)[:, None, None, None], tp / jnp.asarray(sc["T"], jnp.float32)[:, None, None, None], up / jnp.asarray(sc["U"], jnp.float32)[:, None, None, None, None]
        fT = (mp[:, None] * tp[None]).reshape(NM * NB, 6, 128, 64); fU = (mp[:, None, None] * up[None]).reshape(NM * NB, 2, 6, 128, 64); w = jnp.sqrt(W); fT, fU, eT, eU = fT * w, fU * w, eT * w, eU * w
        out = {"T": (jnp.einsum("alxy,blxy->abl", fT, fT), jnp.einsum("alxy,lxy->al", fT, eT), (eT ** 2).sum((1, 2)), fT, eT), "U": (jnp.einsum("aclxy,bclxy->abl", fU, fU), jnp.einsum("aclxy,clxy->al", fU, eU), (eU ** 2).sum((0, 2, 3)), fU, eU)}
        ms = m / jnp.asarray(sc["m"], jnp.float32)[:, None, None, None]; pw = wa * sp[0] / 1e5  # W/m2 of a unit coefficient, layer by layer: heating, and the wind's work
        heat = jnp.einsum("mlxy,blxy,y,l->mbl", ms, bt / jnp.asarray(sc["T"], jnp.float32)[:, None, None, None], wa, mass) * 1004.6; work = jnp.einsum("mlxy,bclxy,clxy,y,l->mbl", ms, bu / jnp.asarray(sc["U"], jnp.float32)[:, None, None, None, None], bu[0], wa, mass); return out, heat, work
    P = {}
    for ro in ("fit", "val"):
        A, n = None, 0
        for d in [i for i in range(len(days)) if role[i] == ro]:
            o = acc(R._state(days[d])[0], jnp.asarray(E[d, ix["t"]]), jnp.asarray(np.stack([E[d, ix["u"]], E[d, ix["v"]]]))); A = o if A is None else jax.tree.map(jnp.add, A, o); n += 1
        o, heat, work = jax.tree.map(lambda x: x / n, A); P[ro] = {"heat": np.asarray(heat).reshape(-1, L), "work": np.asarray(work).reshape(-1, L)}
        for t in "TU":
            G, b, e, f, em = o[t]; q = "alxy,blxy->abl" if t == "T" else "aclxy,bclxy->abl"; qb = "alxy,lxy->al" if t == "T" else "aclxy,clxy->al"; ax = (1, 2) if t == "T" else (0, 2, 3)
            P[ro][t] = {"raw": tuple(np.asarray(x, np.float64) for x in (G, b, e)), "anom": tuple(np.asarray(x, np.float64) for x in (G - jnp.einsum(q, f, f), b - jnp.einsum(qb, f, em), e - (em ** 2).sum(ax)))}
        print(ro, n, "days", f"{time.time()-t0:.0f} s", flush=True)
    P["scale"] = sc; pickle.dump(P, open(PREP, "wb"))
P = pickle.load(open(PREP, "rb")); SC = {k: jnp.asarray(1 / v, jnp.float32) for k, v in P["scale"].items()}; IN = {"T": np.array([k for k in range(NK) if KIND[k][0] == "T"]), "U": np.array([k for k in range(NK) if KIND[k][0] == "U"])}; LOC = {int(k): i for t in "TU" for i, k in enumerate(IN[t])}
o_ = np.argsort(LVP); prof = lambda c: np.interp(R.sig * 1000, np.array(LVP, float)[o_], np.asarray(c)[o_])  # six levels -> the model's thirteen  # noqa: E731
HEAT = np.zeros((NK, L)); WORK = np.zeros((NK, L)); HEAT[IN["T"]] = P["fit"]["heat"]; WORK[IN["U"]] = P["fit"]["work"]
# an equation: tuple of (kind, coefficients at six levels as bytes-safe tuple, label)


def fits(eq, how):  # conditional fit of every kind beside the standing equation -> coefficients [NK, 6], share of what the standing terms leave
    C, sh_ = np.zeros((NK, 6)), np.zeros(NK)
    for t in "TU":
        G, b, e = P["fit"][t][how]; st = [(LOC[k], np.array(c)) for k, c, _ in eq if KIND[k][0] == t]; r = b.copy(); left = e.copy()
        for i, c in st: r -= G[:, i] * c; left += -2 * b[i] * c
        for i, c in st:
            for j, d in st: left += G[i, j] * c * d
        g = np.einsum("aal->al", G); c = r / np.maximum(g, 1e-12) * (g > 1e-8)
        for i, k in enumerate(IN[t]):
            if k in WET or k in DIFF: c[i] = np.maximum(c[i], 0)
        C[IN[t]] = c; sh_[IN[t]] = ((2 * r * c - g * c ** 2) / np.maximum(left, 1e-30)).mean(1)
    return C, sh_


def real_share(eq, ro="val"):  # part 2, days never fitted: share of the core's 6 h error explained by the equation as it stands, wind and temperature
    out = []
    for t in "UT":
        G, b, e = P[ro][t]["raw"]; st = [(LOC[k], np.array(c)) for k, c, _ in eq if KIND[k][0] == t]; g = sum((2 * b[i] * c for i, c in st), np.zeros(6)) - sum((G[i, j] * c * d for i, c in st for j, d in st), np.zeros(6)); out.append(float((g / e).mean()))
    return out


budget = lambda eq: (sum((WORK[k] * prof(c)).sum() for k, c, _ in eq if KIND[k][0] == "U"), sum((HEAT[k] * prof(c)).sum() for k, c, _ in eq if KIND[k][0] == "T"))  # W/m2 on ERA5 states  # noqa: E731
gate = lambda eq: (lambda b: -12 <= b[0] <= .5 and abs(b[1]) <= 25)(budget(eq))  # physics may take 0-12 W/m2 of motion (observed 2-4), and heat by at most 25 net  # noqa: E731


def coef(eq):
    A = np.zeros((2, NM, NB, L), np.float32)
    for k, c, _ in eq: t, m, b = KIND[k]; A["UT".index(t), m, b] += prof(c)
    return A


if True:
    ALLD = FITD + HELD; S = [R._state(d)[0] for d in ALLD]; X = jax.tree.map(lambda *x: jnp.stack(x), *S); SH = np.stack([TR.day(d) for d in ALLD]) - R._fields0(X); DS = (1, 3, 5, 10); Y = np.stack([np.stack([TR.day(d + dt.timedelta(k)) for k in DS]) for d in ALLD]).astype(np.float32); W2 = jnp.asarray(TR.w / TR.w.mean(), jnp.float32)
wetm = np.zeros((NM, NB), np.float32); wetm[2, 0] = wetm[3, 0] = 1


def tend(s, A):
    m, bt, bu = pieces(s); m = m * SC["m"][:, None, None, None]; bt = bt * SC["T"][:, None, None, None]; bu = bu * SC["U"][:, None, None, None, None]; mb = jnp.einsum("mlxy,mbl->blxy", m, A[1]); dT = (mb * bt).sum(0); wet = jnp.einsum("mlxy,ml->lxy", m, (A[1] * wetm[:, :, None]).sum(1)) * SC["T"][0]
    wd = (jnp.einsum("mlxy,mbl->blxy", m, A[0])[:, None] * bu).sum(0) * R.k["ms"] * R.k["s_inv"]; vor, div = sh.uv_nodal_to_vor_div_modal(hz, wd[0], wd[1])
    return pe.State(vorticity=vor, divergence=div, temperature_variation=hz.to_modal(dT * R.k["Ks"]), log_surface_pressure=0 * s.log_surface_pressure, tracers={"specific_humidity": hz.to_modal(-1004.6 / 2.501e6 * wet * R.k["s_inv"])})


def runner(days):
    def one(s, A, sh_):
        class Term(ti.ExplicitODE):
            def explicit_terms(self, state): return tend(state, A)
        step = ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters); day = lambda s, _: (lambda n: (n, R._post(n) + sh_))(jax.lax.scan(lambda s, _: (step(s), None), s, None, length=R.steps_per_day)[0])  # noqa: E731
        s, o = jax.lax.scan(day, s, None, length=days); return s, o
    return one


@jax.jit
@jax.vmap
def go10(s, A, sh_, y): s, o = runner(10)(s, A, sh_); return s, ((o[jnp.array(DS) - 1] - y) ** 2 * W2).mean((-2, -1)), jnp.isfinite(o).all((1, 2, 3)).sum(), (o[0, 1] * W2).mean()


@jax.jit
@jax.vmap
def go40(s, A, sh_): s, o = runner(30)(s, A, sh_); return TR.stats(o[jnp.array(TR.OFF) - 11], jnp), jnp.isfinite(o).all((1, 2, 3)).sum(), (o[10:, 1] * W2).mean()


z = np.load("runs/tree/ref.npz"); ii = [list(z["days"]).index(str(d)) for d in ALLD]; REF = z["ref"][ii]; MUR, SD = REF.mean(1), np.sqrt((REF.std(1, ddof=1) ** 2).mean(0, keepdims=True)); nm = TR.N_MEAN; FL = np.array([np.mean([np.abs(REF[:, j] - np.delete(REF, j, 1).mean(1)) / SD for j in range(8)], 0)[:, s].mean() for s in (slice(0, nm), slice(nm, None))])
B = 64; BASE = {}; NSIM = [0]
take = lambda T, i: jax.tree.map(lambda v: v[i], T)  # noqa: E731


def simulate(eqs, held=False, promote=None):  # short run of all, the long run of those ``promote`` names; -> records
    idx = np.arange(len(FITD), len(ALLD)) if held else np.arange(len(FITD)); n = len(idx); co = [coef(e) for e in eqs]; rec = []; ends = []
    flat = [(k, i) for k in range(len(eqs)) for i in idx]
    for s in range(0, len(flat), B):
        c = flat[s:s + B]; pad = c + [c[-1]] * (B - len(c)); i = np.array([x[1] for x in pad]); r = go10(take(X, i), jnp.asarray(np.stack([co[x[0]] for x in pad])), jnp.asarray(SH[i], jnp.float32), jnp.asarray(Y[i])); ends.append(r[0]); rec += [tuple(np.asarray(v)[j] for v in r[1:]) for j in range(len(c))]
    NSIM[0] += len(flat) * 10; out = []
    for k, e in enumerate(eqs):
        r = rec[k * n:(k + 1) * n]; f = min(int(x[1]) for x in r); m = np.stack([x[0] for x in r]).mean(0); out.append({"eq": e, "days": f, "mse": m, "d1T": np.array([x[2] for x in r]), "long": np.nan, "J": 2.}); b = BASE.get(held, {"mse": m})["mse"]; out[-1]["w"] = (m / b).mean(1) if f == 10 else np.full(4, np.nan)
        out[-1]["Js"] = float(min(np.nan_to_num(.5 * out[-1]["w"][:3].mean() + .5 * out[-1]["w"][3], nan=2.), 2.)) if f == 10 else 2.
    go_on = [k for k in (promote(out) if promote else range(len(eqs))) if out[k]["days"] == 10]; flat2 = [(k, j) for k in go_on for j in range(n)]; got = []
    for s in range(0, len(flat2), B):
        c = flat2[s:s + B]; pad = c + [c[-1]] * (B - len(c)); gl = [x[0] * n + x[1] for x in pad]; st = jax.tree.map(lambda *v: jnp.stack(v), *[take(ends[g // B], g % B) for g in gl]); i = np.array([idx[x[1]] for x in pad]); r = go40(st, jnp.asarray(np.stack([co[x[0]] for x in pad])), jnp.asarray(SH[i], jnp.float32)); got += [tuple(np.asarray(v)[j] for v in r) for j in range(len(c))]
    NSIM[0] += len(flat2) * 30
    for q, k in enumerate(go_on):
        r = got[q * n:(q + 1) * n]; o = out[k]; f = min(int(x[1]) for x in r); o["days"] = 10 + f
        if f < 30: o["J"] = 2.; continue
        zs = np.clip((np.stack([x[0] for x in r]) - MUR[idx]) / SD, -20, 20); o["z"] = zs.mean(0); o["mean"], o["var"] = np.abs(zs[:, :nm]).mean() / FL[0], np.abs(zs[:, nm:]).mean() / FL[1]; o["drift"] = float(np.mean([x[2] for x in r] - o["d1T"])); b = BASE.get(held, o); o["long"] = .5 * (o["mean"] / b["mean"] + o["var"] / b["var"])
        o["J"] = float(min(.5 * o["Js"] + .5 * o["long"] + .05 * max(0, abs(o["drift"]) - 2), 2.)); o["full"] = True
    if held not in BASE and not eqs[0]: BASE[held] = out[0]; out[0].update(w=np.ones(4), Js=1., long=1., J=1.)
    return out


def text(eq, si=True):  # part 1: the physics, SI, per day
    r = []
    for k, c, lab in eq:
        t, m, b = KIND[k]; u = np.array(c) / P["scale"]["m"][m] / P["scale"][t][b] * D86; r.append(f"d{t}/dt += c(p) * {'' if m == 0 else MU[m] + ' * '}{BO[t][b]}   c per day at {LVP}: " + " ".join(f"{x:.2g}" for x in u))
    return r


short = lambda eq: " + ".join(f"[{t}] {'' if m == 0 else MU[m] + '·'}{BO[t][b]}({lab})" for (k, _, lab) in eq for t, m, b in [KIND[k]]) or "bare"  # noqa: E731
line = lambda r: f"J {r['J']:.3f} | d1 {r['w'][0]:.2f} d3 {r['w'][1]:.2f} d5 {r['w'][2]:.2f} d10 {r['w'][3]:.2f} | " + (f"days 21-40: mean state {r['mean']:.1f} variability {r['var']:.1f} drift {r['drift']:+.1f} K" if r.get("full") else f"{r['days']} days") + (lambda b, s: f" | work {b[0]:+.1f} heat {b[1]:+.1f} W/m2 | real 6 h error explained: wind {100*s[0]:.0f} % T {100*s[1]:.0f} %")(budget(r["eq"]), real_share(r["eq"]))  # noqa: E731
print(f"ready {time.time()-t0:.0f} s, {NK} kinds of term", flush=True)
# ---- actions
SIZE = {}
for t in "TU":
    e = np.sqrt(P["fit"][t]["raw"][2]); g = np.sqrt(np.einsum("aal->al", P["fit"][t]["raw"][0]))
    for i, k in enumerate(IN[t]): SIZE[int(k)] = .1 * e / np.maximum(g[i], 1e-6)  # a flat term as large as a tenth of the error


def actions(eq):  # every allowed next equation: (equation, features, guide)
    out = []; use = {k for k, _, _ in eq}; F = {h: fits(eq, h) for h in ("anom", "raw")}
    if len(eq) < 8:
        for k in range(NK):
            if k in use: continue
            for h, how in enumerate(("anom", "raw", "+", "-")):
                if how == "-" and (k in WET or k in DIFF): continue
                if how in F:
                    c, s = F[how][0][k], F[how][1][k]
                    if s <= 1e-4: continue
                else: c, s = (1 if how == "+" else -1) * SIZE[k], 0.
                for g, x in enumerate((.5, 1., 2.)): out.append((eq + ((k, tuple(np.round(c * x, 9)), f"{how}{x:g}"),), (0, k, h, g), s * (.75 if g != 1 else 1.) if how in F else 0.))
    for i, (k, c, lab) in enumerate(eq):
        for g, x in enumerate((.5, 2.)): out.append((eq[:i] + ((k, tuple(np.round(np.array(c) * x, 9)), lab + f"x{x:g}"),) + eq[i + 1:], (1, k, 0, g), .002))
        if len(eq) > 1: out.append((eq[:i] + eq[i + 1:], (2, k, 0, 0), .002))
    return [q for q in out if gate(q[0])]


def feats(rec, acts):
    v = np.zeros((len(acts), 100 + 7 + NM + 2 * NB + 3 + 2 + NM + NB + 4 + 3 + 3), np.float32); v[:, :100] = rec["z"] / 5; v[:, 100:104] = rec["w"]; v[:, 104:107] = len(rec["eq"]) / 8, rec["drift"] / 5, rec["J"]
    for k, _, _ in rec["eq"]: t, m, b = KIND[k]; v[:, 107 + m] += 1; v[:, 107 + NM + NB * (t == "T") + b] += 1
    o = 107 + NM + 2 * NB; W0, H0 = budget(rec["eq"])
    for i, (e, (ty, k, h, g), s) in enumerate(acts): t, m, b = KIND[k]; v[i, o + ty] = 1; v[i, o + 3 + (t == "T")] = 1; v[i, o + 5 + m] = 1; v[i, o + 5 + NM + b] = 1; v[i, o + 5 + NM + NB + h] = 1; v[i, o + 9 + NM + NB + g] = 1; bb = budget(e); v[i, -3:] = 10 * s, (bb[0] - W0) / 5, (bb[1] - H0) / 10
    return v


import torch  # noqa: E402
torch.manual_seed(SEED)
torch.set_num_threads(8)


def learn(F, ys, yl, nens=8, steps=300):  # one network a member, two answers: the gain of the short score, the gain of the whole J (only where the long run was made); each member sees its own weights
    n, d = F.shape; X_, a_, b_ = torch.tensor(F), torch.tensor(ys, dtype=torch.float32), torch.tensor(yl, dtype=torch.float32); known = ~torch.isnan(b_); b_ = torch.nan_to_num(b_); g = lambda *s: torch.nn.Parameter(torch.randn(*s) / s[1] ** .5)  # noqa: E731
    W1, W2_, W3, B1, B2 = g(nens, d, 64), g(nens, 64, 64), torch.nn.Parameter(torch.zeros(nens, 64, 2)), torch.nn.Parameter(torch.zeros(nens, 1, 64)), torch.nn.Parameter(torch.zeros(nens, 1, 64)); Bm = torch.nn.Parameter(torch.zeros(nens, 1, 2)); ps = [W1, W2_, W3, B1, B2, Bm]
    pri = [torch.randn(nens, d, 32) / d ** .5 * 1., torch.randn(nens, 32, 2) / 32 ** .5 * .15]  # a fixed random function in each member: they disagree where nothing was tried
    f = lambda x: torch.nn.functional.silu(torch.nn.functional.silu(x @ W1 + B1) @ W2_ + B2) @ W3 + Bm + torch.tanh(x @ pri[0]) @ pri[1]  # noqa: E731
    bw = torch.poisson(torch.ones(nens, n)); opt = torch.optim.AdamW(ps, lr=3e-3, weight_decay=.03)
    for _ in range(steps): p = f(X_.expand(nens, -1, -1)); loss = (bw * ((p[..., 0] - a_) ** 2 + known * (p[..., 1] - b_) ** 2)).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return lambda x: f(torch.tensor(x).expand(nens, -1, -1)).detach().numpy()


if MODE == "test":  # the compiled tensor says the same as the terms written out one by one (dino_reward.tendencies)
    from ncore.discovery import grammar as G
    s = S[0]; k1, k2, k3, k4 = (KIND.index(q) for q in (("U", 0, 0), ("U", 0, 1), ("T", 2, 0), ("T", 0, 11))); rnd = np.random.default_rng(0); eq = ((k1, tuple(-SIZE[k1]), ""), (KIND.index(("U", 0, 2)), tuple(SIZE[KIND.index(("U", 0, 2))]), ""), (KIND.index(("T", 1, 8)), tuple(SIZE[KIND.index(("T", 1, 8))]), ""), (k3, tuple(SIZE[k3]), ""))
    T_ = [("Mul(cz, U)", 0), ("Mul(cz, Adv(Ke, U))", 1), ("Mul(cz, Mul(q, Rot(Psi, T)))", 2), ("Mul(cz, Mul(q, Div(Sub(Sqrt(Sq(omega_p)), omega_p), Add(one, one))))", 3)]; print([BO[KIND[e[0]][0]][KIND[e[0]][2]] for e in eq])
    tm = [(G.parse(G.from_text(x)), jnp.asarray(prof(eq[i][1]) / P["scale"]["m"][KIND[eq[i][0]][1]] / P["scale"][KIND[eq[i][0]][0]][KIND[eq[i][0]][2]], jnp.float32), *(["latent"] if i == 3 else [])) for i, (x, _) in enumerate(T_)]; q = R.tendencies(tm, s, 0., 0.); p = tend(s, jnp.asarray(coef(eq)))
    for n in ("vorticity", "divergence", "temperature_variation"): x, y = np.asarray(getattr(p, n)), np.asarray(getattr(q, n)); print(n, "relative difference", float(np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())))
    x, y = (np.asarray(v.tracers["specific_humidity"]) for v in (p, q)); print("water", float(np.sqrt(((x - y) ** 2).sum() / (y ** 2).sum())))
    for h in ("anom", "raw"): c, s_ = fits((), h); print(h, "guide, bare core:", [(short(((int(k), (), ""),)), round(float(s_[k]), 3)) for k in np.argsort(-s_)[:12]])
    b = simulate([()])[0]; t1 = time.time(); print(line(b), f"{t1-t0:.0f} s"); ac = actions(()); print(len(ac), "actions"); ac = sorted(ac, key=lambda q: -q[2])[:8]; r = simulate([q[0] for q in ac]); print(f"8 equations {time.time()-t1:.0f} s")
    for q in r: print("  ", short(q["eq"]), line(q))
    f = feats(b, actions(())); m = learn(f[:32], np.zeros(32), np.full(32, np.nan)); print("net", m(f).shape, f"{time.time()-t0:.0f} s"); sys.exit()
rng = np.random.default_rng(SEED); root = simulate([()])[0]; root["par"], root["kids"] = None, 0; N = {short(()): root}; key = lambda e: repr(sorted((k, c) for k, c, _ in e)); SEEN = {key(()): root}; NODES, EDGE = [root], []; log = []; print("bare", line(root), flush=True)  # noqa: E731
for rnd in range(ROUNDS):
    t1 = time.time(); below = {}
    for n in NODES:  # best J of the subtree of each node, for the credit
        q, d = n, 0
        while q is not None: below[id(q)] = min(below.get(id(q), 9.), n["J"]); q = q["par"]; d += 1
    net = None
    if ARM == "rl" and len(EDGE) >= 24:
        ys = np.array([np.clip(p["Js"] - c["Js"], -.5, .5) for p, c, _ in EDGE]); yl = np.array([np.clip(p["J"] - c["J"] + .5 * max(0., c["J"] - below.get(id(c), c["J"])), -.5, .5) if c.get("full") or c["days"] < 40 and c.get("tried") else np.nan for p, c, _ in EDGE]); net = learn(np.stack([f for _, _, f in EDGE]), ys, yl)
    front = sorted([n for n in NODES if n.get("full")], key=lambda n: .5 * n["J"] + .5 * below[id(n)] + .02 * n["kids"] ** .5)[:6]; cand = []
    for n in front:
        ac = [q for q in actions(n["eq"]) if key(q[0]) not in SEEN]
        if ac: f = feats(n, ac); cand.append((n, ac, f, net(f) if net else None))
    pick, taken = [], set()
    for j in range(16):
        best = None; e = rng.integers(8); lam = 24. / (24 + len(EDGE))  # the guide leads at first, the learned value takes over; Thompson: one member a pick
        if ARM == "random": n, ac, f, _ = cand[rng.integers(len(cand))]; i = rng.integers(len(ac)); best = (0, n, ac[i], f[i])
        else:
            for n, ac, f, v in cand:
                g = np.array([q[2] for q in ac]); u = (lam * g + .5 * (v[e, :, 0] + v[e, :, 1])) if v is not None else g; u = u + rng.gumbel(size=len(u)) * (.004 if v is not None else .01) - n["J"] * (1. if v is not None else .5)
                for i in np.argsort(-u)[:32]:
                    if key(ac[i][0]) not in taken:
                        if best is None or u[i] > best[0]: best = (u[i], n, ac[i], f[i])
                        break
        if best is None or key(best[2][0]) in taken: continue
        taken.add(key(best[2][0])); pick.append(best[1:]); best[1]["kids"] += 1

    def promote(out):  # half by the short run, three of the rest by lot (tree_small: the best half at day 10 holds 14 of the 20 best long runs): a term that pays only in the long run must be seen
        o = [k for k in np.argsort([r["Js"] for r in out]) if out[k]["days"] == 10]; top = o[:5]; rest = o[5:]; return [int(k) for k in top + list(rng.permutation(rest)[:3])]
    R_ = simulate([p[1][0] for p in pick], promote=promote)
    for (n, q, f), r in zip(pick, R_): r["par"], r["kids"] = n, 0; r["tried"] = r["days"] != 10 or r.get("full", False); SEEN[key(r["eq"])] = r; NODES.append(r); EDGE.append((n, r, f))
    b = min(NODES, key=lambda n: n["J"]); fu = [r for r in R_ if r.get("full")]; log.append({"round": rnd + 1, "best": b["J"], "median": float(np.median([r["J"] for r in fu])) if fu else None, "better than parent": float(np.mean([r["J"] < n["J"] for (n, _, _), r in zip(pick, R_) if r.get("full")])) if fu else 0., "blown": int(sum(r["days"] not in (10, 40) for r in R_)), "sim days": NSIM[0]})
    print(f"round {rnd+1}: best {b['J']:.3f} ({len(b['eq'])} terms), this round median {log[-1]['median']}, better than its parent {log[-1]['better than parent']:.2f}, blown up {log[-1]['blown']}/{len(R_)}, {time.time()-t1:.0f} s", flush=True)
    if rnd % 6 == 5 or rnd == ROUNDS - 1: print("   ", short(b["eq"]), "\n   ", line(b), flush=True)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("par", "d1T")} | {"par": NODES.index(r["par"]) if r["par"] is not None and any(r["par"] is x for x in NODES) else None} if False else {k: v for k, v in r.items() if k not in ("par", "d1T")}; idn = {id(n): i for i, n in enumerate(NODES)}; pickle.dump({"nodes": [strip(n) | {"par": idn.get(id(n["par"])) if n["par"] is not None else None} for n in NODES], "log": log, "kinds": KIND}, open(f"{OUT}{NAME}.pkl.new", "wb")); os.replace(f"{OUT}{NAME}.pkl.new", f"{OUT}{NAME}.pkl")
top = sorted([n for n in NODES if n.get("full")], key=lambda n: n["J"])[:3]; h = simulate([()] , True); h = simulate([n["eq"] for n in top], True); print("\nHELD-OUT 2016-17, the three best of the search")
for n, r in zip(top, h): print(line(r), "\n   search days", f"J {n['J']:.3f}\n   " + "\n   ".join(text(n["eq"])))
json.dump({"held": [{"J": r["J"], "w": np.asarray(r["w"]).tolist(), "mean": float(r.get("mean", np.nan)), "var": float(r.get("var", np.nan)), "drift": r.get("drift"), "budget": budget(r["eq"]), "real": real_share(r["eq"]), "text": text(r["eq"])} for r in h], "log": log}, open(f"{OUT}{NAME}.json", "w"), default=float); print(f"{time.time()-t0:.0f} s, {NSIM[0]} simulated days")
