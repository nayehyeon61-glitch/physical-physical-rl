"""The equation in two parts (12-27, the user; Strogatz 9.3 and 7.6): W = M + A, M = main stream (zonal mean, P), A = eddies (1 - P); W/M = A and W/A = M, so the two quotients together are W.
A term F acts whole (part 0, the coupling), on the main stream only (P F, part 1) or on the eddies only ((1 - P) F, part 2); the same coefficient in 1 and 2 is part 0, so every older tree is a part of this one.
Reward by case, in the units of J: whole: weather + 2 min(mean, motion); main stream: weather + mean - 2 (harm to the motion); eddies: weather + motion - 2 (harm to the mean).
motion = variability of days 21-40 and the growth of a small first error, which may not fall under .8 of the bare core's (else damping would be paid). The final J is the old one.
By lead as well (12-27, the user: chaos together with the long term): what can be forecast is paid by the forecast (days 1-5, every part); an eddy term is not paid for the squared error of day 10, where chaos
makes smoothing pay; the first error must grow at .8-1.2 of the bare core's rate (days 3-9); days 21-40 by statistics; the best also run 120 days (rl_parts_lead.py) and lose what gets worse there.
Exec'd by rl_parts_lead.py; a copy of rl_split.py with the parts put in. needs split_prep.py, split_prep_zonal.py, split_ref.py"""
src = open("scripts/discovery/rl_eq.py").read().split("FITD, HELD = TR.FIT")[0]; exec(src); exec(open("scripts/discovery/split_lib_season.py").read())
import dataclasses, torch  # noqa: E401,E402
OUT = "runs/rl_split/"; SPL = int(a.get("splits", 1)); cuts = jnp.asarray(np.load(CUTS)["cuts"]); SC0 = pickle.load(open("runs/rl_eq/prep.pkl", "rb"))["scale"]; SC = {k: jnp.asarray(1 / v, jnp.float32) for k, v in SC0.items()}; MAXT, NQ = 16, NM * NB
if not os.path.exists("runs/split/guide.npz"):  # the big matrices once, without the step-by-step part
    o = {}
    for r in ("fit", "sel", "val"):
        d = pickle.load(open(f"runs/split/prep_{r}.pkl", "rb"))
        for t in "TU":
            for w in "rd":
                for q, x in zip("Gbe", d[w][t]): o[f"{r}_{t}_{w}_{q}"] = x / d[w][t][2].mean() if q != "e" else x / d[w][t][2].mean()
        if r == "fit": o["heat"], o["work"] = d["heat"], d["work"]
    np.savez("runs/split/guide.tmp.npz", **o); os.replace("runs/split/guide.tmp.npz", "runs/split/guide.npz")
Z = np.load("runs/split/guide.npz"); GU = {(r, t, w): tuple(Z[f"{r}_{t}_{w}_{q}"] for q in "Gbe") for r in ("fit", "sel", "val") for t in "TU" for w in "rd"}; HEAT, WORK = Z["heat"], Z["work"]  # [21, m, b, L], W/m2 of a unit coefficient
if not os.path.exists("runs/split/guide_zonal.npz"):
    o = {}
    for r in ("fit", "sel", "val"):
        d, e = (pickle.load(open(f"runs/split/{q}_{r}.pkl", "rb")) for q in ("prep", "prepz")); assert d["meta"] == e["meta"]
        for t in "TU":
            for w in "rd":
                for q, x in zip("Gbe", e[w][t]): o[f"{r}_{t}_{w}_{q}"] = x / d[w][t][2].mean()  # the units of the whole
        if r == "fit": o["heat"], o["work"] = e["heat"], e["work"]
    np.savez("runs/split/guide_zonal.tmp.npz", **o); os.replace("runs/split/guide_zonal.tmp.npz", "runs/split/guide_zonal.npz")
ZZ = np.load("runs/split/guide_zonal.npz"); GP = {}
S_ = np.load("runs/split/guide_season.npz"); SZ = {"GU": S_["heat"], "ZZ": S_["zheat"]}; GU = {q: tuple(S_["_".join(q) + "_" + x] for x in "Gbe") for q in GU}; ZZ = {k[1:]: S_[k] for k in S_.files if k[0] == "z"}; HEAT, WORK = S_["heat"], S_["work"]  # 24 classes, the old 21 to the last digit (season_merge.py)
for q, g in GU.items(): z = tuple(ZZ["_".join(q) + "_" + x] for x in "Gbe"); GP[q] = (g, z, tuple(x - y for x, y in zip(g, z)))  # whole, main stream, eddies
HP, WP = (HEAT, ZZ["heat"], HEAT - ZZ["heat"]), (WORK, ZZ["work"], WORK - ZZ["work"])
KIND = [(s, t, m, b) for s in range(9 if SPL else 1) for t in "UT" for m in range(NM) for b in range(NB)]; NK0 = len(KIND); KIND = KIND * 3; NK = len(KIND); part = lambda k: k // NK0; PN = ("", "mean ", "eddy "); iswet = lambda t, m, b: t == "T" and b == 0 and m in (2, 3); isdiff = lambda t, b: BO[t][b].startswith("Lap")  # noqa: E731
o_ = np.argsort(LVP); prof = lambda c: np.interp(R.sig * 1000, np.array(LVP, float)[o_], np.asarray(c)[o_])  # noqa: E731
cl = lambda s: [0, 1, 2] if s == 0 else [3 * (s - 1) + k for k in range(3)]  # the classes of a split; no split = the three of the first, one coefficient  # noqa: E731


def theta(eq, t, ps=(0,)):  # the terms of these parts as a vector over class x multiplier x body, [24 * 96, 6], with its nonzero places
    d = {}
    for k, c, _ in eq:
        s, tt, m, b = KIND[k]
        if tt == t and part(k) in ps:
            for i, q in enumerate(cl(s)): j = (q * NM + m) * NB + b; d[j] = d.get(j, 0) + np.array(c[0 if s == 0 else i])
    j = np.array(sorted(d), int); return j, np.array([d[x] for x in j]).reshape(len(j), 6)


def rest1(eq, G, b, e, t, ps):  # what the standing terms of these parts leave: b - G th [2016, 6], and the error left [6]
    j, th = theta(eq, t, ps); br = b.T - np.einsum("laj,jl->al", G[:, :, j], th, optimize=True) if len(j) else b.T.copy(); left = e - np.einsum("jl,jl->l", th, b.T[j] + br[j]) if len(j) else e; return br, left


def rest(eq, r, t, w, p=0):
    g, z, e = GP[r, t, w]
    if p == 1: return rest1(eq, *z, t, (0, 1))
    if p == 2: return rest1(eq, *e, t, (0, 2))
    if not any(part(k) for k, _, _ in eq): return rest1(eq, *g, t, (0,))  # as before, to the last digit: the older trees are found again
    x, y = rest1(eq, *z, t, (0, 1)), rest1(eq, *e, t, (0, 2)); return x[0] + y[0], x[1] + y[1]


def share(eq, r):  # of r and of dr, wind and temperature, fraction of the error of a step explained (mean over levels)
    return [float((1 - rest(eq, r, t, w)[1] / GU[r, t, w][2]).mean()) for t in "UT" for w in "rd"]


JX = {s: np.array([[q * NQ + z for q in cl(s)] for z in range(NQ)]) for s in range(9 if SPL else 1)}
BLK = {(p, r, t, w, s): GP[r, t, w][p][0][:, JX[s][:, :, None], JX[s][:, None, :]].astype(np.float64) for p in range(3) for r in ("fit", "sel") for t in "TU" for w in "rd" for s in JX}  # [6, 96, 3, 3]
DG = lambda p, r, t, w, s: np.einsum("lzii->lzi", BLK[p, r, t, w, s])  # noqa: E731
LIVE = {(p, t, s): np.ones(NQ, bool) if p == 0 else (np.minimum(*(DG(p, r, t, "r", s).sum((0, 2)) / np.maximum(DG(0, r, t, "r", s).sum((0, 2)), 1e-30) for r in ("fit", "sel"))) > 2e-3) for p in range(3) for t in "TU" for s in JX}  # a term that has no such part (a zonal term has no eddies) is no action


def guide(eq, parts=(0, 1, 2)):  # every kind beside the standing equation -> {(how, kind): (coefficients, worth on 2005-07 as a share of that part's own miss)}
    out = {}
    for p in parts:
        for t in "TU":
            rs = {(r, w): rest(eq, r, t, w, p) for r in ("fit", "sel") for w in "rd"}; pos = np.array([iswet(t, m, b) or isdiff(t, b) for m in range(NM) for b in range(NB)])
            for hi, how in enumerate(("step", "var")):  # fitted on the miss of a step | on the miss and on its change together
                W_ = {"r": 1., "d": 0. if how == "step" else 1.}; one = None
                for s in JX:
                    J = JX[s]; w_ = {w: W_[w] / GP["fit", t, w][p][2] for w in "rd"}; g = sum(BLK[p, "fit", t, w, s] * w_[w][:, None, None, None] for w in "rd"); h = sum(rs["fit", w][0][J] * w_[w] for w in "rd").transpose(2, 0, 1)
                    if s == 0: c = np.repeat((h.sum(-1) / np.maximum(g.sum((-1, -2)), 1e-12))[..., None], 3, -1)
                    else: d = np.einsum("lzii->lzi", g); d = d if p == 0 else np.maximum(d, 0); c = np.linalg.solve(g + (1e-3 * d + 1e-9 * d.max())[..., None] * np.eye(3), h[..., None])[..., 0]
                    c = np.where(pos[None, :, None], np.maximum(c, 0), c); worth = 0
                    for w in "rd": x = 2 * np.einsum("zil,lzi->lz", rs["sel", w][0][J], c) - np.einsum("lzi,lzij,lzj->lz", c, BLK[p, "sel", t, w, s], c); worth = worth + .5 * (x / GP["sel", t, w][p][2][:, None]).mean(0)
                    worth = np.where(LIVE[p, t, s], worth, 0)
                    if s == 0: one = np.maximum(worth, 0)
                    else: worth = np.where(worth > one + 5e-4, worth, 0)  # a split has to beat the same term without it, on years it has not seen
                    base = p * NK0 + (s * 2 + "UT".index(t)) * NQ
                    for z in np.flatnonzero(worth > 1e-4): out[hi, base + z] = (tuple(map(tuple, (c[:, z].T[:1] if s == 0 else c[:, z].T))), float(worth[z]))
    return out


def power(eq):  # W/m2 on ERA5 states: wind work and heating, total; and the largest wind work inside one class
    w = h = 0.; per = np.zeros(24)
    for k, c, _ in eq:
        s, t, m, b = KIND[k]
        for i, q in enumerate(cl(s)):
            x = float(((WP if t == "U" else HP)[part(k)][q, m, b] * prof(c[0 if s == 0 else i])).sum())
            if t == "U":
                w += x
                if s: per[q] += x
                else: per += (WP[part(k)][:, m, b] @ prof(c[0])) / 3  # every split sees the whole of a common term, once a class
            else: h += x
    return w, h, max(0., per.max())


gate = lambda p: -12 <= p[0] <= .5 and abs(p[1]) <= 25 and p[2] <= .5  # no condition may feed the wind, not only the sum of them  # noqa: E731


def coef(eq):  # the equation as arrays of MAXT terms
    A = dict(p=np.zeros(MAXT, np.int32), s=np.zeros(MAXT, np.int32), m=np.zeros(MAXT, np.int32), b=np.zeros(MAXT, np.int32), T=np.zeros(MAXT, np.float32), w=np.zeros(MAXT, np.float32), c=np.zeros((MAXT, 3, L), np.float32))
    for i, (k, c, _) in enumerate(eq): s, t, m, b = KIND[k]; A["p"][i] = part(k); A["s"][i], A["m"][i], A["b"][i], A["T"][i], A["w"][i] = s, m, b, t == "T", iswet(t, m, b); A["c"][i] = np.stack([prof(x) for x in (c * 3 if s == 0 else c)])
    return A


stackA = lambda As: {k: jnp.asarray(np.stack([x[k] for x in As])) for k in As[0]}  # noqa: E731


zm = lambda x: jnp.broadcast_to(x.mean(-2, keepdims=True), x.shape)  # P: the mean along the latitude circle  # noqa: E731


def by_part(h, p):  # sum over the terms [t, ...]: whole ones as they are, main-stream ones through P, eddy ones through 1 - P
    x = lambda v: v.reshape(-1, *[1] * (h.ndim - 1)); m, e = (h * x(p == 1)).sum(0), (h * x(p == 2)).sum(0); return (h * x(p == 0)).sum(0) + e + zm(m - e)  # noqa: E731


def tend(s, A, sun):
    m, bt, bu = pieces(s); mem = members(condvars(s, m), sun, cuts).reshape(8, 3, L, 128, 64); mem = jnp.concatenate([jnp.full((1, 3, L, 128, 64), 1 / 3, mem.dtype), mem])
    f = jnp.einsum("tklxy,tkl->tlxy", mem[A["s"]], A["c"]) * m[A["m"]] * SC["m"][A["m"]][:, None, None, None]; hT = f * bt[A["b"]] * (SC["T"][A["b"]] * A["T"])[:, None, None, None]; dT = by_part(hT, A["p"]); wet = by_part(hT * A["w"][:, None, None, None], A["p"])
    wd = by_part(f[:, None] * bu[A["b"]] * (SC["U"][A["b"]] * (1 - A["T"]))[:, None, None, None, None], A["p"]) * R.k["ms"] * R.k["s_inv"]; vor, div = sh.uv_nodal_to_vor_div_modal(hz, wd[0], wd[1])
    return pe.State(vorticity=vor, divergence=div, temperature_variation=hz.to_modal(dT * R.k["Ks"]), log_surface_pressure=0 * s.log_surface_pressure, tracers={"specific_humidity": hz.to_modal(-1004.6 / 2.501e6 * wet * R.k["s_inv"])})


def runner(days, first):
    n = R.steps_per_day

    def one(s, A, sh_, doy):
        def step(s, i):
            sun = sun_now(doy, 12. + (first * n + i + .5) * 24. / n)  # the clock goes on: the condition is new at every step

            class Term(ti.ExplicitODE):
                def explicit_terms(self, state): return tend(state, A, sun)
            return ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters)(s), None

        def day(s, d): s = jax.lax.scan(step, s, d * n + jnp.arange(n))[0]; return s, R._post(s) + sh_
        return jax.lax.scan(day, s, jnp.arange(days))
    return one


DS = (1, 3, 5, 10); W2 = jnp.asarray(TR.w / TR.w.mean(), jnp.float32)


@jax.jit
@jax.vmap
def go10(s, A, sh_, y, doy): s, o = runner(10, 0)(s, A, sh_, doy); return s, ((o[jnp.array(DS) - 1] - y) ** 2 * W2).mean((-2, -1)), jnp.isfinite(o).all((1, 2, 3)).sum(), (o[0, 1] * W2).mean(), o[jnp.array([2, 8])]


@jax.jit
@jax.vmap
def go40(s, A, sh_, doy): s, o = runner(30, 10)(s, A, sh_, doy); return TR.stats(o[jnp.array(TR.OFF) - 11], jnp), jnp.isfinite(o).all((1, 2, 3)).sum(), (o[10:, 1] * W2).mean()


@jax.jit
@jax.vmap
def twin(s, k, A, sh_, doy, o3, o9):  # the same day with .1 K of noise: how fast the two part between day 3 and day 9, per day
    s = dataclasses.replace(s, temperature_variation=s.temperature_variation + hz.to_modal(.1 * R.k["K"] * jax.random.normal(k, (L, *hz.nodal_shape)))); o = runner(9, 0)(s, A, sh_, doy)[1]; v = ((o9 - o9.mean((1, 2), keepdims=True)) ** 2 * W2).mean((1, 2)); d = lambda x, y: ((((x - y) ** 2) * W2).mean((1, 2)) / v).mean(); return .5 * jnp.log(d(o[8], o9) / d(o[2], o3)) / 6  # noqa: E731


SELD = [TR.last(dt.date.fromisoformat(str(d))) for y in (2005, 2007) for d in periods.dates_over([y], 4)]; SETS = {"fit": TR.FIT, "sel": SELD, "new": TR.HELD}
z1, z2 = np.load("runs/tree/ref.npz"), np.load("runs/split/ref_sel.npz"); RF = {str(d): r for z in (z1, z2) for d, r in zip(z["days"], z["ref"])}; ALLD = sum(SETS.values(), []); REF = np.stack([RF[str(d)] for d in ALLD]); nm = TR.N_MEAN; IDX = {}; q = 0
for k, v in SETS.items(): IDX[k] = np.arange(q, q + len(v)); q += len(v)
R0 = z1["ref"]; SD = np.sqrt((R0.std(1, ddof=1) ** 2).mean(0, keepdims=True)); FL = np.array([np.mean([np.abs(R0[:, j] - np.delete(R0, j, 1).mean(1)) / SD for j in range(8)], 0)[:, s].mean() for s in (slice(0, nm), slice(nm, None))]); MUR = REF.mean(1)
X = [R._state(d)[0] for d in ALLD]; X = jax.tree.map(lambda *x: jnp.stack(x), *X); SH = np.stack([TR.day(d) for d in ALLD]) - R._fields0(X); Y = np.stack([np.stack([TR.day(d + dt.timedelta(k)) for k in DS]) for d in ALLD]).astype(np.float32); DOY = np.array([d.timetuple().tm_yday for d in ALLD], np.float32)
low = lambda n: .5 * max(0., .8 - n["gr"], n["gr"] - 1.2) if np.isfinite(n.get("gr", np.nan)) else 0.  # an error that grows too slowly (motion damped) or too fast  # noqa: E731
NEED = 2.3  # W/m2 the core lacks (ERA5 2016-17: +2.3 +- .5, runs/memory/heat.txt); a surplus warms the long run


def heat(n):  # what more than 1 W/m2 off the need costs: it belongs to the main stream
    if "heat" not in n: n["heat"] = float(power(n["eq"])[1])
    return .03 * max(0., abs(n["heat"] - NEED) - 1)


parts4 = lambda n: np.array([.25 * float(np.mean(n["w"][:3])) - .5 * n["step"], .25 * float(n["w"][3]), .25 * n["rm"] + .05 * max(0, abs(n["drift"]) - 2) + heat(n), .25 * n["rv"] + low(n)])  # days 1-5 and the step, day 10, main stream, motion  # noqa: E731
FE = [0.]  # what the long check is expected to take off an equation that has not had it: the median of those that have, else the untested would lead
total = lambda n: float(parts4(n).sum() + n.get("far", FE[0]))  # the reward JR: J - half the step's share + the guards of growth and of days 101-120  # noqa: E731
eddy = lambda n: total(n) - .25 * float(n["w"][3])  # the same without the squared error of day 10: what a branch of eddy terms is judged by  # noqa: E731
TOL = .005


def case(g, p):  # gains [..., (days 1-5, day 10, mean, motion)] -> the reward of an action on part p
    s, x, m, v = (g[..., i] for i in range(4)); hurt = lambda x: 2 * np.maximum(0, -x - TOL)  # noqa: E731
    return s + (x + 2 * np.minimum(m, v) if p == 0 else x + m - hurt(v) if p == 1 else v - hurt(m))


B = 64; BASE = {}; NSIM = [0]; take = lambda T, i: jax.tree.map(lambda v: v[i], T)  # noqa: E731


def simulate(eqs, on="fit", promote=None):
    idx = IDX[on]; n = len(idx); co = [coef(e) for e in eqs]; rec, ends, out = [], [], []; flat = [(k, i) for k in range(len(eqs)) for i in idx]
    for s in range(0, len(flat), B):
        c = flat[s:s + B]; pad = c + [c[-1]] * (B - len(c)); i = np.array([x[1] for x in pad]); r = go10(take(X, i), stackA([co[x[0]] for x in pad]), jnp.asarray(SH[i], jnp.float32), jnp.asarray(Y[i]), jnp.asarray(DOY[i])); ends.append(r[0]); rec += [tuple(np.asarray(v)[j] for v in r[1:]) for j in range(len(c))]
    NSIM[0] += len(flat) * 10
    for k, e in enumerate(eqs):
        r = rec[k * n:(k + 1) * n]; f = min(int(x[1]) for x in r); m = np.stack([x[0] for x in r]).mean(0); b = BASE.get(on, {"mse": m})["mse"]; o = {"eq": e, "days": f, "mse": m, "d1T": np.array([x[2] for x in r]), "long": np.nan, "J": 2., "w": (m / b).mean(1) if f == 10 else np.full(4, np.nan)}
        o["Js"] = float(min(np.nan_to_num(.5 * o["w"][:3].mean() + .5 * o["w"][3], nan=2.), 2.)) if f == 10 else 2.; o["step"] = float(np.mean(share(e, "sel"))); o["z"] = np.zeros(100); out.append(o)
    go_on = [k for k in (promote(out) if promote else range(len(eqs))) if out[k]["days"] == 10]; flat2 = [(k, j) for k in go_on for j in range(n)]; got = []
    for s in range(0, len(flat2), B):
        c = flat2[s:s + B]; pad = c + [c[-1]] * (B - len(c)); gl = [x[0] * n + x[1] for x in pad]; st = jax.tree.map(lambda *v: jnp.stack(v), *[take(ends[g // B], g % B) for g in gl]); i = np.array([idx[x[1]] for x in pad])
        r = go40(st, stackA([co[x[0]] for x in pad]), jnp.asarray(SH[i], jnp.float32), jnp.asarray(DOY[i])); got += [tuple(np.asarray(v)[j] for v in r) for j in range(len(c))]
    NSIM[0] += len(flat2) * 39; gw = []
    for s in range(0, len(flat2), B):
        c = flat2[s:s + B]; pad = c + [c[-1]] * (B - len(c)); i = np.array([idx[x[1]] for x in pad]); o39 = np.stack([rec[x[0] * n + x[1]][3] for x in pad]); gw += list(np.asarray(twin(take(X, i), jax.random.split(jax.random.key(7), len(ALLD))[i], stackA([co[x[0]] for x in pad]), jnp.asarray(SH[i], jnp.float32), jnp.asarray(DOY[i]), o39[:, 0], o39[:, 1])))[:len(c)]
    for q, k in enumerate(go_on):
        r = got[q * n:(q + 1) * n]; o = out[k]; f = min(int(x[1]) for x in r); o["days"] = 10 + f
        if f < 30: continue
        zs = np.clip((np.stack([x[0] for x in r]) - MUR[idx]) / SD, -20, 20); o["z"] = zs.mean(0); o["mean"], o["var"] = np.abs(zs[:, :nm]).mean() / FL[0], np.abs(zs[:, nm:]).mean() / FL[1]; o["drift"] = float(np.mean([x[2] for x in r] - o["d1T"])); b = BASE.get(on, o); o["g"] = float(np.mean(gw[q * n:(q + 1) * n])); o["gr"] = o["g"] / b["g"]; o["rm"], o["rv"] = o["mean"] / b["mean"], o["var"] / b["var"]
        o["long"] = .5 * (o["mean"] / b["mean"] + o["var"] / b["var"]); o["J"] = float(min(.5 * o["Js"] + .5 * o["long"] + .05 * max(0, abs(o["drift"]) - 2), 2.)); o["full"] = True
    if on not in BASE and not eqs[0]: BASE[on] = out[0]; out[0].update(w=np.ones(4), Js=1., long=1., J=1., rm=1., rv=1., gr=1.)
    for o in out: o["JR"] = total(o) if o.get("full") else 2.  # the reward: the weather, the attractor, and the step with its change
    return out


name = lambda k: PN[part(k)] + (lambda s, t, m, b: f"[{t}{'' if s == 0 else '|' + SPLIT[s-1]}] {'' if m == 0 else MU[m] + '·'}{BO[t][b]}")(*KIND[k])  # noqa: E731
short = lambda eq: " + ".join(f"{name(k)}({lab})" for k, _, lab in eq) or "bare"  # noqa: E731
line = lambda r: f"J {r['J']:.3f} | d1 {r['w'][0]:.2f} d3 {r['w'][1]:.2f} d5 {r['w'][2]:.2f} d10 {r['w'][3]:.2f} | " + (f"days 21-40: mean state {r['mean']:.1f} variability {r['var']:.1f} drift {r['drift']:+.1f} K, error growth {r.get('gr', np.nan):.2f} of bare" if r.get("full") else f"{r['days']} days") + (lambda b, s: f" | work {b[0]:+.1f} heat {b[1]:+.1f} W/m2 | step explained on new years: wind {100*s[0]:.1f} (change {100*s[1]:.1f}) T {100*s[2]:.1f} ({100*s[3]:.1f}) %")(power(r["eq"]), share(r["eq"], "val"))  # noqa: E731


def text(eq):  # SI, per day, condition by condition
    r = []
    for k, c, _ in eq:
        s, t, m, b = KIND[k]; body = f"{('', 'zonal mean of ', 'eddy part of ')[part(k)]}{'' if m == 0 else MU[m] + ' * '}{BO[t][b]}"
        for i, x in enumerate(c): u = np.array(x) / SC0["m"][m] / SC0[t][b] * D86; r.append(f"{'always' if s == 0 else SPLIT[s-1] + ': ' + CLS[SPLIT[s-1]][i]:28s} d{t}/dt += c(p) * {body}   c at {LVP}: " + " ".join(f"{v:.2g}" for v in u))
    return r


SIZE = {(t, p): .1 * np.sqrt(GP["fit", t, "r"][p][2]) / np.maximum(np.sqrt(np.maximum(BLK[p, "fit", t, "r", 0].sum((-1, -2)), 0)).T, 1e-6) for t in "TU" for p in range(3)}  # [96, 6]


f2_ = 100 + 4 + 4 + 9 + NM + 2 * NB + 3 + 2 + 9 + NM + NB + 4 + 3  # where feats() writes the part of the action


def actions(eq, parts=(0, 1, 2)):  # (equation, (type, kind, how, size), guide)
    out = []; use = {k for k, _, _ in eq}; p0 = power(eq); ok = lambda e: gate(power(e))  # noqa: E731
    if len(eq) < MAXT:
        for (hi, k), (c, s) in guide(eq, parts).items():
            if k in use: continue
            for g, x in enumerate((.5, 1., 2.)):
                e = eq + ((k, tuple(tuple(np.round(np.array(v) * x, 9)) for v in c), f"{('step', 'var')[hi]}{x:g}"),); out.append((e, (0, k, hi, g), s * (.75 if g != 1 else 1.)))
        for k in [p * NK0 + z for p in parts for z in range(2 * NQ)]:
            _, t, m, b = KIND[k]; z = m * NB + b
            if k in use or not LIVE[part(k), t, 0][z]: continue
            for h, sg in ((2, 1), (3, -1)):
                if sg < 0 and (iswet(t, m, b) or isdiff(t, b)): continue
                for g, x in enumerate((.5, 1., 2.)): out.append((eq + ((k, (tuple(np.round(sg * x * SIZE[t, part(k)][z], 9)),), f"{'+-'[sg < 0]}{x:g}"),), (0, k, h, g), 0.))
    for i, (k, c, lab) in enumerate(eq):
        for g, x in enumerate((.5, 2.)): out.append((eq[:i] + ((k, tuple(tuple(np.round(np.array(v) * x, 9)) for v in c), lab + f"x{x:g}"),) + eq[i + 1:], (1, k, 0, g), .002))
        if len(eq) > 1: out.append((eq[:i] + eq[i + 1:], (2, k, 0, 0), .002))
        if part(k) == 0:  # a whole term keeps only one of its two parts
            for p in parts:
                if p and k + p * NK0 not in use and LIVE[p, KIND[k][1], KIND[k][0]][KIND[k][2] * NB + KIND[k][3]]: out.append((eq[:i] + ((k + p * NK0, c, lab + "|" + PN[p].strip()),) + eq[i + 1:], (1, k + p * NK0, 1, 1), .002))
    return [q for q in out if ok(q[0])]


def feats(rec, acts):
    f0 = 100 + 4 + 4; f1 = f0 + 9 + NM + 2 * NB; f2 = f1 + 3 + 2 + 9 + NM + NB + 4 + 3; v = np.zeros((len(acts), f2 + 10 + 3), np.float32); v[:, f2 + 3:f2 + 10] = *(sum(part(k) == p for k, _, _ in rec["eq"]) / 4 for p in range(3)), rec["rm"], rec["rv"], np.nan_to_num(rec.get("gr", np.nan), nan=.9), 0; v[:, :100] = rec["z"] / 5; v[:, 100:104] = rec["w"]; v[:, 104:108] = len(rec["eq"]) / 8, rec["drift"] / 5, rec["J"], 5 * rec["step"]
    for k, _, _ in rec["eq"]: s, t, m, b = KIND[k]; v[:, f0 + s] += 1; v[:, f0 + 9 + m] += 1; v[:, f0 + 9 + NM + NB * (t == "T") + b] += 1
    p0 = power(rec["eq"])
    for i, (e, (ty, k, h, g), s_) in enumerate(acts): s, t, m, b = KIND[k]; o = f1; v[i, o + ty] = v[i, o + 3 + (t == "T")] = v[i, o + 5 + s] = v[i, o + 14 + m] = v[i, o + 14 + NM + b] = v[i, o + 14 + NM + NB + h] = v[i, o + 18 + NM + NB + g] = v[i, f2 + part(k)] = 1; p = power(e); v[i, -3:] = 10 * s_, (p[0] - p0[0]) / 5, (p[1] - p0[1]) / 10
    return v


if a.get("dry"):  # the whole loop without the simulator, to see that the program runs to its end
    _r = np.random.default_rng(1); go10 = lambda s, A, sh_, y, d: (s, .6 + .5 * _r.random((B, 4, 8)), np.where((_r.random(B) < .01) & (np.abs(np.asarray(A["c"])).sum((1, 2, 3)) > 0), 5, 10), 250 + _r.random(B), np.zeros((B, 2, 1))); twin = lambda s, k, A, sh_, d, x, y: .2 + .1 * _r.random(B); go40 = lambda s, A, sh_, d: (MUR[0] + _r.normal(size=(B, 100)) * SD, np.full(B, 30), 250 + _r.random(B))  # noqa: E731
torch.manual_seed(SEED); torch.set_num_threads(8); exec("def learn" + open("scripts/discovery/rl_eq.py").read().split("def learn")[1].split('if MODE == "test"')[0].replace("nens, 64, 2", "nens, 64, 5").replace("nens, 1, 2", "nens, 1, 5").replace("nens, 32, 2", "nens, 32, 5").replace("known * (p[..., 1] - b_) ** 2", "(known * (p[..., 1:] - b_) ** 2).sum(-1)")); assert True; print(f"ready {time.time()-t0:.0f} s, {NK} kinds of term", flush=True)

def learn(F, ys, yl, nens=8, steps=300):  # 12-27: the same net, inputs and answers standardised (on searches it had not seen: rank correlation with the case reward .50 against .40, runs/opnet)
    n = len(F); Y = np.column_stack([ys, yl]); xm, xs = F.mean(0), F.std(0); on = xs > 1e-6; ok = np.isfinite(Y); cnt = np.maximum(ok.sum(0), 1); ym = np.where(ok, Y, 0).sum(0) / cnt; sd = np.sqrt((np.where(ok, Y - ym, 0) ** 2).sum(0) / cnt) + 1e-6
    nx = lambda x: torch.tensor(np.clip((x[:, on] - xm[on]) / xs[on], -5, 5), dtype=torch.float32).expand(nens, -1, -1); X_, T_, K_ = nx(F), torch.tensor(np.where(ok, np.clip((Y - ym) / sd, -5, 5), 0), dtype=torch.float32), torch.tensor(ok)  # noqa: E731
    g = lambda *s: torch.nn.Parameter(torch.randn(*s) / s[1] ** .5); z = lambda *s: torch.nn.Parameter(torch.zeros(*s)); o = Y.shape[1]; W = [g(nens, int(on.sum()), 64), g(nens, 64, 64), z(nens, 64, o)]; b = [z(nens, 1, 64), z(nens, 1, 64), z(nens, 1, o)]; sil = torch.nn.functional.silu  # noqa: E731
    f = lambda x: sil(sil(x @ W[0] + b[0]) @ W[1] + b[1]) @ W[2] + b[2]; bw = torch.poisson(torch.ones(nens, n))[..., None]; opt = torch.optim.AdamW(W + b, lr=3e-3, weight_decay=.03)  # noqa: E731
    for _ in range(steps): loss = (bw * K_ * (f(X_) - T_) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return lambda x: (f(nx(x)).detach().numpy() * sd + ym).astype(np.float32)


if MODE == "test":
    s = take(X, 0); sun = sun_now(DOY[0], 12.); ks = [KIND.index(q) for q in ((0, "U", 0, 1), (0, "T", 1, 8), (0, "T", 2, 0))]; e0 = tuple((k, (tuple(SIZE[KIND[k][1], 0][KIND[k][2] * NB + KIND[k][3]]),), "") for k in ks); rel = lambda x, y: float(np.sqrt(((np.asarray(x) - np.asarray(y)) ** 2).sum() / (np.asarray(y) ** 2).sum()))  # noqa: E731
    m, bt, bu = pieces(s); sz = lambda k, w: jnp.asarray(prof(e0[k][1][0]), jnp.float32)[:, None, None] * SC["m"][KIND[ks[k]][2]] * SC[w][KIND[ks[k]][3]]  # noqa: E731
    p = jax.jit(tend)(s, jax.tree.map(jnp.asarray, coef(e0)), sun); print("written out by hand: T", rel(p.temperature_variation, hz.to_modal((sz(1, "T") * m[1] * bt[8] + sz(2, "T") * m[2]) * R.k["Ks"])), "water", rel(p.tracers["specific_humidity"], hz.to_modal(-1004.6 / 2.501e6 * sz(2, "T") * m[2] * R.k["s_inv"])))
    vo = sh.uv_nodal_to_vor_div_modal(hz, *((sz(0, "U") * bu[1]) * R.k["ms"] * R.k["s_inv"])); print("wind", rel(p.vorticity, vo[0]))
    for sp in range(1, 9): e1 = tuple((KIND.index((sp, *KIND[k][1:])), c * 3, l) for k, c, l in e0); p1 = jax.jit(tend)(s, jax.tree.map(jnp.asarray, coef(e1)), sun); print(SPLIT[sp - 1], "same coefficient in the three classes = no split:", rel(p1.temperature_variation, p.temperature_variation), "| guide algebra", np.abs(np.array(share(e1, "val")) - share(e0, "val")).max(), "| power", np.abs(np.array(power(e1))[:2] - np.array(power(e0))[:2]).max())
    for sp in (0, 3):  # W = M + A: main-stream part + eddy part with one coefficient = the whole term, in the core, in the guide and in the budgets
        e2 = tuple((KIND.index((sp, *KIND[k][1:])) + p * NK0, c if sp == 0 else c * 3, l) for k, c, l in e0 for p in (1, 2)); only = [tuple(q for q in e2 if part(q[0]) == p) for p in (1, 2)]; T_ = lambda e: jax.jit(tend)(s, jax.tree.map(jnp.asarray, coef(e)), sun); q = T_(e2)  # noqa: E731
        print("parts, split", sp, "| core: T", rel(q.temperature_variation, p.temperature_variation), "wind", rel(q.vorticity, p.vorticity), rel(q.divergence, p.divergence), "water", rel(q.tracers["specific_humidity"], p.tracers["specific_humidity"]), "| guide", np.abs(np.array(share(e2, "val")) - share(e0, "val")).max(), "| power", np.abs(np.array(power(e2))[:2] - np.array(power(e0))[:2]).max())
        x, y = (np.asarray(hz.to_nodal(T_(e).temperature_variation)) for e in only); print("   main stream: its waves", float(np.abs(x - x.mean(-2, keepdims=True)).max() / np.abs(x).max()), "| eddies: their zonal mean", float(np.abs(y.mean(-2)).max() / np.abs(y).max()))
    print("kinds that have the part:", {k: int(v.sum()) for k, v in LIVE.items() if k[2] in (0, 2)})
    t1 = time.time(); ac = actions(()); print(len(ac), "actions", f"{time.time()-t1:.1f} s"); ac = sorted(ac, key=lambda q: -q[2]); seen = set(); top = []
    for q in ac:
        if q[1][1] not in seen: seen.add(q[1][1]); top.append(q)
    for q in top[:14]: print("  ", short(q[0]), round(q[2], 4), "| power", np.round(power(q[0]), 2).tolist())
    t1 = time.time(); b = simulate([()])[0]; print(line(b), f"{time.time()-t1:.0f} s with compiling"); t1 = time.time(); r = simulate([q[0] for q in top[:8]]); print(f"8 equations {time.time()-t1:.0f} s"); [print("  ", short(x["eq"]), line(x), f"JR {x['JR']:.3f}") for x in r]
    f = feats(b, ac); print("net", learn(f[:32], np.zeros(32), np.full(32, np.nan))(f).shape, f"{time.time()-t0:.0f} s"); sys.exit()
rng = np.random.default_rng(SEED); root = simulate([()])[0]; root.update(par=None, kids=0, up=()); key = lambda e: repr(sorted((k, c) for k, c, _ in e)); SEEN = {key(()): root}; NODES, EDGE, log, ACT = [root], [], [], {}; print("bare", line(root), flush=True)  # noqa: E731
def gain_line(pick, R_):  # how often an action on each part paid by its own case
    o = [[case(parts4(n) - parts4(r), p) > 0 for (n, q, _), r in zip(pick, R_) if r.get("full") and part(q[1][1]) == p] for p in range(3)]; return "paid by its case: " + " ".join(f"{x} {sum(q)}/{len(q)}" for x, q in zip(("whole", "mean", "eddy"), o))


for rnd in range(ROUNDS):
    t1 = time.time(); below, belowe = {}, {}
    for n in NODES:
        q = n; ne = eddy(n) if n.get("full") else 9.
        while q is not None: below[id(q)] = min(below.get(id(q), 9.), n["JR"]); belowe[id(q)] = min(belowe.get(id(q), 9.), ne); q = q["par"]
    net = None
    if ARM == "rl" and len(EDGE) >= 24:
        ys, yl = np.zeros(len(EDGE)), np.full((len(EDGE), 4), np.nan)  # days 1-5 | day 10, main stream, motion, half of what grew from it later
        for i, (p, c, f) in enumerate(EDGE):
            if c["days"] >= 10 and np.isfinite(c["w"]).all(): ys[i], yl[i, 0] = np.clip([.25 * np.mean(p["w"][:3]) - .5 * p["step"] - .25 * np.mean(c["w"][:3]) + .5 * c["step"], .25 * (p["w"][3] - c["w"][3])], -.3, .3)
            else: ys[i], yl[i, 0] = -.3, -.3
            if c.get("full"): e2 = f[f2_ + 2] > 0; now, best_ = (eddy(c), belowe.get(id(c), 9.)) if e2 else (c["JR"], below.get(id(c), 9.)); yl[i, 1:] = *np.clip((parts4(p) - parts4(c))[2:], -.3, .3), np.clip(.5 * max(0., now - best_), 0, .3)
            elif c.get("tried"): yl[i, 1:] = -.3, -.3, 0.
        net = learn(np.stack([f for _, _, f in EDGE]), ys, yl)
    front, fam = [], {}
    for n in sorted([n for n in NODES if n.get("full")], key=lambda n: .5 * n["JR"] + .5 * below[id(n)] + .02 * n["kids"] ** .5):  # at most two of a family (same first two terms): rl_0 of rl_eq sat in one branch from round 6 on
        if fam.get(n["up"], 0) < 2: fam[n["up"]] = fam.get(n["up"], 0) + 1; front.append(n)
        if len(front) == 6: break
    ok_ = [n for n in NODES if n.get("full") and n["JR"] < min(q["JR"] for q in NODES) + .06]
    for j in (1, 2):  # and the two best at each part alone, if they are not far behind as a whole
        for n in sorted(ok_, key=lambda n: parts4(n)[j + 1])[:2]:
            if all(n is not q for q in front): front.append(n)
    cand = []
    for n in front:
        if id(n) not in ACT: x = actions(n["eq"]); ACT[id(n)] = (x, feats(n, x))
        x, f = ACT[id(n)]; go = [i for i, q in enumerate(x) if key(q[0]) not in SEEN]
        if go: cand.append((n, [x[i] for i in go], f[go], net(f[go]) if net else None))
    pick, taken, quota = [], set(), {}; grp = lambda q: (q[1][0], *KIND[q[1][1]][:2]) if SPL and q[1][0] == 0 and KIND[q[1][1]][0] else None  # noqa: E731
    for j in range(16):
        want = (1, 2, 0)[j % 3] if j < 12 else None  # four picks for each part, the last four free
        best = None; e = rng.integers(8); lam = 24. / (24 + len(EDGE))
        if ARM == "random": n, ac, f, _ = cand[rng.integers(len(cand))]; i = rng.integers(len(ac)); best = (0, n, ac[i], f[i])
        else:
            for n, ac, f, v in cand:
                g = np.array([q[2] for q in ac]); pt = np.array([part(q[1][1]) for q in ac]); u = lam * g + np.choose(pt, [case(v[e][:, :4], p) for p in range(3)]) + v[e, :, 4] if v is not None else g; u = np.where((pt == want) | (want is None), u, -np.inf); u = np.where([KIND[q[1][1]][0] == 8 for q in ac], u, -np.inf) if j == 0 else u;  # one main-stream pick a round for the season
                u = u + rng.gumbel(size=len(u)) * (.004 if v is not None else .01) - n["JR"] * (1. if v is not None else .5)  # the long run weighs more than the short one
                for i in np.argsort(-u):
                    if not np.isfinite(u[i]): break
                    if key(ac[i][0]) not in taken and quota.get(grp(ac[i]), 0) < 3:  # at most three new terms a round for one condition and target: sunlight explains the step best and, alone, spoils the long run (J 1.19)
                        if best is None or u[i] > best[0]: best = (u[i], n, ac[i], f[i])
                        break
        if best is None or key(best[2][0]) in taken: continue
        quota[grp(best[2])] = quota.get(grp(best[2]), 0) + (grp(best[2]) is not None); taken.add(key(best[2][0])); pick.append(best[1:]); best[1]["kids"] += 1

    PP = [part(q[1][1][1]) for q in pick]; mix = lambda o: (lambda h: h + [k for k in o if k not in h])([k for p in (1, 2, 0) for k in [k for k in o if PP[k] == p][:2]])  # the long run for the two best of every part first  # noqa: E731

    def promote(out): o = [k for k in np.argsort([r["Js"] - .5 * r["step"] for r in out]) if out[k]["days"] == 10]; o = mix(o); return [int(k) for k in o[:6] + list(rng.permutation(o[6:])[:2])]
    t2 = time.time(); R_ = simulate([p[1][0] for p in pick], promote=promote)
    for (n, q, f), r in zip(pick, R_): r["par"], r["kids"] = n, 0; r["up"] = tuple(k for k, _, _ in r["eq"][:2]); r["tried"] = r["days"] != 10 or r.get("full", False); SEEN[key(r["eq"])] = r; NODES.append(r); EDGE.append((n, r, f))
    b = min(NODES, key=lambda n: n["JR"]); fu = [r for r in R_ if r.get("full")]; log.append({"round": rnd + 1, "best": b["J"], "bestR": b["JR"], "bestJ": min(n["J"] for n in NODES), "blown": sum(r["days"] not in (10, 40) for r in R_)})
    print(f"round {rnd+1}: best reward {b['JR']:.3f} (J {b['J']:.3f}, {len(b['eq'])} terms), lowest J {log[-1]['bestJ']:.3f}, round median J {np.median([r['J'] for r in fu]) if fu else np.nan:.3f}, {gain_line(pick, R_)}, better than its parent {np.mean([r['JR'] < n['JR'] for (n, _, _), r in zip(pick, R_) if r.get('full')] or [0]):.2f}, blown up {log[-1]['blown']}/{len(R_)}, {time.time()-t1:.0f} s ({t2-t1:.0f} choosing)", flush=True)
    if rnd % 6 == 5 or rnd == ROUNDS - 1: print("   ", short(b["eq"]), "\n   ", line(b), flush=True)
    idn = {id(n): i for i, n in enumerate(NODES)}; pickle.dump({"nodes": [{k: v for k, v in n.items() if k not in ("par", "d1T")} | {"par": idn.get(id(n["par"]))} for n in NODES], "log": log, "kinds": KIND}, open(f"{OUT}{NAME}.pkl.new", "wb")); os.replace(f"{OUT}{NAME}.pkl.new", f"{OUT}{NAME}.pkl")
top = sorted([n for n in NODES if n.get("full")], key=lambda n: n["JR"])[:8]; simulate([()], "sel"); s = simulate([n["eq"] for n in top], "sel"); od = np.argsort([r["J"] + n["J"] for r, n in zip(s, top)]); print("\nCHOICE among the eight best, on other start days (2005, 2007): J", [f"{r['J']:.3f}" for r in s], flush=True)
ch = [top[i] for i in od[:3]]; simulate([()], "new"); h = simulate([n["eq"] for n in ch], "new"); print("NEW YEARS 2016-17; the first is THE equation of this arm, chosen before")
for i, n, r in zip(od, ch, h): print(line(r), f"\n   search days J {n['J']:.3f}, choice days {s[i]['J']:.3f}\n   " + "\n   ".join(text(n["eq"])))
json.dump({"new": [{"J": r["J"], "search": n["J"], "choice": s[i]["J"], "w": np.asarray(r["w"]).tolist(), "mean": float(r.get("mean", np.nan)), "var": float(r.get("var", np.nan)), "drift": r.get("drift"), "power": power(r["eq"]), "share": share(r["eq"], "val"), "text": text(r["eq"])} for i, n, r in zip(od, ch, h)], "log": log}, open(f"{OUT}{NAME}.json", "w"), default=float); print(f"{time.time()-t0:.0f} s, {NSIM[0]} simulated days")
