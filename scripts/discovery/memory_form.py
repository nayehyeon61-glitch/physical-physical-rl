"""Chaos judged by short runs only, long runs in memory form (12-28, the user; Mori-Zwanzig, Hasselmann 1976).
    dy/dt = core + equation - d0 y' - d1 z + W,   dz/dt = (y' - z) / tau,   y' = eddies (m > 0) of vorticity, divergence, temperature
d0 (instant part) and d1, tau (memory kernel d1/tau exp(-s/tau)) per variable, layer and band of wavenumbers, W = noise with the covariance over variables and layers, all from 6 h misses of the
standing equation on ERA5 (2008-11), no long run used. d0, d1 >= 0: a kernel of this shape never feeds the eddies in the mean (its Laplace transform has a positive real part).
Analysis errors stand in y(n) and, with the other sign, in the miss of step n and would look like damping: hence instruments one step older (y, z at n-1).
W: 2 D = integral of the lag covariance of what is left (Hasselmann's 3.2), run as a red noise of the step's memory.
Arms: none | clip (terms U and T-T0 may not feed) | inst, mem without noise | the same with noise (+W) | clip with either and noise. Long runs: 118 days, four start days of 2005/07.
usage: memory_form.py [neq=4 days=118 fitonly=0 out=trial]; needs runs/memform/states_*.pkl"""
import sys, glob  # noqa: E401
own = dict(x.split("=") for x in sys.argv[1:]); sys.argv = sys.argv[:1] + ["out=memform_unused"]
exec(open("scripts/discovery/rl_parts_season.py").read().split("# ---- start:")[0])
NEQ, DAYS, FITONLY, NAME2 = int(own.get("neq", 4)), int(own.get("days", 118)), int(own.get("fitonly", 0)), own.get("out", "trial"); OUTD = "runs/memform/"; tb = time.time()
ND = R.steps_per_day; PERDAY = 1 / (R.dt * ND)  # a rate per day in the model's own time
TAUS = (.25, .5, 1., 2., 4.); BANDS = ((1, 4), (5, 9), (10, 16), (17, 26), (27, 60)); LL = np.asarray(hz.modal_axes[1]); MASK = np.asarray(hz.mask).astype(np.float32).copy(); MASK[0] = 0  # m = 0 is the main stream: untouched
BI = np.array([next((i for i, (a, b) in enumerate(BANDS) if a <= l <= b), 0) for l in LL]); MJ = jnp.asarray(MASK)
stk = lambda s: jnp.stack([s.vorticity, s.divergence, s.temperature_variation]) * MJ  # y' [3, L, m, l]  # noqa: E731
raw = sorted(sum((pickle.load(open(p, "rb")) for p in sorted(glob.glob(OUTD + "states_*.pkl"))), []), key=lambda x: x[0]); NC, NT = len(raw), len(raw[0][1]); assert NC == 24 and NT == 17
STT = jax.tree.map(lambda *x: np.stack(x), *[q[0] for _, c in raw for q in c]); SDOY, SHR = (np.array([q[i] for _, c in raw for q in c], np.float32) for i in (1, 2)); YS = np.asarray(jax.vmap(stk)(jax.tree.map(jnp.asarray, STT))).reshape(NC, NT, 3, L, *MASK.shape)
say(f"ready {time.time()-tb:.0f} s, {NC} x {NT} states, {ND} steps a day")


@jax.jit
@jax.vmap
def six(s, doy, hour, A):  # the standing equation over 6 h
    def step(s, i):
        sun = sun_now(doy, hour + (i + .5) * 24. / ND)

        class Term(ti.ExplicitODE):
            def explicit_terms(self, state): return tend(state, A, sun)
        return ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters)(s), None
    return stk(jax.lax.scan(step, s, jnp.arange(ND // 4))[0])


def misses(eq):  # [case, step, 3, L, m, l] per day
    n = NC * NT; out = []; A = coef(eq)
    for s in range(0, n, 48): i = np.minimum(np.arange(s, s + 48), n - 1); out.append(np.asarray(six(jax.tree.map(lambda x: jnp.asarray(x[i]), STT), jnp.asarray(SDOY[i]), jnp.asarray(SHR[i]), stackA([A] * 48))))
    e = np.concatenate(out)[:n].reshape(YS.shape); return (YS[:, 1:] - e[:, :-1]) * 4


def zseries(tau):  # the memory variable along ERA5, z(0) = y'(0) as in the runs; mean over the step for constant slopes is not needed: 6 h against tau >= 6 h
    z = np.empty_like(YS); z[:, 0] = YS[:, 0]; r = np.exp(-.25 / tau)
    for n in range(1, NT): z[:, n] = r * z[:, n - 1] + (1 - r) * .5 * (YS[:, n] + YS[:, n - 1])
    return z


ZS = {t: zseries(t) for t in TAUS}; BURN = 4
OB = np.stack([(BI == b) * MASK for b in range(len(BANDS))]).astype(np.float32)  # [band, m, l]
dot = lambda a, b: np.einsum("cnvkml,cnvkml,bml->cvkb", a, b, OB, optimize=True)  # by case  # noqa: E731


def fit(r, mem):  # (d0, d1, tau) [3, L, band]; the choice of tau and the gain by cases left out
    n = np.arange(BURN, NT - 1); y, yo, rr = YS[:, n], YS[:, n - 1], r[:, n]; fold = np.arange(NC) % 4; ryo, ryy, yyo = dot(rr, yo), dot(rr, y), dot(y, yo); yy, e0 = dot(y, y), dot(rr, rr); o = np.zeros(yy.shape[1:]); best = (o, o, o, o + 1.)  # a damping that does not pay on cases left out is none

    def solve(keep, M=None):  # -b = G d with instruments, both >= 0
        s = lambda x: x[keep].sum(0); d_ = lambda g, b: np.maximum(-b / np.where(np.abs(g) > 0, g, 1), 0) * (g > 0); a = d_(s(yyo), s(ryo))  # noqa: E731
        if M is None: return a, 0 * a
        zyo, yzo, zzo, rzo = (s(M[k]) for k in ("zyo", "yzo", "zzo", "rzo")); g11, b1, b2 = s(yyo), -s(ryo), -rzo; det = g11 * zzo - zyo * yzo; ok = np.abs(det) > 1e-3 * np.abs(g11 * zzo); dd = np.where(ok, det, 1)
        p, q = np.where(ok, (b1 * zzo - zyo * b2) / dd, -1), np.where(ok, (g11 * b2 - yzo * b1) / dd, -1); only = d_(zzo, rzo); both = (p >= 0) & (q >= 0)
        return np.where(both, p, np.where(q < 0, a, 0)), np.where(both, q, np.where(q < 0, 0, only))
    for t in (TAUS if mem else (1.,)):
        M = None
        if mem: z, zo = ZS[t][:, n], ZS[t][:, n - 1]; M = dict(zyo=dot(z, yo), yzo=dot(y, zo), zzo=dot(z, zo), rzo=dot(rr, zo)); rz, yz, zz = dot(rr, z), dot(y, z), dot(z, z)
        g = 0
        for f in range(4):
            h = fold == f; d0, d1 = solve(~h, M); g = g - 2 * d0 * ryy[h].sum(0) - d0 ** 2 * yy[h].sum(0)
            if mem: g = g - 2 * d1 * rz[h].sum(0) - d1 ** 2 * zz[h].sum(0) - 2 * d0 * d1 * yz[h].sum(0)
        d0, d1 = solve(np.ones(NC, bool), M); g = g / e0.sum(0); new = (g, d0, d1, np.full(g.shape, t)); best = tuple(np.where(g > best[0], u, v) for u, v in zip(new, best))
    return best


def noise_of(r, d0, d1, tau):  # what is left -> lower factor per l [l, 39, 39] of the noise's amplitude per day, its step-to-step correlation
    n = np.arange(BURN, NT - 1); D0, D1 = d0[..., BI][..., None, :], d1[..., BI][..., None, :]; z = sum(ZS[t][:, n] * (tau[..., BI][..., None, :] == t) for t in TAUS); w = r[:, n] + D0 * YS[:, n] + D1 * z; w = w - w.mean((0, 1)); w = w * MASK
    w = w.reshape(NC, len(n), 3 * L, *MASK.shape); cnt = np.maximum(MASK.sum(0), 1) * NC * len(n); C = [np.einsum("cnaml,cnbml->lab", w[:, k:], w[:, :len(n) - k], optimize=True) / cnt[:, None, None] * len(n) / (len(n) - k) for k in range(4)]
    S = C[0] + sum(c + c.transpose(0, 2, 1) for c in C[1:]); S = .5 * (S + S.transpose(0, 2, 1)); m = lambda x: np.stack([x[max(0, l - 1):l + 2].mean(0) if l > 1 else x[l] for l in range(len(LL))]); S, C0, C1 = m(S), m(C[0]), m(C[1])  # noqa: E731
    sc = np.sqrt(np.einsum("laa->la", C0)) + 1e-30; rho = float(np.clip(np.nanmean(np.einsum("laa->la", C1)[1:-2] / sc[1:-2] ** 2), 0., .9)); V = S / sc[:, :, None] / sc[:, None, :]; e, U = np.linalg.eigh(V); part = np.maximum(e, 0)
    F = U * np.sqrt(part * (1 - rho) / (1 + rho))[:, None, :]; F = F * sc[:, :, None]; F[MASK.sum(0) == 0] = 0; return F.astype(np.float32), rho, float(np.einsum("laa->", V)) / V[:, 0].size


def clip(eq):  # U and T - T0 bodies with a positive strength feed what they stand on: not allowed
    out = []
    for k, c, lab in eq: _, t, _, b = KIND[k]; out.append((k, tuple(tuple(min(float(x), 0.) for x in q) for q in c), lab) if (t, b) in (("U", 0), ("T", 1)) else (k, c, lab))
    return tuple(out)


OFFS = jnp.array(TR.OFF)


@jax.jit
@jax.vmap
def long(s, A, P, key, sh_, doy, y):  # P: d0, d1, tau [3, L, l], F [l, 39, 39], rho; -> mse of days 1, 3, 5, 10; statistics of days 21-40 and 101-118; a line a day
    n = ND; q4 = n // 4; back = jnp.exp(-1. / n / P["tau"])[:, :, None, :]; D0, D1 = P["d0"][:, :, None, :] * PERDAY, P["d1"][:, :, None, :] * PERDAY
    white = lambda k: jnp.einsum("lab,bml->aml", P["F"], jax.random.normal(k, (3 * L, *MASK.shape))).reshape(3, L, *MASK.shape) * MJ * PERDAY  # noqa: E731

    def quarter(c, j):
        s, z, w, key = c

        def step(c, i):
            s, z = c; sun = sun_now(doy, 12. + (j * q4 + i + .5) * 24. / n)

            class Term(ti.ExplicitODE):
                def explicit_terms(self, state):
                    e = tend(state, A, sun); f = -D0 * stk(state) - D1 * z + w
                    return dataclasses.replace(e, vorticity=e.vorticity + f[0], divergence=e.divergence + f[1], temperature_variation=e.temperature_variation + f[2])
            o = ti.step_with_filters(ti.imex_rk_sil3(ti.compose_equations([R.eq, Term()]), R.dt), R.filters)(s); return (o, back * z + (1 - back) * .5 * (stk(s) + stk(o))), None
        s, z = jax.lax.scan(step, (s, z), jnp.arange(q4))[0]; key, k = jax.random.split(key); return (s, z, P["rho"] * w + jnp.sqrt(1 - P["rho"] ** 2) * white(k), key), None

    def day(c, d):
        c = jax.lax.scan(quarter, c, 4 * d + jnp.arange(4))[0]; o = R._post(c[0]) + sh_; e = o - o.mean(1, keepdims=True)
        return c, (o, jnp.stack([(.5 * (e[4] ** 2 + e[6] ** 2) * W2).mean(), jnp.abs(o[4].mean(0)).max(), jnp.abs(o[4]).max(), (o[1] * W2).mean(), jnp.isfinite(o).all().astype(jnp.float32)]))
    key, k = jax.random.split(key); o, g = jax.lax.scan(day, (s, stk(s), white(k), key), jnp.arange(DAYS))[1]
    st = [TR.stats(o[OFFS - 1 + a], jnp) if DAYS >= a + 40 else jnp.zeros(100) for a in (0, 80)]  # 80: days 101-118 lie at OFF + 80 (OFF = 21 .. 38), as in far()
    return ((o[jnp.array(DS) - 1] - y) ** 2 * W2).mean((-2, -1)) if DAYS >= 10 else jnp.zeros((4, 8)), jnp.stack(st), g


if __name__ == "__main__":
    q = pickle.load(open("runs/rl_parts/parts.pkl", "rb")); assert [tuple(k) for k in q["kinds"]] == KIND; N_ = [n for n in q["nodes"] if "farm" in n]; ok_ = sorted([n for n in N_ if n.get("full")], key=lambda n: n["JR"]); bad, fam = [], set()
    for n in sorted([n for n in N_ if not n.get("full")], key=lambda n: float(np.mean(n["w"]) + .5 * (n["rm"] + n["rv"]))):  # the best of the fallen, one of a family
        if n["up"] not in fam: fam.add(n["up"]); bad.append(n)
    npass = 0 if NEQ == 1 else 1; EQ = [("passed", ok_[0]["eq"])] * npass + [(f"fallen{i+1}", n["eq"]) for i, n in enumerate(bad[:NEQ - npass])]; EQ = [("bare", ())] + EQ; say(f"cycle {q['cy']}: {len(ok_)} passed, {len(N_)-len(ok_)} fallen, {len(fam)} families")
    zero = dict(d0=np.zeros((3, L, len(LL)), np.float32), d1=np.zeros((3, L, len(LL)), np.float32), tau=np.ones((3, L, len(LL)), np.float32), F=np.zeros((len(LL), 3 * L, 3 * L), np.float32), rho=np.float32(0)); JOB = []; REC = {}
    for nme, eq in EQ:
        say(f"{nme}: {short(eq)}"); cv = {"": eq}
        if clip(eq) != tuple(eq) and eq: cv["clip"] = clip(eq); say(f"   clip takes the feeding part of {sum(a != b for a, b in zip(clip(eq), eq))} terms, wind work {power(eq)[0]:+.2f} -> {power(clip(eq))[0]:+.2f} W/m2")
        for cn, e in cv.items():
            r = misses(e); fits_ = {}
            for m in ("inst", "mem"):
                g, d0, d1, tau = fit(r, m == "mem"); F, rho, frac = noise_of(r, d0, d1, tau); ex = lambda x: x[..., BI].astype(np.float32); fits_[m] = dict(d0=ex(d0), d1=ex(d1), tau=ex(tau), F=F, rho=np.float32(rho)); REC[nme, cn, m] = dict(g=g, d0=d0, d1=d1, tau=tau, rho=rho)  # noqa: E731
                say(f"   {cn or 'as it is':8s} {m:4s}: miss explained on cases left out, % (vor div T): " + " ".join(f"{100*g[v].mean():.2f}" for v in range(3)) + " | per day by band, d0 " + "/".join(f"{x:.3f}" for x in d0.mean((0, 1))) + ", d1 " + "/".join(f"{x:.3f}" for x in d1.mean((0, 1))) + f", tau median {np.median(tau[d1 > 0]) if (d1 > 0).any() else 0:.2f} d | noise step to step {rho:.2f}, slow part of its variance {frac:.2f}")
            z = {k: v for k, v in zero.items()}; base = [("none", z)] if cn == "" else [("clip", z)]; pre = cn + "+" if cn else ""
            for m, p in fits_.items():
                if cn == "": base.append((m, p | {"F": zero["F"], "rho": zero["rho"]}))
                base.append((f"{pre}{m}+W", p))
            JOB += [(nme, a_, coef(e), p) for a_, p in base]
    pickle.dump(REC, open(OUTD + NAME2 + "_fit.pkl", "wb")); say(f"kernels {time.time()-tb:.0f} s; {len(JOB)} arms x 4 starts x {DAYS} days")
    if FITONLY: sys.exit()
    ix = IDX["sel"][FAR]; flat = [(j, i) for j in range(len(JOB)) for i in range(4)]; BL = int(own.get("batch", 32)); got = []; keys = jax.random.split(jax.random.key(5), 4)
    for s in range(0, len(flat), BL):
        c = flat[s:s + BL]; pad = c + [c[-1]] * (BL - len(c)); i = np.array([ix[x[1]] for x in pad]); t = time.time()
        o = long(take(X, i), stackA([JOB[x[0]][2] for x in pad]), {k: jnp.asarray(np.stack([JOB[x[0]][3][k] for x in pad])) for k in zero}, keys[np.array([x[1] for x in pad])], jnp.asarray(SH[i], jnp.float32), jnp.asarray(DOY[i]), jnp.asarray(Y[i])); got += [tuple(np.asarray(v)[j] for v in o) for j in range(len(c))]; say(f"   {len(got)}/{len(flat)} runs, {time.time()-t:.0f} s")
    res = []
    for j, (nme, a_, _, _) in enumerate(JOB):
        g = got[4 * j:4 * j + 4]; d = [int(np.argmin(x[2][:, 4])) if (x[2][:, 4] == 0).any() else DAYS for x in g]; res.append(dict(eq=nme, arm=a_, last=d, mse=np.stack([x[0] for x in g]), st=np.stack([x[1] for x in g]), line=np.stack([x[2] for x in g])))
    pickle.dump(res, open(OUTD + NAME2 + ".pkl", "wb")); b = res[0]; er = lambda st, mu, s: float((np.abs(np.clip((st - mu) / SD, -20, 20))[:, s]).mean()); S_M, S_V = slice(0, nm), slice(nm, None)  # noqa: E731
    say(f"\n{'equation':9s} {'arm':12s} days lasted (4 starts) | mse of bare, d1 d3 d5 d10 | days 21-40 mean, motion | days 101-118 mean, motion (of the bare core's error) | eddy energy at 300 hPa, days 1-5, 21-40, last 18")
    for r in res:
        w = [float((r["mse"][:, k].mean(0) / b["mse"][:, k].mean(0)).mean()) for k in range(4)]; q = [er(r["st"][:, a], mu, s) / er(b["st"][:, a], mu, s) if np.isfinite(r["st"][:, a]).all() else np.nan for a, mu in ((0, MUR[ix]), (1, MUF)) for s in (S_M, S_V)] if DAYS >= 118 else [np.nan] * 4; E_ = r["line"][:, :, 0]
        say(f"{r['eq']:9s} {r['arm']:12s} {str(r['last']):22s} | " + " ".join(f"{x:.2f}" for x in w) + " | " + " ".join(f"{x:.2f}" for x in q[:2]) + " | " + " ".join(f"{x:.2f}" for x in q[2:]) + f" | {E_[:, :5].mean():.0f} {E_[:, 20:40].mean():.0f} {E_[:, -18:].mean():.0f}")
    say("\nthe last days before the end (300 hPa: eddy energy m2/s2, largest zonal mean wind, largest wind m/s; mean t500 K)")
    for r in res:
        for i, d in enumerate(r["last"]):
            if d < DAYS: say(f"{r['eq']} {r['arm']} start {i}, day {d}: " + " | ".join(" ".join(f"{x:.0f}" for x in r["line"][i, k, :4]) for k in range(max(0, d - 4), d)))
    say(f"DONE {time.time()-tb:.0f} s")
