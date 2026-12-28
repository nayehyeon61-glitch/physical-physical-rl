"""Value nets on searches they have not seen. cmp.py FOLD SEED
now  = the net of rl_parts_lead (hand-made features, raw units, random prior)      norm = the same features and size, inputs and outputs standardised
aux  = norm + it also has to give the functions (change of the error by lead and field, change of the 100 statistics)
oper = neural operator: every term is a function of pressure c(class, p), two layers of a learned kernel integral over p (graph / low-rank kernel of arXiv 2108.08481; six uneven levels, so no FFT), terms summed, output functions read at query points"""
import sys, json, time, numpy as np, torch; torch.set_num_threads(2); from scipy.stats import spearmanr  # noqa: E401,E402
A = ["rl_cond_0", "guide_cond_0", "guide_one_0", "rl_one_0", "random_cond_0"]; F, SD_ = int(sys.argv[1]), int(sys.argv[2]); D = {a: dict(np.load(f"runs/opnet/{a}.npz", allow_pickle=True)) for a in A}
te = D[A[F]]; seen = set(te["key"]); tr = {k: np.concatenate([D[a][k][[q not in seen for q in D[a]["key"]]] for a in A if a != A[F]]) for k in te}; _, u = np.unique(tr["key"], return_index=True); tr = {k: v[u] for k, v in tr.items()}
E = 8; n = len(tr["Y"]); t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32); torch.manual_seed(SD_)  # noqa: E731
Yt = np.concatenate([tr["Y"], tr["dmse"].reshape(n, -1), tr["dz"]], 1); ym, ys = np.nanmean(Yt, 0), np.nanstd(Yt, 0) + 1e-6; Yn = np.clip((Yt - ym) / ys, -5, 5); K = t(np.isfinite(Yn)); Yn = t(np.nan_to_num(Yn)); xm, xs = tr["X"].mean(0), tr["X"].std(0); on = xs > 1e-6; nx = lambda d: t(np.clip((d["X"][:, on] - xm[on]) / xs[on], -5, 5))  # noqa: E731
BW = torch.poisson(torch.ones(E, n)); sil = torch.nn.functional.silu
def ens(d_in, out, zero=True): g = lambda *s: torch.nn.Parameter(torch.randn(*s) / s[1] ** .5); W = [g(E, d_in, 64), g(E, 64, 64), torch.nn.Parameter(torch.zeros(E, 64, out))]; b = [torch.nn.Parameter(torch.zeros(E, 1, k)) for k in (64, 64, out)]; return W + b, lambda x: sil(sil(x @ W[0] + b[0]) @ W[1] + b[1]) @ W[2] + b[2]
def fit(ps, f, loss, steps, lr=3e-3, wd=.03):
    o = torch.optim.AdamW(ps, lr=lr, weight_decay=wd)
    for _ in range(steps): l = loss(f(tr)); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): return f(te).mean(0).numpy()
def now():
    d = tr["X"].shape[1]; ps, f = ens(d, 4); pri = [torch.randn(E, d, 32) / d ** .5, torch.randn(E, 32, 4) / 32 ** .5 * .15]; y, k = t(np.nan_to_num(tr["Y"])), t(np.isfinite(tr["Y"])); c = {id(q): t(q["X"]).expand(E, -1, -1) for q in (tr, te)}
    return fit(ps, lambda q: f(c[id(q)]) + torch.tanh(c[id(q)] @ pri[0]) @ pri[1], lambda p: (BW * (k * (p - y) ** 2).sum(-1)).mean(), 300)
def sloss(aux): w = torch.cat([torch.ones(4), torch.full((132,), aux * 4 / 132)]); return lambda p: (BW[..., None] * K * w * (p - Yn) ** 2).mean() * 34
def norm(aux): ps, f = ens(int(on.sum()), 136); c = {id(q): nx(q).expand(E, -1, -1) for q in (tr, te)}; return fit(ps, lambda q: f(c[id(q)]), sloss(aux), 300)[:, :4] * ys[:4] + ym[:4]
def oper():
    H = 24; P = torch.log(torch.tensor([925., 850, 700, 500, 300, 200]) / 500); wq = torch.tensor([.075, .1125, .175, .2, .15, .1]); wq = wq / wq.sum(); pp = torch.stack(torch.meshgrid(P, P, indexing="ij"), -1); pp = torch.cat([pp, (pp[..., :1] - pp[..., 1:]) ** 2], -1); g = lambda *s, sc=1.: torch.nn.Parameter(torch.randn(*s) * sc)  # noqa: E731
    em = [g(E, k, H, sc=.5) for k in (8, 2, 8, 12)]; lift = g(E, 4, H, sc=.5); ker = [(g(E, 3, 16), torch.nn.Parameter(torch.zeros(E, 1, 16)), g(E, 16, H, sc=.25), g(E, H, H, sc=H ** -.5)) for _ in range(2)]; ctx = 132; cw = g(E, ctx, H, sc=ctx ** -.5); ps, f = ens(5 * H, 64); basis = g(E, 64, 136, sc=.02); ps = ps + em + [lift, cw, basis] + [x for k in ker for x in k]
    pzm, pzs = tr["pz"].std(0) + .1, tr["pz"].mean(0); C = {}
    for q in (tr, te): C[id(q)] = {"i": {s: torch.tensor(q[s + "i"]) for s in "pc"}, "c": {s: t(np.clip(q[s + "c"] / 5, -4, 4)) for s in "pc"}, "m": {s: t(q[s + "m"]) for s in "pc"}, "x": t(np.concatenate([q["pmse"].reshape(len(q["Y"]), -1), (q["pz"] - pzs) / pzm], 1))}
    def eqn(q, s):  # [n, T, 3, 6] -> [E, n, H, 2]: sum over the terms, mean and end value over pressure
        i, c, m = q["i"][s], q["c"][s], q["m"][s]; e = sum(em[j][:, i[..., j]] for j in range(4)); x = torch.cat([c.transpose(2, 3), P.view(1, 1, 6, 1).expand(*c.shape[:2], 6, 1)], -1); h = torch.einsum("ntpa,eah->entph", x, lift) * (1 + e[:, :, :, None])
        for a, b, d, w in ker: k = torch.einsum("pqk,eko->epqo", pp, a) + b[:, None]; k = torch.einsum("epqo,eoh->epqh", sil(k), d); h = h + sil(torch.einsum("entqh,epqh,q->entph", h, k, wq) + torch.einsum("entph,ehg->entpg", h, w))
        return torch.cat([torch.einsum("entph,p,nt->enh", h * 1., wq, m), torch.einsum("enth,nt->enh", h[:, :, :, 0], m)], -1)
    def run(d): q = C[id(d)]; a, b = eqn(q, "p"), eqn(q, "c"); return f(torch.cat([b - a, a, torch.einsum("nc,ech->enh", q["x"], cw)], -1)) @ basis
    return fit(ps, run, sloss(.5), 400, 2e-3)[:, :4] * ys[:4] + ym[:4]
hurt = lambda x: 2 * np.maximum(0, -x - .005); whole = lambda g: g[:, 0] + g[:, 1] + 2 * np.minimum(g[:, 2], g[:, 3])  # noqa: E731
def score(p):
    Y, ok = te["Y"], te["full"]; r = [spearmanr(p[ok if j > 1 else slice(None), j], Y[ok if j > 1 else slice(None), j])[0] for j in range(4)]; J, Jp = Y[ok].sum(1), p[ok].sum(1); C_, Cp = whole(Y[ok]), whole(p[ok]); k = max(1, int(ok.sum()) // 10); top = np.argsort(-Jp)[:k]
    return dict(zip(("d1-5", "d10", "mean", "motion"), map(float, r))) | {"sum": float(spearmanr(Jp, J)[0]), "case": float(spearmanr(Cp, C_)[0]), "top10%": float((J[top].mean() - J.mean()) / (np.sort(J)[::-1][:k].mean() - J.mean()))}
o = {}
for nme, fn in (("now", now), ("norm", lambda: norm(0.)), ("aux", lambda: norm(.5)), ("oper", oper)): t1 = time.time(); p = fn(); o[nme] = score(p) | {"s": time.time() - t1}; np.save(f"runs/opnet/pred_{nme}_{F}_{SD_}.npy", p)
g = te["X"][:, -3]; o["guide"] = score(np.repeat(g[:, None], 4, 1)); json.dump(o, open(f"runs/opnet/res_{F}_{SD_}.json", "w")); print("OK", F, SD_, {k: round(v.get("s", 0)) for k, v in o.items()})
