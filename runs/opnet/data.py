# every edge (parent equation -> child) of one search, as the value net sees it and as functions of pressure. CPU only.  data.py NAME
import sys; W_ = sys.argv[1]; sys.argv = ["x", "arm=rl", "splits=1", "dry=1"]
exec(open("scripts/discovery/parts_split_lead.py").read().split("rng = np.random.default_rng(SEED); root")[0])
key = lambda e: repr(sorted((k, c) for k, c, _ in e))  # noqa: E731
nd = pickle.load(open(f"runs/rl_split/{W_}.pkl", "rb"))["nodes"]; b0 = nd[0]; T = 12
for n in nd: n["gr"] = np.nan; n["rm"], n["rv"] = (n["mean"] / b0["mean"], n["var"] / b0["var"]) if n.get("full") else (np.nan, np.nan)
def fun(eq):  # terms as (split, target, multiplier, body) and strength c(class, pressure) in units of the reference size
    i, c = np.zeros((T, 4), int), np.zeros((T, 3, 6), np.float32)
    for j, (k, v, _) in enumerate(eq): s, t, m, b = KIND[k]; i[j] = s, t == "T", m, b; c[j] = np.array(v if s else v * 3) / SIZE[t, 0][m * NB + b]
    return i, c, np.arange(T) < len(eq)
D = {k: [] for k in ("X", "Y", "full", "pi", "pc", "pm", "ci", "cc", "cm", "dmse", "dz", "pmse", "pz", "key", "round", "type")}; ac = {}; miss = 0
for q, n in enumerate(nd):
    if q == 0 or n["days"] < 10 or not np.isfinite(n["w"]).all(): continue
    p = nd[n["par"]]
    if not p.get("full"): continue
    if n["par"] not in ac: ac[n["par"]] = {key(x[0]): x for x in actions(p["eq"], (0,))}
    x = ac[n["par"]].get(key(n["eq"]))
    if x is None: miss += 1; continue
    g = np.array([.25 * (np.mean(p["w"][:3]) - np.mean(n["w"][:3])) - .5 * (p["step"] - n["step"]), .25 * (p["w"][3] - n["w"][3]), np.nan, np.nan])
    if n.get("full"): g = parts4(p) - parts4(n)
    a_, b_ = fun(p["eq"]), fun(n["eq"]); l = lambda v: np.log(np.maximum(v["mse"], 1e-12) / b0["mse"])  # noqa: E731
    for k, v in zip(D, (feats(p, [x])[0], np.clip(g, -.3, .3), bool(n.get("full")), *a_, *b_, l(n) - l(p), (n["z"] - p["z"]) if n.get("full") else np.full(100, np.nan), l(p), p["z"], key(n["eq"]), (q - 1) // 16, x[1][0])): D[k].append(v)
np.savez(f"runs/opnet/{W_}.npz", **{k: np.array(v) for k, v in D.items()}); Y = np.array(D["Y"]); print("EDGES", W_, len(Y), "with long run", int(np.sum(D["full"])), "not found", miss, "sd of gains", np.round(np.nanstd(Y, 0), 4).tolist())
