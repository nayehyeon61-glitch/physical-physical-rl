# the learn() that the 48 h run uses, on the same unseen searches
import numpy as np, torch; torch.set_num_threads(8); from scipy.stats import spearmanr  # noqa: E702
s = open("scripts/discovery/parts_split_lead.py").read(); exec("def learn" + s.split("\ndef learn")[1].split("\n\n")[0]); A = ["rl_cond_0", "guide_cond_0", "guide_one_0", "rl_one_0", "random_cond_0"]; D = {a: dict(np.load(f"runs/opnet/{a}.npz")) for a in A}
W = lambda g: g[:, 0] + g[:, 1] + 2 * np.minimum(g[:, 2], g[:, 3]); r = []  # noqa: E731
for a in A:
    te = D[a]; tr = {k: np.concatenate([D[b][k][~np.isin(D[b]["key"], te["key"])] for b in A if b != a]) for k in ("X", "Y", "full")}; torch.manual_seed(0); cr = np.where(tr["full"], 0., np.nan); p = learn(tr["X"], tr["Y"][:, 0], np.column_stack([tr["Y"][:, 1:], cr]))(te["X"]); assert p.shape == (8, len(te["X"]), 5) and np.isfinite(p).all(); ok = te["full"]; r.append(spearmanr(W(p.mean(0))[ok], W(te["Y"][ok]))[0])
x = learn(tr["X"][:32], np.zeros(32), np.full((32, 4), np.nan))(te["X"][:4]); assert np.isfinite(x).all(); print("LIVE rank corr with the case reward", np.round(r, 2), "mean", round(np.mean(r), 3))
