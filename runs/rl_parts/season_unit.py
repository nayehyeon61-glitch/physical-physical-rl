import sys; sys.argv = ["x", "out=su", "dry=1"]
T3 = open("scripts/discovery/rl_parts_season.py").read(); H = T3.split("simulate([()], \"sel\"); b0 =")[0].split("# ---- eps: up to three terms")[0]; exec(H)
q = pickle.load(open("runs/rl_parts/ptest.pkl", "rb")); K0 = len(q["kinds"]) // 3; old = [n["eq"] for n in q["nodes"]]; names = q["kinds"]; ne = [(p, c, f) for p, c, f in q["edge"]]; NODES = q["nodes"]; EDGE = q["edge"]; O = K0
B_ = "    if O != NK0:" + T3.split("    if O != NK0:")[1].split("    SEEN = {key")[0]; exec("q['kinds'] = [tuple(k) for k in q['kinds']]\nif 1:\n" + B_); R_ = {}
R_["terms keep their meaning"] = all([(tuple(names[k]), k // K0) for k, _, _ in a_] == [(KIND[k], part(k)) for k, _, _ in n["eq"]] for a_, n in zip(old, NODES))
i = next(j for j, (p, c, _) in enumerate(EDGE) if NODES[p].get("full") and len(NODES[p]["eq"]) > 5 and "rm" in NODES[p]); p, c, f = EDGE[i]; ac = {key(x[0]): x for x in actions(NODES[p]["eq"])}; g = feats(NODES[p], [ac[key(NODES[c]["eq"])]])[0] if key(NODES[c]["eq"]) in ac else None
R_[f"carried features = features made anew (largest difference {np.abs(g - f)[np.r_[0:len(f) - 3]].max() if g is not None else 'child not found'})"] = g is not None and np.abs((g - f)[:-3]).max() < 1e-4
R_["heat: the need is free, 1 W/m2 off is free, +4.2 costs, 0 costs"] = [round(heat({"heat": x}), 4) for x in (2.3, 3.2, 4.2, 0.)] == [0, 0, .027, .039]
d = np.array([[float(x) for x in np.asarray(season(jnp.float32(t)))[:, 0, j]] for t in (15, 196) for j in (5, 32, 58)]); print("season classes, Jan then Jul, lat", np.round(R.lat[[5, 32, 58]]), "\n", d.round(2)); R_["season: sums to one and turns over in half a year"] = np.allclose(d.sum(1), 1, atol=1e-5) and d[0, 2] > .8 and d[2, 0] > .8 and d[3, 0] > .8 and d[5, 2] > .8
n = min((x for x in NODES if x.get("full") and "rm" in x), key=lambda x: x["J"]); print("best tested: J %.3f heat %+.1f W/m2, costs %.3f" % (n["J"], power(n["eq"])[1], heat(n)))
for nm_, e in (("bare core", ()), ("best tested", n["eq"])):
    g = guide(e); print("GUIDE beside the", nm_)
    for t in "TU":
        b = sorted(((v[1], short(((k, v[0], h),))) for (h, k), v in g.items() if part(k) == 1 and KIND[k][1] == t), reverse=True); se = [x for x in b if "season" in x[1]]; print(f"  main stream {t}: best {b[0][0]:.3f} {b[0][1]} | best with the season {se[0][0]:.3f} {se[0][1]}, rank {b.index(se[0]) + 1} of {len(b)}" if se else f"  {t}: no season term")
for k, v in R_.items(): print("PASS" if v else "FAIL", k)
print("ALL PASS" if all(R_.values()) else "SOME FAIL")
