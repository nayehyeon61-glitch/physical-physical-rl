import re, numpy as np
s = open("scripts/discovery/parts_split_lead.py").read(); t = open("scripts/discovery/rl_parts_lead.py").read(); ns = {"np": np}
exec("\n".join(l for l in s.split("\n") if re.match(r"(low|parts4|FE|total|eddy) = ", l)), ns); exec("def repay" + t.split("def repay")[1].split("\n\n\n")[0], ns); top = [l for l in t.split("\n") if l.startswith("top_node = ")][0]
mk = lambda j, **k: dict(w=np.full(4, j), step=0., rm=j, rv=j, drift=0., gr=1., full=True, **k)  # noqa: E731
N = [mk(1.), mk(.70, far=.09, farm=1.2), mk(.72, far=.05, farm=1.1), mk(.73, far=.06, farm=1.1), mk(.725)]; ns["NODES"] = N; ns["repay"](); exec(top, ns); r = [round(n["JR"], 3) for n in N]; print(r, "FE", ns["FE"])
assert ns["FE"][0] == .06 and r[4] == .785 and r[0] == 1. and ns["top_node"]() is N[2], "wrong"; print("REPAY OK")
