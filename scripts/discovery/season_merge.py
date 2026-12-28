"""The pieces of split_prep_season.py -> runs/split/guide_season.npz: whole and zonal ("z...") matrices with 24 classes, in the units of guide.npz; the old 21 classes are checked, then taken over to the last digit"""
import glob, numpy as np, pickle  # noqa: E401
Z, ZZ = np.load("runs/split/guide.npz"), np.load("runs/split/guide_zonal.npz"); o = {}; bad = 0.; Q = 21 * 96
for r, cnt in (("fit", (320, 256)), ("sel", (160, 128)), ("val", (160, 128))):
    P = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"runs/split/season_{r}_*.pkl"))]; q, qd = sum(p[3] for p in P), sum(p[4] for p in P); assert (q, qd) == cnt, (r, q, qd)
    for w, i, c in (("r", 0, q), ("d", 1, qd)):
        for t in "TU":
            S = {z: [sum(p[i][t, z][k] for p in P) / c for k in range(3)] for z in (0, 1)}; s = S[0][2].mean()
            for z, old, pre in ((0, Z, ""), (1, ZZ, "z")):
                for k, n in enumerate("Gbe"):
                    x, y = (S[z][k] / s).astype(np.float32), old[f"{r}_{t}_{w}_{n}"]; ix = (slice(None),) + (slice(Q),) * (2 - k); d = float(np.linalg.norm(x[ix] - y) / np.linalg.norm(y)); bad = max(bad, d); x[ix] = y; o[f"{pre}{r}_{t}_{w}_{n}"] = x
    if r == "fit":
        for k, n in enumerate(("heat", "work", "zheat", "zwork")): x = (sum(p[2][k] for p in P) / q).astype(np.float32); y = (Z if k < 2 else ZZ)[n[-4:]]; bad = max(bad, float(np.linalg.norm(x[:21] - y) / np.linalg.norm(y))); x[:21] = y; o[n] = x
print("old classes again, largest relative difference", bad); assert bad < 2e-3; np.savez("runs/split/guide_season.tmp.npz", **o); import os; os.replace("runs/split/guide_season.tmp.npz", "runs/split/guide_season.npz"); print("MERGED")  # noqa: E702
