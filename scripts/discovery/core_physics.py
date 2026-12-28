"""Do fixed physics terms, written as expressions, make the bare core better INSIDE its run (12-24, stage 1)? Coefficients from the 6 h error of 2008-11
(core_compass.py 6 OUT); strength chosen on start days of 2008-11, scored on 2016-17 against ERA5 at 12 UTC up to 10 days; wrong signs as a control."""
import dataclasses, datetime as dt, json, os, sys, time, numpy as np  # noqa: E401
from ncore.discovery import grammar as G, periods
from ncore.discovery.dino_reward import DinoReward
t0 = time.time(); FI = tuple((v, l) for v, l in (("t", 850), ("t", 500), ("u", 850), ("v", 850), ("u", 300), ("v", 300), ("z", 500)))
sixq = [d for y in (2008, 2009, 2010) for d in periods.dates_over([y], 8)]; test = periods.dates_over([2016], 14)[:-1] + periods.dates_over([2017], 14)[:-1]
nq = int(sys.argv[1]) if len(sys.argv) > 1 else 24; fit, test = sixq[:nq], test[:nq]; os.environ["NCORE_FIT_YEARS"] = "2016"


class Core(DinoReward):
    def _clim(self, day): return self._read(day)

    def _post(self, s):
        o = super()._post(s) if False else None; m, k, hz = self.m, self.k, self.coords.horizontal; jnp, pe = m["jax"].numpy, m["pe"]  # noqa: F841
        T = hz.to_nodal(s.temperature_variation) + self.ref[:, None, None]; q = hz.to_nodal(s.tracers["specific_humidity"]); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure))
        gz = pe.get_geopotential_on_sigma(T, q, nodal_orography=hz.to_nodal(self.oro), sigma=self.coords.vertical, gravity_acceleration=self.ps.gravity_acceleration,
                                          ideal_gas_constant=self.ps.ideal_gas_constant, water_vapor_gas_constant=self.ps.water_vapor_gas_constant)
        u, v = m["sh"].vor_div_to_uv_nodal(hz, s.vorticity, s.divergence)
        on = m["vi"].interp_sigma_to_pressure({"t": T / k["K"], "z": gz / k["gz"], "u": u / k["ms"], "v": v / k["ms"]}, self.pc, self.coords.vertical, sp, m["vi"].vectorize_vertical_interpolation(m["vi"].linear_interp_with_linear_extrap))
        return jnp.stack([on[v][list(self.lev).index(l)] for v, l in FI])

    def tendencies(self, terms, state, tbar, lnps_bar):  # ZERO: heating moves heat inside a layer (no radiation here to take it out again)
        t = super().tendencies(terms, state, tbar, lnps_bar); return dataclasses.replace(t, temperature_variation=t.temperature_variation.at[..., 0, 0].set(0.0))


R = Core(os.environ["NCORE_DATA"], n_dates=1, days=1, grid="T42", layers=13, fields=FI); jax, jnp = R.m["jax"], R.m["jax"].numpy
C = json.load(open("runs/chaos_toy/core_coef_6h.json")); order = np.argsort(C["levels"]); prof = lambda n: np.interp(R.sig * 1000, np.array(C["levels"], float)[order], np.array(C[n])[order]).astype(np.float32)  # noqa: E731
EX = {"drag": ("P drag u", "Mul(cz, U)"), "smooth u": ("P smooth u", "Mul(cz, Lap(U))"), "rising q": ("P rising x q", "Mul(cz, Mul(q, Div(Sub(Sqrt(Sq(omega_p)), omega_p), Add(one, one))))"), "q": ("P q", "Mul(cz, q)"), "smooth T": ("P smooth T", "Mul(cz, Lap(T))")}
TM = {k: (G.parse(G.from_text(e)), prof(n)) for k, (n, e) in EX.items()}
D = 10


def load(days):
    R.dates = [dt.date.fromisoformat(str(d)) for d in days]; S = [R._state(d) for d in R.dates]; R.x0 = jax.tree.map(lambda *a: jnp.stack(a), *[s[0] for s in S]); R.tbar = jnp.stack([s[1] for s in S]); R.lnps_bar = jnp.stack([s[2] for s in S])
    R.shift = np.stack([R._targets(R._read(d)) for d in R.dates]) - R._fields0(R.x0); return np.stack([np.stack([R._targets(R._read(d + dt.timedelta(k))) for k in range(1, D + 1)]) for d in R.dates])


w = np.cos(np.radians(R.lat)); mse = lambda o, y: ((o - y) ** 2 * w).mean((-2, -1)) / w.mean()  # [N, D, F]  # noqa: E731
pick = lambda names, amp=1.0: [(TM[n][0], jnp.asarray(TM[n][1] * amp)) for n in names]  # noqa: E731
gain = lambda e, b, d: 100 * (1 - e[:, d].sum(0) / b[:, d].sum(0))  # % of the squared error, by field  # noqa: E731
ALL = list(EX); W = ["drag", "smooth u"]; TT = ["rising q", "q", "smooth T"]; name = " ".join(f"{v}{l:<4d}" for v, l in FI)
yf = load(fit); b = mse(R.run(None, None, 1), yf[:, :1]); print(f"ready {time.time()-t0:.0f} s; strength on 2008-10 ({len(fit)} days), mean gain % at day 1", flush=True); best = {}
for lab, ns in (("wind", W), ("temperature", TT)):
    r = {a: float(np.nanmean(gain(mse(R.run(pick(ns, a), None, 1), yf[:, :1]), b, 0))) for a in (0.5, 1.0, 1.5)}; best[lab] = max(r, key=r.get); print(" ", lab, {k: round(v, 1) for k, v in r.items()}, flush=True)
y = load(test); base = R.run(None, None, D); B = mse(base, y); per = mse(np.repeat((R._fields0(R.x0) + R.shift)[:, None], D, 1), y)
print(f"2016-17, {len(test)} start days: gain % of the squared error (day 1 | 3 | 5 | 10), finite runs at day 10\n{'':22s}{name}"); act = lambda o, d: np.sqrt((((o[:, d] - o[:, d].mean(-2, keepdims=True)) ** 2 * w).mean((-2, -1)) / w.mean()).mean(0))  # noqa: E731
runs = {"drag": pick(["drag"], best["wind"]), "wind terms": pick(W, best["wind"]), "T terms": pick(TT, best["temperature"]), "all": pick(W, best["wind"]) + pick(TT, best["temperature"]), "all, WRONG sign": [(n, -c) for n, c in pick(["drag"], best["wind"]) + pick(["rising q", "q"], best["temperature"])]}
out = {"strength": best, "rmse core": np.sqrt(B.mean(0)).tolist(), "persistence": np.sqrt(per.mean(0)).tolist()}; keep = {}
for lab, tm in runs.items():
    o = R.run(tm, None, D); e = mse(o, y); ok = int(np.isfinite(o[:, -1]).all((1, 2, 3)).sum()); keep[lab] = o; out[lab] = {"finite": ok, "gain": [gain(e, B, d).tolist() for d in (0, 2, 4, 9)]}
    d1 = (B[:, 0] - e[:, 0]) / B[:, 0].mean(0); out[lab]["se1"] = (100 * d1.std(0, ddof=1) / len(d1) ** .5).tolist()
    for d in (0, 2, 4, 9): print(f"{lab if d == 0 else '':17s}d{d+1:<3d} " + " ".join(f"{x:5.1f}" for x in gain(e, B, d)) + (f"   finite {ok}/{len(test)}, mean {gain(e, B, d).mean():.1f}, se {np.mean(out[lab]['se1']):.1f}" if d == 0 else ""), flush=True)
print("eddy activity, model / ERA5 at day 1, 5, 10 (mean of the fields):", {k: [round(float((act(o, d) / act(y, d)).mean()), 2) for d in (0, 4, 9)] for k, o in {"core": base, **keep}.items()})
eps = np.random.default_rng(0).normal(0, .1 * R.k["K"], (len(test), 13, *R.coords.horizontal.nodal_shape)).astype(np.float32); x1 = dataclasses.replace(R.x0, temperature_variation=R.x0.temperature_variation + jax.vmap(R.coords.horizontal.to_modal)(jnp.asarray(eps))); sh = R.shift
for lab, tm, o in (("core", None, base), ("all", runs["all"], keep["all"])):
    df = mse(R.run(tm, x1, D, np.arange(len(test))), o); gr = np.log(df[:, 9] / df[:, 2]).mean(0) / 14; out[lab + " growth"] = gr.tolist(); print(f"growth of small differences a day, days 3-10, {lab}: {np.round(gr, 2).tolist()} mean {gr.mean():.2f}")
json.dump(out, open("runs/chaos_toy/core_physics.json", "w")); print(f"{time.time()-t0:.0f} s")
