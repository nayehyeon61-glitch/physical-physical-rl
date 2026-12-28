"""Which temperature term makes the core run away, and does condensation that takes its water stay stable? (12-24) As core_physics.py: Do fixed physics terms, written as expressions, make the bare core better INSIDE its run (12-24, stage 1)? Coefficients from the 6 h error of 2008-11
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
TM["smooth T"] = (TM["smooth T"][0], np.maximum(TM["smooth T"][1], 0)); LAT = lambda a: [(TM["rising q"][0], jnp.asarray(TM["rising q"][1] * a), "latent")]  # noqa: E731
yf = load(fit); Wd = pick(W); b = mse(R.run(Wd, None, 3), yf[:, :3]); print(f"ready {time.time()-t0:.0f} s. Fit days 2008-10, gain % over the core WITH wind terms, day 1 | 3 (mean of the fields)", flush=True); s13 = {}
for a in (.25, .5, 1.):
    e = mse(R.run(Wd + LAT(a), None, 3), yf[:, :3]); s13[a] = [float(gain(e, b, d).mean()) for d in (0, 2)]; print("  condensation x", a, [round(x, 1) for x in s13[a]], flush=True)
A = max(s13, key=lambda a: s13[a][0] + s13[a][1] if np.isfinite(s13[a]).all() else -1e9); y = load(test); base = R.run(None, None, D); B = mse(base, y); keep = {"core": base}; out = {"strength": A, "fit": s13}
act = lambda o, d: np.sqrt((((o[:, d] - o[:, d].mean(-2, keepdims=True)) ** 2 * w).mean((-2, -1)) / w.mean()).mean(0))  # noqa: E731
runs = {"wind": Wd, "wind+rising q, dry": Wd + [(TM["rising q"][0], jnp.asarray(TM["rising q"][1] * A))], "wind+condensation": Wd + LAT(A), "wind+q": Wd + pick(["q"]), "wind+smooth T": Wd + pick(["smooth T"]), "wind+cond+smooth": Wd + LAT(A) + pick(["smooth T"])}
print(f"2016-17, {len(test)} start days: gain % over the bare core\n{'':27s}{name}   mean")
for lab, tm in runs.items():
    o = R.run(tm, None, D); e = mse(o, y); keep[lab] = o; ok = [int(np.isfinite(o[:, d]).all((1, 2, 3)).sum()) for d in (4, 9)]; out[lab] = {"finite": ok, "gain": [gain(e, B, d).tolist() for d in (0, 2, 4, 9)]}
    for d in (0, 2, 4, 9): print(f"{lab if d == 0 else '':21s}d{d+1:<4d} " + " ".join(f"{x:5.1f}" for x in gain(e, B, d)) + f"  {gain(e, B, d).mean():6.1f}" + (f"   finite d5 {ok[0]}, d10 {ok[1]} of {len(test)}" if d == 0 else ""), flush=True)
print("eddy activity, model / ERA5 at day 1, 5, 10:", {k: [round(float((act(o, d) / act(y, d)).mean()), 2) for d in (0, 4, 9)] for k, o in keep.items()})
eps = np.random.default_rng(0).normal(0, .1 * R.k["K"], (len(test), 13, *R.coords.horizontal.nodal_shape)).astype(np.float32); x1 = dataclasses.replace(R.x0, temperature_variation=R.x0.temperature_variation + jax.vmap(R.coords.horizontal.to_modal)(jnp.asarray(eps)))
for lab in ("core", "wind", "wind+cond+smooth"):
    df = mse(R.run(runs.get(lab), x1, D, np.arange(len(test))), keep[lab]); gr = np.log(df[:, 9] / df[:, 2]).mean(0) / 14; out[lab + " growth"] = gr.tolist(); print(f"growth a day, days 3-10, {lab}: mean {gr.mean():.2f}")
json.dump(out, open("runs/chaos_toy/core_physics2.json", "w")); print(f"{time.time()-t0:.0f} s")
