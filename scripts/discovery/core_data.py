"""Dinosaur's dry-physics core (primitive equations alone, T42, 13 layers) from ERA5 at 12 UTC (12-24, direction A): T, u, v, z, q and omega/p after
6 and 24 h beside ERA5 and the start; and 10-day pairs of runs a small difference apart, for the growth of chaos."""
import datetime as dt, os, sys, time, numpy as np  # noqa: E401
from ncore.discovery import periods
from ncore.discovery.dino_reward import DinoReward
t0 = time.time(); assert os.environ["NCORE_SIX"]; LEV = (925, 850, 700, 500, 300, 200); F = tuple((v, l) for v in "tuvzq" for l in LEV)
small = "--small" in sys.argv; N1 = 4 if small else 96
fit = periods.dates_over([2008, 2009, 2010, 2011], N1); ng = [str(d) for d in np.load("runs/chaos_toy/ngcm_day1_12utc.npz")["days"]][: 4 if small else None]; days = [dt.date.fromisoformat(d) for d in fit + ng]


class Core(DinoReward):
    def _clim(self, day): return self._read(day)
    def _truth(self, days, n=None): return np.stack([self._targets(self._read(d))[None] for d in self.dates[:n]])

    def _post(self, s):
        m, k, hz = self.m, self.k, self.coords.horizontal; jnp, pe = m["jax"].numpy, m["pe"]
        T = hz.to_nodal(s.temperature_variation) + self.ref[:, None, None]; q = hz.to_nodal(s.tracers["specific_humidity"]); sp = jnp.exp(hz.to_nodal(s.log_surface_pressure))
        gz = pe.get_geopotential_on_sigma(T, q, nodal_orography=hz.to_nodal(self.oro), sigma=self.coords.vertical, gravity_acceleration=self.ps.gravity_acceleration,
                                          ideal_gas_constant=self.ps.ideal_gas_constant, water_vapor_gas_constant=self.ps.water_vapor_gas_constant)
        u, v = m["sh"].vor_div_to_uv_nodal(hz, s.vorticity, s.divergence); f = self._features(s, 0.0 * T / k["K"], 0.0)
        on = m["vi"].interp_sigma_to_pressure({"t": T / k["K"], "z": gz / k["gz"], "u": u / k["ms"], "v": v / k["ms"], "q": q, "w": f["omega_p"]}, self.pc, self.coords.vertical, sp,
                                              m["vi"].vectorize_vertical_interpolation(m["vi"].linear_interp_with_linear_extrap))
        i = [list(self.lev).index(l) for l in LEV]; return jnp.stack([on[x][j] for x in ("tuvzqw" if getattr(self, "full", False) else "tuvzq") for j in i])


R = Core(os.environ["NCORE_DATA"], n_dates=1, days=1, grid="T42", layers=13, fields=F); R.full = True; jax = R.m["jax"]; jnp = jax.numpy; ti = R.m["ti"]
step = ti.step_with_filters(ti.imex_rk_sil3(R.eq, R.dt), R.filters); H6 = R.steps_per_day // 4
go = lambda n: jax.jit(jax.vmap(lambda s: ti.trajectory_from_step(step, outer_steps=n, inner_steps=H6, post_process_fn=R._post)(s)[1]))  # noqa: E731
post0 = jax.jit(jax.vmap(R._post)); X = [R._state(d)[0] for d in days]; stack = lambda a: jax.tree.map(lambda *v: jnp.stack(v), *a); print(f"states {time.time()-t0:.0f} s, steps a day {R.steps_per_day}", flush=True)  # noqa: E731
rd = lambda d, h: R._targets({v: R._grid(a) for v, a in R._raw(d.year, (d - dt.date(d.year, 1, 1)).days, h).items()})  # noqa: E731
an0 = np.stack([rd(d, 12) for d in days]); an6 = np.stack([rd(d, 18) for d in days]); an24 = np.stack([rd(d + dt.timedelta(1), 12) for d in days])
g4 = go(4); o, p0 = [], []
for i in range(0, len(X), 32): s = stack(X[i:i + 32]); o.append(np.asarray(g4(s))); p0.append(np.asarray(post0(s)))
o, p0 = np.concatenate(o), np.concatenate(p0); nf = len(F); sh = an0 - p0[:, :nf]; f6, f24 = o[:, 0, :nf] + sh, o[:, 3, :nf] + sh; print(f"runs {time.time()-t0:.0f} s, finite {np.isfinite(o).mean():.3f}", flush=True)
w = np.cos(np.radians(R.lat)); rms = lambda a: np.sqrt((a**2 * w).mean((-2, -1)) / w.mean())  # noqa: E731
q = lambda a: np.sqrt((rms(a) ** 2).mean(0))  # noqa: E731
print("field    6 h error | persistence   24 h error | persistence")
for i, r in enumerate(zip(q(f6 - an6), q(an0 - an6), q(f24 - an24), q(an0 - an24))): print(f"{F[i][0]}{F[i][1]:<5d}" + "".join(f"{x:12.4g}" for x in r))
np.savez("runs/chaos_toy/core_day1%s.npz" % ("_small" if small else ""), f6=f6, f24=f24, w6=o[:, 0, nf:], w24=o[:, 3, nf:], w0=p0[:, nf:], an0=an0, an6=an6, an24=an24, lat=R.lat, lon=R.lon, days=np.array([str(d) for d in days]),
         role=np.array(["fit"] * len(fit) + ["val"] * len(ng)), var=np.array([v for v, _ in F]), lev=np.array([l for _, l in F]))
n = 4 if small else 16; S = stack(X[:: len(X) // n][:n]); hz = R.coords.horizontal; d = np.random.default_rng(0).normal(0, .1 * R.k["K"], (n, 13, *hz.nodal_shape)).astype(np.float32)
S2 = S.replace(temperature_variation=S.temperature_variation + jax.vmap(hz.to_modal)(jnp.asarray(d))) if hasattr(S, "replace") else __import__("dataclasses").replace(S, temperature_variation=S.temperature_variation + jax.vmap(hz.to_modal)(jnp.asarray(d)))
G = go(40); a, b = np.asarray(G(S))[:, 3::4], np.asarray(G(S2))[:, 3::4]; ok = np.isfinite(a).all((2, 3, 4)); print("finite runs by day", ok.sum(0).tolist())
for v, l in (("t", 850), ("t", 500), ("u", 300), ("z", 500)):
    i = F.index((v, l)); r = np.sqrt((rms((a - b)[:, :, i]) ** 2).mean(0)); act = np.sqrt((rms(a[:, :, i] - a[:, :, i].mean(2, keepdims=True).mean(0, keepdims=True)) ** 2).mean(0)); print(f"{v}{l} difference by day", np.round(r, 3).tolist(), "growth/day d3-10", round(float(np.log(r[9] / r[2]) / 7), 3), "| activity d1, d5, d10", np.round(act[[0, 4, 9]], 2).tolist())
print(f"{time.time()-t0:.0f} s")
