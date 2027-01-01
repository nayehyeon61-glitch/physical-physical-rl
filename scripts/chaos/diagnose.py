"""What the reanalysis says of the large-scale turbulence, of the Rossby waves, of the way to the attractor and of when
a scale stops being a trajectory: the conditions of the roadmap (``ncore.chaos.roadmap``), read from ERA5.

    python scripts/chaos/diagnose.py --data DIR [--data-6h DIR6] --out runs/chaos/earth_diagnosis

``DIR``: daily fields (``scripts/chaos/era5_fetch.py``); ``DIR6``: the same every 6 hours for a year or two
(``--hour-step 6``), for the structure functions. Writes ``diagnosis.json``:

    scales      the eddies' spectrum by total wavenumber, the fluxes of energy and enstrophy, Rhines' scale
    rossby      the phase speed of every total wavenumber against Rossby & Haurwitz' law, the wave packets
    conditions  for every scale of the track: its share, its error growth, the leads at which it is lost; the stages
    regime      (with DIR6) for every part of the state: the exponent of its structure function at every lag, the lag
                at which its increments are forgotten, its decorrelation time
    forecast    the forecast density (flow matching on Hasselmann's base) judged on the last years
    generated   whether the generated attractor (flow matching) holds the conditions of the turbulence: the cascades'
                directions, the relations between the parts of the state, its density at days it has not seen
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import attractor as A, era5, flow, liouville, roadmap  # noqa: E402, F401
from ncore.chaos.models import earth  # noqa: E402
from ncore.chaos.scales import KEYS, OMEGA, RADIUS  # noqa: E402

MASS = 1.013e5 / 9.80665  # kg/m^2: a rate per unit mass times this is W/m^2
GROUPS = {"energy amounts": ("energy", slice(0, 4)), "energy flows": ("energy", slice(4, 10)), "scale energies": ("scale", slice(0, 4)),
          "scale fluxes": ("scale", slice(5, 9)), "geometry": ("geometry", slice(0, 13)), "phase speeds": ("wave", slice(0, 6)),
          "wave packets": ("wave", slice(6, 12)), "entropy": ("entropy", slice(0, 2))}


def scales_and_waves(model, fields, feats):
    sc = model.scales
    dev = {k: jnp.asarray(fields[k]) for k in ("u", "v", "T", "w", "ps")}
    pick = lambda i: {k: dev[k][i] for k in dev}  # noqa: E731
    prof = jax.jit(lambda idx: jax.lax.map(lambda i: sc.profile(model.common(pick(i)), model.common(pick(i - 1)), 1.0), idx, batch_size=32))(jnp.arange(1, dev["u"].shape[0]))
    prof = {k: np.asarray(v, np.float64) for k, v in prof.items()}
    l, top = sc.l, sc.top
    k, kz = prof["k"].mean(0), prof["kz"].mean(0)
    ke = k - kz
    flux = lambda t: t.sum(-1, keepdims=True) - np.cumsum(t, -1)  # noqa: E731
    pi_e, pi_z = flux(prof["t_e"]), flux(prof["t_z"])
    fit = (l >= 8) & (l <= top)
    k_all = float(ke[1:top + 1].sum())
    turn = sc.turnover(ke)
    scales = {"l": l[1:top + 1].astype(int).tolist(), "k_eddy_J_per_kg": np.round(ke[1:top + 1], 4).tolist(), "k_zonal_J_per_kg": np.round(kz[1:top + 1], 4).tolist(),
              "energy_flux_W_per_m2": np.round(pi_e.mean(0)[1:top + 1] * MASS, 4).tolist(), "enstrophy_flux_1e-15_per_s3": np.round(pi_z.mean(0)[1:top + 1] * 1e15, 4).tolist(),
              "slope_8_to_top": float(np.polyfit(np.log(l[fit]), np.log(ke[fit]), 1)[0]), "k_eddy_total": k_all, "rhines": float(sc.rhines(k_all)),
              "centre": float((l * ke).sum() / ke.sum()), "peak": int(l[np.argmax(ke)]), "turnover_per_day": np.round(turn[1:top + 1], 3).tolist(),
              "days_energy_upscale_at_4": float((pi_e[:, 4] < 0).mean()), "days_enstrophy_downscale_at_10": float((pi_z[:, 10] > 0).mean()),
              "closure_energy": float(prof["t_e"].mean(0).sum() / np.abs(prof["t_e"].mean(0)).sum()),
              "enstrophy_rate_per_day": float(np.cbrt(max(pi_z.mean(0)[10], 0.0)) * 86400.0)}
    # Rossby & Haurwitz: the observed turning of every total wavenumber, the law, and the law with a steering flow U and a
    # term F for the divergence, c = U - 2 (Omega + U) / (l (l + 1) + F), fitted by least squares over l = 2..12
    c_obs = np.degrees(prof["c"].mean(0))
    sel = (l >= 2) & (l <= 12)
    best = (np.inf, 0.0, 0.0)
    for U in np.arange(0.0, 25.01, 0.25):
        for F in np.arange(0.0, 60.01, 0.5):
            law = U - 2.0 * (np.degrees(OMEGA * 86400.0) + U) / (l[sel] * (l[sel] + 1.0) + F)
            miss = float(np.sqrt(((law - c_obs[sel]) ** 2).mean()))
            if miss < best[0]:
                best = (miss, float(U), float(F))
    wave = np.asarray(feats["wave"], np.float64)
    rossby = {"l": l[1:13].astype(int).tolist(), "phase_speed_deg_per_day": np.round(c_obs[1:13], 2).tolist(),
              "haurwitz_deg_per_day": np.round(np.degrees(prof["c_rh"].mean(0))[1:13], 2).tolist(),
              "fit": {"steering_deg_per_day": best[1], "divergence_term_F": best[2], "rms_misfit_deg_per_day": best[0]},
              "zonal_wavenumber_phase_speed_deg_per_day": np.round(np.degrees(wave[:, :6].mean(0)), 2).tolist(),
              "group_speed_deg_per_day": {"north": float(np.degrees(wave[:, 6].mean())), "south": float(np.degrees(wave[:, 7].mean()))},
              "envelope_m_per_s": {"north": float(wave[:, 8].mean()), "south": float(wave[:, 9].mean())},
              "gathering": {"north": float(wave[:, 10].mean()), "south": float(wave[:, 11].mean())}}
    return scales, rossby


def deseason(x, hours, period: float):
    """Take the yearly march (two harmonics) off a series ``x [N, d]``, apart for every hour of the day."""
    x = np.asarray(x, np.float64)
    t = 2.0 * np.pi * np.arange(x.shape[0]) / period
    basis = np.stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)], -1)
    out = np.empty_like(x)
    for h in np.unique(hours):
        sel = hours == h
        out[sel] = x[sel] - basis[sel] @ np.linalg.lstsq(basis[sel], x[sel], rcond=None)[0]
    return out


def regimes(model6, fields6, every_hours: float):
    feats, maps, _, _ = earth.series(model6, fields6)
    n = np.asarray(feats["energy"]).shape[0]
    hours, per_day = (np.arange(n) % int(round(24 / every_hours))), 24.0 / every_hours
    lags = [x for x in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128) if x < n // 4]
    out = {"lag_days": (np.sqrt(np.array(lags[1:]) * np.array(lags[:-1])) / per_day).round(3).tolist(), "parts": {}}

    def add(name, x):
        x = deseason(x, hours, 365.25 * per_day)
        x = x / np.maximum(x.std(0), 1e-12)
        r = liouville.regime(lags, liouville.structure(x, lags), 1.0 / per_day)
        out["parts"][name] = {"exponent": np.round(r["exponent"], 2).tolist(), "memory_days": r["memory"], "memory_resolved": r["memory_resolved"],
                              "decorrelation_days": r["decorrelation"]}

    track = np.concatenate([np.asarray(m).reshape(n, -1) for m in maps], -1)
    for b, name in enumerate(("track planetary", "track cyclone", "track small")):
        x = deseason(track[:, model6.band[b]], hours, 365.25 * per_day)
        r = liouville.regime(lags, liouville.structure(x / np.sqrt((x**2).mean()), lags), 1.0 / per_day)  # one variance for the whole scale
        out["parts"][name] = {"exponent": np.round(r["exponent"], 2).tolist(), "memory_days": r["memory"], "memory_resolved": r["memory_resolved"],
                              "decorrelation_days": r["decorrelation"]}
    for name, (block, sl) in GROUPS.items():
        add(name, np.asarray(feats[block])[:, sl])
    return out


def forecast(att, report, learn_to: float, test_from: float, steps: int, log=print):
    blocks = list(att.ema)
    z = np.concatenate([(np.asarray(report["features"][b]) - np.asarray(att.offset[b])) / np.asarray(att.obs_sd[b]) for b in blocks], -1)
    names = [(b, i) for b in blocks for i in range(np.asarray(att.obs_sd[b]).shape[0])]
    keep = z.std(0) > 1e-6
    z, names = z[:, keep], [n for n, k in zip(names, keep) if k]
    groups = {g: [j for j, (b, i) in enumerate(names) if b == block and sl.start <= i < sl.stop] for g, (block, sl) in GROUPS.items()}
    n = z.shape[0]
    # the size of the net and its decay were chosen by the loss on the last tenth of the learnt days (not by the test)
    fc = liouville.Forecast(z, np.asarray(att.context), leads=32, learn=(1, int(learn_to * n)), key=jax.random.key(0), hidden=(128, 128), weight_decay=1e-3)
    t0 = time.time()
    hist = fc.fit(jax.random.key(1), steps=steps, check=250, log=log)
    out = fc.verify(jax.random.key(2), int(test_from * n), n, groups=groups)
    out.update(features=int(z.shape[1]), learnt_days=int(learn_to * n), tested_days=int(n - test_from * n), fit_seconds=time.time() - t0,
               loss_not_learnt_base=fc.start, kept_step=fc.kept_step,
               loss_learnt=np.round(hist[:, 0], 4).tolist(), loss_not_learnt=np.round(hist[:, 1], 4).tolist(),
               correlation_by_lead={g: np.round(fc.r[[1, 2, 3, 5, 8, 12, 16, 24, 32]][:, idx].mean(-1), 3).tolist() for g, idx in groups.items()})
    return out


# pairs of numbers from different parts of the state that the physics ties together
PAIRS = {"eddy kinetic energy, all levels ~ barotropic cyclone waves": (("energy", 2), ("scale", 2)),
         "zonal kinetic energy, all levels ~ barotropic zonal flow": (("energy", 3), ("scale", 0)),
         "conversion K_E -> K_Z ~ energy flux through l = 4": (("energy", 7), ("scale", 5)),
         "conversion A_E -> K_E ~ enstrophy flux through l = 10": (("energy", 6), ("scale", 8)),
         "what the cyclone waves take from the zonal flow by their momentum flux ~ conversion K_E -> K_Z": (("geometry", 1), ("energy", 7)),
         "phase speed of zonal wavenumber 5 ~ barotropic zonal flow": (("wave", 4), ("scale", 0)),
         "wave packets' envelope (north) ~ barotropic cyclone waves": (("wave", 8), ("scale", 2))}


def generated(att, key, n: int = 4096, steps: int = 4000, **kw) -> dict:
    """Does the generated attractor hold what makes a large-scale turbulence? Its samples next to days of the
    reanalysis it has not seen (8-day running means, the year's mean put back on the anomalies):

    turbulence   how often energy goes up the scales through l = 4 and enstrophy down through l = 10, the spectrum's
                 slope, where the energy sits and how that goes with Rhines' wavenumber
    relations    the correlations between numbers of different parts of the state (the cascade with the energy cycle,
                 the waves' speed with the zonal flow, ..): the generated ones against the unseen days', and how far
                 the learnt days themselves are from the unseen ones (what cannot be asked for)
    density      Liouville's density of the generating flow (in the plane it lives in) at unseen days, at learnt days,
                 at its own samples, and at states put together from parts of different days (every part is right,
                 their relation is not); next to it the density of one Gaussian with the learnt days' mean and
                 covariance, and how far each kind of state is from the plane

    ``kw``: further arguments of ``flow.generated_attractor`` (``hold=0, hidden=(256, 256, 256), weight_decay=0``: the
    first version of the generator, which learnt all the days for all the steps; ``base=False``: no Gaussian to start from)."""
    k0, k1 = jax.random.split(key)
    gen, model, fit = flow.generated_attractor(att, k0, n=n, steps=steps, **kw)
    data, slices = flow.pack(att)
    blocks = list(slices)
    cut = int(0.75 * data.shape[0])
    first = cut + (data.shape[0] - cut) // 4
    held, learnt = data[first:], data[:cut]
    z = jnp.concatenate([gen.ref[b] for b in blocks], -1)
    year = {b: np.asarray(att.offset[b]).mean(0) for b in blocks}
    own = lambda x: {b: np.asarray(v, np.float64) + year[b] for b, v in flow.unpack(att, x, slices).items()}  # noqa: E731
    sets = {"era5_not_seen": own(held), "generated": own(z), "era5_learnt": own(learnt)}
    inside = lambda a, b, x: float((jax.vmap(lambda v: A.region(a, b, v)[1])(x) <= 1.0).mean())  # noqa: E731
    out = {"samples": int(n), "fit": fit, "days_not_seen": int(held.shape[0]),
           "inside": {b: {"generated_region": inside(gen, b, att.ema[b][first:]), "data_region": inside(att, b, att.ema[b][first:])} for b in blocks}}

    i = {k: j for j, k in enumerate(KEYS)}

    def turbulence(f):
        s = f["scale"]
        ke = np.maximum(s[:, i["K_PLANET"]] + s[:, i["K_CYCLONE"]] + s[:, i["K_SMALL"]], 1e-6)
        rhines = np.sqrt(RADIUS * OMEGA * np.cos(np.pi / 4) / np.sqrt(2.0 * ke))
        return {"energy_upscale_at_4": float((s[:, i["PI_E_1"]] < 0).mean()), "energy_flux_at_4_W_per_m2": float(s[:, i["PI_E_1"]].mean() * 1e-5 * MASS),
                "energy_flux_at_10_W_per_m2": float(s[:, i["PI_E_2"]].mean() * 1e-5 * MASS), "enstrophy_downscale_at_10": float((s[:, i["PI_Z_2"]] > 0).mean()),
                "enstrophy_flux_at_10": float(s[:, i["PI_Z_2"]].mean()), "slope": [float(s[:, i["SLOPE"]].mean()), float(s[:, i["SLOPE"]].std())],
                "centre": [float(s[:, i["CENTRE"]].mean()), float(s[:, i["CENTRE"]].std())], "rhines": [float(rhines.mean()), float(rhines.std())],
                "centre_with_rhines": float(np.corrcoef(s[:, i["CENTRE"]], rhines)[0, 1])}

    out["turbulence"] = {name: turbulence(f) for name, f in sets.items()}
    # the energy cycle's own balance: the zonal available potential energy gains what it gives on (flow.budget_residual)
    out["budget_residual"] = {name: flow.budget_residual(jnp.asarray(f["energy"])) for name, f in sets.items()}

    # the relations between the parts
    flat = {name: np.concatenate([f[b] for b in blocks], -1) for name, f in sets.items()}
    keep = flat["era5_not_seen"].std(0) > 1e-9 * (1.0 + np.abs(flat["era5_not_seen"].mean(0)))
    part = np.concatenate([np.full(sets["generated"][b].shape[1], j) for j, b in enumerate(blocks)])[keep]
    between = np.triu(part[:, None] != part[None], 1)
    c = {name: np.corrcoef(x[:, keep].T) for name, x in flat.items()}
    gap = lambda a, b: float(np.sqrt(((c[a] - c[b])[between] ** 2).mean()))  # noqa: E731
    out["relations"] = {"pairs": int(between.sum()), "rms_gap_generated": gap("generated", "era5_not_seen"), "rms_gap_learnt_days": gap("era5_learnt", "era5_not_seen"),
                        "rms_gap_generated_to_learnt": gap("generated", "era5_learnt"), "rms_size": float(np.sqrt((c["era5_not_seen"][between] ** 2).mean())),
                        "pattern_correlation": float(np.corrcoef(c["generated"][between], c["era5_not_seen"][between])[0, 1]),
                        "pattern_correlation_learnt_days": float(np.corrcoef(c["era5_learnt"][between], c["era5_not_seen"][between])[0, 1]),
                        "named": {name: {s_: float(np.corrcoef(f[a[0]][:, a[1]], f[b[0]][:, b[1]])[0, 1]) for s_, f in sets.items()} for name, (a, b) in PAIRS.items()}}

    # Liouville's density of the generated attractor, in the plane the flow lives in; one Gaussian of the learnt days is
    # the standard normal there
    sub = held[:: max(1, held.shape[0] // 256)]
    rng = np.random.default_rng(0)
    mixed = jnp.concatenate([sub[rng.permutation(sub.shape[0])][:, slices[b]] for b in blocks], -1)
    cases = {"era5_not_seen": sub, "era5_learnt": learnt[:: max(1, learnt.shape[0] // 256)], "generated": z[:256], "parts_of_different_days": mixed}
    y = {name: flow.to_flow(model, x) for name, x in cases.items()}
    lp = {name: np.asarray(liouville.flow_log_density(model, v, steps=32), np.float64) for name, v in y.items()}
    gauss = {name: np.asarray(-0.5 * (v**2).sum(-1) - 0.5 * v.shape[1] * np.log(2.0 * np.pi), np.float64) for name, v in y.items()}
    off = {name: float(np.sqrt(((np.asarray(x) - np.asarray(flow.from_flow(model, y[name]))) ** 2).sum(-1).mean())) for name, x in cases.items()}
    auc = lambda v: float((v["era5_not_seen"][:, None] > v["parts_of_different_days"][None]).mean())  # noqa: E731
    out["density"] = {"dimensions": int(model.dim), "of": int(data.shape[1]), "flow": {k: float(v.mean()) for k, v in lp.items()},
                      "one_gaussian": {k: float(v.mean()) for k, v in gauss.items()}, "distance_from_the_plane": off,
                      "unseen_day_denser_than_mixed": {"flow": auc(lp), "one_gaussian": auc(gauss)},
                      "flow_denser_than_gaussian_at_unseen_days": float((lp["era5_not_seen"] > gauss["era5_not_seen"]).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-6h", default="")
    ap.add_argument("--out", default="runs/chaos/earth_diagnosis")
    ap.add_argument("--flow-steps", type=int, default=2500, help="0: no forecast density")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fields, meta = earth.load(a.data)
    model = earth.Earth(np.asarray(meta["level"]), np.asarray(meta["lat"]), fields["zs"])
    t0 = time.time()
    att, report = earth.bank(model, fields, dt.date.fromisoformat(meta["start"]), 16)
    print(f"bank: {att.track.shape[0]} days in {time.time() - t0:.0f}s", flush=True)
    result = {"days": int(att.track.shape[0]), "start": meta["start"]}
    result["scales"], result["rossby"] = scales_and_waves(model, fields, report["features"])
    result["conditions"] = {**roadmap.conditions(att, report), "stages": roadmap.stages(att)}
    print(json.dumps({k: result[k] for k in ("scales", "rossby", "conditions")}, indent=1), flush=True)
    if a.data_6h:
        f6, m6 = earth.load(a.data_6h, None)
        model6 = earth.Earth(np.asarray(m6["level"]), np.asarray(m6["lat"]), f6["zs"], step_hours=float(m6["every_hours"]))
        result["regime"] = {"start": m6["start"], "every_hours": m6["every_hours"], **regimes(model6, f6, float(m6["every_hours"]))}
        print(json.dumps(result["regime"], indent=1), flush=True)
    if a.flow_steps:
        result["forecast"] = forecast(att, report, 0.7, 0.8, a.flow_steps)
        print(json.dumps(result["forecast"], indent=1), flush=True)
        result["generated"] = generated(att, jax.random.key(3))
        print(json.dumps(result["generated"], indent=1), flush=True)
    (out / "diagnosis.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
