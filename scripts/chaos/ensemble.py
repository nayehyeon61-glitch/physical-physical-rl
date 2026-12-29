"""Liouville's equation in numbers: an ensemble of the model from states of the reanalysis a little apart.

    python scripts/chaos/ensemble.py --data DIR --starts 24 --members 4 --days 16 --out runs/chaos/earth_ensemble

For ``--starts`` days of the last part of the years the model (task earth, no correction) is run from ``--members``
states that differ by the uncertainty of an analysis. Writes ``ensemble.json``: for every scale of the track and every
lead

    twin        the rms distance of two members (in units of that scale's size on the truth's attractor): how the
                model's own density spreads, and from its logarithm's slope the model's error growth rate
    error       the distance of the members' mean from the reanalysis: what the model's own faults add
    spread_over_error   the members' spread about their mean over that error, 1 for an ensemble whose density holds
                the truth (Palmer & Hagedorn 2006 ch. 1); below 1 the model's own density is too narrow: what it
                lacks is a fault of the model or a part of the flow that it would have to carry as a noise
    flow        how different the growth is from one start to another (the spread over the starts of the logarithm of
                the growth of the whole distance): the dependence of the density on where on the attractor it starts
"""
import argparse
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ncore.chaos import tasks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--starts", type=int, default=24)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--days", type=int, default=16)
    ap.add_argument("--first", type=float, default=0.8, help="the starts are taken from this share of the days on")
    ap.add_argument("--out", default="runs/chaos/earth_ensemble")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    task = tasks.make("earth", data=a.data)
    m, att, p = task.model, task.attractor, task.p_model
    n = att.track.shape[0]
    starts = np.linspace(int(a.first * n), n - a.days - 2, a.starts).astype(np.int32)

    def run(i, key):
        x0 = jax.tree.map(lambda s: s[i], att.states)
        xs = jax.vmap(lambda k: m.perturb(k, x0, att.eps))(jax.random.split(key, a.members))
        track = lambda x: jax.vmap(lambda u: m.track(u, p))(x)  # noqa: E731

        def f(x, _):
            x = jax.vmap(lambda u: m.step(u, p, None))(x)
            return x, track(x)

        return jnp.concatenate([track(xs)[None], jax.lax.scan(f, xs, None, length=a.days)[1]])  # [days + 1, members, D]

    t0 = time.time()
    tracks = np.asarray(jax.jit(lambda idx, keys: jax.lax.map(lambda ik: run(*ik), (idx, keys), batch_size=4))(
        jnp.asarray(starts), jax.random.split(jax.random.key(a.seed), a.starts)))  # [starts, days + 1, members, D]
    seconds = time.time() - t0
    band, e_b, D = np.asarray(att.band, bool), np.asarray(att.e_inf_b), att.track.shape[1]
    truth = np.stack([np.asarray(att.track[i:i + a.days + 1]) for i in starts])  # [starts, days + 1, D]
    pair = [(i, j) for i in range(a.members) for j in range(i + 1, a.members)]
    d2 = np.mean([(tracks[:, :, i] - tracks[:, :, j]) ** 2 for i, j in pair], 0)  # [starts, days + 1, D]
    err2 = (tracks.mean(2) - truth) ** 2
    by = lambda x2: np.stack([np.sqrt(x2[..., b].sum(-1) / D) for b in band], -1)  # noqa: E731  [.., B] as the environment measures it
    twin_s, err_s = by(d2), by(err2)  # [starts, days + 1, B]
    twin, err = np.sqrt((twin_s**2).mean(0)) / e_b, np.sqrt((err_s**2).mean(0)) / e_b
    # two members are sqrt(2) spreads apart; the mean of M members of a reliable ensemble errs by spread * sqrt(1 + 1/M)
    reliable = twin / np.sqrt(2.0) * np.sqrt(1.0 + 1.0 / a.members) / np.maximum(err, 1e-9)
    lead = np.arange(a.days + 1)
    rates = []
    for b in range(band.shape[0]):  # the slope of ln(distance) while the distance is small: the exponential part of Lorenz's law
        use = (lead >= 2) & (twin[:, b] < 0.35)
        rates.append(float(np.polyfit(lead[use], np.log(twin[use, b]), 1)[0]) if use.sum() >= 3 else float("nan"))
    whole = np.sqrt((twin_s**2).sum(-1))  # [starts, days + 1]
    log_growth = np.log(whole[:, 1:] / whole[:, :1])
    result = {"starts": int(a.starts), "members": int(a.members), "days": int(a.days), "seconds": seconds, "scales": ["planetary", "cyclone", "small"][:band.shape[0]],
              "twin": np.round(twin, 4).tolist(), "error": np.round(err, 4).tolist(), "spread_over_error": np.round(reliable, 3).tolist(), "rate_per_day": rates,
              "truth_rate_per_day": np.asarray(task.report["rate_b"]).tolist(), "truth_rate_from_analogues": np.asarray(task.report["rate_measured"]).tolist(),
              "flow": {"lead": lead[1:].tolist(), "mean_log_growth": np.round(log_growth.mean(0), 3).tolist(), "spread_of_log_growth": np.round(log_growth.std(0), 3).tolist(),
                       "least_and_most_growth_at_day_5": [float(np.exp(log_growth[:, 4].min())), float(np.exp(log_growth[:, 4].max()))]}}
    (out / "ensemble.json").write_text(json.dumps(result, indent=1))
    print(f"{a.starts} starts x {a.members} members x {a.days} days in {seconds:.0f}s")
    print("lead   twin distance by scale     error of the mean by scale     spread over error")
    for t in (0, 1, 2, 3, 5, 8, 12, 16):
        if t <= a.days:
            print(f"{t:4d}   {np.round(twin[t], 3)}   {np.round(err[t], 3)}   {np.round(reliable[t], 2)}")
    print("model's rate per day", np.round(rates, 3), " truth's", np.round(result["truth_rate_per_day"], 3), result["truth_rate_from_analogues"])
    print("flow dependence:", result["flow"])


if __name__ == "__main__":
    main()
