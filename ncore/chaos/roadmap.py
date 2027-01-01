"""The roadmap of the reinforcement learning: the conditions the truth itself sets for when each thing can be learnt.

A forecast is a density in phase space that starts as a point and ends as the attractor (Liouville's equation; Palmer
& Hagedorn 2006 ch. 1, 4). On the way the scales are lost one after the other, the small ones first (Lorenz 1969; ch. 3
there), and what can be asked of a model changes with the lead:

    while a scale can still be followed     its trajectory, inside the scale's own tube (the short-term attractor)
    after that                              the attractor: the energy cycle and the cascade, the waves' form and speed,
                                            the entropy productions

``conditions`` reads these leads from an attractor whose track is sorted by scale (``Attractor.band``): for every scale
its share of the attractor's size, the rate at which errors grow in it, and the leads at which half and a tenth of it
can still be followed. ``stages`` turns them into the horizons of a curriculum: the policy first learns the days in
which even the smallest scale is predictable, and the horizon grows to the lead at which the next scale is lost, up
to the whole episode, where most of the reward is the attractor's. ``gate`` is the condition for going on: on episodes
that were not learnt on, the policy must be better than the model without a correction by more than chance allows.
"""
from __future__ import annotations

import numpy as np

from ncore.chaos import attractor as A


def lead_below(w, level: float) -> float:
    """The first lead (interpolated) at which the predictable share ``w [H + 1]`` is below ``level``; the last lead if never."""
    w = np.asarray(w, np.float64)
    hit = np.nonzero(w < level)[0]
    if hit.size == 0:
        return float(len(w) - 1)
    i = int(hit[0])
    return float(i) if i == 0 else float(i - 1 + (w[i - 1] - level) / (w[i - 1] - w[i]))


def conditions(att, report: dict | None = None, names=("planetary", "cyclone", "small")) -> dict:
    """The roadmap's conditions by scale, from the attractor (and the analogues' report where there is one)."""
    w_b, share = (np.asarray(x) for x in A.weight_b(att))
    out = {"horizon": int(att.growth.shape[0] - 1), "scales": []}
    for b in range(w_b.shape[0]):
        row = {"scale": names[b] if b < len(names) else str(b), "share": float(share[b]), "lead_half": lead_below(w_b[b], 0.5), "lead_tenth": lead_below(w_b[b], 0.1)}
        if report is not None and "rate_b" in report:
            row.update(rate_per_day=float(report["rate_b"][b]), rate_from_analogues=bool(report["rate_measured"][b]),
                       analogue_start=float(report["analog_curve_b"][b][0] / report["e_inf_b"][b]))
            if "turnover" in report:
                row["turnover_per_day"] = float(report["turnover"][b])
        out["scales"].append(row)
    follow = (share[:, None] * w_b).sum(0)
    out["follow"] = np.round(follow, 4).tolist()  # the share of the time reward that is the trajectory, at every lead
    out["lead_half_all"] = lead_below(follow, 0.5)
    return out


def stages(att, level: float = 0.5, shortest: int = 2) -> list:
    """The horizons of the curriculum: for every scale, smallest first, the lead at which less than ``level`` of it can
    still be followed (rounded up), and at the end the attractor's whole horizon."""
    if att.band is None:
        return [int(att.growth.shape[0] - 1)]
    w_b, _ = A.weight_b(att)
    H = int(att.growth.shape[0] - 1)
    hs = {min(H, max(shortest, int(np.ceil(lead_below(w, level))))) for w in np.asarray(w_b)}
    return sorted(hs | {H})


def gate(policy_returns, base_returns, sigmas: float = 2.0) -> dict:
    """May the learning go on to the next stage? The paired gain over the same held-out episodes must be more than
    ``sigmas`` standard errors above zero."""
    d = np.asarray(policy_returns, np.float64) - np.asarray(base_returns, np.float64)
    gain, se = float(d.mean()), float(d.std() / np.sqrt(len(d)))
    return {"gain": gain, "stderr": se, "better_in": int((d > 0).sum()), "of": int(len(d)), "passed": bool(gain > sigmas * se)}
