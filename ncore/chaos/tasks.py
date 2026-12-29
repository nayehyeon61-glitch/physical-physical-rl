"""The learning problems, in the order of the curriculum. Each is a twin experiment: the truth is a model with its true
parameters, the imperfect model has some of them wrong, and the correction terms can repair them (``exact``: the
strengths that do so, known here because the truth is ours; the learning never sees them).

    lorenz       Lorenz's convection model (a test of the learning loop)
    kolmogorov   stage 1a, local turbulence: HydroGym's Kolmogorov flow, stirred too weakly and too viscous
    qg           stage 1b, the atmosphere's mechanisms on a plane: two layers, beta, a mountain range, the sun's heating;
                 the model has too much friction, too small a beta and too low a mountain
    sphere       stage 2, the global atmosphere: Dinosaur's primitive equations with Held & Suarez' forcing
    earth        stage 2 with the reanalysis as the truth (not a twin experiment): the same core over the real mountains
                 is started from ERA5 and is rewarded with ERA5's trajectory and ERA5's attractor (``data``: the
                 directory written by ``scripts/chaos/era5_fetch.py``)
"""
from __future__ import annotations

from typing import Any, NamedTuple


class Task(NamedTuple):
    model: Any
    p_true: Any
    p_model: Any
    terms: tuple  # the correction terms the agent may use
    exact: dict  # term -> action that repairs the model (for the report only)
    horizon: int
    bank: dict  # arguments of ``attractor.build``
    attractor: Any = None  # the attractor itself where the truth is not a model but data
    report: Any = None  # what was read of the data
    env: Any = None  # further settings of the environment (``EnvConfig``)


def make(name: str, **kw) -> Task:
    if name == "lorenz":
        from ncore.chaos.models.lorenz import L63Params, Lorenz63
        return Task(Lorenz63(), L63Params(), L63Params(rho=24.0, sigma=8.0), ("sigma", "rho", "beta", "damp"), {"sigma": 1.0, "rho": 1.0}, 64,
                    dict(n=20000, spinup=1000, twins=256))
    if name == "kolmogorov":
        from ncore.chaos.models.kolmogorov import KolmoParams, Kolmogorov
        m = Kolmogorov(n=kw.get("n", 32), substeps=100)
        terms = tuple(t for t in m.term_names if not t.startswith("err."))  # the strengths of learnt errors: scripts/chaos/law.py
        return Task(m, KolmoParams(), KolmoParams(dforce=-0.2, dnu=0.005), terms, {"force1": 1.0, "visc": -0.5}, 48,
                    dict(n=kw.get("bank", 4096), spinup=400, twins=64))
    if name == "qg":
        from ncore.chaos.models.qg import QG, QGParams
        from ncore.chaos.spectral import Grid
        n = kw.get("n", 32)
        m = QG(Grid(n, n), dt=0.01 * 32 / n, substeps=20 * n // 32)
        terms = ("drag2.m", "drag2.e", "beta", "topo.m", "topo.e", "heat", "therm.m", "therm.e")
        return Task(m, QGParams(), QGParams(r_ek=1.5, beta=28.0, topo=3.0), terms,
                    {"drag2.m": -0.5, "drag2.e": -0.5, "beta": 0.5, "topo.m": 0.25, "topo.e": 0.25}, 64, dict(n=kw.get("bank", 4096), spinup=500, twins=64))
    if name == "sphere":
        from ncore.chaos.models.sphere import make_task
        return make_task(**kw)
    if name == "earth":
        from ncore.chaos.models.earth import make_task
        return make_task(**kw)
    raise ValueError(name)
