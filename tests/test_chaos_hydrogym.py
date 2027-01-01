"""Stage 1a: HydroGym's Kolmogorov flow as a model with a correction (needs hydrogym with its JAX solvers)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hydrogym.jax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import plane  # noqa: E402
from ncore.chaos.models.kolmogorov import KolmoParams, Kolmogorov  # noqa: E402


@pytest.fixture(scope="module")
def flow():
    m, p = Kolmogorov(n=32, substeps=100), KolmoParams()
    w = jax.jit(lambda w: jax.lax.scan(lambda u, _: (m.step(u, p, None), None), w, None, length=60)[0])(m.rest(jax.random.key(0), p))
    return m, p, w


def test_the_energy_budget_of_one_layer_closes(flow):
    """d/dt of the zonal and the eddy kinetic energy along the model's own tendency is the stirring, the transfer
    between the two and the dissipation, with and without a correction."""
    m, p, w = flow
    assert bool(jnp.isfinite(w).all())
    for a in (None, 0.5 * jax.random.normal(jax.random.key(1), (m.n_terms,))):
        rhs = plane.energy_tendencies(plane.energy_cycle(m.grid, m.fields(w, p, a)))
        res = lambda x: jnp.stack([plane.energy_cycle(m.grid, m.fields(x, p, a))[k] for k in ("E_ZK", "E_EK")])  # noqa: E731
        _, lhs = jax.jvp(res, (w,), (m.tendency(w, p, a),))
        scale = float(jnp.abs(lhs).max()) + 1e-6
        assert float(lhs[0]) == pytest.approx(float(rhs["E_ZK"]), abs=2e-3 * scale + 1e-5)
        assert float(lhs[1]) == pytest.approx(float(rhs["E_EK"]), abs=2e-3 * scale + 1e-5)
    b = m.blocks(w, p)
    assert all(bool(jnp.isfinite(v).all()) for v in b.values())


def test_the_step_is_hydrogyms_own(flow):
    """One action window of HydroGym's environment and one step of the adapter with the same forcing give the same
    vorticity."""
    from hydrogym.jax.envs.kolmogorov import KolmogorovFlow
    m, p, w = flow
    env = KolmogorovFlow(flow_config=dict(Re=40.0, k=4, grid_size=(32, 32)))
    prm = env.default_params
    act = jnp.asarray([0.1, -0.05, 0.02, 0.0])
    theirs, _ = env._rollout(w, prm, env._control_field(act, prm))
    same = Kolmogorov(n=32, dt=float(prm.dt), substeps=int(round(float(prm.action_time) / float(prm.dt))))
    ours = same.step(w, p, jnp.concatenate([act / 0.2, jnp.zeros(same.n_terms - 4)]))  # a unit action of a force term is 0.2 of HydroGym's
    assert float(jnp.abs(theirs - ours).max()) < 1e-4 * float(jnp.abs(theirs).max())
