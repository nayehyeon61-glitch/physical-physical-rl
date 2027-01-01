"""The policy gradient through the model, on Lorenz's model (seconds on a CPU)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import tasks  # noqa: E402
from ncore.chaos.apg import APG, APGConfig  # noqa: E402
from ncore.chaos.env import CorrectionEnv, EnsembleEnv, EnvConfig, energy_score  # noqa: E402

H = 16


@pytest.fixture(scope="module")
def lorenz():
    task = tasks.make("lorenz")
    return task, A.build(task.model, task.p_true, jax.random.key(0), horizon=H, n=4000, spinup=500, twins=64)


def test_the_gradient_is_the_derivative_of_the_return(lorenz):
    """Against finite differences of the same episodes, along the gradient; with a window the later rewards of an action
    are left out, and with a window of a step only the reward of the same step is left."""
    task, att = lorenz
    env = EnsembleEnv(task.model, task.p_model, EnvConfig(horizon=H), task.terms, members=3)
    keys = jax.random.split(jax.random.key(3), 4)
    grads = {}
    for window in (H, 4, 1):
        agent = APG(env, att, APGConfig(window=window, episodes=4, side_by_side=4, hidden=(16,)), jax.random.key(0))
        agent_mu = agent.state.mu + 0.05 * jax.random.normal(jax.random.key(1), agent.state.mu.shape)
        g = jax.jit(agent.gradients)(agent_mu, keys, att)[1]
        grads[window] = np.asarray(g.mean(0))
    g = grads[H]
    unit = g / np.linalg.norm(g)
    value = jax.jit(lambda p: jax.vmap(lambda k: env.rollout(agent.policy, p, k, att)[2])(keys).mean())
    h = 0.02
    slope = float(value(agent_mu + h * unit) - value(agent_mu - h * unit)) / (2 * h)
    assert slope == pytest.approx(np.linalg.norm(g), rel=0.1)
    cos = {w: float(v @ unit / np.linalg.norm(v)) for w, v in grads.items()}
    assert cos[1] < cos[4] < 0.999 and cos[4] > 0.3


def test_an_ensemble_whose_members_agree_has_a_finite_gradient():
    truth = jnp.arange(4.0)
    g = jax.grad(lambda x: energy_score(jnp.stack([x, x, x]), truth)[0][0])(truth + 0.5)
    assert np.isfinite(np.asarray(g)).all() and np.linalg.norm(g) > 0


def test_it_learns_what_the_model_lacks(lorenz):
    task, att = lorenz
    env = CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=H), task.terms)
    agent = APG(env, att, APGConfig(window=8, episodes=8, side_by_side=8, lr=1e-2), jax.random.key(0))
    keys = jax.random.split(jax.random.key(9), 64)
    value = jax.jit(lambda p: jax.vmap(lambda k: env.rollout(agent.policy, p, k, att)[2])(keys).mean())
    before = float(value(agent.state.mu))
    assert np.asarray(agent.policy(agent.state.mu, jnp.ones(env.obs_dim(att)))) == pytest.approx(0.0)  # it starts as no correction
    hist = agent.run(60, log=None)
    exact = float(jax.jit(lambda a: jax.vmap(lambda k: env.rollout(lambda p, o: p, a, k, att)[2])(keys).mean())(
        jnp.asarray([task.exact.get(t, 0.0) for t in task.terms], jnp.float32)))
    after = float(value(agent.state.mu))
    assert after > before + 0.5 * (exact - before)
    assert all(h["fine"] == 1.0 for h in hist)


def test_strengths_of_an_earlier_stage_are_what_the_agent_adds_to(lorenz):
    task, att = lorenz
    earlier = {"rho": 0.8}
    env, on_it = (CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=H), task.terms, base) for base in (None, earlier))
    act = np.array([0.1, -0.2, 0.0, 0.3], np.float32)
    whole = act + np.array([earlier.get(t, 0.0) for t in task.terms], np.float32)
    np.testing.assert_allclose(on_it.strengths(act), env.strengths(whole), rtol=1e-6)
