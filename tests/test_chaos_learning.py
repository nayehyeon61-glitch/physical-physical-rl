"""The attractor as the reward, the learner and the generative model, on Lorenz's model (seconds on a CPU)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import flow, liouville, tasks  # noqa: E402
from ncore.chaos.cemrl import CEMRL, CEMRLConfig  # noqa: E402
from ncore.chaos.env import CorrectionEnv, EnvConfig  # noqa: E402


@pytest.fixture(scope="module")
def lorenz():
    task = tasks.make("lorenz")
    att = A.build(task.model, task.p_true, jax.random.key(0), horizon=32, n=6000, spinup=500, twins=64)
    env = CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=32), task.terms)
    return task, att, env


def _returns(env, att, action, n=64):
    keys = jax.random.split(jax.random.key(1), n)
    tr, info, ret = jax.jit(lambda a: jax.vmap(lambda k: env.rollout(lambda p, o: p, a, k, att))(keys))(jnp.asarray(action, jnp.float32))
    return float(ret.mean()), info


def test_short_term_attractor(lorenz):
    """Twin runs of the truth diverge: the tube grows from the first distance towards the size of the attractor, and
    the predictable share falls from 1."""
    _, att, _ = lorenz
    g, w = np.asarray(att.growth), np.asarray(A.weight(att))
    assert g[0] == pytest.approx(float(att.eps), rel=0.2) and g[-1] > 5 * g[0] and g[-1] < 1.2 * float(att.e_inf)
    assert w[0] > 0.99 and w[-1] < w[0] and np.all((w >= 0) & (w <= 1))


def test_reward_is_highest_at_the_true_repair(lorenz):
    task, att, env = lorenz
    exact = np.array([task.exact.get(t, 0.0) for t in task.terms], np.float32)
    best, info = _returns(env, att, exact)
    assert best > 0.9 * env.cfg.horizon  # the repaired model stays inside all regions and inside the tube
    for scale in (0.0, 0.5, 1.5, -1.0):
        assert _returns(env, att, scale * exact)[0] < best - 2.0, scale
    assert float(info["gate"].min()) == pytest.approx(1.0)


def test_second_law_gate_and_early_termination(lorenz):
    task, att, _ = lorenz
    env = CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=32, act_scale=40.0), task.terms)
    # sigma, beta and the damping of y all made strongly negative: phase-space volume grows, the state runs away
    ret, info = _returns(env, att, [-1.0, 0.0, -1.0, -1.0], n=16)
    assert float(info["gate"].min()) < 0.5 or float(info["alive"].mean()) < 1.0
    assert ret < 0.5 * env.cfg.horizon


def test_cem_rl_improves_the_policy(lorenz):
    _, att, env = lorenz
    agent = CEMRL(env, att, CEMRLConfig(pop_size=10, episodes=2, actor_steps=32, critic_hidden=(64, 64), buffer=20_000), jax.random.key(0))
    hist = agent.run(12, log=None)
    first, last = np.mean([h["fit_mu"] for h in hist[:2]]), np.mean([h["fit_mu"] for h in hist[-3:]])
    assert last > first + 2.0, (first, last)
    assert int(agent.state.size) == 12 * agent.steps_per_gen and agent.act(jnp.zeros(agent.obs_dim)).shape == (env.act_dim,)


def test_generated_attractor_is_a_region(lorenz):
    """Flow matching learns the attractor in the reward's features; its samples can stand in for the truth's cloud."""
    task, att, env = lorenz
    gen, model, report = flow.generated_attractor(att, jax.random.key(3), n=1024, steps=1500, hidden=(128, 128))
    assert report["loss_last"] < report["loss_first"] and 0.7 < report["std_ratio"] < 1.3 and report["mean_gap"] < 0.3
    exact = np.array([task.exact.get(t, 0.0) for t in task.terms], np.float32)
    assert _returns(env, gen, exact)[0] > _returns(env, gen, 0.0 * exact)[0] + 2.0


def test_generated_attractor_is_more_than_a_gaussian(lorenz):
    """Lorenz's attractor is far from a Gaussian. The flow starts as the Gaussian of the learnt states and the one that
    does best on states it only looks at is kept: here a trained one, whose density (Liouville's equation) at states
    it has not learnt is well above the Gaussian's. Its samples lie in the plane of the truth's states."""
    _, att, _ = lorenz
    gen, model, report = flow.generated_attractor(att, jax.random.key(3), n=256, steps=1500)
    full, _ = flow.pack(att)
    cut = int(0.75 * full.shape[0])
    y = flow.to_flow(model, full[cut + (full.shape[0] - cut) // 4:][::8])
    gain = np.asarray(liouville.flow_log_density(model, y, steps=32)) - np.asarray(-0.5 * (y**2).sum(-1) - 0.5 * y.shape[1] * np.log(2.0 * np.pi))
    assert report["kept_step"] > 0 and report["loss_looked_at"] < report["loss_looked_at_start"] and gain.mean() > 3.0
    z = jnp.concatenate([gen.ref[b] for b in A.blocks_of(att)], -1)
    assert float(jnp.abs(z - flow.from_flow(model, flow.to_flow(model, z))).max()) < 1e-3

