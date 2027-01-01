"""The forecast as a density: the energy score, an episode of an ensemble, and CEM-RL learning from one."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import tasks  # noqa: E402
from ncore.chaos.cemrl import CEMRL, CEMRLConfig  # noqa: E402
from ncore.chaos.env import CorrectionEnv, EnsembleEnv, EnvConfig, energy_score  # noqa: E402


def test_the_energy_score_is_best_for_the_true_spread():
    """Members drawn from the density the truth is drawn from score better than members that are too close together or
    too far apart; for one member the score is its error; by scale it is the score of each scale's numbers."""
    D, M, n = 24, 8, 600
    keys = jax.random.split(jax.random.key(0), n)

    def mean_score(spread):
        def one(k):
            k0, k1 = jax.random.split(k)
            return energy_score(spread * jax.random.normal(k1, (M, D)), jax.random.normal(k0, (D,)))[0][0]
        return float(jax.vmap(one)(keys).mean())

    narrow, right, wide = mean_score(0.2), mean_score(1.0), mean_score(3.0)
    assert right < narrow and right < wide
    truth, member = jax.random.normal(keys[0], (D,)), jax.random.normal(keys[1], (1, D))
    score, err, between = energy_score(member, truth)
    assert float(score[0]) == pytest.approx(float(jnp.sqrt(((member[0] - truth) ** 2).mean())), rel=1e-6) and float(between[0]) == 0.0
    band = jnp.stack([jnp.arange(D) < 8, jnp.arange(D) >= 8]).astype(jnp.float32)
    members = jax.random.normal(keys[2], (M, D))
    by_scale = energy_score(members, truth, band)[0]
    alone = energy_score(members[:, :8], truth[:8])[0][0] * np.sqrt(8 / D)  # the distance is counted over all D numbers
    assert by_scale.shape == (2,) and float(by_scale[0]) == pytest.approx(float(alone), rel=1e-5)


@pytest.fixture(scope="module")
def lorenz():
    task = tasks.make("lorenz")
    att = A.build(task.model, task.p_true, jax.random.key(0), horizon=16, n=2000, spinup=300, twins=32)
    return task, att


def test_an_episode_of_an_ensemble(lorenz):
    task, att = lorenz
    cfg = EnvConfig(horizon=16)
    env, single = EnsembleEnv(task.model, task.p_model, cfg, task.terms, members=3), CorrectionEnv(task.model, task.p_model, cfg, task.terms)
    key = jax.random.key(4)
    assert int(env.reset(key, att)[0].i0) == int(single.reset(key, att)[0].i0)  # the same day for the same key
    policy = lambda p, o: jnp.tanh(p * jnp.ones(env.act_dim))  # noqa: E731
    tr, info, ret = jax.jit(lambda ks: jax.vmap(lambda k: env.rollout(policy, 0.1, k, att))(ks))(jax.random.split(key, 8))
    assert tr["obs"].shape == (8, 16, 3, env.obs_dim(att)) and tr["act"].shape == (8, 16, 3, env.act_dim) and tr["rew"].shape == (8, 16, 3)
    assert bool((tr["rew"][..., 0] == tr["rew"][..., 2]).all())  # the members share the ensemble's reward
    assert np.allclose(np.asarray(ret), np.asarray(tr["rew"][..., 0].sum(1))) and bool(jnp.isfinite(tr["obs"]).all())
    # the members start an analysis apart and part (on average: where on the attractor they start decides how fast)
    spread = info["spread_b"][..., 0].mean(0)
    assert info["spread_b"].shape == (8, 16, 1) and float(spread[-1]) > 2.0 * float(spread[0]) > 0.0
    assert bool((info["score_b"][..., 0] <= info["err"] * 1.0001 + 1e-6).all())  # what the members' distance takes off the error


def test_the_truth_is_one_more_member_of_a_centred_ensemble(lorenz):
    """About an analysis the error of the members' mean at the start is their spread (times 1 + 1/M), as for a truth that is
    drawn from what the members are drawn from. Scattered about the truth itself they have the spread without the error."""
    task, att = lorenz
    M = 6

    def error_over_spread(centred):
        env = EnsembleEnv(task.model, task.p_model, EnvConfig(horizon=4, centred=centred), task.terms, members=M)

        def one(k):
            s = env.reset(k, att)[0]
            x = jax.vmap(lambda u: env.model.track(u, env.p).reshape(-1))(s.x)
            return ((x.mean(0) - att.track[s.i0]) ** 2).mean(), x.var(0, ddof=1).mean()

        err, var = jax.jit(jax.vmap(one))(jax.random.split(jax.random.key(8), 400))
        return float(jnp.sqrt(err.mean() / (var.mean() * (1 + 1 / M))))

    assert error_over_spread(True) == pytest.approx(1.0, abs=0.12) and error_over_spread(False) == pytest.approx(np.sqrt(1 / (M + 1)), abs=0.08)


def test_cemrl_learns_from_an_ensemble(lorenz):
    task, att = lorenz
    env = EnsembleEnv(task.model, task.p_model, EnvConfig(horizon=8), task.terms, members=2)
    agent = CEMRL(env, att, CEMRLConfig(pop_size=4, episodes=1, actor_steps=8, start=1), jax.random.key(0))
    assert agent.steps_per_gen == 4 * 1 * 8 * 2
    agent.run(2, log=None)
    buf = agent.transitions()
    assert buf["obs"].shape == (2 * agent.steps_per_gen, env.obs_dim(att)) and buf["act"].shape == (2 * agent.steps_per_gen, env.act_dim)
    assert np.isfinite(buf["rew"]).all() and bool(jnp.isfinite(agent.state.mu).all())
    assert buf["done"].reshape(2, 4, 1, 8, 2)[..., -1, :].all() and not buf["done"].reshape(2, 4, 1, 8, 2)[..., 0, :].any()  # an episode ends at its last step
