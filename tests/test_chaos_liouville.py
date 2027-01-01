"""The density on the way to the attractor: Liouville's equation along a flow, the structure function that says when a
series stops being a trajectory, and the forecast density on Hasselmann's base. Seconds on a CPU."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import flow, liouville, tasks  # noqa: E402
from ncore.chaos.env import CorrectionEnv, EnvConfig  # noqa: E402


def test_liouville_solution_of_ehrendorfers_example():
    """dx/dt = x - x^3 (Palmer & Hagedorn 2006, eq. 4.36): the density from the divergence along the trajectory is the
    one from the change of variables, rho0(Xi) dXi/dx with Xi = x e^-t / sqrt(1 - x^2 + x^2 e^-2t)."""
    mu, sd, t = 0.5, 0.2, 1.0
    logp0 = lambda x: (-0.5 * ((x - mu) / sd) ** 2 - jnp.log(sd * jnp.sqrt(2.0 * jnp.pi))).sum()  # noqa: E731
    x = np.linspace(0.3, 0.99, 8)
    got = np.array([float(liouville.log_density(lambda y, s: y - y**3, logp0, jnp.array([v]), 0.0, t, 200)) for v in x])
    q = 1.0 - x**2 + x**2 * np.exp(-2.0 * t)
    xi = x * np.exp(-t) / np.sqrt(q)
    want = -0.5 * ((xi - mu) / sd) ** 2 - np.log(sd * np.sqrt(2.0 * np.pi)) + np.log(np.exp(-t) * q**-1.5)
    assert np.abs(got - want).max() < 1e-3


def test_density_of_a_generated_gaussian():
    """Flow matching on a Gaussian with spreads 2 and 0.5: the mean log-density of fresh points of that Gaussian under
    the flow is minus its entropy, -(1 + ln 2 pi) - ln(2 * 0.5)."""
    sd = jnp.array([2.0, 0.5])
    data = jax.random.normal(jax.random.key(0), (4096, 2)) * sd
    model = flow.FlowModel(2, hidden=(64, 64), key=jax.random.key(1))
    model.fit(data, jax.random.key(2), steps=3000)
    fresh = jax.random.normal(jax.random.key(3), (256, 2)) * sd
    assert float(liouville.flow_log_density(model, fresh).mean()) == pytest.approx(-(1.0 + np.log(2.0 * np.pi)), abs=0.2)


def test_structure_function_tells_a_walk_from_a_trajectory():
    """An Ornstein-Uhlenbeck walk has the exponent 1 from the first lag (nothing of an increment is remembered) and
    decorrelates at its time T; a smooth series has the exponent 2 until its memory ends."""
    rng = np.random.default_rng(0)
    n, T = 100000, 20.0
    noise = rng.normal(size=n)
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = ou[i - 1] * (1.0 - 1.0 / T) + noise[i]
    smooth = np.convolve(rng.normal(size=n + 200), np.exp(-0.5 * (np.arange(-100, 101) / 10.0) ** 2), "valid")[:n]
    lags = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    walk, path = (liouville.regime(lags, liouville.structure(x[:, None], lags)) for x in (ou, smooth))
    assert walk["exponent"][0] == pytest.approx(1.0, abs=0.1) and not walk["memory_resolved"] and walk["decorrelation"] == pytest.approx(T, rel=0.15)
    assert path["exponent"][0] == pytest.approx(2.0, abs=0.05) and path["memory_resolved"] and 8.0 < path["memory"] < 20.0


def test_scores_of_a_gaussian_and_of_its_ensemble_agree():
    y = jnp.linspace(-2.0, 2.0, 9)
    x = jax.random.normal(jax.random.key(0), (9, 4000)) * 0.7 + 0.3
    assert np.allclose(np.asarray(liouville.crps_members(y, x)), np.asarray(liouville.crps_gauss(y, 0.3, 0.7)), atol=0.02)


def test_forecast_density_goes_from_the_point_to_the_climate():
    """A walk whose noise is larger where the state is far out: Hasselmann's base has the right correlations and beats
    the climate at short leads; at long leads both are the climate; the flow, told the state, knows where the spread
    is large (the base's spread is the same everywhere)."""
    rng = np.random.default_rng(1)
    n, a = 12000, 0.9
    z = np.zeros((n, 2))
    for i in range(1, n):
        z[i] = a * z[i - 1] + np.sqrt(1.0 - a**2) * (0.4 + 0.8 * np.abs(z[i - 1])) * rng.normal(size=2)
    z = (z - z.mean(0)) / z.std(0)
    fc = liouville.Forecast(z, leads=16, learn=(1, 9000), key=jax.random.key(0), hidden=(64, 64))
    assert np.allclose(fc.r[1], np.corrcoef(z[1:9000, 0], z[:8999, 0])[0, 1], atol=0.02) and float(fc.r[16].max()) < 0.4
    fc.fit(jax.random.key(1), steps=3000, check=1000)
    v = fc.verify(jax.random.key(2), 9000, n, leads=(1, 16), every=5, members=32)
    assert v["crps_base"][0] < 0.8 * v["crps_climate"][0] and v["crps_base"][1] > 0.9 * v["crps_climate"][1]
    assert v["crps_flow"][0] < v["crps_base"][0] and v["spread_error_corr"][0] > 0.2 and v["info_base"][0] > 5.0 * v["info_base"][1]
    x = np.asarray(fc.sample(jax.random.key(3), np.array([9000, 9001]), np.array([1, 1]), members=16))
    assert x.shape == (2, 16, 2)


def test_one_scale_that_holds_everything_gives_the_plain_reward():
    """The reward by scale with a single scale is the reward with one tube."""
    task = tasks.make("lorenz")
    att = A.build(task.model, task.p_true, jax.random.key(0), horizon=16, n=3000, spinup=300, twins=32)
    env = CorrectionEnv(task.model, task.p_model, EnvConfig(horizon=16), task.terms)
    one = att._replace(band=jnp.ones((1, att.track.shape[1])), growth_b=att.growth[None], e_inf_b=att.e_inf[None])
    run = lambda a_: jax.jit(lambda k: env.rollout(lambda p, o: p, jnp.zeros(env.act_dim), k, a_))(jax.random.key(5))  # noqa: E731
    (tr0, info0, ret0), (tr1, info1, ret1) = run(att), run(one)
    assert float(ret0) == pytest.approx(float(ret1), rel=1e-5) and np.allclose(np.asarray(tr0["obs"]), np.asarray(tr1["obs"]))
    assert np.allclose(np.asarray(info1["err_b"][:, 0]), np.asarray(info0["err"]), rtol=1e-4)


def test_unpack_gives_back_features_of_very_different_sizes():
    """A block with an amount of the order 100 next to a flow of the order 1e-4 (the energy cycle of a reanalysis):
    whitened and brought back, both are the numbers that went in."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal((400, 3))
    feats = np.stack([300.0 + 10.0 * base[:, 0], 2e-4 + 4e-5 * (0.6 * base[:, 0] + 0.8 * base[:, 1]), 0.2 + 0.05 * base[:, 2]], -1).astype(np.float32)
    mu, white = A._whitening(jnp.asarray(feats))
    att = A.Attractor(*([None] * 13))._replace(ema={"energy": jnp.asarray(feats)}, mu={"energy": mu}, white={"energy": white})
    z, slices = flow.pack(att)
    back = np.asarray(flow.unpack(att, z, slices)["energy"])
    assert np.abs(back / feats - 1.0).max() < 1e-3
