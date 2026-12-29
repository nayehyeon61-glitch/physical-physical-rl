import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from ncore.chaos.spread import spread

WORK = """
import jax, jax.numpy as jnp, numpy as np
from ncore.chaos.spread import parts, spread
assert parts() == 4
one = lambda a, b: jax.random.normal(a, (3,)) + b
f = spread(lambda k, i, x: {"x": x + jax.vmap(one)(k, i), "i": i})
for n in (3, 4, 10):
    k, i, x, y = jax.random.split(jax.random.key(1), n), jnp.arange(n), jnp.zeros((n, 3)), np.zeros((n, 3))
    for _ in range(2):  # what comes out can go in again
        out = f(k, i, x)
        x, y = out["x"], y + np.asarray(jax.vmap(one)(k, i))
    assert (np.asarray(out["i"]) == np.arange(n)).all(), out["i"]
    np.testing.assert_allclose(x, y, rtol=1e-6)
print("same")
"""


@pytest.mark.parametrize("how", [dict(CORES="4"), dict(XLA_FLAGS="--xla_force_host_platform_device_count=4")])
def test_the_work_shared_among_cores_is_the_same_work(how):
    x = jnp.arange(5.0)
    np.testing.assert_allclose(spread(lambda v: 2 * v)(x), 2 * x)  # one core: compiled and no more
    r = subprocess.run([sys.executable, "-c", WORK], env=dict(os.environ, JAX_PLATFORMS="cpu", **how), capture_output=True, text=True, timeout=120)
    assert "same" in r.stdout, r.stderr[-2000:]
