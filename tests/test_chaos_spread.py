import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np

from ncore.chaos.spread import spread

WORK = """
import jax, jax.numpy as jnp, numpy as np
from ncore.chaos.spread import spread
assert jax.local_device_count() == 4
f = spread(lambda k, i: {"x": jax.vmap(lambda a, b: jax.random.normal(a, (3,)) + b)(k, i), "i": i})
for n in (3, 4, 10):
    k, i = jax.random.split(jax.random.key(1), n), jnp.arange(n)
    out = f(k, i)
    assert (np.asarray(out["i"]) == np.arange(n)).all(), out["i"]
    np.testing.assert_allclose(out["x"], jax.vmap(lambda a, b: jax.random.normal(a, (3,)) + b)(k, i), rtol=1e-6)
print("same")
"""


def test_the_work_shared_among_devices_is_the_same_work():
    x = jnp.arange(5.0)
    np.testing.assert_allclose(spread(lambda v: 2 * v)(x), 2 * x)  # one device: compiled and no more
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-c", WORK], env=env, capture_output=True, text=True, timeout=120)
    assert "same" in r.stdout, r.stderr[-2000:]
