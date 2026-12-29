"""The same work on all the devices there are.

The fields of the core are small (64 x 32 points, 8 layers), and one program keeps one or two cores of a processor busy with them,
however many it has. Told that every core is a device,

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python scripts/chaos/find_equation.py ..

``spread`` shares the episodes out among them. On a machine with several GPUs it does the same without the flag.
"""
from __future__ import annotations

import jax
import numpy as np


def spread(f):
    """``f(*args)``, which works along the first axis of its arguments and gives back trees with that axis, compiled; with several
    devices every one takes its part of the axis (the last parts are filled up with the first rows, which are cut off again)."""
    n = jax.local_device_count()
    if n == 1:
        return jax.jit(f)
    g = jax.pmap(f)

    def run(*args):
        N = jax.tree.leaves(args[0])[0].shape[0]
        m = -(-N // n)
        rows = np.arange(n * m) % N
        out = g(*(jax.tree.map(lambda v: v[rows].reshape((n, m) + v.shape[1:]), a) for a in args))
        return jax.tree.map(lambda v: v.reshape((n * m,) + v.shape[2:])[:N], out)

    return run
