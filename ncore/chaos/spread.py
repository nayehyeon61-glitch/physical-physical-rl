"""The same work on all the cores, or all the devices, there are.

The fields of the core are small (64 x 32 points, 8 layers), and one program keeps little more than one core of a processor busy with them,
however many it has. With

    CORES=4 python scripts/chaos/find_equation.py ..

``spread`` shares the episodes out among four threads that run the same compiled function side by side; the attractor and the learnt
physics are in memory once. (Every core told to be a device, ``--xla_force_host_platform_device_count``, is as fast, but every device
then holds its own copy: 8 GB for four.) On a machine with several GPUs the episodes go to all of them.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np


def parts() -> int:
    """In how many parts the work is done side by side."""
    n = jax.local_device_count()
    return n if n > 1 else max(1, int(os.environ.get("CORES", "1")))


def spread(f):
    """``f(*args)``, which works along the first axis of its arguments and gives back trees with that axis, compiled; every core or
    device takes its part of the axis (the last parts are filled up with the first rows, which are cut off again)."""
    n = parts()
    if n == 1:
        return jax.jit(f)
    many = jax.local_device_count() > 1
    g = jax.pmap(f) if many else jax.jit(f)

    def run(*args):
        N = jax.tree.leaves(args[0])[0].shape[0]
        m = -(-N // n)
        rows = np.arange(n * m) % N
        if many:
            out = g(*(jax.tree.map(lambda v: v[rows].reshape((n, m) + v.shape[1:]), a) for a in args))
            return jax.tree.map(lambda v: jnp.asarray(v.reshape((n * m,) + v.shape[2:])[:N]), jax.device_get(out))  # from all the devices to one
        part = lambda i: tuple(jax.tree.map(lambda v: v[rows[i * m:(i + 1) * m]], a) for a in args)  # noqa: E731
        todo = [part(i) for i in range(n)]
        first = jax.block_until_ready(g(*todo[0])) if not run.warm else None  # one thread compiles it
        with ThreadPoolExecutor(n) as pool:
            work = [None if first is not None and i == 0 else pool.submit(lambda q: jax.block_until_ready(g(*q)), todo[i]) for i in range(n)]
            out = [first if w is None else w.result() for w in work]
        run.warm = True
        return jax.tree.map(lambda *v: jnp.concatenate(v)[:N], *out)

    run.warm = False
    return run
