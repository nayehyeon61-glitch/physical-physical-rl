"""Edit Flow: the alignment is a valid edit script, and the flow learns to edit sequences into the ones it was shown."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

from ncore.chaos import editflow as ef  # noqa: E402


def test_alignment_is_an_edit_script():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x0, x1 = (list(rng.integers(0, 5, rng.integers(0, 7))) for _ in range(2))
        z0, z1 = ef.align(x0, x1, 14)
        assert [v for v in z0 if v != ef.BLANK] == x0 and [v for v in z1 if v != ef.BLANK] == x1
        assert not np.any((z0 == ef.BLANK) & (z1 == ef.BLANK) & (np.arange(14) < max(len(x0), len(x1))))
    z0, z1 = ef.align([1, 2, 3], [1, 3], 6)
    assert int(((z0 != z1)).sum()) == 1  # one deletion


def test_encode_decode_and_edits():
    flow = ef.EditFlow(vocab=6, max_len=5)
    x = ef.encode(flow.model, [3, 1, 4])
    assert x.tolist() == [6, 3, 1, 4, 7, 7] and ef.decode(flow.model, x) == [3, 1, 4]
    # with no time to act nothing is edited
    same = ef.euler_step(flow.model, flow.params, jax.numpy.asarray(x), 0.5, 0.0, jax.numpy.zeros(3), jax.random.key(0))
    assert same.tolist() == x.tolist()


def test_flow_learns_the_edits():
    """Pairs (any short sequence -> the same with token 5 put in and token 0 taken out): the flow does that to new ones."""
    rng = np.random.default_rng(1)
    flow = ef.EditFlow(vocab=6, max_len=6, key=jax.random.key(0))

    def better(x):
        return sorted(set(v for v in x if v != 0) | {5})

    for _ in range(300):
        x0 = sorted(set(rng.integers(0, 5, rng.integers(1, 4)).tolist()))
        flow.add(x0, better(x0))
    losses = flow.train(400, jax.random.key(1))
    assert np.mean(losses[-20:]) < np.mean(losses[:20])
    parents = [sorted(set(rng.integers(0, 5, rng.integers(1, 4)).tolist())) for _ in range(64)]
    children = flow.propose(parents, jax.random.key(2))
    hit = np.mean([sorted(c) == better(p) for p, c in zip(parents, children)])
    assert hit > 0.7, hit
