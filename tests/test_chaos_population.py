"""Actors that together are one ensemble, and the attractor that leads them (``ncore.chaos.population``)."""
import numpy as np

from ncore.chaos import population as P

NAMES = ("z:die.8", "z:birth.4", "z:own.physics", "z:own.chaos")


def day(true, n=40, D=90, J=4, F=8, V=4, seed=0):
    """A world whose days are made of the strengths ``true``: waves lose a share of themselves that grows with their number, new ones are born, and the
    versions of the physics differ in the first third, where nothing is born."""
    rng, scale = np.random.default_rng(seed), np.repeat([0, 1, 2], D // 3)
    x = rng.normal(size=(n, D))
    dies, size = -x * np.array([0.0, 0.3, 1.0])[scale], np.array([0.0, 1.0, 1.0])[scale]
    birth, physics = rng.normal(size=(n, J, D)) * size, rng.normal(size=(n, V, D)) * np.array([1.0, 0.2, 0.0])[scale]
    g = rng.normal(size=(n, F, V))
    own = np.einsum("nfv,nvd->nfd", (g - g.mean(-1, keepdims=True)) / np.sqrt(V - 1), physics)
    eps = np.exp(true[3] * rng.normal(size=(n, F, 1)) - 0.5 * true[3] ** 2)
    drawn = true[0] * eps * dies[:, None] + true[1] * np.sqrt(eps) * rng.normal(size=(n, F, D)) * size + true[2] * own
    a = np.concatenate([dies[:, None], birth, physics, drawn], 1)
    gram = np.stack([np.einsum("nbd,ncd->nbc", a[..., scale == q], a[..., scale == q]) for q in range(3)], 1)
    return P.Day(gram.astype(np.float32), np.array([0] + [1] * J + [-2] * V + [-1] * F), np.r_[0, np.arange(J), np.arange(V), np.arange(F)])


def test_the_guide_leads_to_what_a_day_of_the_attractor_is_made_of():
    true = np.array([0.5, 0.7, 0.8, 0.3])
    guide = P.Guide(day(true), range(4), NAMES)
    begun = np.log([0.15, 1.5, 0.3, 0.2])
    end = guide.follow(begun)
    np.testing.assert_allclose(np.exp(end)[:3], true[:3], rtol=0.2)
    assert float(guide.excess(end).mean()) < 0.03 < 0.15 < float(guide.excess(begun).mean())  # as good as the attractor's own draws
    near = guide.follow(begun, reach=0.25)
    assert np.abs(near - begun).max() <= 0.25 + 1e-9 and ((near - begun) * (end - begun))[:3].min() > 0.0


class Leads:
    """A guide that points to a place."""
    def __init__(self, to):
        self.to = np.asarray(to)

    def follow(self, v, reach=np.inf):
        return np.clip(self.to, v - reach, v + reach)


def test_the_better_twins_find_the_strengths_and_a_good_guide_is_faster():
    """Actors whose reward is the weather of their start and member and a little of what their strengths are."""
    best, on, coeffs = np.log([0.5, 2.0]), [0, 2], np.array([0.1, 0.0, 6.0])

    def world(seed):
        rng = np.random.default_rng(seed)

        def run(c, keys, starts):
            v = np.log(c[..., on])
            weather = rng.normal(size=(1,) + c.shape[1:3]) * 2.0
            w = -((v - best) ** 2).sum(-1) + weather + 0.3 * rng.normal(size=v.shape[:3])
            return w, w.mean(-1), w.mean(-1)
        return run

    def off(**kw):
        c, record = P.learn(world(1), coeffs, on, np.arange(50), np.random.default_rng(2), 12, 8, 4, **kw)
        assert c[1] == 0.0 and len(record) == 12
        return [np.abs(np.log(r["strengths"]) - best).max() for r in record], c

    alone, c = off()
    assert np.abs(np.log(c[on]) - best).max() < 0.3
    led, c = off(guide=Leads(best + 0.1))
    assert led[2] < 0.35 < alone[2] and np.abs(np.log(c[on]) - best).max() < 0.3
    misled, c = off(guide=Leads(best + 3.0))  # a guide that leads away is not followed
    assert np.abs(np.log(c[on]) - best).max() < 0.35


def test_every_part_of_the_reward_has_a_vote():
    """Two parts that see one strength each, the one in units a thousand times those of the other: both strengths are found."""
    best, on, coeffs, rng = np.log([0.5, 2.0]), [0, 1], np.array([0.2, 4.0]), np.random.default_rng(3)

    def run(c, keys, starts):
        w = (-((np.log(c[..., on]) - best) ** 2) + 0.1 * rng.normal(size=c.shape)) * np.array([1e3, 1.0])
        return w, w.mean((-1, -2)), w.mean((-1, -2))

    c, record = P.learn(run, coeffs, on, np.arange(50), np.random.default_rng(2), 14, 12, 4)
    assert np.abs(np.log(c) - best).max() < 0.3
    assert np.shape(record[0]["sure"]) == (2, 2)
