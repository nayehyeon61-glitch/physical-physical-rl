"""The reanalysis as the truth: the reader, the reward's physics on pressure levels and the attractor made from data.
Synthetic fields and a store on the disk: no network."""
import datetime as dt
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ncore.chaos import attractor as A  # noqa: E402
from ncore.chaos import era5, plane  # noqa: E402

LEVEL = np.array([200.0, 300.0, 500.0, 700.0, 850.0, 1000.0]) * 100.0
NLON, NLAT = 64, 32
LAT = np.radians(-90.0 + 180.0 / NLAT * (np.arange(NLAT) + 0.5))
LON = 2.0 * np.pi * np.arange(NLON) / NLON
ENV = np.exp(-(((LAT - np.radians(45.0)) / np.radians(12.0)) ** 2))  # a wave train around 45 N


def state(m=7, heat_flux=1.0, rising_warm=1.0, shift=0.0, tilt=0.0, amp=10.0):
    """A zonal flow with a jet, a temperature that falls to the poles and one wave of zonal wavenumber ``m`` around
    45 N. ``heat_flux``: the wave's warm air goes poleward; ``rising_warm``: it rises; ``shift``: the wave is moved to
    the east by this angle (radians of longitude); ``tilt``: the upper half's wave is this phase to the west."""
    lam = LON[:, None] - shift
    upper = (LEVEL < 5.0e4)[:, None, None]
    phase = m * lam + tilt * upper
    T0 = 288.0 * (LEVEL / 1.0e5) ** 0.19
    T = T0[:, None, None] - 30.0 * np.sin(LAT) ** 2 + heat_flux * 3.0 * np.cos(phase) * ENV
    v = amp * np.cos(phase) * ENV
    u = 20.0 * np.exp(-(((LAT - np.radians(60.0)) / np.radians(15.0)) ** 2)) * np.ones((len(LEVEL), NLON, 1)) + 5.0 * np.cos(phase) * ENV
    w = -rising_warm * 0.1 * np.cos(phase) * ENV * np.ones((len(LEVEL), 1, 1))
    return {k: jnp.asarray(x, jnp.float32) for k, x in dict(u=u, v=v, T=T, w=w).items()}


@pytest.fixture(scope="module")
def globe():
    return era5.Globe(LEVEL, LAT, NLON)


def test_the_energy_cycle_runs_forward_in_a_growing_wave(globe):
    """Warm air that goes poleward and rises, and a momentum flux into the jet: A_Z -> A_E -> K_E -> K_Z."""
    e = {k: float(v) for k, v in globe.energy_cycle(state()).items()}
    assert min(e["E_ZA"], e["E_EA"], e["E_EK"], e["E_ZK"]) > 0
    assert e["C_ZA_EA"] > 0 and e["C_EA_EK"] > 0 and e["C_EK_ZK"] > 0
    back = {k: float(v) for k, v in globe.energy_cycle(state(heat_flux=-1.0)).items()}
    assert back["C_ZA_EA"] < 0 and back["C_EA_EK"] < 0  # cold air poleward and rising: the eddies give back
    b = globe.blocks(state())
    assert [int(v.shape[0]) for v in (b["energy"], b["geometry"], b["wave"], b["entropy"])] == [10, 13, 6, 3]
    conv_bt, conv_bc = np.asarray(b["geometry"][:2]), np.asarray(b["geometry"][6:8])
    assert conv_bc[1] > 0 and abs(conv_bc[0]) < 1e-3 * conv_bc[1]  # wavenumber 7 is a cyclone wave, not a long one
    assert conv_bt[1] < 0  # the eddies lose to the jet
    flat = globe.blocks(state(rising_warm=0.0))  # without a vertical heat flux the conversion is the horizontal transfer alone
    assert float(flat["energy"][plane.ENERGY_KEYS.index("C_ZA_EA")]) == pytest.approx(float(flat["geometry"][6:8].sum()), rel=0.01)


def test_the_energy_cycle_does_not_ask_the_top_layer_for_its_vertical_motion(globe):
    """The air of the highest layer may rise and sink as it will: the reading does not know it, and no conversion changes. One layer lower it counts."""
    now, prev = state(), state(shift=0.1)
    cold = np.asarray(now["T"] - now["T"].mean(-2, keepdims=True))  # what rises there is cold: the sign of waves that come from below
    top, next_ = ({**now, "w": now["w"] + jnp.asarray(0.05 * cold * (np.arange(len(LEVEL)) == i)[:, None, None], jnp.float32)} for i in (0, 1))
    a, b, c = (globe.energy_cycle(f, prev) for f in (now, top, next_))
    for k in a:
        assert float(b[k]) == pytest.approx(float(a[k]), rel=1e-5, abs=1e-12)
    assert float(c["C_EA_EK"]) < float(a["C_EA_EK"])


def test_phase_speed_and_the_lean_with_height(globe):
    c = 0.1  # radians of longitude per day to the east
    for m in (2, 4, 6):
        b = globe.blocks(state(m=m, shift=c), state(m=m), 1.0)
        assert float(b["wave"][m - 1]) == pytest.approx(c, rel=0.02)
        assert float(globe.blocks(state(m=m, shift=-c), state(m=m), 1.0)["wave"][m - 1]) == pytest.approx(-c, rel=0.02)
    west = globe.blocks(state(m=7, tilt=0.5))["geometry"][8:10]  # sin of the phase by which the upper wave is to the west
    assert float(west[1]) == pytest.approx(np.sin(0.5), abs=0.02)
    assert float(globe.blocks(state(m=7, tilt=-0.5))["geometry"][9]) == pytest.approx(-np.sin(0.5), abs=0.02)


def test_the_standing_wave_against_the_mountains():
    """A wave of the stream function with its ridge over the mountain has the correlation 1; moved, the cosine and the
    sine of the phase."""
    m = 2
    h = 1000.0 * np.cos(m * LON[:, None]) * ENV
    g = era5.Globe(LEVEL, LAT, NLON, orography=h)
    for theta in (0.0, 0.7, -1.2):
        f = state()
        f["v"] = jnp.asarray(-10.0 * np.sin(m * LON[:, None] + theta) * ENV * np.ones((len(LEVEL), 1, 1)), jnp.float32)  # psi ~ cos(m x + theta)
        f["ps"] = jnp.full((NLON, NLAT), 1.0e5, jnp.float32)
        corr, quad = np.asarray(g.blocks(f)["geometry"][11:13])
        assert corr == pytest.approx(np.cos(theta), abs=0.03) and quad == pytest.approx(np.sin(theta), abs=0.03)


def test_heating_from_the_state_and_the_ground(globe):
    """At rest the heating is the warming; where the warm places are warmed the zonal available energy is generated and
    entropy is taken out. Levels below the ground do not count."""
    rest = {k: 0.0 * v for k, v in state().items()}
    rest["T"] = state(amp=0.0, heat_flux=0.0)["T"]
    warm = rest["T"] - (rest["T"] * globe.w_lat).sum(-1, keepdims=True)  # > 0 in the tropics
    prev = {**rest, "T": rest["T"] - 0.5 * warm / 30.0}  # a day earlier the contrast was smaller
    q = np.asarray(globe.heating(rest, prev, 1.0))
    assert q.shape == (len(LEVEL), NLAT) and np.allclose(q, np.asarray(0.5 * warm.mean(-2) / 30.0 / 86400.0), rtol=1e-3, atol=1e-9)
    e = globe.energy_cycle(rest, prev, 1.0)
    assert float(e["G_ZA"]) > 0 and float(e["S_HEAT"]) > 0
    cooled = globe.energy_cycle(rest, {**rest, "T": rest["T"] + 0.5 * warm / 30.0}, 1.0)
    assert float(cooled["G_ZA"]) < 0 and float(cooled["S_HEAT"]) < 0
    high = {**state(), "ps": jnp.where(jnp.asarray(LAT)[None, :] > 1.2, 6.0e4, 1.0e5) * jnp.ones((NLON, 1))}  # a plateau around the pole
    above = np.asarray(globe.above(high))
    assert above.shape == (len(LEVEL), NLAT) and above[-1, -1] == 0.0 and above[2, -1] == 1.0 and above[-1, 0] == 0.0 and above[-2, 0] == 1.0
    assert float(globe.energy_cycle(high)["E_EK"]) <= float(globe.energy_cycle(state())["E_EK"])


def test_store_reads_a_zarr_directory(tmp_path):
    t, chunk = 16, 8  # six-hourly, four days
    u = np.arange(t * 2 * 4 * 3, dtype="<f4").reshape(t, 2, 4, 3)
    meta = {"level/.zarray": dict(shape=[2], chunks=[2], dtype="<i8", compressor=None), "latitude/.zarray": dict(shape=[3], chunks=[3], dtype="<f8", compressor=None),
            "longitude/.zarray": dict(shape=[4], chunks=[4], dtype="<f8", compressor=None), "time/.zattrs": dict(units="hours since 1959-01-01"),
            "u/.zarray": dict(shape=[t, 2, 4, 3], chunks=[chunk, 2, 4, 3], dtype="<f4", compressor=None),
            "zs/.zarray": dict(shape=[4, 3], chunks=[4, 3], dtype="<f4", compressor=None)}
    (tmp_path / ".zmetadata").write_text(json.dumps({"metadata": meta}))
    for name, x in (("level", np.array([500, 850], "<i8")), ("latitude", np.array([-60.0, 0.0, 60.0])), ("longitude", np.array([0.0, 90.0, 180.0, 270.0]))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "0").write_bytes(x.tobytes())
    (tmp_path / "u").mkdir()
    (tmp_path / "zs").mkdir()
    for c in range(t // chunk):
        (tmp_path / "u" / f"{c}.0.0.0").write_bytes(u[c * chunk:(c + 1) * chunk].tobytes())
    (tmp_path / "zs" / "0.0").write_bytes(np.ones((4, 3), "<f4").tobytes())
    s = era5.Store(str(tmp_path))
    assert np.allclose(s.level, [5.0e4, 8.5e4]) and np.allclose(np.degrees(s.lat), [-60.0, 0.0, 60.0])
    assert s.index(dt.date(1959, 1, 2)) == 4
    assert np.array_equal(s.read("u", dt.date(1959, 1, 2), 2), u[[4, 8]])  # 00 UTC of the second and the third day
    assert np.array_equal(s.read("u", dt.date(1959, 1, 1), 1, every_hours=6), u[:4])
    assert s.read("zs", dt.date(1959, 1, 1), 1).shape == (4, 3)


def test_data_with_another_interval_are_refused(tmp_path):
    """The task's step, the heating and the attractor's days take one state a day."""
    from ncore.chaos.models import earth
    for name in ("u", "v", "T", "w", "ps", "zs"):
        np.save(tmp_path / (name + ".npy"), np.zeros(4, np.float32))
    json.dump({"start": "2010-01-01", "days": 1, "every_hours": 6}, open(tmp_path / "meta.json", "w"))
    with pytest.raises(ValueError, match="every 6 hours"):
        earth.load(str(tmp_path))
    fields, meta = earth.load(str(tmp_path), None)
    assert meta["every_hours"] == 6 and fields["u"].shape == (4,)


def test_the_attractor_of_a_data_series():
    """Features with a march of the seasons and weather on top: the offset takes the seasons, fresh days of the truth
    are inside the region and a day far from all others is not; the tube grows from the first error to the size of the
    attractor."""
    rng = np.random.default_rng(0)
    n, dims = 6 * 365, dict(energy=10, geometry=13, wave=6, entropy=3)
    doy = era5.day_of_year(dt.date(2001, 1, 1), n)
    assert doy[0] == 0 and doy.max() == 364
    season = np.cos(2 * np.pi * doy / 365.0)[:, None]

    def weather(d):  # red noise with a memory of a few days
        x = np.zeros((n, d))
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + rng.normal(size=d)
        return x

    feats = {b: 5.0 * season * (1 + np.arange(d)) + weather(d) for b, d in dims.items()}
    fields = [weather(12).reshape(n, 4, 3) + 3.0 * season[:, :, None], weather(12).reshape(n, 4, 3)]
    att, rep = era5.attractor_from(feats, fields, doy, np.full(3, 1 / 3), horizon=12, ema_steps=4, eps=0.05)
    assert att.track.shape == (n, 24) and att.context.shape == (n, 2) and rep["track_sd"].shape == (2,)
    clim = np.asarray(att.offset["energy"][:, 0])
    assert np.corrcoef(clim, season[:, 0])[0, 1] > 0.99 and abs(clim).max() == pytest.approx(5.0, rel=0.1)
    g = np.asarray(att.growth)
    assert g[0] == pytest.approx(0.05 * float(att.e_inf), rel=1e-3) and np.all(np.diff(g) > 0) and g[-1] <= float(att.e_inf)
    assert rep["rate"] > 0
    inside = [float(A.region(att, "energy", att.ema["energy"][i])[0]) for i in range(n - 300, n, 10)]
    assert np.mean(inside) > 0.85
    assert float(A.region(att, "energy", att.ema["energy"][-1] + 6.0)[0]) < 0.2
