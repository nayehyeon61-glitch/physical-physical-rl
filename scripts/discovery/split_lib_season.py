"""Conditions for the equation (12-24, the user): one common primitive equation and, per condition, its own correction; the condition is read again at every step.
Seven splits of three smooth classes, each a partition of unity: sunlight (clock), latitude, stability, wind speed, humidity, |vorticity|, vertical motion. Exec'd on top of the head of rl_eq.py.
12-27, the eighth: season = the day's mean sunlight, known from latitude and date alone: a slow forcing from outside (runs/memory: another year's past explains as much as the true one)."""
SPLIT = ["sun", "lat", "stab", "speed", "q", "vort", "omega", "season"]; NS = 8; CLS = {"sun": ("night", "low sun", "high sun"), "lat": ("south", "tropics", "north"), "stab": ("weakly stable", "mid", "very stable"), "speed": ("calm", "mid", "strong wind"),
         "q": ("dry", "mid", "moist"), "vort": ("weak vorticity", "mid", "strong vorticity"), "omega": ("rising", "still", "sinking"), "season": ("little sun (winter side)", "mid", "much sun (summer side)")}; CUTS = "runs/split/cuts.npz"
T1, T2 = 0.233, 0.315
LONR = jnp.asarray(np.arange(128) * 2 * np.pi / 128, jnp.float32)[:, None]; LATR = jnp.asarray(np.radians(np.asarray(R.lat)), jnp.float32)[None]


def mu_sun(doy, hour): dec = -.4091 * jnp.cos(2 * jnp.pi * (doy + hour / 24 + 9) / 365.25); return jnp.sin(LATR) * jnp.sin(dec) + jnp.cos(LATR) * jnp.cos(dec) * jnp.cos(LONR + (hour - 12) * jnp.pi / 12)


def soft(x, c1, c2, s): lo, hi = jax.nn.sigmoid((c1 - x) / s), jax.nn.sigmoid((x - c2) / s); return jnp.stack([lo, jnp.maximum(1 - lo - hi, 0), hi])


def condvars(s, m): c = R._flow_ctx(s, R._features(s, 0., 0.)); return jnp.stack([m[7], m[5], m[1], m[6], c["omega_p"]])


def members(x, sun, cuts):  # x [5, L, lon, lat] the state's condition variables, sun [6, lon, lat]: sunlight now, the season -> [24, L, lon, lat]
    f = lambda a: jnp.broadcast_to(a[:, None], (3, L, 128, 64)); g = lambda i: soft(x[i], cuts[0, i][:, None, None], cuts[1, i][:, None, None], .15 * (cuts[1, i] - cuts[0, i])[:, None, None])  # noqa: E731
    return jnp.concatenate([f(sun[:3]), f(jnp.broadcast_to(soft(jnp.degrees(LATR), -25., 25., 4.), (3, 128, 64)))] + [g(i) for i in range(5)] + [f(sun[3:])])


def season(doy):  # the day's mean of the sun's height, 0-.55; classes of a third of the globe each over the year
    dec = -.4091 * jnp.cos(2 * jnp.pi * (doy + 9.5) / 365.25); h = jnp.arccos(jnp.clip(-jnp.tan(LATR) * jnp.tan(dec), -1, 1)); return jnp.broadcast_to(soft((h * jnp.sin(LATR) * jnp.sin(dec) + jnp.cos(LATR) * jnp.cos(dec) * jnp.sin(h)) / jnp.pi, T1, T2, .02), (3, 128, 64))


sun_now = lambda doy, hour: jnp.concatenate([soft(mu_sun(doy, hour), .05, .5, .04), season(doy)])  # noqa: E731
sun_6h = lambda doy, hour: jnp.mean(jnp.stack([sun_now(doy, hour + .5 * k) for k in range(13)]), 0)  # noqa: E731
