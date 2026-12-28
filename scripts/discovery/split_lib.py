"""Conditions for the equation (12-24, the user): one common primitive equation and, per condition, its own correction; the condition is read again at every step.
Seven splits of three smooth classes, each a partition of unity: sunlight (clock), latitude, stability, wind speed, humidity, |vorticity|, vertical motion. Exec'd on top of the head of rl_eq.py."""
SPLIT = ["sun", "lat", "stab", "speed", "q", "vort", "omega"]; NS = 7; CLS = {"sun": ("night", "low sun", "high sun"), "lat": ("south", "tropics", "north"), "stab": ("weakly stable", "mid", "very stable"), "speed": ("calm", "mid", "strong wind"),
         "q": ("dry", "mid", "moist"), "vort": ("weak vorticity", "mid", "strong vorticity"), "omega": ("rising", "still", "sinking")}; CUTS = "runs/split/cuts.npz"
LONR = jnp.asarray(np.arange(128) * 2 * np.pi / 128, jnp.float32)[:, None]; LATR = jnp.asarray(np.radians(np.asarray(R.lat)), jnp.float32)[None]


def mu_sun(doy, hour): dec = -.4091 * jnp.cos(2 * jnp.pi * (doy + hour / 24 + 9) / 365.25); return jnp.sin(LATR) * jnp.sin(dec) + jnp.cos(LATR) * jnp.cos(dec) * jnp.cos(LONR + (hour - 12) * jnp.pi / 12)


def soft(x, c1, c2, s): lo, hi = jax.nn.sigmoid((c1 - x) / s), jax.nn.sigmoid((x - c2) / s); return jnp.stack([lo, jnp.maximum(1 - lo - hi, 0), hi])


def condvars(s, m): c = R._flow_ctx(s, R._features(s, 0., 0.)); return jnp.stack([m[7], m[5], m[1], m[6], c["omega_p"]])


def members(x, sun, cuts):  # x [5, L, lon, lat] the state's condition variables, sun [3, lon, lat] -> [21, L, lon, lat]
    f = lambda a: jnp.broadcast_to(a[:, None], (3, L, 128, 64)); g = lambda i: soft(x[i], cuts[0, i][:, None, None], cuts[1, i][:, None, None], .15 * (cuts[1, i] - cuts[0, i])[:, None, None])  # noqa: E731
    return jnp.concatenate([f(sun), f(jnp.broadcast_to(soft(jnp.degrees(LATR), -25., 25., 4.), (3, 128, 64)))] + [g(i) for i in range(5)])


sun_now = lambda doy, hour: soft(mu_sun(doy, hour), .05, .5, .04)  # noqa: E731
sun_6h = lambda doy, hour: jnp.mean(jnp.stack([sun_now(doy, hour + .5 * k) for k in range(13)]), 0)  # noqa: E731
