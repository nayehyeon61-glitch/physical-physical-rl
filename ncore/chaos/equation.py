"""The equation of the chaos effect: what the eddies that a model does not follow do to the flow that it does.

    dx/dt = P(x) + sum_k c_k T_k(x, s)          P: the given equations (Navier-Stokes in a box, the primitive equations)
    ds/dt = (x - s) / tau                       s: the slow flow, what is left of the past; f = x - s: the fast eddies

The terms T_k are written with a small vocabulary (``Term``), the same in the box of stage 1 and on the globe of stage 2,
and every coefficient is a number without units: lengths are measured with the smallest scale the grid resolves, Delta,
and times with the rate S at which the flow strains itself. So an equation found in the box can be carried to the globe.

    grad2[ab]    -div( Delta^2 / 12  d_k u_a  d_k q_b )            the stress of the unresolved eddies, first order of its
                 expansion in the filter's width (Leonard 1974; Clark et al. 1979), of the parts a and b of the flow
    grad4        -div( Delta^4 / 288  d_kl u  d_kl q )             the second order, which carries the transfer of energy
                 between the scales that the first lacks (Jakhar, Guan & Hassanzadeh 2025)
    front         -div( Delta^2 / 12  S-  grad q )                 the part of grad2 that works only where the flow draws the air together (S-: the
                 strain with its negative eigenvalues alone), and only across the front that this makes: there gradients steepen until
                 the grid no longer holds them. Along the front and where the flow spreads it does nothing, so the variance of q never
                 grows by it, which is the entropy condition of a shock (Evans, ch. 3.4 and 11.4; Balarac et al. 2012)
    visc.R[b]     div( Delta^2 R  grad q_b )                       eddy viscosity with the rate R
    hyper.R      -lap( Delta^4 / pi^2 R  lap q )                   the same for the smallest scales (at k_c as strong as visc.R)
    adv[ab]      -u_a . grad q_b                                   more (or less) of an interaction that P has already
    fric[a]      -S q_a                                            friction on a part of the flow
    renew.p      each wavenumber k forgets a share of itself, at the rate R_k (k / k_c)^p with R_k the turnover rate of its eddies,
                 and a random eddy of the same energy comes in its place: damping and noise as a pair (the
                 fluctuation-dissipation relation), which leaves the attractor's energy as it is
    die.p        the renewal's two halves as terms of their own, for what dies and what is born need not be as much: the travelling
    birth.p      eddies forget a share of themselves at the rate c R_k (k / k_c)^p and nothing comes in its place (``GlobeOps.fade``);
                 whole waves are born and none dies for it, and how much is born hardly grows with what is alive (``GlobeOps.bear``);
                 birth.all: the same share at every wavenumber, at the rate of the fastest eddies
                 birth.mean: what new waves do to the zonal mean, the flux [v* q~] + [v~ q*] that they make with the living ones, for c steps in a step
                 birth.heat: the latent heat of the rain that falls beside what the state lets one expect (``ncore.chaos.rain``), c times ERA5's; the
                 given equations make rising air and then eddies of it
    born.*       how the whole waves are made that ``birth`` puts into the flow (``FORMS``). They add nothing of their own; without them a
                 newborn wave is a living one with a new phase, the same in all layers, new at every step, as strong as the living ones
    own.*        what every member i of an ensemble has of its own and keeps for the whole of a run (``OWN``): a physics N_i(x) beside the given
                 equations and a strength epsilon_i of all the terms that let eddies die and be born. An ensemble is then not one equation with
                 many random numbers but a draw from a density of equations; the coefficient is how wide that density is
    kick.R        div( Delta^2 / 12 R |grad q| xi ) sqrt(dt / S)   a random stress, strong where the flow strains itself

Parts of the flow: a all of it, s slow, f fast, m the zonal mean, e the eddies. Rates R: ``one`` the domain's rms strain S,
``strain`` the local strain |S| (Smagorinsky 1963), ``leith`` Delta |grad zeta| (Leith 1996), ``fast`` |u_f| / Delta: the speed of the
fast eddies (mixing length). The deterministic terms are linear in their coefficients, so a structure's first strengths
come from a regression on one-step errors (``Fit``); which structure is right is for the reward of many steps to say.

The strength of the random terms need not be a constant. Read along the truth's own path (scripts/chaos/epsilon.py) it sways about
its mean as a random process with a short memory. That is what the dissipation of a turbulent flow does, and the standard
model of it is a log-normal one: its logarithm is an Ornstein-Uhlenbeck process (Pope & Chen 1990). So the terms C have

    epsilon(t) = epsilon exp(sigma eta - sigma^2),   d eta = -eta dt / T + sqrt(2 / T) dW          (``sway`` = (sigma, T))

``WithEquation`` puts the terms under a model. Its state is the pair (x, s); to the environment (``ncore.chaos.env``) it is a model
whose correction terms are the vocabulary and whose action is the vector of coefficients.
"""
from __future__ import annotations

import copy
import os
import pathlib
import time
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ncore.chaos.attractor import root


# how waves are born: the coefficient of born.*, 0 for each being as if the term were not there
FORMS = {"memory": "steps of the environment that the births alike at all scales (birth.all) go on",
         "thin": "by how much these births part from layer to layer: those of two layers are as like as exp(-c |d ln sigma|)",
         "loose": "the share of the temperature's random numbers in them that is its own and not the wind's",
         "lean": "the share of all births that lean against the shear, as growing waves do",
         "hold": "how the attractor holds the births: their energy goes with the power 1 - c of the living waves', in every variable and wavenumber",
         "pace": "epsilon(t): all births are large or small together, as the power c of the rate at which the day's waves turn, rise and sink",
         "even": "the births' energy at a height and a latitude goes with the power 1 - c of the living waves' energy there",
         "free": "waves are born the sooner the less the earth's rotation holds them: the share of the living energy that is born goes with (|sin latitude| + 1/2)^-c",
         "place": "the births' energy along a circle of latitude goes with the power c of the living waves' energy there",
         "rise": "the air that heat hidden below the grid lifts: when a step ends the births alike at all scales (birth.all) have c times the divergence of living waves on top",
         "late": "the share of all births that comes in at the end of a step, when the given equations are done: part of what is new in a day has lived for hours only",
         "bound": "how much of the births' temperature belongs to their wind by the balance of the two: the correlation of the two parts",
         "steep": "epsilon(x, t): the births' energy at a place goes with the power c of the rate at which the flow strains itself there, and its mean stays what it is",
         "drawn": "what is born stands where the flow draws its waves out: the amplitude of a new wave at the angle a from the axis of stretching is 1 + c cos 2a",
         "rife": "epsilon(x, t): the births' energy at a place goes with the power c of the energy of the small waves that are there already, and its mean stays what it is",
         "along": "what is born stands as the small waves that are there already do: the amplitude of a new wave at the angle a from them is 1 + c g cos 2a, with g (0 to 1) how much they agree"}
BOXED = ("rife", "along")  # forms that only stage 1 has: on the globe a day and 5.6 degrees average the place and the axis away
SHARES = ("loose", "lean", "even", "late", "bound", "drawn")  # those that cannot be more than 1
APART = ("mean", "heat")  # births that are no waves: birth.mean, birth.heat
# what the members of an ensemble have of their own: the coefficient of own.*, 0 for all alike
OWN = {"physics": "the members' learnt physics differ by c times as much as those that separate parts of the years teach (``ncore.chaos.wide.Versions``)",
       "chaos": "the members' epsilon_i, one factor on the rate of all that dies and is born, are log-normal with the mean 1 and the spread c of the logarithm"}


class Term(NamedTuple):
    kind: str  # grad2, grad4, front, back, beyond, visc, hyper, adv, fric, die | renew, kick, birth | born, own
    rate: str = ""  # one, strain, leith, fast, or the power of ``renew``, ``birth``, ``die`` and ``back`` (or birth.all, birth.mean, birth.heat), or one of the ``FORMS`` or of ``OWN``
    part: str = "a"  # of the flow; two letters where a wind meets a gradient
    of: str = "z"  # the field whose equation it stands in: z vorticity, T temperature

    @property
    def name(self):
        return f"{self.of}:{self.kind}" + (f".{self.rate}" if self.rate else "") + ("" if self.part in ("a", "aa") or self.kind in ("renew", "birth", "die", "born", "own") else f"[{self.part}]")

    @property
    def random(self):
        return self.kind in ("renew", "kick", "birth")

    @property
    def text(self):
        """The term as it is written on the right-hand side, with ``{c}`` for its coefficient."""
        q = {"z": "ζ", "T": "T"}[self.of]
        if self.kind == "back":
            clock = "" if self.rate == "0" else f"(k_c/k)^{self.rate} "
            return f"+ {{c}}/S [u(J)·∇{q} + u·∇J], J = {clock}(u·∇{q}) beyond k_c"
        if self.kind == "beyond":
            return "+ [P(X + h) − P(X)] within k_c, ∂h/∂t = P(X + h) beyond k_c − 0.7 S (k/k_h)⁸ h" if not self.rate else "with h(0) = waves of the attractor beyond k_c, of which {c} goes on from day to day and √(1 − {c}²) is born anew"
        sub = lambda v, p: v if p == "a" else v + {"s": "ₛ", "f": "′", "m": "̄", "e": "*"}[p]  # noqa: E731
        R = {"one": "S", "strain": "|S|", "leith": "Δ|∇ζ|", "fast": "|u′|/Δ"}.get(self.rate, self.rate)
        a, b = (self.part * 2)[:2] if len(self.part) == 1 else self.part
        if self.kind == "born":
            return {"memory": "| ξ goes on for {c} steps", "thin": "| ξ of two layers alike as exp(−{c} |Δ ln σ|)", "loose": "| {c} of the temperature's ξ its own",
                    "lean": f"| {{c}} of {q}̃* leans against the shear", "hold": "| births as (Eₖ/Ēₖ)^(1−{c})", "pace": "| births as (√(ζ*δ*)/usual)^{c}",
                    "even": "| births as e(σ, φ)^(1−{c})", "free": "| births as (|sin φ| + ½)^(−{c})", "place": "| births as e(λ, φ)^{c}",
                    "rise": "| {c} D of living waves with the births alike at all scales, at every moment",
                    "late": "| {c} of the births at the end of a step", "bound": f"| {q}̃* and T̃* in thermal wind balance to {{c}}", "steep": "| births as (|S(x, t)|/S)^{c}",
                    "drawn": "| births 1 + {c} cos 2(k, stretching axis)", "rife": "| births as (|∇ζ′(x, t)|²)^{c}", "along": "| births 1 + {c} cos 2(k, ∇ζ′)"}[self.rate]
        if self.kind == "own":
            return {"physics": "+ {c} Nᵢ(x)", "chaos": "| εᵢ = exp({c} ηᵢ − {c}²/2)"}[self.rate]
        if self.rate == "heat":
            return "+ {c} (L/c_p) h(σ) √(k R(x)^1.6) ξ"
        if self.rate == "mean":
            return f"− {{c}} ∂ᵧ([v* {q}̃*] + [ṽ* {q}*])"
        return {"front": f"− {{c}} ∇·(Δ²/12 S⁻∇{q})", "grad2": f"− {{c}} ∇·(Δ²/12 ∂ₖ{sub('u', a)} ∂ₖ{sub(q, b)})", "grad4": f"− {{c}} ∇·(Δ⁴/288 ∂ₖₗu ∂ₖₗ{q})",
                "visc": f"+ {{c}} ∇·(Δ² {R} ∇{sub(q, b)})", "hyper": f"− {{c}} ∇²(Δ⁴/π² {R} ∇²{q})", "adv": f"− {{c}} {sub('u', a)}·∇{sub(q, b)}",
                "fric": f"− {{c}} S {sub(q, a)}", "renew": f"− r {q}* + √(2r) |{q}ₖ| ξ,  r = {{c}}² Rₖ (k/k_c)^{self.rate}",
                "die": f"− {{c}} Rₖ (k/k_c)^{self.rate} {q}*",
                "birth": f"+ {{c}} √(2R̄{' max' if self.rate == 'all' else f'ₖ (k/k_c)^{self.rate}'}) (Eₖ/Ēₖ)^((β−1)/2) {q}̃*",
                "kick": f"+ {{c}} ∇·(Δ²/12 {R} |∇{q}| ξ)/√S"}[self.kind]


def vocabulary(of=("z",), second: bool = True, births: bool = False) -> tuple:
    """All the terms for the equations of the fields ``of``. ``second``: also the one with second derivatives of the wind.
    ``births``: also the deaths and the births of whole waves, each without the other (they stand in the equation of the vorticity), how
    the births are made, and what the members of an ensemble have of their own."""
    out = []
    for q in of:
        t = lambda *a: Term(*a, of=q)  # noqa: E731
        out += [t("grad2", "", p) for p in ("aa", "ss", "ff", "fs")] + ([t("grad4", "", "aa")] if second else []) + [t("front", "", "a")]
        out += [] if births else [t("back", p, "a") for p in ("0", "2")]
        out += [t("visc", r, p) for r, p in (("one", "a"), ("strain", "a"), ("leith", "a"), ("fast", "a"), ("fast", "s"), ("strain", "f"))]
        out += [t("hyper", "one", "a"), t("hyper", "strain", "a")]
        out += [t("adv", "", p) for p in ("ff", "fs", "sf")]
        out += [t("fric", "", p) for p in ("m", "e", "s", "f")]
        out += [t("renew", p, "e") for p in ("0", "2", "4", "8")] + [t("kick", "one", "a"), t("kick", "strain", "a")]
    return tuple(out) + ((Term("birth", "all", "e"),) + tuple(Term(kind, p, "e") for kind in ("birth", "die") for p in ("0", "2", "4", "8")) + tuple(Term("born", f, "e") for f in FORMS if f not in BOXED) + tuple(Term("own", f, "a") for f in OWN)
                         + (Term("birth", "mean", "e"), Term("birth", "heat", "a", of="T"), Term("back", "0", "a"), Term("back", "2", "a"), Term("beyond", "", "a"), Term("beyond", "kept", "a")) if births else tuple(Term("born", f, "e") for f in ("steep", "drawn") + BOXED))


def recorded(found: dict) -> dict:
    """``{term: strength}`` of the equation in an ``equation.json``. In the records from before the ``FORMS`` were terms (turns 10 to 18 of the loop) they
    stand among the options of the search, and what the attractor holds was the same in all."""
    law, of = {k: v for k, v in zip(found["terms"], found["strengths"]) if v}, found.get("args", {})
    if any(".birth." in k or ":birth." in k for k in law) and not any(":born." in k for k in found["terms"]):
        old = {"hold": 2.0 / 3.0, "memory": of.get("memory"), "lean": of.get("lean"), "place": of.get("place")}
        if of.get("thin"):  # in scale heights; the temperature had its own numbers
            old.update(thin=1.0 / of["thin"], loose=1.0)
        law.update({f"z:born.{k}": v for k, v in old.items() if v})
    return law


class Pair(NamedTuple):
    x: Any
    slow: Any
    sway: Any = None  # [fields] where the strength of the chaos terms stands in its own random walk (``WithEquation.sway``)
    born: Any = None  # the random numbers of the births, if they may have a memory (born.memory)
    last: Any = None  # [numbers of a state] what the last step has brought that nothing had foretold, if it is known (``Residual.yesterday``)
    own: Any = None  # [1 + versions] the random numbers of a member that has an equation of its own (own.*): that of its epsilon and those of its physics
    hidden: Any = None  # (which, h) the waves beyond the grid of a run that does not forget them (beyond.kept), as ``lift`` gives a state; which: see ``begins``. In a bank only which


GOES_ON = -2


def begins(which=None):
    """How a run that keeps the waves beyond its grid gets its first ones: a number from 0 on is that of its first day among the days whose hidden waves are known (``Earth.begun``), -1 leaves
    it to ``Earth.first``. ``GOES_ON`` in a run: it has them."""
    which = which[0] if isinstance(which, tuple) else which  # a run that has been opened already
    return jnp.asarray(-1 if which is None else which, jnp.int32)


def moved(s, x, model):
    """The pair ``s`` with the state ``x`` of another analysis in the place of its own. What an analysis says the last step has brought holds the error of the
    analysis too."""
    return s._replace(x=x, last=None if s.last is None else s.last + model.flat(x) - model.flat(s.x))


def unknown(memory: float) -> float:
    """The spread of an Ornstein-Uhlenbeck process (of variance 1, with a ``memory`` in steps) at the end of a step, if its mean over that step is known."""
    m = max(float(memory), 1e-3)
    seen = m * (1.0 - np.exp(-1.0 / m))  # the covariance of the end with the mean over the step
    return float(np.sqrt(max(0.0, 1.0 - seen**2 / (2.0 * m * (1.0 - seen)))))


class WithEquation:
    """``model`` with the terms of the vocabulary. ``ops`` gives what the terms are made of:

        delta          the smallest resolved scale, k_c = pi / delta
        look(x)        a linear map of the state to the fields the terms read, as a dict: u, v, ux, uy, vx, vy, uxx, uxy, uyy, vxx,
                       vxy, vyy, zx, zy (the vorticity's gradient), and for every field q of the equations a dict
                       ``q`` -> (x, y, xx, xy, yy) derivatives (all on the grid)
        rms(f)         the root mean square of a grid field over the domain (kept as a broadcastable array)
        push(F, H, G)  the change of the state with these for every field: -div F - lap H + G (F, H, G on the grid)
        friction(x, {(field, part): coefficient})  the state's tendency -c q_part, in the state's own space
        back(x, [(coefficient, power)], h, S)  if the vocabulary has it: what the flow sends beyond the grid, alive for a time in units of 1 / S, acts back over the time h
        renew(key, x, rates {field: (coefficients of the powers, powers)}, h)    the renewal of the eddies over the time h
        bear(key, x, [(coefficient, power)], h, chance), fade(x, [(coefficient, power)], h)    births without a death and deaths
                       without a birth, if the vocabulary has them; chance(key) the random numbers of a birth, which ``bear``
                       takes in the place of the key's for the births that have a memory
        heated(), goes_on(memory)    the same operators for births of heat (birth.heat); how many steps every part of ``chance`` goes on
        able(forms), made(**{form: coefficient})    the same operators that can make births of these ``FORMS``, and that make them so;
                       ``measured`` {form: coefficient} what is known of the forms before the search
        advance(x, p, part)  the given equations over the time ``h``, the ``part``-th of the step
        lift(x), resolved(x)  (if they are there) the state as ``advance`` takes it, with more than the terms can see, and what they see of it: during a step the given equations keep what is
                       hidden from the terms
        at(p)          (if it is there) the same operators for the time of the year of ``p``
        finish(x, p)   (if it is there) what the given equations add at the end of a step; finish(x, p, own) for a member with a physics of its own,
                       which is made of ``versions`` numbers
    """
    stochastic = True
    lasts = None  # [numbers of a state] the share of ``Pair.last`` that comes again in the next step (``Residual.memory``)
    quiet = False  # True: the renewal forgets but puts nothing in the place (``Fit`` asks what the forgetting alone does)
    kinds = None  # only the terms of these kinds act (``newborn``)
    absent = ()  # the terms of these kinds have no strength here and are not worked out (``without``)

    def __init__(self, model, ops, terms, tau: float, every: int, sway=None):
        """``tau``: the memory of the slow flow, in the model's time; ``every``: how many of the model's own time steps the
        terms are held for. ``sway`` = (sigma, T): the strength of the random terms sways, sigma the spread of its logarithm
        (one number, or one for every field) and T its memory in the model's time. Its mean square stays what it was.

        With born.memory in the vocabulary the births that are alike at all scales (``birth.all``) go on. They stand for the processes that
        the given equations miss, which do not miss at random from one step to the next: their random numbers are then an
        Ornstein-Uhlenbeck process and not white. In one step of the environment as much is born as without a memory; only over
        several does more of it come together. The births that follow the eddies' turnover (``birth.p``) are new at every step."""
        self.model, self.ops, self.terms, self.tau, self.every = model, ops, tuple(terms), float(tau), int(every)
        self.term_names, self.n_terms = tuple(t.name for t in self.terms), len(self.terms)
        self.term_scale = np.ones(self.n_terms, np.float32)
        self.random = np.array([t.random for t in self.terms])
        self.forms = {t.rate: i for i, t in enumerate(self.terms) if t.kind == "born"}
        self.owns = {t.rate: i for i, t in enumerate(self.terms) if t.kind == "own"}
        self.form = np.array([t.kind in ("born", "own") or t.name.endswith("beyond.kept") for t in self.terms])  # what makes no change of the state by itself
        self.rates = np.array([t.kind == "die" for t in self.terms])  # the deterministic terms whose rate is that of the chaos
        self.beyond, self.kept = (next((i for i, t in enumerate(self.terms) if t.kind == "beyond" and t.rate == k), None) for k in ("", "kept"))
        # ``beyond`` is there or not there: an equation with it runs as ``following`` says
        if self.forms:
            self.ops = ops.able(self.forms)
        if any(t.kind == "birth" and t.rate == "heat" for t in self.terms):
            self.ops = self.ops.heated()
        self.needs_prev = getattr(model, "needs_prev", False)
        self.fields = tuple(dict.fromkeys(t.of for t in self.terms))
        self.sway = None if sway is None else (jnp.broadcast_to(jnp.asarray(sway[0], jnp.float32), (len(self.fields),)), float(sway[1]))
        self.field_of = np.array([self.fields.index(t.of) for t in self.terms])
        self.h, self.n_eq = model.dt * self.every, model.substeps // self.every
        assert self.n_eq * self.every == model.substeps, "``every`` must divide the model's time steps"

    def without(self, *kinds):
        """This equation for strengths that are 0 for the terms of ``kinds``: they are not worked out."""
        new = copy.copy(self)
        new.absent = kinds
        return new

    def at(self, p):
        """This model on the day of the year that ``p`` stands for, if its operators know the seasons."""
        if not hasattr(self.ops, "at"):
            return self
        new = copy.copy(self)
        new.ops = self.ops.at(p)
        return new

    # ---- a model for the environment
    def blocks(self, s, p, a=None, prev=None):
        return self.model.blocks(s.x, p, None, prev.x) if self.needs_prev else self.model.blocks(s.x, p, None)

    def track(self, s, p):
        return self.model.track(s.x, p)

    def flat(self, s):
        return self.model.flat(s.x)

    def perturb(self, key, s, size):
        return self.wake(key, moved(s, self.model.perturb(key, s.x, size), self.model))

    def wake(self, key, s):
        """A state of the bank as the beginning of a run: what the random parts remember is drawn. If it is known what the last step has brought,
        the births that it stands for are not drawn again (``unknown``)."""
        if self.sway is not None:
            s = s._replace(sway=jax.random.normal(jax.random.fold_in(key, 10**7), (len(self.fields),)))
        if self.owns:
            s = s._replace(own=jax.random.normal(jax.random.fold_in(key, 10**7 + 2), (1 + getattr(self.ops, "versions", 0),)))
        s = self.open(s)
        if "memory" not in self.forms:
            return s
        known = s.last is not None and self.lasts is not None
        born = self.ops.chance(jax.random.fold_in(key, 10**7 + 1))
        if known:  # of the rain nothing is known
            born = (unknown(self.ops.measured["memory"]) * born[0], *born[1:]) if isinstance(born, tuple) else unknown(self.ops.measured["memory"]) * born
        return s._replace(born=born)

    def open(self, s):
        """The pair ``s`` as the beginning of a run that keeps the waves beyond the grid, if this equation can: they are drawn in the first step, which knows the time of the year."""
        if self.kept is None or getattr(self.model, "beyond", None) is None or self.model.unseen is None:
            return s if s.hidden is None else s._replace(hidden=None)
        return s._replace(hidden=(begins(s.hidden), self.model.nothing()))

    def legal(self, c):
        """The coefficients ``c [.., K]`` within what they can mean: the forms of the births are not below 0, and a share is not above 1; the waves beyond the grid are followed
        (1) or not (0)."""
        most = np.array([1.0 if t.kind == "born" and t.rate in SHARES else np.inf for t in self.terms])
        most[[] if self.kept is None else self.kept] = 1.0
        c = np.where(self.form, np.clip(c, 0.0, most), c)
        return c if self.beyond is None else np.where(np.arange(self.n_terms) == self.beyond, (c > 0.0).astype(c.dtype), c)

    whole = False  # ``following``: the other terms stand where the equation ends and not where the seen grid does

    def following(self, grid: str = "T31"):
        """This equation for coefficients with the term ``beyond``, which has an equation of its own: its model follows the waves that the grid cannot hold (``Earth.follow``).
        In the box the equation then ends at the end of the finer grid, and that is where its other terms stand (``BoxOps.farther``): what dies and is born at the end of a grid
        follows the same law at both ends (docs/chaos_loop.md, turn 48)."""
        new, model = copy.copy(self), copy.copy(self.model)
        model.follow(grid)
        new.model, new.whole = model, hasattr(self.ops, "farther")
        if new.whole:
            new.ops = self.ops.farther(model)
        else:
            new.ops = copy.copy(self.ops)
            new.ops.m = model
        return new

    def mine(self, c, own):
        """The coefficients ``c`` as the member with the numbers ``own`` has them: all that dies and is born goes at epsilon_i times the rate."""
        if own is None or "chaos" not in self.owns:
            return c
        wide = c[self.owns["chaos"]]
        epsilon = jnp.exp(wide * own[0] - 0.5 * wide**2)
        return jnp.where(jnp.asarray(self.random), c * jnp.sqrt(epsilon), jnp.where(jnp.asarray(self.rates), c * epsilon, c))

    def pairs(self, states, step_time: float, past: int = 0):
        """The states of a bank (consecutive, ``step_time`` apart) with their slow parts."""
        keep = np.exp(-step_time / self.tau).astype(np.float32)
        start = jax.tree.map(lambda v: v[: max(1, int(3 * self.tau / step_time))].mean(0), states)

        def f(s, x):
            s = jax.tree.map(lambda u, v: keep * u + (1.0 - keep) * v, s, x)
            return s, s

        return Pair(states, jax.lax.scan(f, start, states)[1])

    grow, level = 1.0, {}  # ``settled``

    def settled(self, states, grow: float):
        """This equation with random stresses that grow as the power ``grow`` of |S| |grad q| and not in proportion to it, and that
        have the same variance as before in the mean over ``states``, days of the attractor. In proportion, a flow that is stirred
        harder stirs itself harder still, and now and then a run leaves the attractor for good. The errors of a day do not grow like
        that: on ERA5 their energy goes with the power 0.65 of the eddies' energy at the same place at the smallest scales, so
        ``grow`` is about 1/3. Then what is born falls behind the damping in a strong flow and gets ahead of it in a weak one."""
        new, ops = copy.copy(self), self.ops
        kicks = [t for t in self.terms if t.kind == "kick" and t.rate != "one"]

        def sizes(x):
            a = ops.look(x)
            both = [self._stress(self._rates(a, a, t.rate), a[t.of]) for t in kicks]
            return {t.name: (ops.rms(q) ** 2, ops.rms((q + 1e-4 * ops.rms(q)) ** grow) ** 2) for t, q in zip(kicks, both)}

        new.grow, new.level = grow, {k: jnp.sqrt(u.mean(0) / v.mean(0)) for k, (u, v) in jax.lax.map(sizes, states, batch_size=32).items()}
        return new

    # ---- the terms
    @staticmethod
    def _stress(rate, g):
        return rate * root(g[0] ** 2 + g[1] ** 2)

    @staticmethod
    def closing(a, g):
        """``[2, ..]`` S- g: what the part of the strain that draws the air together does to the gradient ``g``. S- is the strain (grad u + grad u^T) / 2 with
        its negative eigenvalues alone; in a flow without divergence it is one direction with the rate -|S| / 2 and nothing across it."""
        mean, half, cross = (a["ux"] + a["vy"]) / 2.0, (a["ux"] - a["vy"]) / 2.0, (a["uy"] + a["vx"]) / 2.0
        r = root(half**2 + cross**2)
        low, high = jnp.minimum(mean - r, 0.0), jnp.minimum(mean + r, 0.0)
        same, turn = (high + low) / 2.0, (high - low) / (2.0 * jnp.maximum(r, 1e-20))
        return jnp.stack([same * g[0] + turn * (half * g[0] + cross * g[1]), same * g[1] + turn * (cross * g[0] - half * g[1])])

    def _rates(self, a, f, name):
        ops = self.ops
        strain = root((a["ux"] - a["vy"]) ** 2 + (a["uy"] + a["vx"]) ** 2)
        return {"one": lambda: ops.rms(strain) * jnp.ones_like(strain), "strain": lambda: strain,
                "leith": lambda: ops.delta * root(a["zx"] ** 2 + a["zy"] ** 2), "fast": lambda: root(f["u"] ** 2 + f["v"] ** 2) / ops.delta}[name]()

    def change(self, x, slow, c, key=None, chance=None):
        """The change of the state by all the terms with the coefficients ``c`` over the time ``h``; ``chance``: the random numbers of
        the births that have a memory."""
        ops, D, h = self.ops, self.ops.delta, self.h
        a = ops.look(x)
        s = ops.look(slow)
        part = {"a": a, "s": s, "f": jax.tree.map(jnp.subtract, a, s)}
        S = ops.rms(root((a["ux"] - a["vy"]) ** 2 + (a["uy"] + a["vx"]) ** 2))
        F, H, G, fric, ren, new, old, back = {}, {}, {}, {}, {}, [], [], []
        add = lambda d, q, v: d.__setitem__(q, d[q] + v if q in d else v)  # noqa: E731
        rates = {}
        for i, t in enumerate(self.terms):
            if t.kind in self.absent or self.kinds is not None and t.kind not in self.kinds:
                continue
            ci, q = c[i], t.of
            if t.rate and t.kind in ("visc", "hyper", "kick") and t.rate not in rates:
                rates[t.rate] = self._rates(a, part["f"], t.rate)
            if t.kind == "grad2":
                u, g = part[t.part[0]], part[t.part[1]][q]
                add(F, q, ci * h * D**2 / 12.0 * jnp.stack([u["ux"] * g[0] + u["uy"] * g[1], u["vx"] * g[0] + u["vy"] * g[1]]))
            elif t.kind == "grad4":
                g = a[q]
                add(F, q, ci * h * D**4 / 288.0 * jnp.stack([a["uxx"] * g[2] + 2.0 * a["uxy"] * g[3] + a["uyy"] * g[4], a["vxx"] * g[2] + 2.0 * a["vxy"] * g[3] + a["vyy"] * g[4]]))
            elif t.kind == "front":
                add(F, q, ci * h * D**2 / 12.0 * self.closing(a, a[q]))
            elif t.kind == "back":
                back.append((ci, float(t.rate)))
            elif t.kind == "visc":
                add(F, q, -ci * h * D**2 * rates[t.rate] * part[t.part][q][:2])
            elif t.kind == "hyper":
                add(H, q, ci * h * D**4 / np.pi**2 * rates[t.rate] * (a[q][2] + a[q][4]))
            elif t.kind == "adv":
                u, g = part[t.part[0]], part[t.part[1]][q]
                add(G, q, -ci * h * (u["u"] * g[0] + u["v"] * g[1]))
            elif t.kind == "fric":
                fric[(q, t.part)] = ci * h * S
            elif t.kind == "kick" and key is not None:
                g = a[q]
                size = ops.rms(rates["one"]) * ops.rms(root(g[0] ** 2 + g[1] ** 2)) if t.rate == "one" else self._stress(rates[t.rate], g)
                if t.name in self.level:
                    size = self.level[t.name] * (size + 1e-4 * ops.rms(size)) ** self.grow
                xi = getattr(ops, "noise", lambda k, _, shape: jax.random.normal(k, shape))(jax.random.fold_in(key, i), q, (2,) + g[0].shape)
                add(F, q, jax.nn.relu(ci) * D**2 / 12.0 * size * xi * root(h / S))
            elif t.kind == "renew":
                ren.setdefault(q, []).append((ci, float(t.rate)))
            elif t.kind in ("birth", "die"):
                (new if t.kind == "birth" else old).append((ci, None if t.rate == "all" else t.rate if t.rate in APART else float(t.rate)))
        dx = ops.push(F, H, G)
        dx = jax.tree.map(jnp.add, dx, ops.friction(x, slow, fric))
        if back:
            dx = jax.tree.map(jnp.add, dx, ops.back(x, back, h, S))
        if key is not None and ren:
            dx = jax.tree.map(jnp.add, dx, ops.renew(jax.random.fold_in(key, 10**6), x, ren, h, self.quiet))
        if key is not None and new:
            dx = jax.tree.map(jnp.add, dx, ops.bear(jax.random.fold_in(key, 10**6 + 1), x, new, h, chance))
        if old:
            dx = jax.tree.map(jnp.add, dx, ops.fade(x, old, h))
        return ops.carry(dx) if getattr(ops, "balanced", False) else dx

    def today(self, p, c):
        """This equation on the day of ``p`` with the births in the forms that the coefficients ``c`` say, and these forms."""
        new = self.at(p)
        how = {k: jnp.clip(c[i], 0.0, 1.0 if k in SHARES else None) for k, i in self.forms.items()}
        if how:
            new = copy.copy(new)
            new.ops = new.ops.made(**{k: v for k, v in how.items() if k != "memory"})
        return new, how

    def newborn(self, s, p, a, key):
        """What the random terms with the strengths ``a`` put into the state ``s`` in a whole step, before the given equations move it: a draw."""
        c = self.mine(jnp.asarray(a) * self.term_scale, s.own)
        day = copy.copy(self.today(p, c)[0])
        day.h, day.kinds = self.h * self.n_eq, ("kick", "renew", "birth")
        d = day.change(s.x, s.slow, c, key)
        if "rise" in self.forms:
            d = jax.tree.map(jnp.add, d, day.risen(s.x, c, key, None))
        if any(t.kind == "renew" for t in self.terms):  # a renewal also forgets, which is no birth
            day.quiet, day.kinds = True, ("renew",)
            d = jax.tree.map(jnp.subtract, d, day.change(s.x, s.slow, c, key))
        return d

    def risen(self, x, c, key, chance):
        """The air that rises and sinks at the end of a step because of what was born in it alike at all scales (born.rise)."""
        terms = [(c[i], None) for i, t in enumerate(self.terms) if t.kind == "birth" and t.rate == "all"]
        return self.ops.risen(jax.random.fold_in(key, 10**6 + 1), x, terms, self.h * (1 if self.kinds else self.n_eq), chance)

    def late(self, s, x, c, key):
        """The births that come in at the end of a step (born.late), into the state ``x`` that the given equations have made of ``s``."""
        day = copy.copy(self)
        day.h, day.kinds = self.h * self.n_eq, ("birth",)
        return day.change(x, s.slow, c, key, s.born)

    def step(self, s, p, a=None, key=None):
        """One step of the environment: the terms and the given equations by turns, each for the time ``h``."""
        c = jnp.zeros(self.n_terms) if a is None else self.mine(jnp.asarray(a) * self.term_scale, s.own)
        today, how = self.today(p, c)
        forget = float(np.exp(-self.h / self.tau))
        whole = c
        if "late" in how:
            waves = jnp.asarray([t.kind == "birth" and t.rate != "heat" for t in self.terms])  # the rain's heat is what the given equations make air rise with
            c, end = jnp.where(waves, c * root(1.0 - how["late"]), c), jnp.where(waves, c * root(how["late"]), 0.0)
        keys = jax.random.split(jax.random.key(0) if key is None else key, self.n_eq)
        if "memory" in how:
            lasts = self.ops.goes_on(how["memory"]) if hasattr(self.ops, "goes_on") else how["memory"]
            stays = jax.tree.map(lambda v: jnp.exp(-1.0 / jnp.maximum(v * self.n_eq, 1e-3)), lasts)
            apart = np.abs(np.subtract.outer(np.arange(self.n_eq), np.arange(self.n_eq)))
            even = jax.tree.map(lambda v: root(self.n_eq / jnp.where(apart == 0, 1.0, v**apart).sum()), stays)  # numbers that are alike add up: with this a step has as many births as without a memory

        same = lambda x: x  # noqa: E731
        lift, resolved = getattr(self.model, "lift", same), getattr(self.model, "resolved", same)
        up, seen = (same, same) if self.whole else (lift, resolved)  # from where the terms stand to the grid that the given equations run on, and back

        def one(s, k):
            k, part = k
            full, slow, eta, nu = s[:4]
            x, ck = seen(full), c
            if nu is not None and key is not None:
                nu = jax.tree.map(lambda keep, u, v: keep * u + root(1.0 - keep**2) * v, stays, nu, self.ops.chance(jax.random.fold_in(k, 10**7 + 1)))
            if self.sway is not None and eta is not None and key is not None:
                sigma, keep = self.sway[0], float(np.exp(-self.h / self.sway[1]))
                eta = keep * eta + np.sqrt(1.0 - keep**2) * jax.random.normal(jax.random.fold_in(k, 10**7), eta.shape)
                ck = jnp.where(jnp.asarray(self.random), c * jnp.exp(sigma * eta - sigma**2)[self.field_of], c)
            dx = today.change(x, slow, ck, None if key is None else k, None if nu is None else jax.tree.map(jnp.multiply, even, nu))
            full = self.ops.advance(jax.tree.map(jnp.add, full, up(dx)), p, part)
            return Pair(full, jax.tree.map(lambda u, v: forget * u + (1.0 - forget) * v, slow, seen(full)), eta, nu), None

        last, own, hidden, full, began = s.last, s.own, s.hidden, lift(s.x), s.x
        if hidden is not None:  # what the run holds beyond the grid; at its beginning its own if they are known (``Earth.hold``), or waves that the attractor holds there at this time of the year
            (which, h), k = hidden, jax.random.key(1) if key is None else jax.random.fold_in(key, 10**7 + 3)
            goes_on = self.model.renew(jax.random.fold_in(k, 1), h, jnp.clip(c[self.kept], 0.0, 1.0), p)
            full = jax.tree.map(lambda v, u, w: v + (c[self.kept] > 0.0) * jnp.where(which > GOES_ON, w, u), full, goes_on, self.model.first(k, p, which))
        s = jax.lax.scan(one, Pair(full, lift(s.slow) if self.whole else s.slow, s.sway, s.born), (keys, jnp.arange(self.n_eq)))[0]
        if hidden is not None:
            hidden = jax.tree.map(jnp.subtract, s.x, lift(resolved(s.x)))
            if getattr(self.model, "physics", False):  # N(x) of the hidden waves, if it has been learnt
                hidden = self.model.put_right(s.x, hidden, p, self.model.given)
            hidden = (begins(GOES_ON), hidden)
        s = s._replace(x=resolved(s.x), slow=resolved(s.slow) if self.whole else s.slow, hidden=hidden)
        physics = {} if own is None or own.shape[0] < 2 or "physics" not in self.owns else dict(own=c[self.owns["physics"]] * own[1:])
        x = self.ops.finish(s.x, p, began=began, **physics) if hasattr(self.ops, "finish") else s.x
        if key is not None:
            new = ([today.late(s, x, end, jax.random.fold_in(keys[-1], 1))] if "late" in how else []) + ([today.risen(x, whole, keys[-1], s.born)] if "rise" in how else [])
            x = jax.tree.map(lambda *v: sum(v), x, *new)
        if last is not None and self.lasts is not None:  # what goes on of the errors that were there at the start
            last = self.lasts * last
            x = jax.tree.map(jnp.add, x, self.model.unflat(last))
        return s._replace(x=x, last=last, own=own)


# ---- the strengths of a structure from the errors of one step
def variances(V, L, steps: int = 300):
    """The shares ``s >= 0`` of the spectra ``V [J, G]`` in the spectrum ``L [G]``, by maximum likelihood: every group of
    numbers is Gaussian with the variance v = s @ V, and sum_g log v + L / v is least (the multiplicative steps of Fevotte,
    Bertin & Durrieu 2009). Least squares in the place of it are led by the groups where the ratio happens to be large and
    give a noise that is too weak."""
    s = (L / np.maximum(V, 1e-300)).mean(1) / len(V)
    s = np.where(np.isfinite(s), s, 0.0)
    s = np.minimum(s, (L[None] / np.maximum(V, 1e-300)).min(1) * 1e3)
    for _ in range(steps):
        v = np.maximum(s @ V, 1e-300)
        s = s * np.sqrt((V @ (L / v**2)) / np.maximum(V @ (1.0 / v), 1e-300))
    return np.where(s > 1e-12 * s.max(), s, 0.0)


def shared(work, todo, folder, wait: float = 2.0) -> dict:
    """``{k: work(k)}``, dicts of arrays, by several processes at once: each ``k`` is done by the first of those with the same (at the beginning empty) ``folder`` that comes to
    it, and all of them return everything."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for k in todo:
        try:
            open(folder / f"{k}.taken", "x").close()
        except FileExistsError:
            continue
        np.savez(folder / f"{k}.part.npz", **work(k))
        os.replace(folder / f"{k}.part.npz", folder / f"{k}.npz")
    while not all((folder / f"{k}.npz").exists() for k in todo):
        time.sleep(wait)
    return {k: dict(np.load(folder / f"{k}.npz")) for k in todo}


class Fit:
    """What every term does in one step, and with it the first strengths of any structure without running the model again.

    For the pairs (x_i, x_{i+1}) of the truth let r_i = x_{i+1} - M(x_i) be the error of the given equations, D_k the change of
    the forecast by a unit of the term k. A structure's deterministic coefficients are the generalised least squares fit
    of r on its D_k, every wavenumber weighted with one over its error, so that all scales count alike; the noise terms get
    the strengths with which their spectrum is most likely that of what is left (``variances``). The same is asked of the pairs that the fit has not
    seen, as the log-likelihood of a Gaussian with that mean and that spectrum (``score``: 0 for the given equations with
    the best noise of a free spectrum, and more for an equation that knows more).

    Where the other terms of an equation with ``beyond`` stand elsewhere (``WithEquation.whole``), they do something else there: they are read a second time beside it, and
    ``far`` holds these readings."""

    KEEP = ("group", "det", "ran", "V", "err", "count", "skip")
    far = None

    def __init__(self, eq: WithEquation, pairs: Pair, following, p, key, hold: float = 0.25, eps: float = 0.05, noise: float = 0.3, batch: int = 64, group=None,
                 ridge: float = 1e-3, context=None, log=None, noise_pairs: int = 10**9, skip=(), share=None, beyond: str = "T31", again: int = 2, still=None):
        """``pairs``: states with their slow parts ``[n, ..]`` in order of time; ``following``: the states one step later.
        ``group [D]``: the numbers of the state that are weighed together (by wavenumber if not given), the groups ``skip`` not at
        all. ``noise_pairs``: how many of the pairs tell the spectrum of a noise. ``share``: a directory, for several processes that read the same pairs at the same time (``shared``).
        ``beyond``: the grid of the term of this name; if the pairs know what they held beyond the grid (``Pair.hidden``, ``Earth.begun``) it is read with that. ``still [K]``: coefficients that
        all readings have, as if they were part of the given equations. ``again``: so many times a term is read once more, at the strength at which it does the most good by itself. A term that lives on what
        it takes away (the memory term, a strong damping) holds itself back within a step: a unit of it read at the strength ``eps`` promises too much, and the fit makes the term too weak."""
        model, self.eq, self.lam = eq.model, eq, ridge
        n = jax.tree.leaves(following)[0].shape[0]
        of = (lambda i: p) if context is None else (lambda i: p._replace(context=context[i]))

        def run(kind, eq=eq):  # 0: no noise, 1: the forgetting of a renewal alone, 2: with the noise
            def one(i, c, k):
                eq.quiet = kind == 1
                y = eq.flat(eq.step(eq.open(jax.tree.map(lambda v: v[i], pairs)), of(i), c, None if kind == 0 else jax.random.fold_in(k, i)))
                eq.quiet = False
                return y
            which = jnp.arange(n) if kind < 2 else jnp.asarray(some)
            f = jax.jit(lambda c, k: jax.lax.map(lambda i: one(i, c, k), which, batch_size=batch))
            return lambda c: np.asarray(f(jnp.asarray(c if still is None else c + still, jnp.float32), key), np.float64)

        some = np.unique(np.linspace(0, n - 1, min(n, noise_pairs)).astype(int))
        plain, calm, noisy = run(0), run(1), run(2)
        y = np.asarray(jax.jit(lambda s: jax.lax.map(model.flat, s, batch_size=batch))(following), np.float64)
        w = np.asarray(model.weight, np.float64)
        base = plain(np.zeros(eq.n_terms))
        self.group = np.asarray(model.wavenumber if group is None else group)
        self.G = int(self.group.max()) + 1
        self.count = np.bincount(self.group, minlength=self.G)
        self.skip = np.isin(np.arange(self.G), np.asarray(skip, int))
        r, unit = (y - base) * w, np.eye(eq.n_terms)
        self.det, self.ran = np.nonzero(~eq.random & ~eq.form & (True if still is None else still == 0.0))[0], np.nonzero(eq.random)[0]
        say, size = log or (lambda *_: None), np.sqrt((r**2).sum(1).mean())

        def alone(d):  # the strength at which a term does the most by itself, every wavenumber weighted as in the fit, and the share of the error that it takes off
            learnt = np.flatnonzero(np.isfinite(r).all(1) & np.isfinite(d).all(1) & (np.arange(n) < int(n * (1.0 - hold))))
            e, rd, dd = (self._by(v[learnt]) for v in (r**2, r * d, d**2))
            g = (e > 1e-12 * e.max()) & ~self.skip
            rd, dd = ((v[g] / e[g]).mean() for v in (rd, dd))
            return (rd / dd, rd**2 / dd) if dd > 0 else (0.0, 0.0)

        there = np.zeros(eq.n_terms)  # the waves beyond the grid followed, from the pair's own if they are known
        there[[k for k in (eq.beyond, eq.kept if pairs.hidden is not None else None) if k is not None]] = 1.0

        def read(k):
            if k == eq.beyond:
                d = (run(0, eq.following(beyond))(there) - base) * w
                say(f"{eq.term_names[k]}: it changes a step by {np.sqrt((d**2).sum(1).mean()) / size:.3g} of the error")
                return dict(d=d)
            if not eq.random[k]:
                c, d = eps, (plain(eps * unit[k]) - base) * w / eps
                for _ in range(again):
                    best, good = alone(d)
                    if not (best > 1.25 * c and good > 0.01):
                        break
                    new = (plain(min(best, 4.0 * c) * unit[k]) - base) * w / min(best, 4.0 * c)
                    if not np.isfinite(new).all():
                        break
                    c, d = min(best, 4.0 * c), new
                say(f"{eq.term_names[k]}: a unit changes a step by {np.sqrt((d**2).sum(1).mean()) / size:.3g} of the error, read at {c:.3g}")
                return dict(d=d)
            m = calm(noise * unit[k]) if eq.terms[k].kind == "renew" else base  # a noise term: the spectrum of its draws and, for a renewal, what the forgetting alone does
            v = self._by(((noisy(noise * unit[k]) - m[some]) * w / noise) ** 2)
            say(f"{eq.term_names[k]}: the noise of a unit is {np.sqrt(v.sum()) / size:.3g} of the error")
            return dict(d=(m - base) * w / noise**2, v=v)

        todo = [int(k) for k in np.concatenate([self.det, self.ran])]
        seen = {k: read(k) for k in todo} if share is None else shared(read, todo, share)
        cut = int(n * (1.0 - hold))
        self.V, D = np.stack([seen[k]["v"] for k in self.ran]) if len(self.ran) else np.zeros((0, self.G)), np.stack([seen[k]["d"] for k in todo])
        good = np.isfinite(D).all((0, 2)) & np.isfinite(r).all(1)
        if log is not None and not good.all():
            log(f"{(~good).sum()} of {n} pairs are not finite and are left out")
        self.err = np.maximum(self._by(r[:cut][good[:cut]] ** 2), 1e-30)
        x = base * w  # and what the terms do to the energy of every wavenumber, as the errors do
        self.moments = []
        for part in (np.nonzero(good[:cut])[0], cut + np.nonzero(good[cut:])[0]):
            d, rp, xp = D[:, part], r[part], x[part]
            A = np.zeros((len(D), len(D), self.G))
            for i in range(len(D)):
                for j in range(i, len(D)):
                    A[i, j] = A[j, i] = self._by(d[i] * d[j])
            self.moments.append(dict(A=A, b=np.stack([self._by(v * rp) for v in d]), e=self._by(rp**2), t=self._by(xp * rp), T=np.stack([self._by(xp * v) for v in d]),
                                     x=self._by(xp**2)))
        self.order = np.concatenate([self.det, self.ran])  # the rows of the moments as terms
        self._reach()
        if still is None and eq.beyond is not None and eq.following(beyond).whole:
            self.far = Fit(eq.following(beyond), pairs, following, p, key, hold, eps, noise, batch, group, ridge, context, log, noise_pairs, skip, None, beyond, again, there)

    def _reach(self):
        """Leaves out the wavenumbers that no noise can reach: the given equations' own filter at the end of the resolved scales
        clears them within a step (the last three of T21), whatever a term puts there."""
        if len(self.V):
            self.skip = self.skip | (self.V.max(0) < 1e-2 * self.moments[0]["e"])

    def _numbers(self) -> dict:
        return dict(order=self.order, **{k: getattr(self, k) for k in self.KEEP}, **{f"m{i}.{k}": v for i, m in enumerate(self.moments) for k, v in m.items()})

    def save(self, path):
        part = pathlib.Path(path).with_suffix(f".{os.getpid()}.npz")  # whole or not at all: several processes may save the same (``shared``)
        np.savez(part, names=np.array(self.eq.term_names), **self._numbers(), **({} if self.far is None else {f"far.{k}": v for k, v in self.far._numbers().items()}))
        os.replace(part, path)

    @classmethod
    def load(cls, path, eq, ridge: float = 1e-3):
        f = dict(np.load(path))
        assert tuple(f["names"]) == eq.term_names, "the file was made with another vocabulary"
        new, far = (cls._of(eq, ridge, g) for g in ({k: v for k, v in f.items() if not k.startswith("far.")}, {k[4:]: v for k, v in f.items() if k.startswith("far.")}))
        new.far = far
        return new

    @classmethod
    def _of(cls, eq, ridge, f):
        if not f:
            return None
        new = cls.__new__(cls)
        new.eq, new.lam, new.order = eq, ridge, f["order"]
        for k in cls.KEEP:
            setattr(new, k, f.get(k))
        new.G = int(new.group.max()) + 1
        new.skip = np.zeros(new.G, bool) if new.skip is None else new.skip
        new.moments = [{k.split(".")[1]: v for k, v in f.items() if k.startswith(f"m{i}.")} for i in (0, 1)]
        new._reach()
        return new

    def _beside(self, coeff):
        """The readings that hold for the coefficients (or the structure) ``coeff``: with ``beyond`` those of ``far``."""
        return self.far if self.far is not None and self.eq.beyond is not None and coeff[self.eq.beyond] > 0 else self

    def with_power(self, eq, wave, k_c: float, turn=None):
        """The same readings for a runner ``eq`` whose vocabulary has renewals with powers p that this one lacks, or births and deaths. A renewal's
        rate is R_k (k / k_c)^p, so to first order what it does and the noise it makes are, wavenumber by wavenumber, those of
        the renewal with the next lower power q that was read, times (k / k_c)^(p - q). A birth makes the noise of the renewal and lets
        nothing die, a death does what the renewal's forgetting does and makes no noise. ``wave [G]``: the wavenumber of every group;
        ``turn [G]``: the usual turnover rate there, which the births at the rate of the fastest eddies (``birth.all``) need."""
        old, new = {n: i for i, n in enumerate(self.eq.term_names)}, copy.copy(self)
        rows = {int(k): i for i, k in enumerate(self.order)}
        x, nd = np.clip(np.asarray(wave, float) / k_c, 0.0, 1.0), len(self.det)
        det, ran = np.nonzero(~eq.random & ~eq.form)[0], np.nonzero(eq.random)[0]
        take, times, dies = [], [], np.array([float(eq.terms[k].kind != "birth") for k in np.concatenate([det, ran])])[:, None]
        for k in np.concatenate([det, ran]):
            n = eq.term_names[k]
            if n not in old:
                head, p = n.replace("birth", "renew").replace("die", "renew").rsplit(".", 1)
                if p in APART:  # it is not in the eddies that are read
                    take.append(nd)
                    times.append(np.zeros(self.G))
                    continue
                if p == "all":  # renew.0 has the rate R_k
                    take.append(rows[old[f"{head}.0"]])
                    times.append(np.max(turn) / np.maximum(turn, 0.05 * np.max(turn)))
                    continue
                q = max(int(o.rsplit(".", 1)[1]) for o in old if o.startswith(head + ".") and int(o.rsplit(".", 1)[1]) <= int(p))
                take.append(rows[old[f"{head}.{q}"]])
                times.append(x ** (int(p) - q))
            else:
                take.append(rows[old[n]])
                times.append(np.ones(self.G))
        take, times = np.array(take), np.stack(times)
        new.eq, new.det, new.ran, new.order = eq, det, ran, np.concatenate([det, ran])
        new.V, times = self.V[take[len(det):] - nd] * times[len(det):], times * dies
        new.moments = [dict(m, A=m["A"][np.ix_(take, take)] * times[:, None] * times[None], b=m["b"][take] * times, T=m["T"][take] * times) for m in self.moments]
        return new

    def _by(self, v):
        """The mean over the pairs, summed over the numbers of every group: ``[G]``."""
        return np.bincount(self.group, v.mean(0), minlength=self.G)

    def left(self, c, s, which=0):
        """``[G]`` the error's energy that is left with the deterministic coefficients ``c`` (of all rows; a renewal's row has its ``s``)."""
        m = self.moments[which]
        return np.maximum(m["e"] - 2.0 * c @ m["b"] + np.einsum("a,abg,b->g", c, m["A"], c), 1e-30)

    def _noise(self, c, det, ran, use):
        """The variances ``s`` of the noise terms ``ran`` with which the pairs are most likely, the coefficients of ``det`` held. A
        renewal also forgets, so the error that its noise has to explain is itself a function of s: L(s) = l0 + s l1 + s A s.
        Left out of the likelihood (s from L, L from s, by turns) that runs away where the forgetting takes more from
        the forecast than from its error, as on the globe. A noise is never larger than all of the error that it stands for: one that hardly reaches the large scales (renew.8) is
        otherwise made as large as it takes to explain what is missed there, and the equation blows up at the small ones."""
        from scipy.optimize import minimize
        m, V = self.moments[0], self.V[[r - len(self.det) for r in ran]][:, use]
        cd, A = c[det], m["A"][:, :, use]
        l0 = m["e"][use] - 2.0 * cd @ m["b"][det][:, use] + np.einsum("a,abg,b->g", cd, A[np.ix_(det, det)], cd)
        l1 = -2.0 * m["b"][ran][:, use] + 2.0 * np.einsum("rbg,b->rg", A[np.ix_(ran, det)], cd)
        A = A[np.ix_(ran, ran)]

        def f(u):
            s = np.exp(u)
            v, As = np.maximum(s @ V, 1e-300), np.einsum("abg,b->ag", A, s)
            L = np.maximum(l0 + s @ (l1 + As), 1e-30)
            return (np.log(v) + L / v).mean(), ((V / v + (l1 + 2.0 * As) / v - L * V / v**2).mean(1)) * s

        most = np.minimum(np.log(np.maximum(m["e"][use].sum(), 1e-30) / np.maximum(V.sum(1), 1e-30)), 6.0)
        first = np.minimum(np.log(np.clip(variances(V, np.maximum(l0, 1e-30)), 1e-8, 1e2)), most)
        best = min((minimize(f, first + d, jac=True, method="L-BFGS-B", bounds=[(min(-20.0, u - 5.0), u) for u in most]) for d in (0.0, -2.0)), key=lambda q: q.fun)
        s = np.exp(best.x)
        return np.where(s * V.sum(1) > 1e-5 * l0.sum(), s, 0.0)

    def strengths(self, structure, transfer: float = 0.3, rounds: int = 4):
        """The coefficients of all terms ``[K]`` for the terms in ``structure`` (their indices). ``transfer``: the weight of
        the energy that the errors give to every wavenumber next to the errors themselves (an equation that is right in
        the mean square can still move no energy between the scales, and is then unstable: Jakhar et al. 2025). The forms of the
        births change nothing in the spectrum that is born, and the births on the zonal mean and of heat are not in it, so nothing here tells them: they get what
        their operators have ``measured``."""
        if self.far is not None and self.eq.beyond in structure:
            out = self.far.strengths([k for k in structure if k != self.eq.beyond], transfer, rounds)
            out[self.eq.beyond] = 1.0
            return out
        rows, blind = {int(k): i for i, k in enumerate(self.order)}, [k for k in structure if self.eq.form[k] or self.eq.terms[k].rate in APART]
        det = [rows[k] for k in structure if not self.eq.random[k] and k not in blind]
        ran = [rows[k] for k in structure if self.eq.random[k] and k not in blind]
        m, c, s = self.moments[0], np.zeros(len(self.order)), np.zeros(len(ran))
        use = (m["e"] > 1e-12 * m["e"].max()) & ~self.skip
        wg = np.where(use, 1.0 / self.err, 0.0) / use.sum()
        wt = np.where(use, 1.0 / np.maximum(m["e"] * m["x"] / np.maximum(self.count, 1), 1e-60), 0.0) / use.sum()  # the transfer beside sqrt(error x eddy energy)
        for _ in range(rounds):
            if det:
                rest = m["b"][det] - np.einsum("abg,b->ag", m["A"][np.ix_(det, ran)], s) if ran else m["b"][det]
                t = m["t"] - (s @ m["T"][ran] if ran else 0.0)
                N = m["A"][np.ix_(det, det)] @ wg + transfer * (m["T"][det] * wt) @ m["T"][det].T
                N = N + self.lam * np.diag(np.diag(N))
                c[det] = np.linalg.solve(N, rest @ wg + transfer * (m["T"][det] * wt) @ t)
            if ran:
                c[ran] = s = self._noise(c, det, ran, use)
        out = np.zeros(self.eq.n_terms)
        out[self.order] = c
        out[self.ran] = np.sqrt(np.maximum(out[self.ran], 0.0))  # a noise is told by its size, not by its variance
        for k in blind:
            out[k] = self.eq.ops.measured.get(self.eq.terms[k].rate, 0.0)
        return out

    def score(self, coeff, which=1):
        """The log-likelihood of the pairs per number of the state, above that of the given equations with a free noise."""
        by = self._beside(coeff)
        c = np.asarray(coeff, np.float64)[by.order]
        nd = len(by.det)
        c[nd:] = c[nd:] ** 2
        m = self.moments[which]
        use = (self.moments[0]["e"] > 1e-12 * self.moments[0]["e"].max()) & ~self.skip
        count = self.count[use]
        L = by.left(c, None, which)[use]
        var = (c[nd:] @ by.V)[use] if len(by.ran) else np.zeros(use.sum())
        var = np.where(var > 0, var, by.left(c, None, 0)[use]) if not np.any(var > 0) else np.maximum(var, 1e-3 * L)
        free, own = self.moments[0]["e"][use], m["e"][use]
        ll = lambda v, e: -0.5 * (count * (np.log(v) + e / v)).sum() / count.sum()  # noqa: E731
        return float(ll(var, L) - ll(free, own))

    def taken(self, coeff, bands, which=1):
        """The share of the error's energy that the deterministic part takes off, in the bands of groups (first, last)."""
        by = self._beside(coeff)
        c = np.asarray(coeff, np.float64)[by.order]
        c[len(by.det):] = c[len(by.det):] ** 2
        L, e = by.left(c, None, which), self.moments[which]["e"]
        return [float(1.0 - L[a:b + 1].sum() / e[a:b + 1].sum()) for a, b in bands]
