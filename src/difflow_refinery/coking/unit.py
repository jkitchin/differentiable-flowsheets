"""Delayed coking unit (#534): correlation yields, feed pooling, product properties.

The yields are the delayed-coking correlations of Gary, Handwerk & Kaiser,
*Petroleum Refining: Technology and Economics*, 5th ed. (2007), ch. 5. They
are functions of the feed's Conradson carbon residue (CCR, wt%), and the
volume yields are functions of its API gravity:

* coke, wt%     = 1.6 x CCR
* gas (C4-), wt% = 7.8 + 0.144 x CCR
* gasoline, wt% = 11.29 + 0.343 x CCR
* gas oil, wt%  = 100 - coke - gas - gasoline
* gasoline, vol% = 186.5 / (131.5 + API) x gasoline wt%
* gas oil, vol%  = 155.5 / (131.5 + API) x gas oil wt%

These are Table 5.5 of the book, checked against the printed table (#545;
the book prints "1.6 =" for "1.6 x", and its Table 5.7 spells the volume
factor out as 186.5/(131.5 + API)). Table 5.5 states its conditions: coke
drum 35-45 psig, straight-run residue, gas oil end point 875-925 F,
gasoline end point 400 F. The base drum pressure is therefore 40 psig
(2.76 bar g). The delta-base coke vector of the Du et al. (2025) Case 2
cokers (+0.0156 per wt% CCR, against 1.6/100) is consistent with it.

The volume formulas fix the products' gravities. A product with mass yield
``w`` and volume yield ``v`` has ``SG = SG_feed * w / v``. So the gasoline is
at ``SG_feed (131.5 + API) / 186.5`` and the gas oil at
``SG_feed (131.5 + API) / 155.5``.

From the same chapter:

* the dry gas share of the C4- gas, 0.623 by mass, from the gas composition
  of Table 5.8 (H2, CO2, C1, C2 against C3, C4);
* the sulfur and nitrogen distributions, Table 5.9 (light + heavy naphtha
  summed);
* the light/heavy coker gas oil split, 67.3/32.7 vol% at 30 and about 13
  API (Sec. 5.3): 0.648 of the gas oil's mass is light (coker diesel), at
  an SG 0.034 under the gas oil's.

ILLUSTRATIVE (not from a source):

* the olefin contents of naphtha and diesel;
* the operating-lever sensitivities (drum pressure, coil outlet temperature,
  recycle ratio). Their directions for pressure and recycle follow Gary et
  al.'s Table 5.4. For heater outlet temperature the sources disagree: Gary
  et al.'s Table 5.4 has coke, gas and naphtha RISE with it, and Sawarkar et
  al. (2007, Table 9) have coke FALL with drum temperature. The lever here
  makes coke fall; see the docs.

All feed nickel and vanadium report to the coke. Sulfur in the gas leaves
as H2S, and nitrogen in the gas as NH3. Both are carved out of the C4-
total, so the overall mass balance closes exactly.

**Kinetic yield model** (#546, ``CokerParams(yield_model="kinetic")``). The
coke yield comes from the lumped thermal-cracking scheme of Del Bianco et
al., *Fuel* 72 (1993) 75, fitted to batch cracking of Belaym vacuum residue
(CCR 20.8 wt%) at 410-470 C:

* VR -> D (k1), VR -> I (k2), I -> C (k3): distillate (gas included), a
  coke-forming intermediate, coke;
* k_i = A_i exp(-E_i / RT), Table 3: ln A (1/min) = 31.973, 25.808,
  40.921; E (kcal/mol) = 49.4, 41.4, 63.9 (:data:`DEL_BIANCO`).

A coke drum holds its liquid for hours (12-24 h cycles; Sawarkar et al.,
*Can. J. Chem. Eng.* 85 (2007) 1, Table 6), against 1/k3 of 10-20 min at
drum temperature, so the scheme runs to its long-time limit: every VR
converts, and the coke yield is the selectivity ``k2 / (k1 + k2)``. k3
drops out. :func:`del_bianco_batch` is the full time course.

Del Bianco's constants are for one residue. For any other, A2 is scaled by
the correlation's coke odds, ``g = odds(1.6 CCR) / odds(1.6 x 20.8)``. At
the base reaction temperature the kinetic coke therefore equals the
correlation's for every CCR. That base temperature is where the two sources
agree on Belaym residue, about 736 K (463 C, :func:`kinetic_base_T`), inside
Del Bianco's range. The coil outlet temperature moves the reaction
temperature one for one (ILLUSTRATIVE). What the kinetics add is the
temperature response: E1 > E2, so a hotter drum makes less coke, d ln
coke/dT = -0.0050 /K at the base, against the correlation's ILLUSTRATIVE
-0.002. Gas, naphtha and the pressure and recycle levers are as in the
correlation model: Del Bianco has no gas lump (Sawarkar et al. note this),
and neither source separates pressure from recycle. Sloan et al. (1992;
Sawarkar et al., Table 7) report one combined move on a 20.5 wt% CCR feed:
0.2 -> 0.1 MPa drum pressure with 10 -> 5 % recycle takes coke from 32.1 to
29.7 wt%. ``tests/reference/coker_check.py`` checks the ILLUSTRATIVE levers
against that single point.

A coker takes several feeds: atmospheric residue, vacuum residue,
deasphalter pitch, FCC slurry. :meth:`CokerFeed.blend` pools them first,
SG by volume and the rest by mass, as the Du et al. coker mixer does
(their Fig. 5), and the yield model runs on the pooled feed.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Sequence

import jax
import jax.numpy as jnp
from jax import Array

from difflow.params_mixin import ParamsMixin

MW_S, MW_H2S, MW_N, MW_NH3 = 32.06, 34.08, 14.007, 17.031

#: Product names, in the order :meth:`DelayedCoker.yields` reports them.
PRODUCTS = ("dry_gas", "lpg", "h2s", "nh3", "naphtha", "diesel", "gas_oil", "coke")


def api_from_sg(sg):
    return 141.5 / sg - 131.5


#: Gas constant, kcal/(mol K), for the Arrhenius terms of :data:`DEL_BIANCO`.
R_KCAL = 1.98720425864083e-3

#: Del Bianco et al. (1993), Belaym vacuum residue thermal cracking: Table 3
#: Arrhenius parameters (ln A in 1/min, E in kcal/mol) for VR -> D (1),
#: VR -> I (2), I -> C (3); the residue's CCR (Table 1, wt%); and the
#: temperature range of the data (Table 2, K).
DEL_BIANCO = {"lnA": (31.973, 25.808, 40.921), "E": (49.4, 41.4, 63.9),
              "ccr_wt": 20.8, "T_range": (683.15, 743.15)}


def del_bianco_rates(T):
    """``(k1, k2, k3)`` (1/min) of :data:`DEL_BIANCO` at ``T`` (K)."""
    T = jnp.asarray(T, dtype=float)
    return tuple(jnp.exp(a - E / (R_KCAL * T)) for a, E in zip(DEL_BIANCO["lnA"], DEL_BIANCO["E"]))


def del_bianco_batch(T, t):
    """Del Bianco et al.'s batch scheme, integrated: fractions of the residue.

    Args:
        T: Temperature (K).
        t: Time (min).

    Returns:
        ``{"VR", "I", "C", "D"}``: unreacted residue (the paper's VR'),
        intermediate, coke and distillate (gas included), as fractions of the
        initial residue; they sum to 1. The residue the paper measures
        (THF-soluble, not distillable) is ``VR + I``.
    """
    k1, k2, k3 = del_bianco_rates(T)
    t = jnp.asarray(t, dtype=float)
    k = k1 + k2
    vr = jnp.exp(-k * t)
    i = k2 / (k3 - k) * (jnp.exp(-k * t) - jnp.exp(-k3 * t))
    c = k2 / k * (1.0 - (k3 * jnp.exp(-k * t) - k * jnp.exp(-k3 * t)) / (k3 - k))
    return {"VR": vr, "I": i, "C": c, "D": 1.0 - vr - i - c}


def kinetic_base_T(coke_per_ccr=1.6, ref_ccr_wt=DEL_BIANCO["ccr_wt"]):
    """The temperature (K) at which Del Bianco's long-time coke selectivity on
    its own residue equals the correlation's coke (``coke_per_ccr x CCR``)."""
    s_ref = coke_per_ccr * ref_ccr_wt / 100.0
    (a1, a2, _), (E1, E2, _) = DEL_BIANCO["lnA"], DEL_BIANCO["E"]
    return (E1 - E2) / R_KCAL / ((a1 - a2) - jnp.log((1.0 - s_ref) / s_ref))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CokerFeed:
    """A coker feed: one residue stream or a pooled blend.

    Attributes:
        mass: Mass rate (kg/s, or any consistent unit).
        SG: Specific gravity (60/60 F).
        sulfur: Sulfur, mass fraction.
        nitrogen: Nitrogen, mass fraction.
        ccr: Conradson carbon residue, mass fraction.
        nickel_vanadium: Ni + V, mass fraction.
    """

    mass: Array
    SG: Array
    sulfur: Array
    nitrogen: Array = 0.0
    ccr: Array = 0.0
    nickel_vanadium: Array = 0.0

    @classmethod
    def from_properties(cls, mass, *, sg, sulfur_wt, ccr_wt, nitrogen_wppm=0.0,
                        nickel_vanadium_wppm=0.0) -> "CokerFeed":
        """From the usual units: wt% sulfur and CCR, wppm N and Ni+V."""
        f = lambda v: jnp.asarray(v, dtype=float)  # noqa: E731
        return cls(f(mass), f(sg), f(sulfur_wt) / 100.0, f(nitrogen_wppm) * 1e-6,
                   f(ccr_wt) / 100.0, f(nickel_vanadium_wppm) * 1e-6)

    @classmethod
    def blend(cls, feeds: Sequence["CokerFeed"]) -> "CokerFeed":
        """Pool feeds: SG by volume, every other property by mass."""
        if not feeds:
            raise ValueError("blend needs at least one feed")
        m = jnp.stack([jnp.asarray(f.mass, float) for f in feeds])
        total = jnp.sum(m)
        vol = jnp.sum(m / jnp.stack([jnp.asarray(f.SG, float) for f in feeds]))
        avg = lambda k: jnp.sum(m * jnp.stack([jnp.asarray(getattr(f, k), float)  # noqa: E731
                                               for f in feeds])) / total
        return cls(total, total / vol, avg("sulfur"), avg("nitrogen"), avg("ccr"),
                   avg("nickel_vanadium"))


@dataclass
class CokerParams(ParamsMixin):
    """Delayed coker parameters.

    Attributes:
        coke_per_ccr: Coke wt% per wt% CCR (Gary et al., 1.6).
        gas_intercept, gas_per_ccr: Gas (C4-) wt% = a + b CCR (7.8, 0.144).
        gasoline_intercept, gasoline_per_ccr: Gasoline wt% = a + b CCR
            (11.29, 0.343).
        gasoline_vol_k: Gasoline vol% = k / (131.5 + API) x wt% (186.5).
        gas_oil_vol_k: Gas oil vol% = k / (131.5 + API) x wt% (155.5).
        dry_gas_share: Dry gas (H2, CO2, C1, C2) mass share of the
            hydrocarbon gas, from Gary et al. Table 5.8 (0.623).
        diesel_share: Coker diesel (light coker gas oil) mass share of the
            gas oil, from Gary et al.'s 67.3/32.7 vol% split at 30/13 API
            (0.648).
        diesel_sg_offset: Diesel SG = gas oil SG - offset, from the same
            split (0.034); the heavy gas oil takes the volume left.
        sulfur_split: Shares of feed S to (gas as H2S, naphtha, diesel, gas
            oil, coke); sum 1. Gary et al. Table 5.9 (0.30, 0.05, 0.154,
            0.196, 0.30).
        nitrogen_split: Shares of feed N to (gas as NH3, naphtha, diesel,
            gas oil, coke); sum 1. Gary et al. Table 5.9 (0, 0.01, 0.02,
            0.22, 0.75).
        naphtha_olefins_vol, diesel_olefins_vol: ILLUSTRATIVE. Olefins, vol%
            (40, 25).
        drum_P, drum_P_ref: Drum pressure and its base, bar gauge (2.76:
            40 psig, inside Table 5.5's 35-45 psig).
        coil_outlet_T, coil_outlet_T_ref: Heater outlet temperature and its
            base, K (768.15, 495 C).
        recycle, recycle_ref: Recycle ratio (recycle / fresh feed) and its
            base (0.05).
        coke_per_bar, coke_per_K, coke_per_recycle: ILLUSTRATIVE. Relative
            change of the coke yield per bar of drum pressure (+0.04), per K
            of coil outlet (-0.002) and per unit of recycle ratio (+0.6).
            Higher pressure or recycle makes more coke and gas (Gary et al.
            Table 5.4); a hotter coil less coke (Sawarkar et al. Table 9;
            Gary et al. Table 5.4 says more).
        gas_per_bar, gas_per_K, gas_per_recycle: ILLUSTRATIVE. The same for
            the gas yield (+0.03, +0.001, +0.4).
        yield_model: ``"correlation"`` (Gary et al.) or ``"kinetic"``: the
            coke from Del Bianco et al.'s scheme in its long-time limit,
            anchored to the correlation at the base temperature (see the
            module docstring). ``coke_per_K`` is not used by it.
        kinetic_ref_ccr: CCR of Del Bianco's residue, wt% (20.8), where the
            kinetic scheme is used unscaled.
    """

    coke_per_ccr: float = 1.6
    gas_intercept: float = 7.8
    gas_per_ccr: float = 0.144
    gasoline_intercept: float = 11.29
    gasoline_per_ccr: float = 0.343
    gasoline_vol_k: float = 186.5
    gas_oil_vol_k: float = 155.5
    dry_gas_share: float = 0.623
    diesel_share: float = 0.648
    diesel_sg_offset: float = 0.034
    sulfur_split: tuple = (0.30, 0.05, 0.154, 0.196, 0.30)
    nitrogen_split: tuple = (0.0, 0.01, 0.02, 0.22, 0.75)
    naphtha_olefins_vol: float = 40.0
    diesel_olefins_vol: float = 25.0
    drum_P: float = 2.76
    drum_P_ref: float = 2.76
    coil_outlet_T: float = 768.15
    coil_outlet_T_ref: float = 768.15
    recycle: float = 0.05
    recycle_ref: float = 0.05
    coke_per_bar: float = 0.04
    coke_per_K: float = -0.002
    coke_per_recycle: float = 0.6
    gas_per_bar: float = 0.03
    gas_per_K: float = 0.001
    gas_per_recycle: float = 0.4
    yield_model: str = "correlation"
    kinetic_ref_ccr: float = DEL_BIANCO["ccr_wt"]


#: Range of feed CCR (wt%) the correlation is meant for; outside it the
#: unit warns, and never clips.
CCR_RANGE = (4.0, 30.0)

#: The yield models :class:`CokerParams` accepts.
YIELD_MODELS = ("correlation", "kinetic")


class DelayedCoker:
    """A delayed coking unit.

    Args:
        params: :class:`CokerParams`.

    Example:
        >>> feed = CokerFeed.from_properties(10.0, sg=1.01, sulfur_wt=3.0, ccr_wt=19.5)
        >>> out = DelayedCoker(CokerParams()).solve(feed)
        >>> round(float(out["yield.coke"]), 3)
        0.312
    """

    def __init__(self, params: CokerParams | None = None):
        self.params = CokerParams() if params is None else params

    def _check(self, feed: CokerFeed):
        for name in ("mass", "SG"):
            v = getattr(feed, name)
            try:
                if float(v) <= 0.0:
                    raise ValueError(f"feed.{name} must be positive, got {float(v)}")
            except (TypeError, jax.errors.ConcretizationTypeError):
                pass
        for name in ("sulfur", "nitrogen", "ccr", "nickel_vanadium"):
            try:
                if float(getattr(feed, name)) < 0.0:
                    raise ValueError(f"feed.{name} must be nonnegative")
            except (TypeError, jax.errors.ConcretizationTypeError):
                pass
        p = self.params
        for name, split in (("sulfur_split", p.sulfur_split), ("nitrogen_split", p.nitrogen_split)):
            if len(split) != 5 or abs(sum(split) - 1.0) > 1e-9:
                raise ValueError(f"{name} must have 5 shares summing to 1")
        try:
            ccr = 100.0 * float(feed.ccr)
        except (TypeError, jax.errors.ConcretizationTypeError):
            return
        if not CCR_RANGE[0] <= ccr <= CCR_RANGE[1]:
            import warnings
            warnings.warn(f"feed CCR {ccr:.1f} wt% is outside the correlation's range "
                          f"{CCR_RANGE}; yields are extrapolated", CokerRangeWarning)

    @staticmethod
    def _check_kinetic_T(T):
        try:
            t = float(T)
        except (TypeError, jax.errors.ConcretizationTypeError):
            return
        lo, hi = DEL_BIANCO["T_range"]
        if not lo <= t <= hi:
            import warnings
            warnings.warn(f"reaction temperature {t - 273.15:.1f} C is outside Del Bianco's "
                          f"data ({lo - 273.15:.0f}-{hi - 273.15:.0f} C); the kinetics are "
                          "extrapolated", CokerRangeWarning)

    def solve(self, feed: CokerFeed | Sequence[CokerFeed], **overrides) -> dict:
        """Yields, product rates and properties, and balances.

        Args:
            feed: One :class:`CokerFeed`, or several (pooled first).
            **overrides: Numeric :class:`CokerParams` fields to replace
                (traceable), e.g. ``drum_P=jnp.asarray(2.0)``.

        Returns:
            A flat dict:

            * ``yield.<product>``: mass fraction of feed, for each of
              :data:`PRODUCTS`;
            * ``<product>.rate``;
            * ``naphtha.SG``, ``diesel.SG``, ``gas_oil.SG``;
            * ``<liquid>.S_wt``, ``<liquid>.N_wppm``, ``coke.S_wt``,
              ``coke.NiV_wppm``;
            * ``naphtha.olefins_vol``, ``diesel.olefins_vol``;
            * ``naphtha.volume_yield``, ``gas_oil.volume_yield``;
            * ``feed.*`` of the pooled feed;
            * ``kinetic.T_reaction``, ``kinetic.T_base`` (K), with
              ``yield_model="kinetic"`` only;
            * ``balance.mass`` / ``.S`` / ``.N`` / ``.NiV`` (relative closure).
        """
        if not isinstance(feed, CokerFeed):
            feed = CokerFeed.blend(list(feed))
        self._check(feed)
        p = replace(self.params, **overrides) if overrides else self.params
        if p.yield_model not in YIELD_MODELS:
            raise ValueError(f"yield_model must be one of {YIELD_MODELS}, got {p.yield_model!r}")
        g = lambda k: jnp.asarray(getattr(p, k), dtype=float)  # noqa: E731
        ccr = 100.0 * jnp.asarray(feed.ccr, float)
        sg = jnp.asarray(feed.SG, float)
        api = api_from_sg(sg)

        dP = g("drum_P") - g("drum_P_ref")
        dT = g("coil_outlet_T") - g("coil_outlet_T_ref")
        dR = g("recycle") - g("recycle_ref")
        if p.yield_model == "kinetic":
            T_base = kinetic_base_T(g("coke_per_ccr"), g("kinetic_ref_ccr"))
            T_rx = T_base + dT
            self._check_kinetic_T(T_rx)
            # A2 scaled by the correlation's coke odds (1 at Del Bianco's residue):
            # at T_base the selectivity is the correlation's coke for any CCR
            k1, k2, _ = del_bianco_rates(T_rx)
            k1b, k2b, _ = del_bianco_rates(T_base)
            s_c = g("coke_per_ccr") * ccr / 100.0
            k2 = k2 * (k1b / k2b) * s_c / (1.0 - s_c)
            coke = k2 / (k1 + k2) * (1.0 + g("coke_per_bar") * dP
                                     + g("coke_per_recycle") * dR)
            out_T = {"kinetic.T_reaction": T_rx, "kinetic.T_base": T_base}
        else:
            coke = g("coke_per_ccr") * ccr * (1.0 + g("coke_per_bar") * dP + g("coke_per_K") * dT
                                              + g("coke_per_recycle") * dR) / 100.0
            out_T = {}
        gas = (g("gas_intercept") + g("gas_per_ccr") * ccr) * (
            1.0 + g("gas_per_bar") * dP + g("gas_per_K") * dT + g("gas_per_recycle") * dR) / 100.0
        naphtha = (g("gasoline_intercept") + g("gasoline_per_ccr") * ccr) / 100.0
        gas_oil = 1.0 - coke - gas - naphtha

        S = jnp.asarray(feed.sulfur, float)
        N = jnp.asarray(feed.nitrogen, float)
        ss = jnp.asarray(p.sulfur_split, float)
        ns = jnp.asarray(p.nitrogen_split, float)
        h2s = ss[0] * S * MW_H2S / MW_S
        nh3 = ns[0] * N * MW_NH3 / MW_N
        hc_gas = gas - h2s - nh3
        dry = g("dry_gas_share") * hc_gas
        lpg = hc_gas - dry
        diesel = g("diesel_share") * gas_oil
        hgo = gas_oil - diesel
        y = dict(zip(PRODUCTS, (dry, lpg, h2s, nh3, naphtha, diesel, hgo, coke)))

        sg_naphtha = sg * (131.5 + api) / g("gasoline_vol_k")
        sg_go = sg * (131.5 + api) / g("gas_oil_vol_k")
        sg_diesel = sg_go - g("diesel_sg_offset")
        # the heavy gas oil takes the volume the gas oil has left
        sg_hgo = hgo / (gas_oil / sg_go - diesel / sg_diesel)

        F = jnp.asarray(feed.mass, float)
        out = {f"yield.{k}": v for k, v in y.items()}
        out.update(out_T)
        out.update({f"{k}.rate": v * F for k, v in y.items()})
        out.update({"naphtha.SG": sg_naphtha, "diesel.SG": sg_diesel, "gas_oil.SG": sg_hgo,
                    "naphtha.volume_yield": naphtha * sg / sg_naphtha,
                    "gas_oil.volume_yield": gas_oil * sg / sg_go,
                    "naphtha.olefins_vol": g("naphtha_olefins_vol"),
                    "diesel.olefins_vol": g("diesel_olefins_vol")})
        for i, k in enumerate(("naphtha", "diesel", "gas_oil", "coke")):
            out[f"{k}.S_wt"] = 100.0 * ss[i + 1] * S / y[k]
            out[f"{k}.N_wppm"] = 1e6 * ns[i + 1] * N / y[k]
        out["coke.NiV_wppm"] = 1e6 * jnp.asarray(feed.nickel_vanadium, float) / coke
        for f in fields(feed):
            out[f"feed.{f.name}"] = jnp.asarray(getattr(feed, f.name), float)
        # balances: products against feed, relative
        tot = sum(y.values())
        s_out = (h2s * MW_S / MW_H2S + sum(ss[i + 1] * S for i in range(4)))
        n_out = (nh3 * MW_N / MW_NH3 + sum(ns[i + 1] * N for i in range(4)))
        out["balance.mass"] = tot - 1.0
        out["balance.S"] = jnp.where(S > 0, (s_out - S) / jnp.where(S > 0, S, 1.0), 0.0)
        out["balance.N"] = jnp.where(N > 0, (n_out - N) / jnp.where(N > 0, N, 1.0), 0.0)
        out["balance.NiV"] = jnp.asarray(0.0)      # all of it is in the coke by construction
        return out

    def yields(self, feed, **overrides) -> Array:
        """``(len(PRODUCTS),)`` mass yields, in :data:`PRODUCTS` order."""
        o = self.solve(feed, **overrides)
        return jnp.stack([o[f"yield.{k}"] for k in PRODUCTS])


class CokerRangeWarning(UserWarning):
    """Feed CCR outside the correlation's range (extrapolated, not clipped)."""
