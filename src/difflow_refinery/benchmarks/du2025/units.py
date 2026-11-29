"""difflow units mapped onto benchmark process units (#533).

Each mapping does three things:

* it builds the unit's feed from the benchmark inlet's properties;
* it lumps the unit's products onto the benchmark's outlet streams;
* it names the calibration knobs, with their bounds.

:func:`~.calibration.calibrate` fits the knobs to the benchmark yields, and
:func:`~.calibration.substitute` writes the calibrated unit back.

**FCC** (``Upf3``, ``Upf4``). The outlets were identified from the stream
routing and the published properties (#533):

| Benchmark outlet | Evidence | Lump |
|---|---|---|
| s137 / s138 | published sulfur 90 wt%, sent to sulfur recovery (`Upf16`) | sour gas |
| s223 / s224 | sent to fuel-gas processing (`Upf15`) | dry gas |
| s29 / s39 | SG 0.58, sent to gas fractionation | LPG |
| s32 / s40 | RON 92-94, olefins 27.5-38 vol% | gasoline |
| s24 / s34 | cetane index 26-27 | LCO |
| s33 / s41 | SG 1.07-1.08, CCR 6 | slurry |
| s28 / s38 | sent to fuel | coke |
| s61 / s62 | a 0.1 % product | loss (not modelled) |

The sour gas is not H2S alone. ``Upf3`` sends 1.8 % of a 0.24 wt% sulfur
feed there, but that feed can make at most 0.26 % H2S. Its sulfur-free
recracking batch ``m10`` sends 24 %. So sour gas and dry gas are calibrated
as one lump, and the benchmark's split between them is not reproduced.

The knobs are catalyst activity; the riser outlet temperature (490-560 C);
the fractionator gasoline/LCO and LCO/slurry cut points (180-240 C and
320-400 C); multipliers on the dry-gas and coke rate constants (0.2-5x); and
the feed preheat temperature (150-350 C), which sets the coke in heat
balance. A soft target keeps the regenerator near 700 C, on the physical
branch of the heat balance. The kinetic constants are ILLUSTRATIVE (``fcc/CLAUDE.md``), and
calibrating them to the benchmark's perturbed yields does not validate them.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np

#: FCC outlet streams per benchmark unit, by lump (see the module docstring).
FCC_OUTLETS = {
    "Upf3": {"acid_gas": "s137", "dry_gas": "s223", "lpg": "s29", "gasoline": "s32",
             "lco": "s24", "slurry": "s33", "coke": "s28", "loss": "s61"},
    "Upf4": {"acid_gas": "s138", "dry_gas": "s224", "lpg": "s39", "gasoline": "s40",
             "lco": "s34", "slurry": "s41", "coke": "s38", "loss": "s62"},
}

#: Calibrated lumps, in order: (name, FCC output keys summed).
FCC_LUMPS = (("dry_gas+acid_gas", ("yield.dry_gas", "yield.h2s")),
             ("lpg", ("yield.lpg",)), ("gasoline", ("yield.gasoline",)),
             ("lco", ("yield.lco",)), ("slurry", ("yield.slurry",)),
             ("coke", ("yield.coke",)))

#: Knobs: (name, lower, upper, start).
FCC_KNOBS = (("activity", 0.2, 5.0, 1.0),
             ("riser_outlet_T", 763.15, 833.15, 793.15),
             ("gasoline_cut", 453.15, 513.15, 494.15),
             ("lco_cut", 593.15, 673.15, 616.15),
             ("dry_gas_rate", 0.2, 5.0, 1.0),
             ("coke_rate", 0.2, 5.0, 1.0),
             ("feed_T", 423.15, 623.15, 500.0))


def fcc_feed(base, *, sg, sulfur_wt, ccr_wt=0.0, nickel_vanadium_wppm=0.0):
    """An :class:`~difflow_refinery.fcc.FCCFeed` with the benchmark's
    properties. ``base`` supplies the boiling point, MW and the rest. Watson K
    follows the new SG, so the feed stays self-consistent."""
    sg = jnp.asarray(sg, float)
    return dataclasses.replace(
        base, SG=sg, sulfur=jnp.asarray(sulfur_wt, float) / 100.0,
        ccr=jnp.asarray(ccr_wt, float) / 100.0,
        nickel_vanadium=jnp.asarray(nickel_vanadium_wppm, float) * 1e-6,
        Kw=(1.8 * base.Tb) ** (1.0 / 3.0) / sg)


#: Regenerator temperature the calibration steers toward (K), and the scale
#: that makes a 30 K miss count like a 0.3 wt% yield miss. Without it the fit
#: can land on the heat balance's hot branch (regenerator ~1290 K, near a
#: turning point where a 1e-4 change in feed SG loses the solution).
FCC_REGEN_T_TARGET = 973.15
FCC_REGEN_T_SCALE = 1.0e4


def fcc_predict(unit, feed, theta, *, with_regenerator: bool = False):
    """FCC yields on feed, lumped as :data:`FCC_LUMPS`, at knobs ``theta``.

    With ``with_regenerator=True`` a last entry
    ``(T_regenerator - FCC_REGEN_T_TARGET) / FCC_REGEN_T_SCALE`` is appended
    (target 0), for :func:`~.calibration.calibrate`. Under ``jax.jacfwd``,
    ``theta`` and the feed's fields are traceable.
    """
    a, rot, gcut, lcut, mdg, mck, tf = (theta[i] for i in range(7))
    k = unit.theta(feed)["params"]["k_ref"]
    react = unit.scheme.reactions if hasattr(unit.scheme, "reactions") else None
    mult = _rate_multipliers(unit, mdg, mck, k.shape[0], react)
    o = unit.solve(feed, activity=a, riser_outlet_T=rot, gasoline_cut=gcut, lco_cut=lcut,
                   feed_T=tf, k_ref=k * mult)["outputs"]
    y = jnp.stack([sum(o[key] for key in keys) for _, keys in FCC_LUMPS])
    if with_regenerator:
        y = jnp.concatenate([y, ((o["regenerator_T"] - FCC_REGEN_T_TARGET)
                                 / FCC_REGEN_T_SCALE)[None]])
    return y


def _rate_multipliers(unit, mdg, mck, n, reactions):
    """Multipliers on the rate constants of the reactions to dry gas and coke."""
    ones = jnp.ones(n)
    if reactions is None:  # pragma: no cover - every scheme lists its reactions
        return ones
    out = []
    for r in reactions:
        prod = getattr(r, "product", "")
        prods = prod if isinstance(prod, (tuple, list)) else (prod,)
        out.append(mdg if "dry_gas" in prods else mck if "coke" in prods else 1.0)
    return jnp.stack([jnp.asarray(v, float) for v in out])


def fcc_targets(base) -> np.ndarray:
    """A benchmark FCC batch's yields lumped as :data:`FCC_LUMPS` (``base``
    from :func:`~.calibration.unit_base`); an outlet the batch lacks is 0."""
    y = dict(zip(base.outlets, base.yields))
    o = {k: y.get(v, 0.0) for k, v in FCC_OUTLETS[base.unit].items()}
    # the FCC's product slate sums to 1, so the 0.1 % loss rides in gasoline
    return np.array([o["dry_gas"] + o["acid_gas"], o["lpg"], o["gasoline"] + o["loss"],
                     o["lco"], o["slurry"], o["coke"]])


def is_cracking_batch(base) -> bool:
    """Whether an FCC batch has the gas-oil product slate (LCO, slurry, coke)
    the VGO kinetics describe. ``Upf3``'s ``m10`` -- a light, sulfur-free feed
    with only gas, LPG and gasoline outlets -- is a recracking batch the
    model does not cover."""
    o = FCC_OUTLETS[base.unit]
    return all(o[k] in base.outlets for k in ("lco", "slurry", "coke"))


def fcc_outlet_yields(base, lumped) -> np.ndarray:
    """Lumped FCC yields back onto the benchmark outlets (``base.outlets``
    order). The dry-gas+acid-gas lump keeps the benchmark's split, and the
    loss stream keeps its yield, taken from the gasoline."""
    y = dict(zip(base.outlets, base.yields))
    o = FCC_OUTLETS[base.unit]
    dg = lumped[0]
    a, d = y.get(o["acid_gas"], 0.0), y.get(o["dry_gas"], 0.0)
    share = a / (a + d) if a + d > 0 else 0.0
    loss = y.get(o["loss"], 0.0)
    out = {o["acid_gas"]: dg * share, o["dry_gas"]: dg * (1 - share), o["lpg"]: lumped[1],
           o["gasoline"]: lumped[2] - loss, o["lco"]: lumped[3],
           o["slurry"]: lumped[4], o["coke"]: lumped[5], o["loss"]: loss}
    return np.array([out[s] for s in base.outlets])


# --------------------------------------------------------------------------- #
# Fixed-yield blocks (#537)                                                    #
# --------------------------------------------------------------------------- #

#: The benchmark units kept as fixed-yield blocks, and what they are
#: (identified from the data in #530/#532: routing, yields, fixed products).
#: #537 added the first six; ``Upf11`` joined in #542 (a PSA whose published
#: yields no difflow PSA reaches at a normal purity; see :func:`psa_recovery_for_yield`).
FIXED_YIELD_UNITS = {"Upf19": "solvent deasphalter",
                     "Upf12": "aromatics extraction (purchased feed)",
                     "Upf13": "aromatics extraction (reformate)",
                     "Upf5": "gas fractionation", "Upf6": "gas fractionation",
                     "Upf10": "MTBE / C4",
                     "Upf11": "hydrogen PSA"}

#: Benchmark property index -> the difflow name a downstream unit reads
#: (:mod:`difflow_refinery.blending` keys, plus S_wt/CCR_wt/NiV_wppm/N_wppm).
#: Only indices identified with high or medium confidence (#532).
BENCHMARK_KEYS = {"Q168": "SG", "Q0": "S_wt", "Q2": "RON", "Q4": "MON",
                  "Q51": "olefins_vol", "Q11": "aromatics_vol", "Q13": "benzene_vol",
                  "Q21": "CCR_wt", "Q25": "NiV_wppm", "Q18": "N_wppm"}


# --------------------------------------------------------------------------- #
# Hydrogen PSA, Upf11 (#542)                                                   #
# --------------------------------------------------------------------------- #

#: ``Upf11``'s streams, identified from the routing (#542; checked by hand in
#: ``tests/reference/du2025_psa_check.py``). Each batch has one feed and the
#: same two yields: product 0.3714, tail gas 0.5957 (0.033 is not accounted for).
PSA_UNIT = "Upf11"
PSA_OUTLETS = {"product": "s199", "tail_gas": "s71"}
PSA_FEEDS = {"m32": "s244",   # reformer gas (Upf14 -> s238 -> H2 splitter Usplit4)
             "m33": "s214",   # VGO hydrotreater (Upf18) gas
             "m34": "s131"}   # hydrocracker (Upf7) gas


def _psa_terms(feed, purity):
    from difflow_refinery.hydrogen.network import H2, MW, gas_vector
    F = gas_vector(feed)
    y = jnp.asarray(purity, dtype=float)
    imp = F.at[H2].set(0.0)
    m_imp = (imp @ MW) / jnp.maximum(jnp.sum(imp), 1e-300)
    # product kg per mol of H2 in it; its impurity has the feed's impurity mix
    # (the convention of hydrogen.PSA on a header)
    per_h2 = MW[H2] + (1.0 - y) / y * m_imp
    return F[H2], F @ MW, per_h2


def _check_psa_args(feed, purity):
    from difflow_refinery.hydrogen.network import H2, gas_vector
    try:
        y, h = float(purity), float(gas_vector(feed)[H2])
    except Exception:   # traced: nothing to check
        return
    if not 0.0 < y <= 1.0:
        raise ValueError(f"purity is a mole fraction in (0, 1], got {y}")
    if not h > 0.0:
        raise ValueError("the PSA feed carries no hydrogen")


def psa_mass_yields(feed, recovery, purity):
    """Mass yields of a :class:`~difflow_refinery.hydrogen.PSA` on one feed gas.

    The product carries ``recovery`` of the feed H2 at mole fraction
    ``purity``, with the feed's impurity mix; the tail gas is the rest, so
    the two yields sum to 1.

    Args:
        feed: Feed flows on :data:`~difflow_refinery.hydrogen.HEADER_GASES`
            (``{gas: mol/s}`` or an array); only the composition matters.
        recovery: H2 recovery to product (fraction).
        purity: Product H2 mole fraction.

    Returns:
        ``(product, tail_gas)`` mass yields (kg per kg of feed).

    Raises:
        ValueError: If ``purity`` is outside (0, 1] or the feed has no H2
            (concrete arguments only).

    Example:
        >>> psa_mass_yields({"hydrogen": 0.9, "methane": 0.1}, 0.9, 0.999)  # doctest: +SKIP
    """
    _check_psa_args(feed, purity)
    h2, mass, per_h2 = _psa_terms(feed, purity)
    product = jnp.asarray(recovery, dtype=float) * h2 * per_h2 / mass
    return product, 1.0 - product


def psa_recovery_for_yield(feed, product_yield, purity):
    """The H2 recovery at which :func:`psa_mass_yields` gives ``product_yield``.

    Closed form: with a feed composition and a purity assumed, the product's
    mass yield fixes the recovery (two yields, one of them by difference,
    identify one knob). A result above 1 means no PSA reaches that yield at
    that purity on that feed; it is returned, not clipped.

    Args:
        feed: Feed flows on :data:`~difflow_refinery.hydrogen.HEADER_GASES`.
        product_yield: Product mass yield (kg per kg of feed).
        purity: Assumed product H2 mole fraction.

    Returns:
        The recovery (fraction; > 1 is infeasible).

    Raises:
        ValueError: As :func:`psa_mass_yields`.
    """
    _check_psa_args(feed, purity)
    h2, mass, per_h2 = _psa_terms(feed, purity)
    return jnp.asarray(product_yield, dtype=float) * mass / (h2 * per_h2)


def fixed_yield_block(data, unit: str, batch: str | None = None, *, named: bool = True):
    """A :class:`~difflow_refinery.fixed_yield.FixedYieldBlock` from the benchmark.

    Args:
        data: The benchmark case.
        unit: A process unit, e.g. ``"Upf19"``.
        batch: Its batch; default the first.
        named: Key properties by :data:`BENCHMARK_KEYS` (dropping indices
            with no difflow name); ``False`` keeps the benchmark indices.

    Returns:
        The block: ``gamma`` for inlets and outlets, transfers from
        ``alpha`` (from the inlet named in ``QT``), fixed values from ``FIX``
        / ``FQ0`` (0 where ``FQ0`` is silent, as in the benchmark).
    """
    from difflow_refinery.fixed_yield import FixedYieldBlock
    from difflow_refinery.benchmarks.du2025.calibration import unit_base
    b = unit_base(data, unit, batch)
    key = (lambda q: BENCHMARK_KEYS.get(q)) if named else (lambda q: q)
    alpha, f0 = data.param("alpha"), data.param("FQ0")
    fix = set(data.sets["FIX"])
    transfer, fixed = {}, {}
    for o in b.outlets:
        for (s, s2, q), a in alpha.items():
            if s2 == o and s in b.inlets and key(q) and (o, q) not in fix:
                transfer.setdefault(o, {})[key(q)] = (s, a)
        for (s, q) in fix:
            if s == o and key(q):
                fixed.setdefault(o, {})[key(q)] = f0.get((s, q), 0.0)
    return FixedYieldBlock(f"{unit}.{b.batch}", dict(zip(b.inlets, b.gamma_in.tolist())),
                           dict(zip(b.outlets, b.gamma_out.tolist())), transfer, fixed)


def stream_from_solution(sol, unit: str, batch: str, s: str, *, named: bool = True):
    """The published flow of ``s`` in a unit batch, with its traced properties."""
    from difflow_refinery.fixed_yield import PropertyStream
    mass = sol["FVM"].get((unit, batch, s, "1"), 0.0)
    props = {}
    for (ss, q, t), v in sol.get("FQ", {}).items():
        if ss == s:
            k = BENCHMARK_KEYS.get(q) if named else q
            if k:
                props[k] = v
    return PropertyStream(jnp.asarray(mass), {k: jnp.asarray(v) for k, v in props.items()})
