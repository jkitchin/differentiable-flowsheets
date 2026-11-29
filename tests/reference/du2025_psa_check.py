"""Du et al. (2025): the hydrogen PSA ``Upf11`` (#542).

    DIFFLOW_DU2025_DATA=<data> PYTHONPATH=src:. python -m pytest tests/reference/du2025_psa_check.py -v -s

Needs the benchmark data (pounce is not needed). The CCR reformer solve in
the last test takes several minutes. Checks:

1. **Identification, from the routing.** ``Upf11``'s three batches each take
   one gas: the reformer's gas through the splitter that also supplies the
   diesel/jet hydrotreaters' H2 co-feeds (``m32``), the VGO hydrotreater's
   gas (``m33``) and the hydrocracker's gas (``m34``). Its 37 % outlet joins
   the purchased raw material ``s11``, the costliest one in the benchmark, on
   the header that supplies the H2 co-feeds of the hydrocracker, the VGO
   hydrotreater, S Zorb and the naphtha hydrotreater. Its 60 % outlet goes to
   the fuel-gas mixer. That is a hydrogen PSA: H2 product to the
   high-pressure header, tail gas to fuel. "Consistent", not proven.
2. **Calibration.** The benchmark gives no feed composition, so one is
   ASSUMED: difflow's CCR reformer net gas on its own test naphtha, for
   ``m32``. With an assumed purity, the product's mass yield fixes the
   recovery (:func:`~du2025.units.psa_recovery_for_yield`).
3. **Feasibility.** The yields are the same for all three feeds. A recovery
   above 1 means no PSA reaches the published yield on that feed at that
   purity; the minimum feed H2 content that could is reported, and the
   highest product purity the yield allows on the reformer gas.

Result (recorded in the docs, "Calibrating difflow units into the
benchmark"): the routing is a PSA's, but the published 37.1 wt% product is
more mass than the H2 in difflow's reformer gas (19.1 wt%) can supply at
99 mol% or above. The yield needs a product of at most 96.3 mol% H2 (impurity
in the feed's mix) or 89.4 mol% (methane). So ``Upf11`` is kept as a
fixed-yield block (``FIXED_YIELD_UNITS``).
"""

import jax
import numpy as np
import pytest

from difflow_refinery.benchmarks import du2025
from difflow_refinery.benchmarks.du2025.units import (PSA_FEEDS, PSA_OUTLETS, PSA_UNIT,
                                                      psa_mass_yields, psa_recovery_for_yield)

jax.config.update("jax_enable_x64", True)
CASE = du2025.find_case(1)
pytestmark = pytest.mark.skipif(CASE is None, reason="benchmark data not fetched")

PURITIES = (0.999, 0.99, 0.95, 0.90)


@pytest.fixture(scope="module")
def data():
    return du2025.load_case(CASE)


def _routing(data):
    src, dst = {}, {}
    for u, s in data.sets["OU"]:
        src[s] = u
    for u, s in data.sets["IU"]:
        dst.setdefault(s, []).append(u)
    return src, dst


def _gamma(data, m, s):
    return data.param("gamma")[(PSA_UNIT, m, s)]


def test_identification_from_routing(data):
    src, dst = _routing(data)
    # one feed per batch, and where each comes from
    feeds = {m: s for (u, m, s) in data.sets["IM"] if u == PSA_UNIT}
    assert feeds == PSA_FEEDS
    assert src["s244"] == "Usplit4" and src["s214"] == "Upf18" and src["s131"] == "Upf7"
    # Usplit4 splits the reformer's gas (Upf14 -> s238) among the H2 users
    assert src["s238"] == "Upf14"
    users = {dst[s][0] for (u, s) in data.sets["OU"] if u == "Usplit4"}
    assert {"Upd0", "Upd1", "Upd2", "Upf11"} <= users
    # the product joins the purchased s11 on the header feeding the H2 co-feeds
    prod, tail = PSA_OUTLETS["product"], PSA_OUTLETS["tail_gas"]
    assert dst[prod] == ["Umix24"] and dst["s11"] == ["Umix24"]
    cost = data.param("c_M")
    assert cost[("s11",)] == max(cost.values())
    header = [s for (u, s) in data.sets["OU"] if u == "Umix24"]
    split = dst[header[0]][0]
    served = {dst[s][0] for (u, s) in data.sets["OU"] if u == split}
    assert {"Upf7", "Upf18", "Upd4", "Upf17"} == served
    # the tail gas goes to the fuel-gas mixer, with the GFUs' and S Zorb's gas
    assert dst[tail] == ["Umix2"]
    print(f"\n{PSA_UNIT}: feeds {feeds}; product {prod} -> Umix24 -> {split} -> {sorted(served)}")


def test_yields_identical_across_feeds(data):
    for m in PSA_FEEDS:
        assert _gamma(data, m, PSA_OUTLETS["product"]) == 0.3714
        assert _gamma(data, m, PSA_OUTLETS["tail_gas"]) == 0.5957


def _min_h2_fraction(product_yield, purity, impurity):
    """Lowest feed H2 mole fraction at which recovery 1 gives the yield."""
    lo, hi = 1e-6, 1.0 - 1e-12
    for _ in range(80):
        x = 0.5 * (lo + hi)
        feed = {"hydrogen": x, **{g: (1 - x) * v for g, v in impurity.items()}}
        if float(psa_recovery_for_yield(feed, product_yield, purity)) > 1.0:
            lo = x
        else:
            hi = x
    return hi


def test_feasibility_bound(data):
    """Minimum feed H2 for the published yield, lightest impurity (methane)."""
    y = _gamma(data, "m32", PSA_OUTLETS["product"])
    print("\npurity  min H2 mol% (CH4 impurity)  min H2 mol% (C1:C2:C3 = 2:1:1)")
    for p in PURITIES:
        a = _min_h2_fraction(y, p, {"methane": 1.0})
        b = _min_h2_fraction(y, p, {"methane": 0.5, "ethane": 0.25, "propane": 0.25})
        print(f"{p:6.3f}  {100 * a:8.1f}  {100 * b:8.1f}")
        assert 0.0 < a < b < 1.0


@pytest.fixture(scope="module")
def reformer_gas():
    import difflow_refinery.hydrogen as h2
    from difflow_refinery.reforming import lean_naphtha
    from difflow_refinery.reforming.ccr import CCRReformer, ccr_reformer_params
    res = CCRReformer(ccr_reformer_params(feed_sulfur_wppm=0.5)).solve(lean_naphtha())
    return np.asarray(h2.Producer.from_reformer(res.reformer).flows)


def test_calibrate_on_reformer_gas(data, reformer_gas):
    from difflow_refinery.hydrogen.network import HEADER_GASES, MW
    F = reformer_gas
    y = _gamma(data, "m32", PSA_OUTLETS["product"])
    x = F / F.sum()
    print("\nASSUMED m32 feed (difflow CCR net gas, mol%):",
          {g: round(100 * v, 2) for g, v in zip(HEADER_GASES, x) if v > 1e-4})
    print(f"H2: {100 * x[0]:.1f} mol%, {100 * F[0] * MW[0] / (F @ MW):.1f} wt%")
    print("purity  recovery for product yield 0.3714")
    for p in PURITIES:
        R = float(psa_recovery_for_yield(F, y, p))
        prod, tail = psa_mass_yields(F, R, p)
        assert float(prod) == pytest.approx(y, rel=1e-12)
        assert float(prod + tail) == pytest.approx(1.0, abs=1e-14)
        print(f"{p:6.3f}  {R:7.3f}{'  (infeasible: > 1)' if R > 1 else ''}")
    # the highest purity the yield allows (recovery 1), for two product impurities:
    # the feed's impurity mix (hydrogen.PSA's convention) and methane alone
    per_h2 = y * (F @ MW) / F[0]
    imp = F.copy()
    imp[0] = 0.0
    for name, m in (("feed impurity mix", imp @ MW / imp.sum()), ("methane", MW[1])):
        top = 1.0 / (1.0 + (per_h2 - MW[0]) / m)
        print(f"highest purity at recovery 1, impurity = {name}: {100 * top:.1f} mol%")
        assert top < 0.97
