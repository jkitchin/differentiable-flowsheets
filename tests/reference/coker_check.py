"""Delayed coker (#534), checked by hand.

    PYTHONPATH=src:. python -m pytest tests/reference/coker_check.py -v -s

1. Balances (mass, S, N; Ni+V all to coke) close over a range of feeds.
2. Coke yield vs CCR over 5-25 wt% follows the correlation the unit
   implements (Gary, Handwerk & Kaiser, 5th ed., ch. 5: 1.6 x CCR). This is
   a check of the transcription, not an independent validation.
3. AD gradients match central differences.
4. Against the two delayed cokers of Du et al. (2025) Case 2 (``Upd0``,
   ``Upd1``; paper Table 5): base yields at the published base feed, and the
   AD sensitivities with respect to feed SG, sulfur and CCR next to the
   published ``delta / Del``. Sign agreement and ratio are printed, not
   asserted. Needs the benchmark data (``du2025.fetch(cases=(2,))``).

Gary et al. (#545):

10. Table 5.5 is the correlation the unit implements (checked against the
    printed table); Tables 5.8 / 5.9 and Sec. 5.3 give the dry gas share,
    the S/N distributions and the gas oil split -- recomputed here.
11. Published yields for named residues: Gary et al. Table 5.11 (Arabian
    Medium VR) and DeBiase & Elliott (1982) via Sawarkar et al. Table 3 (six
    residues; their yields are "estimated at constant recycle ratio and
    pressure"). Printed with RMS; asserted only loosely.

Kinetic yield model (#546, ``CokerParams(yield_model="kinetic")``):

5. Del Bianco et al. (1993) Table 3: the Arrhenius parameters reproduce the
   tabulated rate constants at 410-470 C (to the printed precision, 2 %).
6. Del Bianco et al. Table 2: the batch scheme against the measured coke and
   distillate (Belaym VR, 410-470 C, up to 120 min); RMS printed, and the
   long-time selectivity against the 120 min points.
7. At the base temperature the kinetic coke equals the correlation's over
   5-25 wt% CCR (by construction), and the mass balance closes.
8. The temperature response: kinetic d ln(coke)/dT against the
   correlation's ILLUSTRATIVE coke_per_K.
9. Sloan et al. (1992), as quoted by Sawarkar et al., Can. J. Chem. Eng. 85
   (2007) 1, Table 7: a 20.5 wt% CCR feed, 0.2 -> 0.1 MPa drum pressure
   with 10 -> 5 % recycle, coke 32.1 -> 29.7 wt%. The ILLUSTRATIVE pressure
   and recycle levers against that one combined move (the pressures read as
   gauge; the source does not say).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from difflow_refinery.benchmarks import du2025
from difflow_refinery.coking import (DEL_BIANCO, PRODUCTS, CokerFeed, CokerParams, DelayedCoker,
                                     del_bianco_batch, del_bianco_rates)

jax.config.update("jax_enable_x64", True)

#: Case 2 coker outlets by product (identified from the published delta:
#: coke +0.0156 / wt% CCR, H2S +0.0035 / wt% S; routing in the case files).
CASE2_OUTLETS = {
    "Upd0": {"dry_gas": "s271", "lpg": "s273", "h2s": "s274", "naphtha": "s276",
             "diesel": "s275", "gas_oil": "s277", "coke": "s272"},
    "Upd1": {"dry_gas": "s279", "lpg": "s281", "naphtha": "s282", "diesel": "s278",
             "gas_oil": "s285", "coke": "s280"},
}
#: Case 2 property indices of the coker feed (Case 2 is anonymized afresh).
CASE2_PROPS = {"SG": "Q0", "S": "Q1", "CCR": "Q22"}


def test_balances_close():
    unit = DelayedCoker()
    for sg, s, ccr in ((0.95, 0.5, 5.0), (1.01, 3.0, 19.5), (1.06, 5.0, 25.0)):
        o = unit.solve(CokerFeed.from_properties(1.0, sg=sg, sulfur_wt=s, ccr_wt=ccr,
                                                 nitrogen_wppm=5000.0, nickel_vanadium_wppm=300.0))
        for k in ("balance.mass", "balance.S", "balance.N"):
            assert abs(float(o[k])) < 1e-12, k
        assert float(o["coke.NiV_wppm"]) * float(o["yield.coke"]) == pytest.approx(300.0)


def test_coke_trend_follows_correlation():
    unit = DelayedCoker()
    for ccr in np.linspace(5.0, 25.0, 9):
        o = unit.solve(CokerFeed.from_properties(1.0, sg=1.0, sulfur_wt=2.0, ccr_wt=ccr))
        assert float(o["yield.coke"]) == pytest.approx(1.6 * ccr / 100.0, rel=1e-12)


def test_gradients_fd():
    unit = DelayedCoker()

    def f(x):
        feed = CokerFeed.from_properties(1.0, sg=x[0], sulfur_wt=x[1], ccr_wt=x[2])
        return jnp.concatenate([unit.yields(feed, drum_P=x[3], recycle=x[4]),
                                jnp.stack([unit.solve(feed)["naphtha.SG"]])])

    x0 = jnp.array([1.01, 3.0, 19.5, 1.5, 0.1])
    J = np.asarray(jax.jacfwd(f)(x0))
    for i, h in enumerate((1e-5, 1e-4, 1e-3, 1e-4, 1e-5)):
        e = jnp.zeros(5).at[i].set(h)
        fd = (np.asarray(f(x0 + e)) - np.asarray(f(x0 - e))) / (2 * h)
        np.testing.assert_allclose(J[:, i], fd, rtol=1e-6, atol=1e-10)


CASE2 = du2025.find_case(2)


@pytest.mark.skipif(CASE2 is None, reason="Case 2 data not fetched")
@pytest.mark.parametrize("u", ["Upd0", "Upd1"])
def test_against_du2025_case2(u):
    from difflow_refinery.benchmarks.du2025.calibration import unit_base
    data = du2025.load_case(CASE2)
    b = unit_base(data, u)
    outlets = CASE2_OUTLETS[u]
    B = {k: b.props[q] for k, q in CASE2_PROPS.items()}
    unit = DelayedCoker()

    def y(x):  # (SG, S wt%, CCR wt%) -> yields on feed, PRODUCTS order
        return unit.yields(CokerFeed.from_properties(1.0, sg=x[0], sulfur_wt=x[1], ccr_wt=x[2]))

    x0 = jnp.array([B["SG"], B["S"], B["CCR"]])
    ours = dict(zip(PRODUCTS, np.asarray(y(x0))))
    J = dict(zip(PRODUCTS, np.asarray(jax.jacfwd(y)(x0))))
    pub = dict(zip(b.outlets, b.yields))
    print(f"\n{u}: base feed SG {B['SG']}, S {B['S']} wt%, CCR {B['CCR']} wt%")
    print(f"{'product':8s} {'ours':>7s} {'pub':>7s} | {'dSG ours':>9s} {'pub':>9s} | "
          f"{'dS ours':>9s} {'pub':>9s} | {'dCCR ours':>9s} {'pub':>9s}")
    agree = n = 0
    for k in PRODUCTS:
        s = outlets.get(k)
        if s is None:
            continue
        d_pub = [b.delta[CASE2_PROPS[p]][b.outlets.index(s)] for p in ("SG", "S", "CCR")]
        d_ours = J[k]
        for a, c in zip(d_ours, d_pub):
            if c != 0 and a != 0:
                n += 1
                agree += np.sign(a) == np.sign(c)
        print(f"{k:8s} {ours[k]:7.4f} {pub[s]:7.4f} | " + " | ".join(
            f"{a:9.5f} {c:9.5f}" for a, c in zip(d_ours, d_pub)))
    print(f"sign agreement where both nonzero: {agree}/{n}")


# ----- kinetic model (#546) ---------------------------------------------------

#: Del Bianco et al. (1993) Table 3: rate constants, 1e-2 /min, (k1, k2, k3).
DB_TABLE3 = {410: (1.19, 0.91, 0.21), 430: (3.36, 2.17, 0.80), 450: (8.95, 4.93, 2.84),
             470: (22.58, 10.71, 9.40)}

#: Del Bianco et al. (1993) Table 2: (T C, t min, coke wt%, distillate wt%);
#: runs with a coke entry (R49 has none; R55/B, deasphalted, is left out).
DB_TABLE2 = [(410, 15, 0.1, 13.9), (410, 30, 0.1, 23.9), (410, 60, 0.6, 36.6),
             (410, 120, 9.0, 53.2),
             (430, 3, 0.2, 16.0), (430, 5, 0.2, 19.4), (430, 15, 0.2, 35.4), (430, 30, 3.4, 51.6),
             (430, 60, 13.5, 60.9), (430, 120, 24.6, 60.1),
             (450, 3, 1.1, 24.2), (450, 8, 3.1, 44.2), (450, 15, 8.4, 57.7), (450, 30, 17.6, 62.9),
             (450, 60, 29.7, 63.0), (450, 120, 39.0, 60.0),
             (470, 1, 0.3, 25.4), (470, 3, 1.3, 45.7), (470, 5, 3.8, 51.3), (470, 8, 10.7, 61.6),
             (470, 15, 17.8, 64.9), (470, 30, 27.1, 68.1), (470, 60, 34.3, 63.8),
             (470, 120, 40.0, 60.0)]


def test_del_bianco_table3():
    for T, ks in DB_TABLE3.items():
        calc = [100.0 * float(k) for k in del_bianco_rates(T + 273.15)]
        for c, k in zip(calc, ks):
            assert c == pytest.approx(k, rel=0.02), (T, c, k)


def test_del_bianco_table2():
    err_c, err_d = [], []
    print("\nT C  t min  coke exp/model  distillate exp/model")
    for T, t, c, d in DB_TABLE2:
        o = del_bianco_batch(T + 273.15, t)
        mc, md = 100.0 * float(o["C"]), 100.0 * float(o["D"])
        err_c.append(mc - c)
        err_d.append(md - d)
        print(f"{T:4d} {t:5d}  {c:5.1f} / {mc:5.1f}   {d:5.1f} / {md:5.1f}")
    rc, rd = np.sqrt(np.mean(np.square(err_c))), np.sqrt(np.mean(np.square(err_d)))
    print(f"RMS: coke {rc:.1f} wt%, distillate {rd:.1f} wt%")
    for T in (430, 450, 470):
        k1, k2, _ = del_bianco_rates(T + 273.15)
        last = [c for TT, t, c, d in DB_TABLE2 if TT == T and t == 120][0]
        print(f"{T} C: long-time coke selectivity {100 * float(k2 / (k1 + k2)):.1f} wt%, "
              f"measured at 120 min {last:.1f}")
    assert rc < 5.0 and rd < 8.0


def test_kinetic_equals_correlation_at_base():
    corr, kin = DelayedCoker(), DelayedCoker(CokerParams(yield_model="kinetic"))
    for ccr in np.linspace(5.0, 25.0, 9):
        f = CokerFeed.from_properties(1.0, sg=1.0, sulfur_wt=2.0, ccr_wt=ccr)
        a, b = corr.solve(f), kin.solve(f)
        for k in PRODUCTS:
            assert float(b[f"yield.{k}"]) == pytest.approx(float(a[f"yield.{k}"]), abs=1e-14)
        assert abs(float(b["balance.mass"])) < 1e-12
    print(f"\nkinetic base reaction T {float(b['kinetic.T_base']) - 273.15:.1f} C")


def test_temperature_response():
    kin = DelayedCoker(CokerParams(yield_model="kinetic"))
    corr = DelayedCoker()
    print("\nCCR  d ln(coke)/dT kinetic  correlation (ILLUSTRATIVE), 1/K")
    for ccr in (5.0, 15.0, 25.0):
        f = CokerFeed.from_properties(1.0, sg=1.0, sulfur_wt=2.0, ccr_wt=ccr)
        dk = jax.grad(lambda T: jnp.log(kin.solve(f, coil_outlet_T=T)["yield.coke"]))(768.15)
        dc = jax.grad(lambda T: jnp.log(corr.solve(f, coil_outlet_T=T)["yield.coke"]))(768.15)
        print(f"{ccr:4.0f}  {float(dk):+.4f}  {float(dc):+.4f}")
        assert float(dk) < 0.0


def test_sloan_pressure_recycle():
    f = CokerFeed.from_properties(1.0, sg=1.03, sulfur_wt=3.0, ccr_wt=20.5)
    for model in ("correlation", "kinetic"):
        u = DelayedCoker(CokerParams(yield_model=model))
        old = float(u.solve(f, drum_P=2.0, recycle=0.10)["yield.coke"])
        new = float(u.solve(f, drum_P=1.0, recycle=0.05)["yield.coke"])
        print(f"\n{model}: coke {100 * old:.1f} -> {100 * new:.1f} wt%, ratio {old / new:.3f}; "
              f"Sloan et al. 32.1 -> 29.7, ratio {32.1 / 29.7:.3f}")
        assert old > new


# ----- Gary et al. (#545) -----------------------------------------------------

#: Gary et al. Table 5.8, delayed coker gas (S-free), mol%, with molar masses.
GARY_T58 = {"H2": (13.7, 2.016), "CO2": (0.2, 44.01), "CH4": (51.4, 16.043),
            "C2H4": (1.5, 28.054), "C2H6": (15.9, 30.069), "C3H6": (3.1, 42.081),
            "C3H8": (8.2, 44.096), "C4H8": (2.4, 56.107), "iC4": (1.0, 58.122),
            "nC4": (2.6, 58.122)}

#: residue: (API, CCR wt%, S wt%, gas C4-, naphtha, gas oil, coke wt%).
NAMED_RESIDUES = {
    "Arabian Medium VR (Gary T5.11)": (4.9, 23.3, 5.4, 9.3, 10.0, 46.7, 34.0),
    "Brega": (12.3, 14.6, 1.06, 7.0, 18.6, 52.4, 22.0),
    "Orinoco": (2.6, 23.3, 4.4, 16.3, 16.2, 29.6, 37.9),
    "Alaskan North Slope": (8.9, 16.1, 2.16, 11.3, 14.6, 47.6, 26.5),
    "Maya": (2.6, 25.5, 4.91, 13.2, 19.3, 29.2, 38.3),
    "Light Arabian": (7.4, 15.4, 4.1, 11.1, 16.1, 45.8, 27.0),
    "Heavy Arabian": (4.5, 24.2, 5.25, 13.2, 13.5, 40.4, 33.0),
}


def test_gary_sourced_constants():
    p = CokerParams()
    m = {k: x * mw for k, (x, mw) in GARY_T58.items()}
    dry = sum(m[k] for k in ("H2", "CO2", "CH4", "C2H4", "C2H6")) / sum(m.values())
    assert p.dry_gas_share == pytest.approx(dry, abs=5e-4)
    assert sum(m.values()) / 100.0 == pytest.approx(22.12, abs=0.06)     # the table's MW
    sg = lambda api: 141.5 / (131.5 + api)                               # noqa: E731
    light, heavy = 67.3 * sg(30.0), 32.7 * sg(13.0)
    assert p.diesel_share == pytest.approx(light / (light + heavy), abs=5e-4)
    assert p.diesel_sg_offset == pytest.approx((light + heavy) / 100.0 - sg(30.0), abs=5e-4)
    assert p.sulfur_split == (0.30, 0.017 + 0.033, 0.154, 0.196, 0.30)
    assert p.nitrogen_split == (0.0, 0.01, 0.02, 0.22, 0.75)


def test_named_residues():
    u = DelayedCoker()
    errs = []
    print("\nresidue                          gas        naphtha     gas oil     coke  (ours / published)")
    for name, (api, ccr, s, *pub) in NAMED_RESIDUES.items():
        o = u.solve(CokerFeed.from_properties(1.0, sg=141.5 / (131.5 + api), sulfur_wt=s, ccr_wt=ccr))
        ours = [100 * float(o["yield.dry_gas"] + o["yield.lpg"] + o["yield.h2s"] + o["yield.nh3"]),
                100 * float(o["yield.naphtha"]),
                100 * float(o["yield.diesel"] + o["yield.gas_oil"]),
                100 * float(o["yield.coke"])]
        errs.append(np.array(ours) - np.array(pub))
        print(f"{name:32s} " + "  ".join(f"{a:5.1f}/{b:5.1f}" for a, b in zip(ours, pub)))
    rms = np.sqrt(np.mean(np.square(errs), axis=0))
    print("RMS gas, naphtha, gas oil, coke:", np.round(rms, 1))
    assert rms[3] < 4.0
