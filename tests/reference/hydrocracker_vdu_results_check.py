"""The series hydrocracker on the two test VDU gas oils; not part of the suite.

Run from the repository root (about 15 minutes)::

    python tests/reference/hydrocracker_vdu_results_check.py [light,recycle,heavy]

Prints every row of the "Results on the test VGOs" table in
docs/unit-operations-refinery.md: the LVGO + HVGO of a ``VacuumColumn`` on the
idealized atmospheric residue (``vacuum.atmospheric_residue``, 150 kg/s of
crude) of the light crude (SG 0.86, 1.8 wt% S, 1500 wppm N) and a heavy one
(SG 0.93, 3.0 wt% S, 2500 wppm N, 8 wt% CCR, a heavier TBP curve), both characterized with a heavy end and the
#305 composition, through the default ``Hydrocracker``:

1. light VGO, once-through;
2. light VGO, 60 % UCO recycle;
3. heavy VGO, once-through, 365 C cracking inlets (at 380 C its beds run away).

The feed rows (rate, S, N, cuts kept) do not depend on the cracking kinetics,
so they check that the setup is the one the table was first made with.
Every cracking constant is illustrative: these are the shape of the answer.
"""

from __future__ import annotations

import time
import warnings

import jax
import jax.numpy as jnp

import difflow_refinery as dr
from difflow_refinery.hydrocracking.unit import Hydrocracker, HydrocrackerParams
from difflow_refinery.vacuum import VacuumColumn, VacuumColumnParams, atmospheric_residue

jax.config.update("jax_enable_x64", True)

TBP_PCT = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
TBP_C = [60, 95, 150, 205, 260, 315, 370, 430, 500, 600, 680]           # light, SG 0.86
TBP_H = [90, 130, 190, 250, 310, 370, 430, 490, 560, 650, 720]          # heavy, SG 0.93
C = 273.15


def crude(heavy: bool):
    """The two test crudes of the table (the heavy one has its own TBP curve, light ends and CCR)."""
    if heavy:
        a = dr.Assay(TBP_PCT, [t + C for t in TBP_H], sg=0.93,
                     light_ends={"propane": 0.3, "n_butane": 0.6, "n_pentane": 1.0},
                     heavy_end=dr.HeavyEnd(), sulfur_wt=3.0, nitrogen_wppm=2500.0, ccr_wt=8.0)
        cut_points = None
    else:
        a = dr.Assay(TBP_PCT, jnp.asarray([t + C for t in TBP_C]), sg=0.86,
                     light_ends={"propane": 0.5, "n_butane": 1.0, "n_pentane": 1.5},
                     heavy_end=dr.HeavyEnd(), sulfur_wt=1.8, nitrogen_wppm=1500.0)
        cut_points = dr.default_cut_points(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cut_points is None:
            return dr.characterize(a, composition=True)
        return dr.characterize(a, cut_points=cut_points, composition=True)


def vgo(char, crude_kg_s=150.0):
    """LVGO + HVGO of a VacuumColumn on the idealized atmospheric residue."""
    out = dict(zip(["vac_overhead", "lvgo", "hvgo", "slop", "vac_residue", "info"],
                   VacuumColumn(VacuumColumnParams(components=char.pseudo_components()))(
                       atmospheric_residue(char, crude_kg_s))))
    f = {}
    for cut in ("lvgo", "hvgo"):
        for k, v in out[cut].items():
            if k.startswith("F_"):
                f[k] = f.get(k, 0.0) + v
    f["T"], f["P"] = jnp.asarray(298.15), jnp.asarray(101325.0)
    return f


def run(name, char, feed, params):
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unit = Hydrocracker(char, feed, params)
        r = unit.solve(feed)
    o = {k: float(v) for k, v in r.outputs.items() if jnp.ndim(v) == 0}
    pct = lambda k: 100 * o[k]
    beds = sorted(k for k in o if k.startswith("crack.bed") and k.endswith(".dT"))
    print(f"\n== {name}: converged {bool(r.converged)} ({time.time() - t:.0f} s); "
          f"{len(unit.cuts)} cuts, dropped {unit.dropped_mass_fraction:.1e} of the feed mass")
    print(f"   fresh feed            {o['feed.rate']:.1f} kg/s; {o['feed.S_wppm'] / 1e4:.2f} wt% S, {o['feed.N_wppm']:.0f} wppm N")
    print(f"   to the cracker        {o['pretreat.S_wppm']:.3g} wppm S, {o['pretreat.N_wppm']:.3g} wppm N")
    print(f"   WABT pretreat / crack {o['wabt.pretreat'] - C:.1f} / {o['wabt.crack'] - C:.1f} C")
    print(f"   pretreat rise         {o['pretreat.dT_total']:.1f} K")
    print(f"   bed rises, cracking   " + ", ".join(f"{o[k]:.1f}" for k in beds) + " K")
    print(f"   conversion            per pass {pct('conversion.per_pass'):.2f} / overall {pct('conversion.overall'):.2f} %")
    print(f"   off-gas, LPG          {pct('off_gas.yield'):.2f}, {pct('lpg.yield'):.2f} wt%")
    print(f"   light, heavy naphtha  {pct('light_naphtha.yield'):.2f}, {pct('heavy_naphtha.yield'):.2f} wt%")
    print(f"   kerosene, diesel      {pct('kerosene.yield'):.2f}, {pct('diesel.yield'):.2f} wt%")
    print(f"   UCO bleed             {pct('uco_bleed.yield'):.2f} wt%")
    print(f"   naphtha / mid dist    {o['naphtha_to_middle_distillate']:.3f}")
    print(f"   chemical H2           {o['h2.chemical_nm3_m3']:.0f} Nm3/m3 ({o['h2.chemical_scf_bbl']:.0f} scf/bbl, "
          f"{o['h2.chemical_wt']:.2f} wt%)")
    print(f"   kero SG; diesel SG, CI {o['kerosene.sg']:.3f}; {o['diesel.sg']:.3f}, {o['diesel.cetane_index']:.1f}")
    print(f"   UCO BMCI              {o['uco.bmci']:.1f}")
    print(f"   closure (worst)       {max(abs(float(v)) for v in r.balances.values()):.0e}")
    tears = f"gas {o['tear.residual']:.0e}"
    if "uco.residual" in o and params.uco_recycle > 0:
        tears += f"; UCO {o['uco.residual']:.1e} relative, {o['uco.steps']:.0f} Anderson passes"
    print(f"   tears                 {tears}")


def main(cases=("light", "recycle", "heavy")):
    if {"light", "recycle"} & set(cases):
        light = crude(False)
        fl = vgo(light)
    if "light" in cases:
        run("light VGO, once-through", light, fl, HydrocrackerParams())
    if "recycle" in cases:
        run("light VGO, 60 % UCO recycle", light, fl, HydrocrackerParams(uco_recycle=0.6))
    if "heavy" in cases:
        heavy = crude(True)
        run("heavy VGO, once-through, 365 C cracking inlets", heavy, vgo(heavy), HydrocrackerParams(T_crack=365.0 + C))


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("light", "recycle", "heavy"))
