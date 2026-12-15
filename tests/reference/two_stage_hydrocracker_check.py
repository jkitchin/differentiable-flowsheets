"""Whole-unit checks of the two-stage hydrocracker; not part of the suite (each solve compiles for minutes).

Run from the repository root::

    python tests/reference/two_stage_hydrocracker_check.py [--no-grad] [--cases series,shared,separate]

On one straight-run VGO it solves

1. the series-flow :class:`~difflow_refinery.hydrocracking.Hydrocracker`
   with the same UCO recycle fraction (the comparison case);
2. :class:`~difflow_refinery.hydrocracking.TwoStageHydrocracker` with a
   shared gas loop; and
3. the same with a separate stage 2 loop,

and prints convergence, the tear residuals and UCO steps, the mass and
element balances (each should be round-off), per-stage conversion, NH3 and
H2S partial pressures at each cracking stage's inlet, H2 and the product
slate. Then (unless ``--no-grad``) d(diesel yield)/d(T_stage2) of the shared
case by reverse mode, against a central difference of +-0.25 K.

These are checks that the unit runs, converges and closes, not a validation:
all cracking constants are illustrative.
"""

from __future__ import annotations

import dataclasses
import sys
import time
import warnings

import jax
import jax.numpy as jnp

import difflow_refinery as dr
from difflow_refinery.hydrocracking import (
    Hydrocracker, HydrocrackerParams, TwoStageHydrocracker, TwoStageHydrocrackerParams)
from difflow_refinery.hydrotreating.feed import select_cuts, straight_run_cut

jax.config.update("jax_enable_x64", True)

TBP_PCT = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
TBP_A = [60, 95, 150, 205, 260, 315, 370, 430, 500, 600, 680]
UCO_RECYCLE = 0.97


def case():
    a = dr.Assay(TBP_PCT, jnp.asarray([t + 273.15 for t in TBP_A]), sg=0.86,
                 light_ends={"propane": 0.5, "n_butane": 1.0, "n_pentane": 1.5},
                 heavy_end=dr.HeavyEnd(), sulfur_wt=1.8, nitrogen_wppm=1500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        char = dr.characterize(a, composition=True)
    return char, straight_run_cut(char, rate=50.0, cuts=select_cuts(char, 643.15, 833.15))


def report(name, r, keys):
    o = {k: float(v) for k, v in r.outputs.items() if jnp.ndim(v) == 0}
    print(f"\n== {name}: converged {bool(r.converged)}; gas tear residual {o['tear.residual']:.1e}, "
          f"UCO residual {o['uco.residual']:.1e} in {o['uco.steps']:.0f} steps")
    print("   balances " + ", ".join(f"{k} {float(v):.1e}" for k, v in r.balances.items()))
    for k in keys:
        if k in o:
            print(f"   {k:28s} {o[k]:.4g}")
    print("   " + "; ".join(f"{p} {100 * o[p + '.yield']:.1f}%" for p in
                           ("off_gas", "lpg", "light_naphtha", "heavy_naphtha", "kerosene", "diesel", "uco_bleed")))


def main(grad: bool = True, cases=("series", "shared", "separate")):
    char, feed = case()
    keys = ["conversion.overall", "conversion.per_pass", "stage1.conversion", "stage2.conversion",
            "crack.pNH3_in", "stage2.pNH3_in", "crack.pH2S_in", "stage2.pH2S_in", "pretreat.N_wppm",
            "stage2.N_wppm_in", "h2.chemical_scf_bbl", "h2.makeup_nm3_m3", "crack.gas_left",
            "wabt.crack", "wabt.stage2", "crack.dT_total", "stage2.dT_total", "uco.recycle_rate",
            "catalyst.crack", "catalyst.stage2", "recycle2.h2_purity", "compressor.power"]
    runs = [("series", "series flow", Hydrocracker, HydrocrackerParams(uco_recycle=UCO_RECYCLE)),
            ("shared", "two-stage, shared loop", TwoStageHydrocracker, TwoStageHydrocrackerParams(uco_recycle=UCO_RECYCLE)),
            ("separate", "two-stage, separate loop", TwoStageHydrocracker,
             TwoStageHydrocrackerParams(uco_recycle=UCO_RECYCLE, gas_loop="separate"))]
    units = {}
    for tag, name, cls, p in runs:
        if tag not in cases:
            continue
        t = time.time()
        unit = cls(char, feed, p)
        r = unit.solve(feed)
        units[name] = unit
        report(f"{name} ({time.time() - t:.0f} s)", r, keys)
    if not grad or "two-stage, shared loop" not in units:
        return
    unit = units["two-stage, shared loop"]
    p0 = unit.params

    def diesel(T2):
        return unit.solve(feed, params=dataclasses.replace(p0, T_stage2=T2), warn=False).outputs["diesel.yield"]

    t = time.time()
    g = jax.grad(diesel)(jnp.asarray(p0.T_stage2))
    h = 0.25  # curvature: +-0.5 K is 1 % off; see the docs
    fd = (diesel(p0.T_stage2 + h) - diesel(p0.T_stage2 - h)) / (2 * h)
    print(f"\nd(diesel yield)/d(T_stage2): reverse mode {float(g):.4e} /K, central difference {float(fd):.4e} /K "
          f"({time.time() - t:.0f} s)")


if __name__ == "__main__":
    sel = next((a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
                for a in sys.argv[1:] if a.startswith("--cases")), "series,shared,separate")
    main(grad="--no-grad" not in sys.argv, cases=tuple(sel.split(",")))
