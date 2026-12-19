"""Both hydrocracker layouts against published operating ranges; not part of the suite (minutes per solve).

Run from the repository root::

    python tests/reference/hydrocracker_literature_check.py [--cases once,clg,two]

Cases, all on the straight-run VGO of ``two_stage_hydrocracker_check.py``
(SG 0.86 crude, 1.8 wt% S, 1500 wppm N; 370-560 C cut, 50 kg/s), unit
defaults otherwise (380 C cracking inlets, LHSV 1.5, 150 bar, 1500 Nm3/m3):

``once``  series flow, once through;
``clg``   series flow with ``uco_recycle = 0.833``: the recycle that, at
          60 % per pass, gives 90 % overall and recycle/fresh = 0.5 (the CLG
          single-stage recycle design of Koldachenko & Yoon, AFPM AM-15-25,
          2015: 90 % conversion, ~60 % per pass, 18 000 BPSD UCO on 36 000
          BPSD fresh) -- the model's per-pass and overall conversion at
          380 C are the outcome, compared with 60 / 90 %;
``clg400`` the same with 400 C cracking inlets (20 K hotter: a recycle unit
          is run hotter than a once-through one on the same catalyst);
``two``   the two-stage unit, shared loop, defaults (97 % recycle);
``sep``   the same with separate loops, 1500 Nm3/m3 each.

For each it prints the quantities that published ranges exist for; the
ranges and their sources are tabulated in docs/unit-operations-refinery.md
("Validation against published data"). These are plausibility checks of a
unit with illustrative constants, not a fit: nothing here is tuned to them.
"""

from __future__ import annotations

import sys
import time
import warnings

import jax
import jax.numpy as jnp

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from two_stage_hydrocracker_check import case  # noqa: E402

from difflow_refinery.hydrocracking import (  # noqa: E402
    Hydrocracker, HydrocrackerParams, TwoStageHydrocracker, TwoStageHydrocrackerParams)

jax.config.update("jax_enable_x64", True)

KEYS = ["conversion.per_pass", "conversion.overall", "stage1.conversion", "stage2.conversion",
        "h2.chemical_scf_bbl", "h2.chemical_nm3_m3", "h2.makeup_nm3_m3", "liquid.volume_yield",
        "lpg.volume_yield", "naphtha_to_middle_distillate", "wabt.pretreat", "wabt.crack", "wabt.stage2",
        "pretreat.dT_total", "crack.dT_total", "stage2.dT_total", "pretreat.N_wppm", "stage2.N_wppm_in",
        "kerosene.aromatics_vol", "diesel.aromatics_vol", "diesel.cetane_index", "kerosene.sg", "diesel.sg",
        "uco.bmci", "uco.recycle_rate", "feed.rate", "crack.pNH3_in", "stage2.pNH3_in", "crack.pH2S_in",
        "stage2.pH2S_in", "tear.residual", "uco.residual", "uco.steps"]
SLATE = ("off_gas", "lpg", "light_naphtha", "heavy_naphtha", "kerosene", "diesel", "uco_bleed")


def run(name, cls, p, char, feed):
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cls(char, feed, p).solve(feed)
    o = {k: float(v) for k, v in r.outputs.items() if jnp.ndim(v) == 0}
    print(f"\n== {name} ({time.time() - t:.0f} s): converged {bool(r.converged)}; worst balance "
          f"{max(abs(float(v)) for v in r.balances.values()):.1e}")
    for k in KEYS:
        if k in o:
            print(f"   {k:30s} {o[k]:.4g}")
    beds = sorted(k for k in o if k.endswith(".dT") and ".bed" in k)
    print("   bed rises (K): " + ", ".join(f"{k.rsplit('.', 1)[0]} {o[k]:.1f}" for k in beds))
    print(f"   recycle / fresh (mass)         {o['uco.recycle_rate'] / o['feed.rate']:.3f}")
    print(f"   C5+ liquid volume yield        {o['liquid.volume_yield'] - o['lpg.volume_yield']:.3f}")
    print("   mass yields: " + "; ".join(f"{s} {100 * o[s + '.yield']:.1f}" for s in SLATE))
    mid = o["kerosene.yield"] + o["diesel.yield"]
    print(f"   middle distillate (kero + diesel) {100 * mid:.1f} wt%; as share of converted "
          f"{mid / max(1e-12, 1 - o['uco_bleed.yield']):.3f}")
    vol = [s for s in SLATE if s + ".volume_yield" in o]
    print("   volume yields: " + "; ".join(f"{s} {100 * o[s + '.volume_yield']:.1f}" for s in vol))


def main(cases):
    char, feed = case()
    runs = {"once": ("series flow, once through", Hydrocracker, HydrocrackerParams()),
            "clg": ("series flow, uco_recycle 0.833", Hydrocracker, HydrocrackerParams(uco_recycle=0.833)),
            "clg400": ("series flow, uco_recycle 0.833, cracking inlets 400 C", Hydrocracker,
                       HydrocrackerParams(uco_recycle=0.833, T_crack=673.15)),
            "two": ("two-stage, shared loop, defaults", TwoStageHydrocracker, TwoStageHydrocrackerParams()),
            "sep": ("two-stage, separate loops", TwoStageHydrocracker,
                    TwoStageHydrocrackerParams(gas_loop="separate", h2_oil=1500.0, stage2_h2_oil=1500.0))}
    for c in cases:
        run(*runs[c], char, feed)


if __name__ == "__main__":
    sel = next((a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
                for a in sys.argv[1:] if a.startswith("--cases")), "once,clg,two,sep")
    main(sel.split(","))
