# difflow_refinery.hydrocracking

Notes for Claude Code, loaded when working in this directory (moved out of
the root CLAUDE.md, which keeps only what every session needs).

Built on `difflow_refinery.hydroprocessing`: read
`src/difflow_refinery/hydroprocessing/CLAUDE.md` before changing anything here;
its invariants hold for this unit too.

## The Hydrocracker (`difflow_refinery.hydrocracking`, #307)

The same building blocks: pretreat bed (`HDTKinetics` + `VGO_PRETREAT_PARAMS`)
-> cracking bed (`HCKinetics`, a new kinetic model: continuous lumping on the
cut grid after Laxminarasimhan et al. 1996, or discrete lumps; organic-N
inhibition; H2 from the H balance of each event; heat per H2) -> HPS and
recycle gas -> simplified fractionator (smooth TBP split, NOT a column) -> UCO
recycle. Layout attributes are `HDT_ATTRIBUTES + ("cracked",)`. `hcu_block`
for planning. A library, not a palette operation.

Invariants (do not weaken them):
- The forms ARE checked against data: `tests/reference/hydrocracking_lumping_check.py`
  puts `continuous_distribution` in Ayafor's isothermal model with his
  400 C parameters and lands within 2.1 wt% (max cumulative) of his Table 1
  Maya bench product; the old D(k) misses by 10.3. A 5-parameter refit on
  that one test is ill-posed (a1 runs away): do not ship one as "fitted".
- The Laxminarasimhan paper is still NOT reached. `k(theta)` and `D(k)` follow
  the restatement in Ayafor (2018) Eqs. 2.4-2.5 (read): species are UNIFORM in
  theta (`species_density` is 1). Do not go back to the old recollected
  `D(k)`, which gave theta^(1/alpha^2 - 1). Our `a1` is Ayafor's a1 SQUARED
  (he puts it inside the square). The unit's own constants are not
  Ayafor's (his are for Maya crude at LHSV 0.5). Constants are illustrative.
- Cracking quench is held to bed-inlet temperature (`quench_crack=None`); its
  total share is one more unknown of the gas tear (no inner Newton). Fixed
  quench rates are a knife-edge (runaway or die-out within a few K).
- The UCO tear (~200 unknowns) is Anderson substitution with a GMRES adjoint
  (`hydrocracking.fixed_point`), never Newton; its test is relative (the bed
  integration's rtol is the noise floor). Balances add nothing for the
  recycle, so an unconverged tear shows in them.
- Recycle at fixed catalyst and T LOWERS per-pass conversion (a recycle
  reactor is less efficient than plug flow); what it buys is selectivity.
- Full-unit tests compile 2-6 min each: slow.

## The two-stage hydrocracker (`two_stage.TwoStageHydrocracker`)

A subclass of `Hydrocracker`: stage 1 = pretreat + cracking on fresh feed;
stage 2 = cracking beds on the UCO only (own `stage2_kinetics`, so its own
`K_N`/`K_nh3`). `gas_loop="shared"` (one HPS/loop, both effluents meet at
it) or `"separate"` (second loop, own makeup to `stage2_h2_oil`, optional
`P_stage2`). Series flow stays `Hydrocracker`; other options are settings.

Invariants (do not weaken them):
- Always a UCO recycle (`uco_recycle` in (0, 1]); the UCO tear starts at half
  the fresh feed's UCO cuts (`_uco_z0`) -- from zero, stage 2's first pass has
  no liquid.
- Both stages hold bed inlets and solve their quench as gas-tear unknowns;
  `quench_crack` must be None. Don't put all of a stage's catalyst in one
  unquenched bed in a test: it runs away (T_out inf, NaN downstream).
- Stage 1 keeps the series catalyst (`K_nh3 = 0`; its k_max already holds
  the NH3 penalty); stage 2 is `stage2_catalyst()` = activity 3 (~25 K at
  E 130, ILLUSTRATIVE), `T_stage2` 360 C, `lhsv_stage2` 4.0 (on fresh feed;
  ~2 on its own feed) in 5 beds, first 8 % (3 beds ran away on the start),
  shared loop `h2_oil` 3000 (~1500 per stage; at 2000 the quench demands
  summed past 100 % and the pretreat oscillated), `stage2_gas` 0.1. Sized by
  an isothermal toy (stage 2 strength ~0.5 of stage 1 -> ~70 %/pass,
  recycle ~0.5 of fresh); per-pass is STEEP in that strength (0.3 -> 22 %,
  recycle 1.4x fresh), so do not weaken stage 2 casually.
- `_uco_z0` strips organic N from the start: raw-feed N poisons stage 2
  (~5 % conversion), stays in the 97 % recycle for many passes, the UCO and
  quench demand grow, the pretreat is starved of gas and the tear goes NaN
  (a NaN step costs minutes). Also rejected: K_nh3 on stage 1 with k_max x4
  (lower beds lose NH3 to quench dilution and run hot). Diagnose a stuck
  solve by stepping `_gas_loop` by hand, not by waiting on `solve`.
- Cracked-product SG/volume use stage 1's `dKw` (the "cracked" attribute has
  no stage); elements are exact. `target` shifts stage 1's T only.
- The base hooks it relies on: `_THETA_SKIP`, `_crack_beds(kinetics=,
  reactor=)`, `_uco_z0`, `o["props_stream"]`, `_result`. Keep them.
- Defaults converge (shared 590 s, 15 Anderson steps; separate 564 s, 14) to
  98.5/98.7 % overall, CFR 1.5/1.43, 2028/2046 scf/bbl, closure 1e-11.
  Separate loops at 1500+1500 reproduce the series once-through stage 1 exactly.
  d(diesel)/d(T_stage2) (shared): reverse -1.5184e-2 /K; Richardson-extrapolated
  central differences -1.51845e-2 (3e-5). A plain +-0.5 K difference is 1 % off
  (strong curvature, NOT tear noise): use h <= 0.25 K or extrapolate.
  The gradient took 1447 s and peaked at ~12.5 GB on a 15 GB box, close to the limit.
- Stage 2 is STEEP in T_stage2: 355/360/365 C -> 13/67/96 %/pass, R/F 2.05/0.50/0.36
  (5 K is only ~22 % in k). Diagnosed (`tests/reference/two_stage_stage2_sensitivity_check.py`):
  mostly RECYCLE THROUGHPUT feedback (catalyst fixed on fresh feed, feed = recycle;
  4.2x recycle -> one pass 67 -> 15 %), times bed-heat feedback (~2x within a pass);
  recycle composition does nothing. Isothermal closed loop 13/21/37 %; adiabatic 19/67/96 %.
  Compare cases at fixed stage 2 conversion, not fixed T_stage2 (no stage 2 `target` yet).
- Whole-unit checks are by hand: `tests/reference/two_stage_hydrocracker_check.py`
  (convergence, balances) and `tests/reference/hydrocracker_literature_check.py`
  (both layouts against published ranges, recorded in the docs' Validation).
