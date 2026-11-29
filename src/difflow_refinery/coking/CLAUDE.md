# difflow_refinery.coking -- delayed coker (#534)

A library, not a palette operation (like `fcc`). `DelayedCoker.solve(feed |
[feeds], **overrides)` -> flat dict; `coker_block` for `difflow.planning`.

Invariants (do not weaken them):
- Yields are Gary, Handwerk & Kaiser (5th ed., ch. 5) delayed-coking
  correlations in CCR, volume yields in API. The constants are TRANSCRIBED,
  NOT re-checked against the book here (UNVERIFIED): mark them so until
  someone checks. Du et al. Case 2's coke delta (+0.0156/wt% CCR) agrees
  with 1.6.
- The product SGs FOLLOW from the volume formulas (SG = SG_feed * w / v);
  never set them independently or the volume balance breaks.
- H2S and NH3 are carved out of the C4- gas, so the mass balance closes
  exactly; S and N splits sum to 1 (validated); all Ni+V goes to coke.
- ILLUSTRATIVE: dry gas/LPG split, diesel/HCGO split and SG offset, S/N
  splits, olefins, every operating-lever sensitivity (drum P, COT, recycle).
- Weight yields do NOT depend on SG (the correlation has none): every AD
  dY/dSG is zero. The published Du deltas have SG terms; that disagreement
  is a property of the correlation, recorded in the docs -- do not invent an
  SG term without a source.
- Out-of-range CCR (outside 4-30 wt%) WARNS (`CokerRangeWarning`), never clips.
- Feeds pool before the yield model (SG by volume, rest by mass), as Du et
  al. Fig. 5 does; a per-batch (slurry fixed-yield) form is not implemented.
- Kinetic model (#546, `yield_model="kinetic"`, opt-in; the correlation
  stays the default and the reference): Del Bianco et al., Fuel 72 (1993) 75,
  Table 3 constants (`DEL_BIANCO`, reproduce Table 3's k to 2 %), in the
  LONG-TIME limit (drum cycles 12-24 h, Sawarkar 2007 Table 6 >> 1/k3), so
  coke = k2/(k1+k2). A2 is scaled by the correlation's coke odds relative to
  Belaym (CCR 20.8), so at the base T (736.0 K, where both sources agree on
  Belaym) kinetic coke == correlation coke for EVERY CCR -- tested; keep it.
  Only the coke's T response comes from the kinetics (coke_per_K unused);
  gas, naphtha, drum_P and recycle are the correlation's. Reaction T =
  base + (COT - COT_ref): the one-for-one coupling is ILLUSTRATIVE. Base is
  7 K under Del Bianco's 470 C top: hotter WARNS (`CokerRangeWarning`).
- The long-time limit UNDERSHOOTS Del Bianco's 120 min batch coke at
  450-470 C (32-35 vs 39-40 wt%): the closed batch keeps its distillate,
  which keeps coking; a drum's vapour leaves. Recorded, not tuned away; do
  not add a D -> coke path without a source for its rate.
- drum_P / recycle levers: ILLUSTRATIVE; the only data is ONE combined move
  (Sloan 1992 via Sawarkar Table 7: ratio 1.081, ours 1.070). It cannot
  split them; do not "fit" both to it.
- Published yield data for named residues are not reproduced (#545);
  Sawarkar Table 3 (DeBiase & Elliott 1982) is a candidate source. 
- Tests: tests/refinery/test_coker.py (fast);
  tests/reference/coker_check.py (by hand, incl. the Du Case 2 comparison).
