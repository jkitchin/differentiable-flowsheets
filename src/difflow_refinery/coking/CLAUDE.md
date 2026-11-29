# difflow_refinery.coking -- delayed coker (#534)

A library, not a palette operation (like `fcc`). `DelayedCoker.solve(feed |
[feeds], **overrides)` -> flat dict; `coker_block` for `difflow.planning`.

Invariants (do not weaken them):
- Yields are Gary, Handwerk & Kaiser (5th ed.) Table 5.5, CHECKED against
  the printed table (#545). Its conditions: drum 35-45 psig (base drum_P
  2.76 barg = 40 psig), straight-run residue, gas oil EP 875-925 F,
  gasoline EP 400 F. Du et al. Case 2's coke delta (+0.0156/wt% CCR) agrees
  with 1.6.
- SOURCED from the same chapter (#545): dry_gas_share 0.623 (Table 5.8 by
  mass), sulfur/nitrogen splits (Table 5.9), diesel_share 0.648 and
  diesel_sg_offset 0.034 (Sec. 5.3: LCGO/HCGO 67.3/32.7 vol% at 30/13 API).
- The product SGs FOLLOW from the volume formulas (SG = SG_feed * w / v);
  never set them independently or the volume balance breaks.
- H2S and NH3 are carved out of the C4- gas, so the mass balance closes
  exactly; S and N splits sum to 1 (validated); all Ni+V goes to coke.
- ILLUSTRATIVE: olefins, every operating-lever sensitivity (drum P, COT,
  recycle). COT: the SOURCES DISAGREE on the coke sign (Gary Table 5.4: +;
  Sawarkar Table 9: - for drum T). The lever is -, a choice; never write
  that Gary supports it.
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
  (Sloan 1992 via Sawarkar Table 7: ratio 1.081, ours 1.075). It cannot
  split them; do not "fit" both to it.
- Named residues (#545, coker_check.py): Gary Table 5.11 + DeBiase &
  Elliott 1982 via Sawarkar Table 3 (themselves ESTIMATES): RMS coke 2.9,
  gas 2.6, naphtha 4.5, gas oil 6.9 wt%. Recorded, not tuned. 
- Tests: tests/refinery/test_coker.py (fast);
  tests/reference/coker_check.py (by hand, incl. the Du Case 2 comparison).
