# difflow_bio

Notes for Claude Code, loaded when working in this directory (moved out of
the root CLAUDE.md, which keeps only what every session needs).

## `difflow_bio` - Bio manufacturing

- Bioreactors: `ContinuousBioreactor`, `FedBatchBioreactor`
- Separation: `Centrifuge`, `DiscStackCentrifuge`
- Filtration: `Ultrafiltration`, `Diafiltration`, `TFF`
- Chromatography: `ProteinAChromatography`, `IonExchangeChromatography`, `SizeExclusionChromatography`
- Economics (#358): `economics.cogs_breakdown` is the cost-of-goods model;
  costs follow the process (per-step resin, cycles = load/(DBC x CV) with a
  softplus floor at one so it stays differentiable, labor from batches and
  steps, buffers, QC, failed batches). All inputs are data
  (`load_cost_model`, `data/mab_reference.yaml`); every number in that file
  carries a `[database]`/`[carried over]`/`[placeholder]` tag and a test
  refuses an untagged one. Do not present the reference result as a
  benchmark. The benchmark is `data/petrides2015_mab.yaml` (Petrides 2015,
  Intelligen "Bioprocess Design and Economics", sec. 11.6.3): production, cycles per batch, elution volumes, resin and
  media cost reproduced the source's stated inputs when it was encoded (no
  test checks this any more). Its labor, facility, QC and total $/g are NOT reproduced (the
  source gives them as totals without inputs); do not claim they are.

## Chemostat steady state (`ContinuousBioreactor`)

- The solve integrates the reactor ODE to steady state (Kvaerno5 +
  steady-state event, inputs stop-gradient'ed) and then polishes with
  `optx.root_find`/Newton, whose implicit adjoint carries the gradients. The
  ODE picks the STABLE branch (washout past the wall); Newton alone from a
  fixed guess can land on the wrong root. Do not go back to a damped
  fixed-point loop: at 200 steps it stopped short and reported nothing
  (X > Y_xs*S_f at D = 0.3; `test_chemostat_reaches_steady_state_below_wall`).
- `info["converged"]` and `info["residual"]` are the honest check; read them.
- `optimal_dilution_rate`/`washout_dilution_rate` on the reactor use its
  `kinetic_fn`; the module-level `optimal_dilution_rate(dict)` is the plain
  Monod closed form only.
