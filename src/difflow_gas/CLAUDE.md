# difflow_gas

Notes for Claude Code, loaded when working in this directory (moved out of
the root CLAUDE.md, which keeps only what every session needs).

## `difflow_gas` -- Gas transmission networks

- Network model: `GasNetwork` (pipes, compressor stations, valves, control valves, resistors, short pipes; signed flows)
- Decomposition: `decompose` computes the spanning tree, tear set and balance schedule from the topology
- Units: `GasPipe`, `BackPipe`, `PipePressure`, `PressureDrivenPipe`, `Compressor`, `CompressorBoost`, `OpenValve`, `PressureEqual`, `ControlValveDrop`, `SourceHead`, `AffineFlow`, `Junction`, splits
- Flowsheets: `GasNetworkFlowsheet` (signed-flow Anderson + damped differentiable tear solve), `build_network_flowsheet`
- Physics: `isothermal_pipe_beta` (alias `weymouth_beta`; jnp, friction="nikuradse"|"colebrook"|"weymouth"|"panhandle_a"|"panhandle_b"|"aga"; no 2 ln(p1/p2) term), `resistor_xi`, `compressor_power`, `smoothed_power_w`, GasLib unit conversions
- Verification: full equation-oriented residual checks (`difflow_gas.verify`)
- Equations: `difflow_gas.residuals.network_residuals` is the single JAX-traceable definition of the equation set; `verify` is the reporting layer over it
- Plotting: `dg.draw_network(net, pos=..., pressures=..., flows=..., highlight=...)` draws a network schematic
- Reconciliation: `reconcile_network`, `monitor_network` (a campaign against a fixed
  model), `reconcile_network_multi` (pool periods sharing a parameter); all three
  fill in the layout's names and scales (see `difflow.reconciliation`)
- Gotchas encoded in docs: solve with `clip_negative_flows=False` (signed flows), damp the tear map (alpha ~ 0.3), pose optimization pressure constraints in squared pressure
- Transients (`transient.py`): `TransientGasNetwork` packs one time row as [node p (bar), cell rho, face m, other-arc q, supply s];
  `horizon_residual` stacks rows. Face density = mean of neighbours, node side = cell rho * p ratio: this makes the steady
  limit Weymouth exactly (any cell count), so do not "improve" it to upwind or EOS-at-node. `TransientGasPipe` is a two-node network.
  Benchmarks live in `tests/reference/gas_transient_check.py`, not in the suite.
- Sources (`sources.py`): a source is anything with `bounds(nt)` and `constraints(s, p_bar, dt, cyclic, s0)` (rows <= 0; `s0` is the rate at `x0`), used by
  `optimize_horizon(sources=...)`; `open_flow(p_bar)` is a closure for `s_set`. Constrain wells through `gap_bar2`, not
  `s - deliverability`: the latter has an infinite slope at shut-in. Benchmarks: `tests/reference/gas_sources_check.py`.
- Raw gas (`raw_gas.py`): `RawGasNetwork` subclasses `TransientGasNetwork`; rows add node mass fractions `w` (last component by
  closure) and cells hold partial densities. With one component it must stay equation-for-equation the parent. Boundary flows use
  `_split_supply` (no exchange at zero flow), interior ones `split_flow` (eps/2 exchange, keeps compositions defined at rest).
  Benchmarks: `tests/reference/raw_gas_check.py`.
- Plant (`plant.py`): `ReducedGasPlant` is a library function with a fixed signature (any replacement must match it), deliberately
  NOT a palette op. Its defaults are one patent's simulation; `suction_ratio` was fitted to that power, see
  `tests/reference/gas_plant_check.py`. Costs have no defaults on purpose.
