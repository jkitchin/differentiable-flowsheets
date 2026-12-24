# Gas Transmission Network Unit Operations

![difflow_gas](../images/plugins/difflow-gas-logo.svg)

This document provides comprehensive documentation for the `difflow_gas` plugin, which models gas transmission networks: steady state as sequential-modular differentiable flowsheets, and transients as an equation-oriented finite-volume model.

---

(gas-overview)=
## Overview

The `difflow_gas` plugin provides:

- **Physics**: the squared-pressure isothermal pipe law `p_from^2 - p_to^2 = beta q|q|` (`isothermal_pipe_beta`; `weymouth_beta` is its historical alias), resistors, a choice of friction law (`friction="nikuradse"` fully rough, the default and the GasLib benchmark form; `"colebrook"` at the line's Reynolds number; `"weymouth"`, Weymouth's diameter-only correlation `lambda = 0.032/d_in^(1/3)`; `"panhandle_a"` and `"panhandle_b"`, the flow-dependent Panhandle transmission factors `F = 7.2111 E (QG/d)^0.07305` and `F = 16.70 E (QG/d)^0.01961` with pipeline efficiency `efficiency=E`; `"aga"`, the AGA fully/partially turbulent pair with drag factor `drag_factor=0.96` (Menon, *Gas Pipeline Hydraulics*, 2005, Ch. 2; `lambda = 4/F^2`)), adiabatic compressor power (plain and NLP-smoothed), GasLib unit conversions. All coefficients are `jax.numpy` and differentiable in length, diameter, roughness, temperature, molar mass and Z. The pipe law omits the kinetic-energy term `2 ln(p_from/p_to)` of the full isothermal line equation; that is negligible against `lambda L/D` for transmission lines, and `difflow.compressible.isothermal_outlet_pressure` keeps it when it is not. "Weymouth" in the GasLib literature names the squared-pressure form, not Weymouth's friction factor.
- **A parser-agnostic network model** (`GasNetwork`) covering pipes, compressor stations, open valves, control valves, resistors, and short pipes
- **A topology-driven sequential decomposition** (`decompose`): the tear set and unit schedule of a meshed network are computed from the graph, not derived by hand
- **Unit operations** for both computed and hand-built decompositions
- **`GasNetworkFlowsheet`**: signed-flow Anderson tear solving plus a damped, jit- and grad-safe fixed-point solve (implicit function theorem gradients)
- **A mechanical flowsheet builder** (`build_network_flowsheet`)
- **Transient pipes and networks** with line pack, flow reversal and cyclic horizons (`difflow_gas.transient`)
- **Equation-oriented residual verification** (`difflow_gas.verify`) usable across solution methods

All operations are fully differentiable using JAX: gradients of any stream quantity with respect to compressor ratios, control valve drops, slack pressure, or pipe coefficients are exact, through the converged tear iteration.

The plugin was extracted from benchmark studies comparing sequential-modular and equation-oriented (interior-point) solutions of GasLib-11 and GasLib-40; see the package README (`src/difflow_gas/README.md`) for the findings that shaped its defaults, and Schmidt et al., *Data* 2(4):40, 2017 (doi:10.3390/data2040040) for the GasLib instances.

---

(gas-installation)=
## Installation

The gas plugin is included as an optional dependency:

```bash
pip install difflow[gas]
```

Or install with all extras:

```bash
pip install difflow[all]
```

---

(gas-conventions)=
## Stream and unit conventions

Gas streams use one pseudo-species `"gas"` whose flow is **signed mass flow in kg/s**; a negative flow is flow against an arc's reference direction, which is routine in meshed networks. Pressures are in Pa internally (bar in the reporting helpers), temperatures in K.

```python
from difflow_gas import gas_stream

s = gas_stream(mass_flow_kg_s=25.0, T_k=283.15, P_pa=50e5)
```

Because tear flows are signed, gas flowsheets must be solved with `clip_negative_flows=False`; `GasNetworkFlowsheet.solve()` does this by default.

**One pseudo-species means one kind of flowsheet.** Every unit in this
plugin reads `F_gas`, so a gas network has to be built on a flowsheet whose
`species_order` is `["gas"]` --- and gas units cannot share a flowsheet with
multi-species units such as a reactor or a column. Drop a `Compressor` onto a
flowsheet carrying, say, water and ethanol and there is no `F_gas` for it to
read; it raises `NotAGasStream` naming what the stream does carry and pointing
at `species_order`. This is a modelling boundary rather than a missing feature:
the plugin's pipes and compressors describe pressure-driven mass transport of a
single fluid, and they have no composition to track.

---

(gas-network-model)=
## The network model

```python
import difflow_gas as dg

net = dg.GasNetwork(
    arcs={
        "p1":  ("src", "a", "pipe"),
        "cs1": ("a", "b", "compressor"),
        "p2":  ("b", "c", "pipe"),
        "p3":  ("b", "d", "pipe"),
        "p4":  ("c", "d", "pipe"),          # closes a loop
    },
    beta={aid: dg.weymouth_beta(L, 0.6, 1e-4)
          for aid, L in [("p1", 20e3), ("p2", 40e3),
                         ("p3", 60e3), ("p4", 80e3)]},
    supply_kg_s={"src": 120.0, "c": -50.0, "d": -70.0},
)
```

Arc kinds and their pressure relations:

| kind            | relation                        | decision parameter | may close a loop |
|-----------------|---------------------------------|--------------------|------------------|
| `pipe`          | `p_f^2 - p_t^2 = beta q abs(q)` | none               | yes              |
| `resistor`      | same, with `xi`                 | none               | yes              |
| `compressor`    | `p_t = ratio * p_f`             | `ratio`            | no               |
| `valve` (open)  | `p_t = p_f`                     | none               | no               |
| `short_pipe`    | `p_t = p_f`                     | none               | no               |
| `control_valve` | `p_t = p_f - dp`                | `dp_pa`            | no               |

The constructor validates kinds, self-loops, parallel arcs (not yet supported), missing/nonpositive resistance coefficients, and that the nominations balance. Optional fields carry node pressure bounds and compressor limits for the verification helpers.

---

(gas-decomposition)=
## The computed decomposition

```python
dec = dg.decompose(net, root="src")
dec.chord_ids     # the tear arcs, one per independent loop
dec.balances      # leaf-to-root affine mass-balance schedule
```

`decompose` builds a spanning tree with the non-invertible arc kinds forced in-tree and the **most resistive pipe/resistor of each loop pushed out as the chord** (tear). Given the chord flows, all tree-arc flows follow from affine leaf-to-root balances; pressures propagate root-to-leaf from the slack node; each chord recomputes its flow from its end pressures, which is the tear update. Every loop must contain at least one pipe or resistor, or `decompose` raises.

The chord choice controls convergence: the tear-map slope of a chord is roughly `-sum(beta_e |q_e|)/(beta_c |q_c|)` over its loop's tree arcs, so resistive chords keep the spectral radius small.

---

(gas-solving)=
## Building and solving

```python
fs, dec = dg.build_network_flowsheet(
    net, root="src", p_slack_pa=60e5, ratios={"cs1": 1.3},
)

streams = fs.solve(tol=1e-8)                    # Anderson, eager
streams = fs.solve_differentiable(alpha=0.3)    # damped, jit/grad-safe

rep = dg.residual_report(streams, net, dec)
assert rep.ok
```

Gas tear maps typically have real negative eigenvalues with spectral radius above 1 (loop updates overshoot), so the differentiable path iterates the damped map `x + alpha (g(x) - x)`. For eigenvalues in `[-m, 0)` the iteration contracts for `alpha < 2/(1+m)`; the default `alpha = 0.3` is safe for `m` up to about 5 (GasLib-40 measured `m ~ 3.1`). Gradients come from the implicit function theorem at the fixed point, so they are exact regardless of `alpha` or the iteration count.

Decision parameters are addressable through difflow's dot notation:

```python
import jax

obj = fs.make_objective_fn(
    lambda s: dg.total_compressor_power_w(s, dec, net.gas_temp_k))
gradient = jax.grad(obj)({"cs_cs1.ratio": 1.3, "src_src.P_set": 60e5})
```

---

(gas-optimization)=
## Optimization guidance

Two findings from the GasLib benchmark studies that apply to any reduced-space optimization over this simulator:

1. **Pose pressure constraints in squared pressure (bar^2).** The network response to controls is nearly linear in p^2; in p, low-pressure constraints are so nonlinear near their bounds that SQP linearizations overshoot into the floored-gradient region and optimizations collapse to false optima.
2. **Mind the pressure floor.** Units floor squared pressures at `MIN_P_SQUARED` ((0.5 bar)^2) to survive unphysical tear transients; gradients vanish there. Squared-pressure constraints and feasible starting points keep optimizers out of that region.

`total_compressor_power_w` uses the smoothed `|q|` (`smoothed_power_w`, eps = 1e-4 kg/s) so reduced-space objectives are identical to standard equation-oriented NLP objectives, making cross-method optimum comparisons meaningful at tight tolerance.

---

(gas-unit-reference)=
## Unit operation reference

Fifteen small units, each one equation. They are listed together rather
than given a chapter apiece because that is how they are understood ---
as the equation set of a network decomposition --- but each has its own
anchor, so a link can land on the unit rather than on this heading.

Which ones you use follows from how the flowsheet was decomposed.
`build_network_flowsheet` uses the tree-propagation set; a hand-built
flowsheet that pushes pressures downstream from a known source uses the
forward-mode set.

### Tree-propagation units

Two inlets each: the parent node's stream (which carries the pressure)
and the arc's flow stream. The output is the child node's stream. These
are what `decompose` schedules.

(gas-op-pipepressure)=
`PipePressure(beta, direction)` --- squared-pressure Weymouth drop along
the arc: `p_child^2 = p_parent^2 ∓ beta q |q|`, with `direction=+1` when
the tree is traversed *with* the arc (the parent is the arc's `from`
node) and `-1` against it. Floored at `MIN_P_SQUARED`.

(gas-op-compressorboost)=
`CompressorBoost(ratio, direction)` --- a compressor station:
`p_child = ratio * p_parent` downstream (`direction=+1`), or
`p_parent / ratio` when the child is the station inlet. `ratio` is the
decision variable.

(gas-op-pressureequal)=
`PressureEqual()` --- open valves and short pipes, in either traversal
direction: `p_child = p_parent`, no parameters.

(gas-op-controlvalvedrop)=
`ControlValveDrop(dp_pa, direction)` --- a control valve's parametric
linear reduction, `p_child = p_parent ∓ dp`, floored at `MIN_P` so an
unphysical iterate cannot produce a nonpositive pressure. `dp_pa` is the
station's decision variable.

### Chord unit

(gas-op-pressuredrivenpipe)=
`PressureDrivenPipe(beta)` --- the inverse relation: *flow* from the two
end pressures, `q = sign(Δp²) sqrt(|Δp²| / beta)`. One per independent
loop; its computed flow is what the tear iteration updates against.

### Forward-mode units

Single inlet (or inlet plus specification), for hand-built flowsheets
that propagate state downstream.

(gas-op-gaspipe)=
`GasPipe(beta)` --- `p_out = sqrt(p_in^2 - beta q |q|)`, carrying the
signed flow through unchanged.

(gas-op-backpipe)=
`BackPipe(beta)` --- the same pipe read backwards:
`p_src = sqrt(p_node^2 + beta q |q|)`, for a flow-specified entry whose
pressure is an *output* of the solve rather than an input.

(gas-op-compressor)=
`Compressor(ratio)` --- fixed-ratio boost, `p_out = ratio * p_in`. (The
catalog name is `Compressor`; difflow's EOS-consistent compressor is
registered as `EOSCompressor`.)

(gas-op-openvalve)=
`OpenValve()` --- `p_out = p_in`.

### Topology and bookkeeping

(gas-op-sourcehead)=
`SourceHead(P_set)` --- pin the slack node's pressure. A nomination
scenario fixes boundary *flows*, so one node must supply the pressure
level; keeping it in a unit parameter rather than in the feed stream is
what makes it differentiable through `Flowsheet._apply_params`.

(gas-op-affineflow)=
`AffineFlow(const, signs, T_k, P_pa)` --- a tree arc's flow from the
node's local mass balance, `q = const + Σ signs_i q_i`, where `const` is
the node's nomination and the inlets are its child tree-arc flows and
incident chord tears. T and P on the output are placeholders: a flow
stream carries only flow.

(gas-op-flowsplit)=
`FlowSplit(w)` --- fixed draw: `w` to the first outlet, the remainder to
the second. For a demand branch whose flow the nomination fixes.

(gas-op-tearsplit)=
`TearSplit()` --- the same split with the flow taken from a second
(tear) inlet instead of a parameter. The entry point of a hand-built
recycle that closes a loop.

(gas-op-junction)=
`Junction()` --- a network node: flows add, and the pressure comes from
the **first** inlet. Unlike difflow's `combine_streams` (which takes the
minimum pressure), every arc at a gas node sees the same nodal pressure,
so the junction takes it from the designated pressure-defining branch;
at convergence all inlets agree, and the difference beforehand is a
residual rather than a modelling choice. The outlet temperature is the
flow-weighted mean.

(gas-op-flowminus)=
`FlowMinus()` --- `q = q_a - q_b`, with T and P from `a`. Tear-update
bookkeeping.

Parameters live in `ParamsMixin` dataclasses (`PipeParams`,
`CompressorParams`, `ControlValveParams`, `SourceHeadParams`, ...), so
`Flowsheet._apply_params` can rebind them functionally for
differentiation.

---

(gas-transient)=
## Transient pipes and networks

`difflow_gas.transient` adds time, and with it **line pack**: the gas stored in the pipes, which lets intake and delivery differ for hours. Example: `examples/85_gas_transient_pipe.ipynb`.

```python
import jax.numpy as jnp
import difflow_gas as dg

pipe = dg.TransientGasPipe(dg.PipeGeometry(length=50e3, diameter=0.6), dg.PapayEOS(), n_cells=6)
x0 = pipe.steady(p_in=60e5, m_out=50.0)                      # Pa, kg/s
res = pipe.run(x0, dt=3600.0, nt=3, p_in=60e5, m_out=jnp.array([50.0, 80.0, -10.0]))
assert res.converged
pack = pipe.line_pack(res.x)                                 # kg, one per step
```

### Model

The isothermal Euler equations without the convective term and without elevation:

$$
A\,\partial_t\rho + \partial_x m = 0, \qquad
\frac{1}{A}\,\partial_t m + \partial_x p + \frac{f\,m|m|}{2DA^2\rho} = 0
$$

on a staggered grid: `nc` cells carry density, `nc + 1` faces carry signed mass flow, the end faces see the node pressures across half a cell. Staggering density and flux is the layout of Gyrya and Zlotnik [[1](#gas-transient-refs)]; they step explicitly, here each step is implicit Euler, so an hourly step is allowed. The three choices that matter:

- `|m|` is `sqrt(m^2 + eps^2)`, so a flow may reverse inside the horizon with finite first and second derivatives.
- The face density is the mean of its two neighbours; at an end face the node's density is the cell's scaled by the pressure ratio. With a constant compressibility factor the friction terms then telescope, and the steady state **is** the Weymouth law `p1^2 - p2^2 = beta q|q|` for any number of cells (agreement with `GasPipe`: 2e-13 relative).
- The equation of state is needed only as `p(rho)`.

Neglecting convective acceleration costs a relative error of order `(v/c)^2`: 0.05 % at 8 m/s, about 3 % at 60 m/s.

**Equation of state.** `IdealGasEOS(molar_mass, z)` (constant `z`; use the same `z` as `isothermal_pipe_beta` to match the steady units), `PapayEOS(molar_mass, T_pc, p_pc)`, or any function `rho(p, T)`, which is inverted by Newton's method. Papay's compressibility factor, `z = 1 - 3.52 p_r exp(-2.26 T_r) + 0.274 p_r^2 exp(-1.878 T_r)`, is the usual choice for natural gas up to 150 bar [[2](#gas-transient-refs), [3](#gas-transient-refs)]; being quadratic in pressure it inverts in closed form.

**Friction** is a constant Darcy factor per pipe: `PipeGeometry(friction=...)`, or Nikuradse's fully rough value from `roughness`.

### Networks

`TransientGasNetwork(network, geometry, eos, n_cells)` takes the same `GasNetwork` as the steady solver plus a `PipeGeometry` per pipe. Pipes store gas; compressors, valves, control valves and resistors keep their steady relation at every instant. The nodes named in `supply_kg_s` are the boundary, and each needs either a pressure (`p_set`, bar) or a flow (`s_set`, kg/s, positive into the network), constant or as a profile. `gaslib40()` returns the GasLib-40 network [[4](#gas-transient-refs)] with its geometry.

| call | what it does | differentiable |
|---|---|---|
| `steady_state(p_set, s_set, ratios, cv_drops_bar)` | steady row, by growing time steps from rest | yes |
| `simulate(x0, dt, nt, ...)` | implicit Euler, step by step | yes, in every input |
| `solve_horizon(dt, nt, ...)` | all steps at once, sparse Newton; **cyclic** if `x0` is not given | no (SciPy LU) |
| `horizon_residual(X, dt, x0 or cyclic=True, ...)` | the residual, for your own NLP | yes |
| `optimize_horizon(objective, dt, nt, bounds, ratios, ...)` | NLP over all states, boundary flows and compressor ratios (pounce) | - |

In a cyclic horizon the last row precedes the first, so an optimizer cannot win by draining the pipes. Results carry `converged` and the largest residual per step; a demand the pipes cannot deliver has no solution and comes back with `converged=False` (`steady_state`, which returns only the row, issues a `ConvergenceWarning`).

`DynamicGasPipe` is the same pipe as a method-of-lines `DynamicUnit` for `difflow.dynamic` (inlet pressure and outlet demand as inputs). It is stiff: sound crosses a cell in seconds. Use `"diffrax:kvaerno5"`.

### Verification

Asserted in `tests/reference/gas_transient_check.py`:

- **Step change**, Gyrya and Zlotnik [[1](#gas-transient-refs)], Sec. 5.2: outlet pressure within 0.045 MPa (of 6.5) and inlet flux within 14 kg/m²/s (of 1200) of values read off their Fig. 5, for both their ideal and their non-ideal gas. Their text cuts the flux to a tenth at 30 min; their figure plots a twentieth, which is what was matched.
- **GasLib-40 stationary state** of the TRR 154 transient data [[5](#gas-transient-refs)]: 7e-7 bar when marched on their 5 km implicit grid. Integrated exactly, single pipes differ from the published pressures by up to 3 bar where the pressure is low: that is the grid error of the published state, and not a target to match.
- **Time integration**: against `DynamicGasPipe` the implicit Euler error falls tenfold for ten times the steps.
- **Mass**: line-pack change equals integrated inflow minus outflow to round-off.
- **Sparsity**: GasLib-40 with 3 cells and 24 steps has 8424 unknowns and 29 424 Jacobian nonzeros, 0.05 % of dense.

### How many cells and steps?

GasLib-40, exits swinging ±10 % over a cyclic day, compressor ratios 1.2, compared at whole hours with 12 cells and 192 steps:

| cells per pipe | steps per day | unknowns | max pressure error (bar) | line-pack swing error |
|---:|---:|---:|---:|---:|
| 3 | 24 | 8 424 | 0.39 | -4.4 % |
| 6 | 24 | 14 040 | 0.39 | -4.4 % |
| 3 | 48 | 16 848 | 0.18 | -2.1 % |
| 6 | 48 | 28 080 | 0.17 | -2.1 % |

For daily swings the error is all in the time step; add steps, not cells. Fast events (a valve closing) need cells of about a kilometre and steps of seconds.

(gas-transient-refs)=
### References

1. V. Gyrya, A. Zlotnik, "An explicit staggered-grid method for numerical simulation of large-scale natural gas pipeline networks", *Applied Mathematical Modelling* 65 (2019) 34-51. [doi:10.1016/j.apm.2018.07.051](https://doi.org/10.1016/j.apm.2018.07.051)
2. S. Göttlich, M. Schuster, A. Ulke, "On the Existence of Steady States for Blended Gas Flow with Non-Constant Compressibility Factor on Networks" (2026), Eq. (1.5). [arXiv:2602.08481](https://arxiv.org/abs/2602.08481)
3. P. Domschke, B. Hiller, J. Lang, C. Tischendorf, "Modellierung von Gasnetzwerken: Eine Übersicht", TU Darmstadt preprint 2717 (2017), Eq. (7) and the 150 bar limit. [PDF](https://www.mathematik.tu-darmstadt.de/media/mathematik/forschung/preprint/preprints/2717.pdf)
4. M. Schmidt et al., "GasLib -- A Library of Gas Network Instances", *Data* 2(4):40 (2017). [doi:10.3390/data2040040](https://doi.org/10.3390/data2040040)
5. D. Gabriel, R. Krug, "A Transient Data Extension to the GasLib" (2022). [TRR 154](https://www.trr154.fau.de/transient-data/)

---

(gas-sources)=
## Sources: wells and producers

A source whose rate is a *decision*, limited by physics or by a contract, instead of a fixed nomination. Every source works three ways:

| Use | How |
|---|---|
| control in a transient optimization | `optimize_horizon(..., sources={node: source})`: applies its bounds and constraints |
| boundary flow in a simulation or a steady network | `s_set={node: well.open_flow}` (the rate follows the line pressure), `s_set={node: associated.rate()}` (the plan) |
| flowsheet unit | call it on a stream that carries the line pressure |

`solve_network(network, p_set, s_set)` solves a steady `GasNetwork` with **any** mix of pressure- and flow-specified boundary nodes, which the sequential flowsheet (one slack node, fixed nominations) cannot. It is differentiable in every value.

```python
import difflow_gas as dg

wells = dg.GasWellCluster(p_res=120e5, C=6.0e-11, n=0.85, s_max=80.0,
                          composition={"gas": 0.95, "condensate": 0.03, "water": 0.02})
net = dg.GasNetwork({"line": ("field", "plant", "pipe")}, {"line": 2.0e9},
                    {"field": 1.0, "plant": -1.0})
r = dg.solve_network(net, p_set={"plant": 50.0}, s_set={"field": wells.open_flow})
print(r["s"]["field"], wells.component_flows(r["s"]["field"]))
```

(gas-op-gaswellcluster)=
### GasWellCluster

Back-pressure deliverability of a group of wells, after Rawlins and Schellhardt [[1](#gas-source-refs)]:

$$s \le C\,(p_{res}^2 - p_{wh}^2)^n, \qquad 0 \le s \le s_{max}, \qquad \left|\frac{ds}{dt}\right| \le r_{max}\ \text{(optional)}$$

An inequality, because the wells can be choked: the gap between available and actual rate is the choke. `deliverability`, `max_rate` and `open_flow` give the right-hand side; `gap_bar2` gives the same limit as $p_{res}^2 - p_{wh}^2 - (s/C)^{1/n} \ge 0$, whose slope stays finite at zero rate and at shut-in, for optimizers. Example: `examples/86_gas_well_deliverability.ipynb`.

**Parameters.** They are specific to the wells; there are no defaults to borrow. `from_test(p_res, p_wh, rates)` fits `C` and `n` to a deliverability test, `from_field_units` takes `C` in MMscf/d/psia²ⁿ. The exponent runs from 1 (Darcy flow in the formation) to 0.5 (fully turbulent flow) [[2](#gas-source-refs)]; values outside raise.

**Limits**, all from [[2](#gas-source-refs)]:

- `C` and `n` hold in the range of rates tested. In its Example 3-1 the equation extrapolates to an absolute open flow of 44.0 MMscf/d, where the more rigorous laminar-inertial-turbulent analysis of the same test gives 37.8.
- The wellbore is lumped into `C`, so `p_wh` is a wellhead pressure and `C` must come from a wellhead test. That relation depends on tubing and reservoir pressure, and is not constant over the life of a well (Sec. 6).
- `p_res` is constant: days to months, not depletion. To plan years, update it between runs; `jax.grad` with respect to `p_res` and `C` gives the value of doing so.

Verified in `tests/reference/gas_sources_check.py`: the published open flow and exponent of Example 3-1, the closed form for `n = 1`, the same rate from the steady and transient networks, and gradients of the optimal rate in `p_res` and `C` against central differences.

(gas-op-associatedgassource)=
### AssociatedGasSource

Gas produced by wells that predominantly produce oil [[3](#gas-source-refs)]. It comes because the oil does, so its rate follows the oil plan, not the line pressure, with a flexibility band $\phi$ (`flex`):

$$s_{plan}(t)\,(1-\phi) \le s(t) \le s_{plan}(t)\,(1+\phi)$$

`plan` is a scalar or one value per time step. `flex=0` is a fixed nomination, and gives the same state. The band is per time step: hold the total to the plan with `inequality=` in `optimize_horizon` if gas withheld would mean oil withheld. Example: `examples/87_gas_associated_source.ipynb`.

**Plan from the oil rate.** `AssociatedGasSource.from_oil_rate(oil_bbl_d, gor_scf_bbl, molar_mass)` multiplies the oil rate by the gas-oil ratio, converted at 14.73 psia and 60 °F, and divides by the gas fraction if the composition includes carried-over liquid.

**Parameters.** Use the field's own gas-oil ratio and gas analysis; `mass_fractions` converts an analysis in mole percent. Published numbers for orientation:

| | Value | Source |
|---|---|---|
| gas-oil ratio, Permian average | 3,628 cf/bbl (2021), nearly 4,200 (2025) | [[4](#gas-source-refs)] |
| largest ratio still counted as an oil well by EIA | 6,000 cf/bbl | [[3](#gas-source-refs)] |
| rich gas, Stomping Horse (Bakken), plant inlet | methane 62.7 %, ethane 21.4 %, propane 11.4 %, C4+ 1.2 %, CO2 0.9 % | [[5](#gas-source-refs)] |

The gas-oil ratio rises as reservoir pressure falls [[4](#gas-source-refs)], and composition moves with it; both are constant here within a run.

(gas-source-refs)=
### References

1. E. L. Rawlins, M. A. Schellhardt, *Back-Pressure Data on Natural-Gas Wells and Their Application to Production Practices*, U.S. Bureau of Mines Monograph 7 (1935). [doi:10.55274/r0010239](https://doi.org/10.55274/r0010239)
2. Energy Resources Conservation Board, *Theory and Practice of the Testing of Gas Wells*, 3rd ed. (1975), now AER Directive 034, Ch. 3 and 6. [PDF](https://static.aer.ca/prd/documents/directives/Directive034-1975.pdf)
3. U.S. Energy Information Administration, *Today in Energy*, 6 December 2023. [Article 61043](https://www.eia.gov/todayinenergy/detail.php?id=61043)
4. U.S. Energy Information Administration, *Today in Energy* (2026), using the Short-Term Energy Outlook of May 2026. [Article 67785](https://www.eia.gov/todayinenergy/detail.php?id=67785)
5. J. Sorensen, "Bakken Rich Gas EOR Project", Energy & Environmental Research Center, DOE/NETL project review meeting, August 2018. [PDF](https://www.netl.doe.gov/sites/default/files/netl-file/J-Sorenson-Bakken.pdf)

---

(gas-raw)=
## Raw gas: composition and a little liquid

`difflow_gas.raw_gas` extends the transient network to raw gas from the field: a mixture whose composition follows whichever wells produce, with some condensate and water. `RawGasPipe` and `RawGasNetwork` have the interface of `TransientGasPipe` and `TransientGasNetwork`, and with one component and no liquid they reproduce them to round-off. Example: `examples/88_gas_raw_gas_pipe.ipynb`.

```python
import difflow_gas as dg

mix = dg.RawGasMixture(["methane", "ethane", "propane"], {"condensate": 720.0, "water": 1000.0})
lean = {"methane": 0.85, "ethane": 0.09, "propane": 0.03, "condensate": 0.02, "water": 0.01}
rich = {"methane": 0.62, "ethane": 0.22, "propane": 0.13, "condensate": 0.02, "water": 0.01}

pipe = dg.RawGasPipe(dg.PipeGeometry(50e3, 0.6), mix, lean, n_cells=10)
x0 = pipe.steady(p_in=60e5, m_out=50.0)
res = pipe.with_feeds({"in": rich}).run(x0, dt=1800.0, nt=12, p_in=60e5, m_out=50.0)
print(pipe.composition(res.x, "out")["ethane"])        # the front arriving
print(pipe.liquid_fraction(res.x, "pipe")[-1])         # no-slip liquid fraction, per cell
```

For a network, `feeds={node: composition}` takes mass fractions or a source from the previous section (its wellstream composition). A supply node without a feed is a delivery point; `steady_state` raises if it delivers gas.

### Model

The state of a cell is the partial density $r_i$ of each component (kg per m³ of pipe):

$$V\frac{dr_{k,i}}{dt} = F_{k-1/2,i} - F_{k+1/2,i}, \qquad F_i = m^+ w_i^{left} + m^- w_i^{right}, \qquad m^+ = \tfrac12\left(m + \sqrt{m^2+\epsilon^2}\right),\; m^- = m - m^+$$

The smooth split upwinds the composition and stays differentiable when a flow reverses. Partial densities as transported variables on a staggered grid follow Brodskyi, Gyrya and Zlotnik [[1](#gas-raw-refs)]; their scheme is explicit and second order, this one is implicit and first order, so that hourly steps are possible.

**Pressure** is an explicit function of the partial densities. Liquid components take up their own volume at constant density, $\alpha_L = \sum_{L} r_i/\rho_{L,i}$, and the gas fills the rest as a Peng-Robinson fluid [[2](#gas-raw-refs)] of molar volume $v = (1-\alpha_L)/\sum_G (r_i/M_i)$, with difflow's cubic equation of state and critical constants. Interaction parameters default to zero; pass `k_ij=` to set them. For a rich gas at 300 K the density is 2 to 4 % above GERG-2008 [[3](#gas-raw-refs)] between 40 and 80 bar (values from CoolProp).

**Momentum** is the dry-gas balance with the density of the mixture. **Nodes** mix perfectly, see [MixingHeader](#gas-op-mixingheader).

(gas-raw-limits)=
### What is left out, and when it matters

Gas and liquid move at **one velocity** and never exchange mass. `liquid_fraction` therefore reports the *no-slip* liquid volume fraction $\lambda$. In a real line the liquid runs slower and fills more of the pipe. `stratified_holdup` solves the stratified-flow momentum balances of Taitel and Dukler [[4](#gas-raw-refs)]; `beggs_brill_holdup` is the 1973 correlation [[5](#gas-raw-refs)]. For a 0.6 m line at 5 m/s, 720 and 55 kg/m³:

| no-slip $\lambda$ | stratified holdup | Beggs-Brill holdup | pressure gradient of this model against stratified flow |
|---|---|---|---|
| 0.1 % | 0.6 % (6.2 times $\lambda$) | 3.1 % | -0.6 % |
| 1.0 % | 5.0 % (4.8 times) | 9.4 % | -2.4 % |
| 1.9 % | 8.4 % (4.3 times) | 12.8 % | -3.1 % |

- **Use the model** for pressures, flows and component deliveries up to a no-slip fraction of 1 to 2 %, where it costs about 3 % in pressure gradient.
- **Do not use it** for liquid inventory, slug catchers, pigging, or the arrival time of liquid: holdup is low by a factor of 4 to 6.
- **Lines are horizontal.** In tests on wet-gas lines a fraction of a degree of slope raised the holdup up to a hundredfold at low rates [[6](#gas-raw-refs)].
- Prefer `stratified_holdup` of the two estimates, and trust neither closely. The same tests found correlations such as Beggs-Brill unsuitable for wet gas and the best mechanistic models off by up to 40 % [[6](#gas-raw-refs)]; earlier measurements reached a similar verdict for low holdups [[7](#gas-raw-refs)].

Next steps, not implemented: slip in the transport itself (a drift-flux or two-fluid model), phase change (retrograde condensation, water drop-out), and hydrates.

**Numerical dispersion.** A composition front moves at the flow velocity but spreads by about $D = u\,\Delta x/2 + u^2\,\Delta t/2$. With 10 cells and hourly steps a sharp front arrives smeared over hours. Component totals are exact on any grid.

Verified in `tests/reference/raw_gas_check.py`: identity with the dry network for one component; every component conserved to 1e-15 in a closed loop; a tagged gas arriving after its residence time (within 1 %) with the width the dispersion formula gives; holdup against an independent solution of Taitel and Dukler's dimensionless equation; gradients through a flow reversal; the header against hand calculations, inside a network and through a reversal.

(gas-op-mixingheader)=
### MixingHeader

Perfect mixing where several lines meet, each free to reverse. With flows $m_a$ signed positive into the header and $w_a$ the composition at the far side of line $a$,

$$\sum_a \left(m_a^+ w_{a,i} + m_a^- w_i\right) = 0, \qquad \sum_i w_i = 1,$$

one balance per component except the last, which closes the sum. Splitting each flow into a positive and a negative part so that only inflows carry their own composition is the standard continuous formulation of mixing in gas networks [[8](#gas-raw-refs)]; there the split is a complementarity constraint for an optimizer, here it is the smooth split of the pipes, so composition and gradient are continuous through a reversal. Every node of a `RawGasNetwork` is such a header: read it with `network.composition(x, node)`.

As a flowsheet unit it takes streams of component mass flows, all negative for a line drawing gas out, and returns the net flow at the mixed composition; `mix(flows, compositions)` works on arrays. No holdup, one pressure, and an outgoing line takes condensate and water in the same proportion as gas, which a real tee does not do. Example: `examples/89_gas_mixing_header.ipynb`, with a CO2 limit at the plant.

(gas-raw-refs)=
### References

1. Y. Brodskyi, V. Gyrya, A. Zlotnik, "Simulation of Gas Mixture Dynamics in a Pipeline Network using Explicit Staggered-Grid Discretization" (2024). [arXiv:2404.04451](https://arxiv.org/abs/2404.04451)
2. D.-Y. Peng, D. B. Robinson, "A New Two-Constant Equation of State", *Industrial & Engineering Chemistry Fundamentals* 15 (1976) 59-64. [doi:10.1021/i160057a011](https://doi.org/10.1021/i160057a011)
3. O. Kunz, W. Wagner, "The GERG-2008 Wide-Range Equation of State for Natural Gases and Other Mixtures: An Expansion of GERG-2004", *Journal of Chemical & Engineering Data* 57 (2012) 3032-3091. [doi:10.1021/je300655b](https://doi.org/10.1021/je300655b)
4. Y. Taitel, A. E. Dukler, "A model for predicting flow regime transitions in horizontal and near horizontal gas-liquid flow", *AIChE Journal* 22 (1976) 47-55. [doi:10.1002/aic.690220105](https://doi.org/10.1002/aic.690220105)
5. H. D. Beggs, J. P. Brill, "A Study of Two-Phase Flow in Inclined Pipes", *Journal of Petroleum Technology* 25 (1973) 607-617. [doi:10.2118/4007-PA](https://doi.org/10.2118/4007-PA)
6. R. H. Shea, J. Rasmussen, P. Hedne, D. Malnes, "Holdup predictions for wet-gas pipelines compared", *Oil & Gas Journal*, 19 May 1997. [Article](https://www.ogj.com/home/article/17241860/holdup-predictions-for-wet-gas-pipelines-compared)
7. K. Minami, J. P. Brill, "Liquid Holdup in Wet-Gas Pipelines", *SPE Production Engineering* 2 (1987) 36-44. [doi:10.2118/14535-PA](https://doi.org/10.2118/14535-PA)
8. G. Kim, C. Lourenco, D. Skipper, L. Xu, "Improved Mixing and Pressure Loss Formulations for Gas Network Optimization" (2025), Sec. 3. [arXiv:2501.11608](https://arxiv.org/abs/2501.11608)

---

(gas-op-reducedgasplant)=
## ReducedGasPlant: what the plant makes of the gas

A reduced-order gas processing plant for the end of a network, cheap enough to sit inside an optimization and differentiable in feed, composition, pressures, prices and its own parameters. It is a library function, not a palette unit. Example: `examples/90_gas_reduced_plant.ipynb`.

```python
import jax.numpy as jnp
import difflow_gas as dg

plant = dg.ReducedGasPlant(["methane", "ethane", "propane", "carbon_dioxide", "water"],
                           capacity=100.0, c0=6.0, c1=4.0, acid_gas_cost=30.0)
xi = jnp.array([0.78, 0.11, 0.06, 0.04, 0.01])                     # mass fractions
sales, ngl, liquids, cost = plant(plant.params, 80.0, xi, 50e5, 70e5, 60.0)
print(sales.sum(), ngl.sum(), cost)                               # kg/s, kg/s, USD/h
```

**The interface** is one function, and anything with the same signature can take its place (a surrogate, a rigorous flowsheet, a contract formula):

`plant(params, F, xi, p_in, p_dis, price_power) -> (sales, ngl, liquids, cost)`

| | |
|---|---|
| `params` | `ReducedGasPlantParams`, or a dict with the same keys |
| `F`, `xi` | feed (kg/s) and its mass fractions, in the plant's species order |
| `p_in`, `p_dis` | inlet and sales gas pressure (Pa) |
| `price_power` | electricity (USD/MWh) |
| `sales`, `ngl`, `liquids` | component flows (kg/s, arrays) |
| `cost` | USD/h |

`detail(...)` takes the same arguments and also returns the acid gas and the fuel, which close the balance, the power and the parts of the cost.

**Model**, in order: the inlet separator drops condensate and water; the amine unit removes `acid_removal` of CO2 and H2S; `fuel` of the methane is burned; the cryogenic section sends a fixed fraction $R_i$ of each component to the NGL product, and the rest is compressed as sales gas.

$$W = n_{sales}\frac{ZRT}{\eta}\frac{\kappa}{\kappa-1}\left[\left(\frac{p_{dis}}{\sigma\,p_{in}}\right)^{(\kappa-1)/\kappa}-1\right] + e_{ref}F, \qquad cost = F\left(c_0 + c_1\frac{F}{F_{cap}}\right) + c_{acid}\,m_{acid} + W\,price$$

Species names are read as in the difflow database (any case). A component lighter than C4 without a default below, such as ethylene, needs an entry in `recoveries`.

**Parameters.** The recoveries are **fixed inputs, not predictions**: they do not respond to load, composition or pressure.

| | Default | Source |
|---|---|---|
| recovery to NGL: methane, ethane, propane, C4+ | 0.25 %, 87.33 %, 99.36 %, 99.99 % | simulated turboexpander plant, 970 psia feed, US 8,919,148 B2 [[1](#gas-plant-refs)], Table III (methane from its flows) |
| `suction_ratio` $\sigma$ | 0.476 | fitted to that table's residue compression, 38,663 kW for 54,222 kmol/h, with $\eta$ = 0.75 |
| `refrigeration` $e_{ref}$ | 9.2 kWh per tonne of feed | same table: 12,419 kW, C4+ taken as butane. A lean feed needs less |
| `fuel` | 1.8 % of the methane | U.S. average 2024: 484 Bcf of plant fuel [[2](#gas-plant-refs)] for 26,976 Bcf processed [[3](#gas-plant-refs)] |
| `eta`, `kappa`, `z`, `T` | 0.75, 1.27, 0.9, 300 K | engineering assumptions |
| `c0`, `c1`, `acid_gas_cost`, `capacity` | none, must be given | plant-specific |

- **Recoveries depend on the design.** The same patent simulates two older designs on the same feed: 84.2 % and 85.1 % ethane, 98.6 % and 99.2 % propane.
- **`suction_ratio` is not a detail.** An expander plant lets the gas down to its column (about 450 psia there) and compresses it again, so compression from inlet to discharge pressure alone would give 5 % of the published power. `suction_ratio=1` gives that simple form, for a plant without an expander.
- **Acid gas.** `acid_gas_cost` covers removal. Compressing and drying the CO2 afterwards for storage or enhanced oil recovery is extra: 16 USD per tonne in a U.S. Department of Energy estimate for a 330 MMscf/d plant [[4](#gas-plant-refs)].
- **Do not count energy twice.** The defaults assume bought power and count all fuel as heat. If the residue compressors burn plant gas, raise `fuel` and call with `price_power=0`.

Verified in `tests/reference/gas_plant_check.py`: products and power of the patent's Table III, and the power of its Table I with the same `suction_ratio` (0.1 %); balance to round-off; gradients with respect to feed, composition and discharge pressure against central differences.

(gas-plant-refs)=
### References

1. J. D. Wilkinson, J. T. Lynch, H. M. Hudson, K. T. Cuellar, T. L. Martinez, "Hydrocarbon Gas Processing", US Patent 8,919,148 B2 (2014), Tables I to III. [Google Patents](https://patents.google.com/patent/US8919148B2/en)
2. U.S. Energy Information Administration, *U.S. Natural Gas Plant Fuel Consumption*. [Series NA1850](https://www.eia.gov/dnav/ng/hist/na1850_nus_2a.htm)
3. U.S. Energy Information Administration, *Natural Gas Plant Processing*. [Table](https://www.eia.gov/dnav/ng/ng_prod_pp_a_epg0_ygp_mmcf_a.htm)
4. S. Hughes, A. Zoelle, "Cost of Capturing CO2 from Industrial Sources", DOE/NETL-2023/3907 (2023), Sec. 5.4. [OSTI 2007619](https://www.osti.gov/biblio/2007619)

---

(gas-limitations)=
## Scope and roadmap

Implemented: the six arc kinds above, isothermal; steady state (sequential with one slack node and fixed nominations, or `solve_network` with any boundary mix and pressure-dependent sources), and transient pipes and networks (same arc kinds), with composition and entrained liquid through `RawGasNetwork`. Not yet: slip between gas and liquid, phase change, parallel arcs, closed/switchable valves (currently a topology edit), elevation terms, AGA-8 or GERG equations of state, compressor maps. See the package README for the ordered roadmap.
