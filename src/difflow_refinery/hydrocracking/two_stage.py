"""The two-stage VGO hydrocracker: a second cracking reactor on the unconverted oil only.

:class:`TwoStageHydrocracker` is the other common hydrocracker layout. The
series-flow :class:`~.unit.Hydrocracker` returns the UCO to the cracking
reactor that also takes the pretreat effluent, NH3 and H2S included. Here the
UCO goes to its own reactor, which sees only scrubbed gas::

    fresh VGO --> [pretreat beds] --> [stage 1 cracking beds] --+
                                                                 +--> HPS --> fractionator --> products
    UCO recycle --> [stage 2 cracking beds] ---------------------+                |
         ^                                                                        |
         +------------------------------------ UCO (bottoms) <--------------------+--> UCO bleed

The pieces are the series-flow unit's: the same pretreat reactor, the same
cracking kinetics (:class:`~.kinetics.HCKinetics`, with a parameter set of
its own for stage 2, ``stage2_kinetics``), the same separator, amine, purge,
compressor and fractionator. What changes is the topology:

* **Stage 1** -- pretreat beds then cracking beds on the fresh feed only.
  Its cracking catalyst sees the organic N the pretreat left and the NH3 and
  H2S the pretreat made.
* **Stage 2** -- cracking beds on the recycled UCO plus treat gas. The UCO
  comes from the fractionator with no dissolved gas; the gas is the scrubbed
  recycle plus makeup. So stage 2 runs nearly free of organic N, NH3 and H2S,
  which is the point of the layout. (How much that matters is set by the
  inhibition constants ``K_N`` and ``K_nh3`` of each stage's kinetics:
  ``K_nh3`` is 0 by default, so only organic-N inhibition differs unless it
  is set.)
* **Gas loop** (``gas_loop``): ``"shared"`` (default) -- one HP separator,
  amine, compressor and recycle gas for both stages; both effluents meet at
  the separator. ``"separate"`` -- stage 2 has its own separator, amine,
  purge, compressor and makeup (to ``stage2_h2_oil``), and may run at its own
  pressure (``P_stage2``). Either way the separator liquids go to one
  fractionator.
* **UCO** -- a fraction ``uco_recycle`` of the fractionator bottoms goes to
  stage 2; the rest is the bleed. A two-stage unit always has the recycle
  (``uco_recycle`` in (0, 1]): with none, stage 2 has no feed.

Both cracking stages hold every bed inlet at their inlet temperature
(``T_crack``, ``T_stage2``) and solve the quench each needs: the quench
shares of both stages are unknowns of the recycle-gas tear (one Newton over
both loops in the separate case). The UCO tear is the series-flow unit's:
Anderson substitution with a GMRES adjoint, whose loop now runs fractionator
-> stage 2 -> separator -> fractionator. Everything stays differentiable in
reverse mode, as for :class:`~.unit.Hydrocracker`.

Modelling simplifications, beyond the series-flow unit's own:

* Cracked-product properties (the Watson K shift ``dKw`` that sets their SG
  and volume) are reported with stage 1's ``crack_kinetics``: the
  ``"cracked"`` attribute does not record which stage made a molecule.
  Elements are carried exactly either way.
* ``target`` (a :class:`~difflow_refinery.hydrotreating.unit.TargetSpec`)
  shifts stage 1's cracking inlet temperature only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp

from difflow_refinery import correlations as corr
from difflow_refinery.composition import NITROGEN_CLASSES
from difflow_refinery.hydrocracking.fractionator import cut_shares, fractionate
from difflow_refinery.hydrocracking.kinetics import HCKineticParams, HCKinetics
from difflow_refinery.hydrocracking.unit import (
    OUTPUT_UNITS, Hydrocracker, HydrocrackerParams, HydrocrackerResult, _tree_float)
from difflow_refinery.hydroprocessing.layout import Flows
from difflow_refinery.hydroprocessing.reactor import TrickleBedReactor
from difflow_refinery.hydroprocessing.recycle import (
    MOL_PER_NM3, amine_scrub, compress, knockout, makeup_for_ratio, purge_split)
from difflow_refinery.hydroprocessing.separator import HPSeparator
from difflow_refinery.hydrotreating.feed import DEFAULT_AROMATIC_SPLIT
from difflow_refinery.hydrotreating.unit import TargetSpec

jax.config.update("jax_enable_x64", True)

GAS_LOOPS = ("shared", "separate")


#: NH3 adsorption constant of the two-stage default catalyst (m^3/mol, on the
#: liquid NH3 concentration). ILLUSTRATIVE: no hydrocracking K_NH3 is published
#: in a readable source. Chosen so that at the ~10 mol/m^3 of NH3 the pretreat
#: leaves in stage 1's cracking liquid (5-14 along the beds on the test VGO,
#: 1500 wppm N) the cracking rate is divided by 1 + 0.3 x 10 = 4, which at
#: E = 130 kJ/mol is 25-30 K of temperature: the pilot gap between the stages
#: in US 2005/0103682 is 19-31 K; patents and model-compound work put the full
#: NH3 penalty higher (56-125 K).
TWO_STAGE_K_NH3 = 0.3

#: Reference NH3 level (mol/m^3) at which the default catalyst matches the
#: series-flow calibration: ``k_max`` is the series ``k_max`` times
#: ``1 + TWO_STAGE_K_NH3 * TWO_STAGE_C_NH3_REF``.
TWO_STAGE_C_NH3_REF = 10.0


def two_stage_catalyst(**changes) -> HCKineticParams:
    """The default cracking catalyst of both stages (illustrative).

    The series-flow constants (:class:`~.kinetics.HCKineticParams`) were set
    on a unit whose cracking beds see the pretreat's NH3 with ``K_nh3 = 0``,
    so their ``k_max`` already holds an NH3 penalty. Here the penalty is
    explicit: ``K_nh3 = TWO_STAGE_K_NH3`` and ``k_max`` raised by the
    inhibition at ``TWO_STAGE_C_NH3_REF``. Stage 1 then cracks about as the
    series unit does, and NH3-free stage 2 about four times faster at the same
    temperature.
    """
    base = HCKineticParams()
    kw = dict(K_nh3=TWO_STAGE_K_NH3, k_max=base.k_max * (1.0 + TWO_STAGE_K_NH3 * TWO_STAGE_C_NH3_REF))
    kw.update(changes)
    return dataclasses.replace(base, **kw)


@dataclass
class TwoStageHydrocrackerParams(HydrocrackerParams):
    """Operating specs of :class:`TwoStageHydrocracker`.

    Every field of :class:`~.unit.HydrocrackerParams` keeps its meaning for
    stage 1 and the shared equipment, with three differences: ``uco_recycle``
    must be in (0, 1] (the UCO is stage 2's only feed), ``quench_crack`` must
    be ``None`` (stage 1's quench is solved, as stage 2's is), and with
    ``gas_loop="separate"`` ``h2_oil`` is stage 1's treat gas only.

    Two defaults differ from :class:`~.unit.HydrocrackerParams`: both stages'
    kinetics are :func:`two_stage_catalyst` (NH3 inhibition explicit, so the
    NH3-free stage 2 is the stronger stage; illustrative), and ``uco_recycle``
    is 0.97.

    Attributes:
        gas_loop: ``"shared"`` (one separator and recycle-gas loop for both
            stages) or ``"separate"`` (stage 2 has its own).
        T_stage2: Inlet temperature of every stage 2 bed (K).
        stage2_beds: Catalyst share of each stage 2 bed (sums to 1).
        lhsv_stage2: Stage 2 LHSV on FRESH feed, 1/h (catalyst volume = fresh
            feed rate / LHSV, as for stage 1).
        stage2_gas: Shared loop only: fraction of the treat gas sent to stage
            2's first bed (its quench comes on top, solved).
        stage2_h2_oil: Separate loop only: stage 2 treat-gas H2 per fresh
            feed, Nm^3/m^3 (quench included).
        P_stage2: Separate loop only: stage 2 reactor pressure (Pa), or
            ``None`` for ``P``. Its separator runs ``loop_dP`` below it.
        stage2_kinetics: :class:`~.kinetics.HCKineticParams` of stage 2 (the
            scheme and whether the hydrotreating network runs may differ from
            stage 1's).
    """

    crack_kinetics: HCKineticParams = field(default_factory=two_stage_catalyst)
    uco_recycle: float = 0.97
    gas_loop: str = "shared"
    T_stage2: float = 633.15
    stage2_beds: tuple = (0.3, 0.35, 0.35)
    lhsv_stage2: float = 1.5
    stage2_gas: float = 0.3
    stage2_h2_oil: float = 800.0
    P_stage2: float | None = None
    stage2_kinetics: HCKineticParams = field(default_factory=two_stage_catalyst)


#: Units of the outputs the two-stage unit adds to :data:`~.unit.OUTPUT_UNITS`.
TWO_STAGE_OUTPUT_UNITS: dict[str, str] = {
    **OUTPUT_UNITS,
    "stage1.conversion": "-", "stage2.conversion": "-", "wabt.stage2": "K", "stage2.dT_total": "K",
    "catalyst.stage2": "kg", "stage2.gas_first_bed": "-", "stage2.N_wppm_in": "wppm",
    "crack.pNH3_in": "Pa", "crack.pH2S_in": "Pa", "stage2.pNH3_in": "Pa", "stage2.pH2S_in": "Pa",
    "stage2.pH2_in": "Pa", "recycle2.rate": "mol/s", "recycle2.h2_purity": "-", "h2.makeup_stage2": "mol/s",
    "compressor2.power": "W",
}


@dataclass(frozen=True)
class TwoStageHydrocrackerResult(HydrocrackerResult):
    """A solved two-stage hydrocracker: :class:`~.unit.HydrocrackerResult` plus ``stage2``.

    ``pretreat`` and ``crack`` are stage 1's reactors; ``stage2`` is the
    second cracking reactor's :class:`~difflow_refinery.hydroprocessing.reactor.ReactorResult`.
    ``streams`` adds ``stage2_in`` and ``stage2_out`` and, with a separate
    loop, ``hps2_vapor``, ``hps2_liquid``, ``hps2_water``, ``acid_gas2``,
    ``purge2``, ``recycle2`` and ``makeup2`` (``makeup``, ``purge``,
    ``acid_gas`` and ``hps_water`` are then the totals of both loops).
    """

    stage2: Any = None


jax.tree_util.register_dataclass(
    TwoStageHydrocrackerResult,
    data_fields=["outputs", "streams", "pretreat", "crack", "product_grid", "balances", "converged", "stage2"],
    meta_fields=["product_names"])


@dataclass(frozen=True)
class _Loop:
    """One pass through a separator and recycle-gas loop."""

    vap: Flows
    liq: Flows
    water: Flows
    absorbed: Flows
    rec: Flows
    purge: Flows
    T2: Any
    Wc: Any


class TwoStageHydrocracker(Hydrocracker):
    """Two-stage VGO hydrocracker on a characterization (see the module docstring).

    Args:
        char, feed, cuts, target, trace, aromatic_split, uco_margin: As for
            :class:`~.unit.Hydrocracker`.
        params: :class:`TwoStageHydrocrackerParams`.
    """

    _THETA_SKIP = Hydrocracker._THETA_SKIP + ("stage2_kinetics", "gas_loop")

    def __init__(self, char, feed: Mapping | None = None, params: TwoStageHydrocrackerParams | None = None,
                 cuts: Sequence[str] | None = None, target: TargetSpec | None = None, trace: float = 1e-4,
                 aromatic_split=DEFAULT_AROMATIC_SPLIT, uco_margin: float = 30.0):
        p = params or TwoStageHydrocrackerParams()
        self._check_params(p)
        super().__init__(char, feed, p, cuts=cuts, recycle=True, target=target, trace=trace,
                         aromatic_split=aromatic_split, uco_margin=uco_margin)
        k2 = p.stage2_kinetics
        self.kinetics2 = HCKinetics(self.layout, self.hdt_kinetics if k2.hdt is not None else None,
                                    scheme=k2.scheme, aromatic_table=aromatic_split)
        self.stage2_reactor = TrickleBedReactor(self.layout, self.kinetics2, p.reactor)

    @staticmethod
    def _check_params(p):
        if not isinstance(p, TwoStageHydrocrackerParams):
            raise TypeError("params must be TwoStageHydrocrackerParams")
        if p.gas_loop not in GAS_LOOPS:
            raise ValueError(f"gas_loop must be one of {GAS_LOOPS}")
        if not 0.0 < float(p.uco_recycle) <= 1.0:
            raise ValueError("uco_recycle must be in (0, 1]: the UCO is stage 2's only feed")
        if p.quench_crack is not None:
            raise ValueError("quench_crack must be None: both cracking stages solve their quench")
        if p.P_stage2 is not None and p.gas_loop != "separate":
            raise ValueError("P_stage2 needs gas_loop='separate' (a shared loop runs at one pressure)")
        if len(p.stage2_beds) < 1:
            raise ValueError("stage2_beds needs at least one bed")

    @property
    def separate(self) -> bool:
        return self.params.gas_loop == "separate"

    # ----- inputs ---------------------------------------------------------------

    def theta(self, feed: Mapping, char=None, params: TwoStageHydrocrackerParams | None = None) -> dict:
        p = self.params if params is None else params
        th = super().theta(feed, char, p)
        th["crk2"] = _tree_float(p.stage2_kinetics)
        return th

    def _crack_state(self, th):
        """The prepared tables of both cracking stages, ``(stage 1, stage 2)``."""
        c = th["cut"]
        m = th["oil"].cut_mass(self.layout)
        Kw = jnp.sum(m * corr.watson_k(c["Tb"], c["SG"])) / jnp.sum(m)
        return (self.kinetics.prepare(th["crk"], c["Tb"], c["T_lo"], c["T_hi"], Kw),
                self.kinetics2.prepare(th["crk2"], c["Tb"], c["T_lo"], c["T_hi"], Kw))

    def _uco_z0(self, th, n_uco: int):
        """Start the UCO tear at half the fresh feed's UCO cuts: stage 2 needs a liquid feed on the first pass."""
        return jax.lax.stop_gradient(0.5 * self._uco_vector(th["oil"]))

    # ----- one pass round the gas loop(s) -------------------------------------------

    def _loop(self, stream: Flows, P, comps, n) -> _Loop:
        """Separator, knock-out, amine, purge and compressor on a reactor effluent."""
        lay = self.layout
        P_hps = P - n["loop_dP"]
        vap, liq, water, _ = HPSeparator(lay)(stream, n["hps_T"], P_hps, comps)
        vap, liq = knockout(vap, liq)
        sweet, absorbed = amine_scrub(vap, lay, n["h2s_removal"], n["nh3_removal"])
        rec, purge = purge_split(sweet, n["purge"])
        T2, Wc = compress(rec, lay, comps, n["hps_T"], P_hps, P, n["compressor_eta"])
        return _Loop(vap, liq, water, absorbed, rec, purge, T2, Wc)

    def _evaluate(self, x, A, adjoint=None):
        """One pass from the recycle gas ``x``; ``A = (th, comps, (cst1, cst2), uco, T_shift)``.

        ``x`` is ``[recycle gas, compressor T, stage 1 quench share, stage 2
        quench share]`` (shared loop) or ``[loop 1 gas, T, stage 1 quench,
        loop 2 gas, T, stage 2 quench]`` (separate loops).
        """
        th, comps, (cst1, cst2), uco, T_shift = A
        lay = self.layout
        p = self.params
        n = th["num"]
        ng = lay.n_gas
        Q = self._feed_volume(th)
        lhsv_W = lambda lhsv: Q * 3600.0 / lhsv * n["catalyst_density"]
        W_pre = [lhsv_W(n["lhsv_pretreat"]) * n["pretreat_beds"][k] for k in range(len(p.pretreat_beds))]
        W_crk = [lhsv_W(n["lhsv_crack"]) * n["crack_beds"][k] for k in range(len(p.crack_beds))]
        W_s2 = [lhsv_W(n["lhsv_stage2"]) * n["stage2_beds"][k] for k in range(len(p.stage2_beds))]
        P1 = n["P"]
        P2 = n["P_stage2"] if "P_stage2" in n else P1
        zero = lambda g: Flows(jnp.maximum(g, 0.0), jnp.zeros(lay.n_cut), jnp.zeros((lay.n_cut, lay.n_attr)))
        # the quench shares are tear unknowns, clipped to a physical range so a Newton
        # iterate cannot starve or flood a bed (inactive at any accepted solution)
        R1, T_gas, s1 = zero(x[:ng]), x[ng], jnp.clip(x[ng + 1], 0.0, 0.9)
        makeup1, M1 = makeup_for_ratio(R1, lay, th["makeup_y"], n["h2_oil"] * Q * MOL_PER_NM3)
        gas = R1 + makeup1
        if self.separate:
            R2, T_gas2, s2 = zero(x[ng + 2:2 * ng + 2]), x[2 * ng + 2], jnp.clip(x[2 * ng + 3], 0.0, 0.9)
            makeup2, M2 = makeup_for_ratio(R2, lay, th["makeup_y"], n["stage2_h2_oil"] * Q * MOL_PER_NM3)
            gas2 = R2 + makeup2
            first2 = 1.0 - s2
            left = 1.0 - s1
        else:
            s2 = jnp.clip(x[ng + 2], 0.0, 0.9)
            gas2, T_gas2 = gas, T_gas
            first2 = n["stage2_gas"]
            left = 1.0 - s1 - first2 - s2
        # the pretreat reactor takes what the quenches and stage 2 leave (floored at 2 %
        # so an iterate cannot hand it no gas; ``crack.gas_left`` reports the true share)
        share = jnp.maximum(left, 0.02)
        q_pre = n["quench_pretreat"]
        quench1 = [q_pre[k] / share for k in range(q_pre.shape[0])] if len(p.pretreat_beds) > 1 else None
        rx1 = self.pretreat_reactor(th["oil"], gas.scale(share), [n["T_pretreat"]], T_gas, P1, W_pre, comps,
                                    th["pre"], quench=quench1, adjoint=adjoint)
        rx2 = self._crack_beds(rx1.outlet, gas, n["T_crack"] + T_shift, T_gas, P1, W_crk, comps, cst1, adjoint)
        s2_in = uco + gas2.scale(first2)
        rx3 = self._crack_beds(s2_in, gas2, n["T_stage2"], T_gas2, P2, W_s2, comps, cst2, adjoint,
                               kinetics=self.kinetics2, reactor=self.stage2_reactor)
        if self.separate:
            L1 = self._loop(rx2.outlet, P1, comps, n)
            L2 = self._loop(rx3.outlet, P2, comps, n)
            liq = L1.liq + L2.liq
            tear = jnp.concatenate([L1.rec.gas, L1.T2[None], jnp.sum(rx2.quench)[None],
                                    L2.rec.gas, L2.T2[None], jnp.sum(rx3.quench)[None]])
            totals = dict(makeup=makeup1 + makeup2, M=M1 + M2, water=L1.water + L2.water,
                          absorbed=L1.absorbed + L2.absorbed, purge=L1.purge + L2.purge, Wc=L1.Wc + L2.Wc)
            extra = dict(L2=L2, makeup2=makeup2, M2=M2, gas2=gas2)
        else:
            L1 = self._loop(rx2.outlet + rx3.outlet, P1, comps, n)
            liq = L1.liq
            tear = jnp.concatenate([L1.rec.gas, L1.T2[None], jnp.sum(rx2.quench)[None], jnp.sum(rx3.quench)[None]])
            totals = dict(makeup=makeup1, M=M1, water=L1.water, absorbed=L1.absorbed, purge=L1.purge, Wc=L1.Wc)
            extra = dict(L2=None)
        prods = fractionate(liq, lay, th["cut"]["Tb"], [n["cut_points"][k] for k in range(4)], n["cut_width"])
        out = dict(R=R1, gas=gas, rx1=rx1, rx2=rx2, rx3=rx3, crack_in=rx1.outlet, stage2_in=s2_in, vap=L1.vap,
                   liq=liq, rec=L1.rec, T2=L1.T2, W_pre=W_pre, W_crk=W_crk, W_s2=W_s2, Q=Q, prods=prods,
                   uco_in=uco, s_crk=1.0 - left - jnp.sum(q_pre), s2=s2, first2=first2,
                   props_stream=rx2.outlet + rx3.outlet, **totals, **extra)
        return tear, out

    def _gas_x0(self, th):
        lay = self.layout
        n = th["num"]
        Q = self._feed_volume(th)
        hi, mi = lay.gas_index("hydrogen"), lay.gas_index("methane")

        def block(h2, T0, s0):
            h2 = jax.lax.stop_gradient(h2)
            x = jnp.concatenate([(jnp.zeros(lay.n_gas) + 1e-4 * h2).at[hi].set(0.85 * h2).at[mi].set(0.08 * h2),
                                 jax.lax.stop_gradient(T0)[None], jnp.asarray([s0])])
            sc = jnp.concatenate([jnp.full(lay.n_gas, 1e-2 * h2).at[hi].set(h2), jnp.asarray([100.0, 0.1])])
            return x, sc

        x1, sc1 = block(n["h2_oil"] * Q * MOL_PER_NM3, n["hps_T"] + 25.0, 0.3)
        if self.separate:
            x2, sc2 = block(n["stage2_h2_oil"] * Q * MOL_PER_NM3, n["hps_T"] + 25.0, 0.3)
            return jnp.concatenate([x1, x2]), jnp.concatenate([sc1, sc2])
        return jnp.concatenate([x1, jnp.asarray([0.15])]), jnp.concatenate([sc1, jnp.asarray([0.1])])

    # ----- products and outputs ---------------------------------------------------------

    def _outputs(self, th, comps, cst, o, full=False):
        res = super()._outputs(th, comps, cst[0], o, full)
        outputs = res[0]
        lay = self.layout
        n = th["num"]
        c = th["cut"]
        rx2, rx3 = o["rx2"], o["rx3"]
        above = cut_shares(c["Tb"], jnp.stack([n["cut_points"][k] for k in range(4)]), n["cut_width"])[:, -1]
        heavy = lambda f: jnp.sum(f.cut_mass(lay) * above)
        outputs["stage1.conversion"] = 1.0 - heavy(rx2.outlet) / heavy(th["oil"])
        outputs["stage2.conversion"] = 1.0 - heavy(rx3.outlet) / heavy(o["uco_in"])
        outputs["wabt.stage2"] = rx3.wabt
        outputs["stage2.dT_total"] = jnp.sum(rx3.delta_T)
        for k, b in enumerate(rx3.beds):
            outputs[f"stage2.bed{k + 1}.T_in"] = b.T_in
            outputs[f"stage2.bed{k + 1}.dT"] = b.T_out - b.T_in
            outputs[f"stage2.bed{k + 1}.quench"] = rx3.quench[k]
        outputs["catalyst.stage2"] = sum(o["W_s2"])
        # share of stage 2's gas (its loop's, or the shared treat gas) that its first bed gets
        outputs["stage2.gas_first_bed"] = o["first2"]
        ai = {a: i for i, a in enumerate(lay.attributes)}
        n_cols = [ai[f"N_{k}"] for k in NITROGEN_CLASSES]
        uco = o["uco_in"]
        outputs["stage2.N_wppm_in"] = 1e6 * jnp.sum(uco.attr[:, n_cols]) * 14.0067e-3 / jnp.sum(uco.cut_mass(lay))
        P2 = n["P_stage2"] if "P_stage2" in n else n["P"]

        def partial(b, gas_name, P):
            return P * b.gas[lay.gas_index(gas_name)] / (jnp.sum(b.gas) + jnp.sum(b.cut))

        for tag, rx, P in (("crack", rx2, n["P"]), ("stage2", rx3, P2)):
            b = rx.beds[0].inlet
            outputs[f"{tag}.pNH3_in"] = partial(b, "ammonia", P)
            outputs[f"{tag}.pH2S_in"] = partial(b, "hydrogen_sulfide", P)
        outputs["stage2.pH2_in"] = partial(rx3.beds[0].inlet, "hydrogen", P2)
        if self.separate:
            L2 = o["L2"]
            hi = lay.gas_index("hydrogen")
            outputs["recycle2.rate"] = jnp.sum(L2.rec.gas)
            outputs["recycle2.h2_purity"] = L2.rec.gas[hi] / jnp.sum(L2.rec.gas)
            outputs["h2.makeup_stage2"] = o["makeup2"].gas[hi]
            outputs["compressor2.power"] = L2.Wc
        if not full:
            return res
        _, streams, grid, balances, conv = res
        streams["stage2_in"] = o["stage2_in"]
        streams["stage2_out"] = rx3.outlet
        if self.separate:
            L2 = o["L2"]
            streams.update(hps2_vapor=L2.vap, hps2_liquid=L2.liq, hps2_water=L2.water, acid_gas2=L2.absorbed,
                           purge2=L2.purge, recycle2=L2.rec, makeup2=o["makeup2"])
        return outputs, streams, grid, balances, conv

    def _result(self, out, outputs, streams, grid, balances, conv):
        return TwoStageHydrocrackerResult(outputs=outputs, streams=streams, pretreat=out["rx1"], crack=out["rx2"],
                                          product_grid=grid, balances=balances, converged=conv,
                                          product_names=tuple(self._product_lights()) + tuple(self.cuts),
                                          stage2=out["rx3"])

    # ----- public ---------------------------------------------------------------------

    def solve(self, feed: Mapping, char=None, params: TwoStageHydrocrackerParams | None = None,
              warn: bool = True) -> TwoStageHydrocrackerResult:
        """Solve the unit for ``feed`` (``F_<char.names>``, mol/s); see :meth:`.unit.Hydrocracker.solve`."""
        if params is not None:
            self._check_params(params)
            if params.gas_loop != self.params.gas_loop:
                raise ValueError("gas_loop shapes the solve; build a new TwoStageHydrocracker")
            if (params.P_stage2 is None) != (self.params.P_stage2 is None):
                raise ValueError("setting P_stage2 shapes the solve; build a new TwoStageHydrocracker")
            if len(params.stage2_beds) != len(self.params.stage2_beds):
                raise ValueError("the bed counts shape the solve; build a new TwoStageHydrocracker")
            k2, k2_0 = params.stage2_kinetics, self.params.stage2_kinetics
            if k2.scheme != k2_0.scheme or (k2.hdt is None) != (k2_0.hdt is None):
                raise ValueError("the stage 2 cracking scheme shapes the solve; build a new TwoStageHydrocracker")
        return super().solve(feed, char, params, warn)

    __call__ = solve


__all__ = ["TwoStageHydrocracker", "TwoStageHydrocrackerParams", "TwoStageHydrocrackerResult",
           "TWO_STAGE_OUTPUT_UNITS", "GAS_LOOPS", "TWO_STAGE_K_NH3", "TWO_STAGE_C_NH3_REF", "two_stage_catalyst"]
