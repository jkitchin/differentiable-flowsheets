r"""Gas sources whose rate is a decision, not a nomination.

:class:`GasWellCluster` is a group of gas wells: what it can deliver falls as
the gathering-line pressure rises (the back-pressure equation).

A source plugs into a model in three ways:

* **a control** in :meth:`~difflow_gas.transient.TransientGasNetwork.
  optimize_horizon` through ``sources={node: source}``, which applies
  ``bounds`` (the band the rate may move in) and ``constraints`` (couplings to
  the line pressure and between time steps);
* **a closure** in a simulation, ``s_set={node: cluster.open_flow}``: the well
  runs wide open and its rate follows the line pressure;
* **a flowsheet unit**, called on a stream that carries the line pressure.

:func:`solve_network` solves a steady :class:`~difflow_gas.network.GasNetwork`
with such sources and with any mix of pressure- and flow-specified nodes.

References:
    E. L. Rawlins and M. A. Schellhardt, "Back-Pressure Data on Natural-Gas
    Wells and Their Application to Production Practices", U.S. Bureau of Mines
    Monograph 7 (1935), doi:10.55274/r0010239.
    Energy Resources Conservation Board, "Theory and Practice of the Testing
    of Gas Wells", 3rd ed. (1975), now AER Directive 034, Ch. 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from difflow.params_mixin import ParamsMixin
from difflow.streams import Stream

from difflow_gas.network import GasNetwork
from difflow_gas.physics import (
    BAR_TO_PA,
    EPS_FLOW,
    PIPELINE_BASE_P_PA,
    R_UNIVERSAL,
)
from difflow_gas.residuals import gas_state_layout, network_residuals
from difflow_gas.streams import gas_stream

__all__ = ["GasWellCluster", "GasWellClusterParams", "solve_network"]

PSI_TO_PA = 6894.757293168
_FT3 = 0.028316846592  # m^3


def _concrete(v):
    """``v`` as a float, or None under a JAX trace."""
    try:
        return float(v)
    except (TypeError, jax.errors.ConcretizationTypeError):
        return None


def _check_composition(composition):
    """Mass fractions as floats summing to one."""
    if composition is None:
        return {"gas": 1.0}
    if not composition or any(v < 0 for v in composition.values()):
        raise ValueError("composition needs nonnegative mass fractions")
    total = sum(composition.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"mass fractions sum to {total}, not 1")
    return {k: v / total for k, v in composition.items()}


def _ramp_rows(s, ramp, dt, cyclic):
    """``|s_i - s_{i-1}| <= ramp dt``, as rows that are feasible at <= 0."""
    prev = jnp.concatenate([s[-1:], s[:-1]]) if cyclic else s[:-1]
    ds = (s if cyclic else s[1:]) - prev
    lim = ramp * jnp.broadcast_to(jnp.asarray(dt, float), s.shape)[-ds.shape[0]:]
    return jnp.concatenate([ds - lim, -ds - lim])


# ---------------------------------------------------------------------------
# Wells
# ---------------------------------------------------------------------------


@dataclass
class GasWellClusterParams(ParamsMixin):
    """Parameters of a gas well cluster.

    Attributes:
        p_res: average reservoir pressure (Pa)
        C: deliverability coefficient (kg/s/Pa^(2n)), wellbore included
        n: deliverability exponent, 1 for Darcy flow in the formation down to
            0.5 for fully turbulent flow
        s_max: largest rate the wells and surface equipment allow (kg/s)
        opening: fraction of the deliverability taken when the cluster is
            used as a flowsheet unit (the choke), 0 to 1
        ramp_max: largest rate of change (kg/s per s); None for no limit
        composition: component -> mass fraction of the wellstream
    """

    p_res: float
    C: float
    n: float = 1.0
    s_max: float = math.inf
    opening: float = 1.0
    ramp_max: float | None = None
    composition: dict = field(default_factory=lambda: {"gas": 1.0})


class GasWellCluster:
    r"""Gas wells delivering against a gathering-line pressure.

    Deliverability is the back-pressure equation of Rawlins and Schellhardt,

    .. math:: s \le C\,(p_{res}^2 - p_{wh}^2)^n

    posed as an **inequality**: the difference between what the wells could
    deliver and what they do deliver is taken across the choke. ``p_res`` and
    ``C`` are constant (no depletion), and the wellbore is lumped into ``C``,
    so ``p_wh`` is the wellhead pressure and ``C`` has to come from a
    *wellhead* deliverability test. The equation is a fit: it holds near the
    rates tested, and extrapolating it far beyond them overstates the well.

    For an optimizer the same limit is written
    ``(s/C)^(1/n) <= p_res^2 - p_wh^2`` (:meth:`gap_bar2`), which is finite
    with a finite slope at zero rate and at ``p_wh = p_res``, where
    ``(...)^n`` is not.

    Args:
        p_res: average reservoir pressure (Pa).
        C: deliverability coefficient (kg/s/Pa^(2n)).
        n: deliverability exponent, 0.5 to 1.
        composition: component -> mass fraction (gas components plus
            condensate and water); None for a single pseudo-species.
        s_max: upper bound on the rate (kg/s).
        opening: fraction of the deliverability taken as a flowsheet unit.
        ramp_max: rate-of-change limit (kg/s per s).

    Raises:
        ValueError: nonpositive ``p_res`` or ``C``, ``n`` outside [0.5, 1],
            or a bad composition.

    Example:
        >>> wells = GasWellCluster(p_res=120e5, C=4e-13, s_max=60.0)
        >>> float(wells.max_rate(60e5))        # C (120^2 - 60^2) 1e10
        43.2
    """

    symbol = "Gas wells"
    equations = [r"s \le C\,(p_\mathrm{res}^2 - p_\mathrm{wh}^2)^n",
                 r"0 \le s \le s_\mathrm{max}"]
    assumptions = [
        "Stabilized flow; reservoir pressure and C constant over the horizon.",
        "Wellbore lumped into C: pressures are at the wellhead.",
        "Fixed wellstream composition.",
    ]
    references = [
        "E. L. Rawlins and M. A. Schellhardt, Back-Pressure Data on "
        "Natural-Gas Wells, U.S. Bureau of Mines Monograph 7 (1935), "
        "doi:10.55274/r0010239.",
        "ERCB, Theory and Practice of the Testing of Gas Wells, 3rd ed. "
        "(1975), AER Directive 034, Ch. 3.",
    ]
    parameter_units = {"p_res": "Pa", "C": "kg/s/Pa^(2n)", "n": "-",
                       "s_max": "kg/s", "opening": "-", "ramp_max": "kg/s^2"}

    def __init__(self, p_res: float, C: float, n: float = 1.0,
                 composition: dict | None = None, s_max: float = math.inf,
                 opening: float = 1.0, ramp_max: float | None = None):
        for name, v in (("p_res", p_res), ("C", C), ("s_max", s_max)):
            c = _concrete(v)
            if c is not None and not c > 0:
                raise ValueError(f"{name} must be positive, got {c}")
        cn = _concrete(n)
        if cn is not None and not 0.5 <= cn <= 1.0:
            raise ValueError(
                f"n = {cn} is outside [0.5, 1]: 1 is Darcy flow, 0.5 fully "
                "turbulent flow; a fit outside that range means a bad test")
        self.params = GasWellClusterParams(
            p_res=p_res, C=C, n=n, s_max=s_max, opening=opening,
            ramp_max=ramp_max, composition=_check_composition(composition))

    # -- other ways to build one ----------------------------------------------

    @classmethod
    def from_test(cls, p_res, p_wh, rates, **kwargs) -> "GasWellCluster":
        """Fit ``C`` and ``n`` to a deliverability test.

        Least squares on ``log s = log C + n log(p_res^2 - p_wh^2)``.

        Args:
            p_res: shut-in pressure (Pa).
            p_wh: stabilized flowing pressures (Pa), at least two.
            rates: the rates at those pressures (kg/s).
            **kwargs: passed to the constructor.
        """
        p_wh, rates = np.asarray(p_wh, float), np.asarray(rates, float)
        if p_wh.size < 2 or p_wh.shape != rates.shape:
            raise ValueError("a deliverability test needs at least two "
                             "(pressure, rate) points")
        if np.any(p_wh >= p_res) or np.any(rates <= 0):
            raise ValueError("test points need p_wh < p_res and rates > 0")
        n, logC = np.polyfit(np.log(p_res**2 - p_wh**2), np.log(rates), 1)
        return cls(p_res, float(np.exp(logC)), float(n), **kwargs)

    @classmethod
    def from_field_units(cls, p_res_psia, C, n=1.0, molar_mass: float = 18.0,
                         **kwargs) -> "GasWellCluster":
        """From ``C`` in MMscf/d/psia^(2n) (60 F, 14.65 psia) and ``p_res`` in
        psia, the units of most published tests; ``molar_mass`` (kg/kmol)
        turns standard volume into mass."""
        rho = 14.65 * PSI_TO_PA * molar_mass / (R_UNIVERSAL * 288.706)
        kg_s = 1e6 * _FT3 * rho / 86400.0
        return cls(p_res_psia * PSI_TO_PA, C * kg_s / PSI_TO_PA ** (2 * n), n,
                   **kwargs)

    # -- the deliverability relation -----------------------------------------

    def deliverability(self, p_wh):
        """``C (p_res^2 - p_wh^2)^n`` (kg/s) at ``p_wh`` (Pa); 0 at or above
        the reservoir pressure (a well does not take gas back)."""
        P = self.params
        d = P.p_res**2 - jnp.asarray(p_wh, float) ** 2
        flowing = d > 0.0
        return jnp.where(flowing, P.C * jnp.where(flowing, d, 1.0) ** P.n, 0.0)

    def max_rate(self, p_wh):
        """Largest rate (kg/s) against ``p_wh`` (Pa): deliverability, capped
        at ``s_max``."""
        return jnp.minimum(self.deliverability(p_wh), self.params.s_max)

    @property
    def open_flow_potential(self):
        """Deliverability against zero pressure (kg/s): the absolute open flow
        of a sandface relation. An extrapolation; see the class notes."""
        return self.deliverability(0.0)

    def flowing_pressure(self, s):
        """Wellhead pressure (Pa) at rate ``s`` (kg/s), upstream of the choke."""
        P = self.params
        d = P.p_res**2 - (jnp.maximum(jnp.asarray(s, float), 1e-12) / P.C) ** (1.0 / P.n)
        return jnp.sqrt(jnp.maximum(d, 1.0))

    def gap_bar2(self, s, p_bar):
        """Slack of the deliverability limit (bar^2), feasible where >= 0:
        ``p_res^2 - p_wh^2 - (s/C)^(1/n)``. Smooth in ``s`` through zero."""
        P = self.params
        e = 1.0 / P.n
        drop = (jnp.asarray(s, float) ** 2 + EPS_FLOW**2) ** (0.5 * e) - EPS_FLOW**e
        return (P.p_res / BAR_TO_PA) ** 2 - p_bar**2 - drop / (
            P.C**e * BAR_TO_PA**2)

    # -- hooks for networks -----------------------------------------------------

    def open_flow(self, p_bar):
        """Rate (kg/s) of the wells wide open against ``p_bar`` (**bar**), for
        ``s_set={node: wells.open_flow}``."""
        return self.max_rate(jnp.asarray(p_bar) * BAR_TO_PA)

    def bounds(self, nt: int):
        """``(lo, hi)`` of the rate over a horizon (kg/s)."""
        hi = float(self.params.s_max)
        return np.zeros(nt), np.full(nt, min(hi, 1e19))

    def constraints(self, s, p_bar, dt, cyclic: bool = True):
        """Rows that must be <= 0: deliverability at each step (scaled by
        ``p_res^2``), then the ramp limit if there is one."""
        P = self.params
        out = -self.gap_bar2(s, p_bar) / (P.p_res / BAR_TO_PA) ** 2
        if P.ramp_max is None:
            return out
        return jnp.concatenate([out, _ramp_rows(s, P.ramp_max, dt, cyclic)])

    def component_flows(self, s) -> dict:
        """Mass flow of each component (kg/s) at total rate ``s``."""
        return {k: w * s for k, w in self.params.composition.items()}

    def __call__(self, line: Stream) -> Stream:
        """Wellstream delivered into the line whose pressure ``line`` carries:
        ``opening`` times :meth:`max_rate`."""
        return gas_stream(self.params.opening * self.max_rate(line["P"]),
                          line["T"], line["P"])


# ---------------------------------------------------------------------------
# Steady network with free boundary flows
# ---------------------------------------------------------------------------


def solve_network(network: GasNetwork, p_set: dict, s_set: dict | None = None,
                  ratios: dict | None = None, cv_drops_bar: dict | None = None,
                  tol: float = 1e-9, max_steps: int = 50) -> dict:
    """Steady state of a :class:`GasNetwork` with any boundary specification.

    The sequential flowsheet needs every boundary flow fixed and one slack
    node. Here each supply node takes a pressure, a flow, or a flow that
    depends on its pressure (a wide-open well), and the equation-oriented
    residual is solved by Newton's method, started from linear friction.
    Differentiable in every value.

    Args:
        network: the network; the nodes of ``supply_kg_s`` are the boundary.
        p_set: supply node -> pressure (bar); at least one, unless a
            pressure-dependent source anchors the level.
        s_set: supply node -> flow (kg/s, positive in), or a function of the
            node pressure (bar) such as :meth:`GasWellCluster.open_flow`.
            Nodes in neither keep the network's nomination.
        ratios, cv_drops_bar: arc id -> value.
        tol: absolute Newton tolerance (kg/s, bar, bar^2).
        max_steps: Newton iterations.

    Returns:
        dict with ``p`` (node -> bar), ``q`` (arc -> kg/s), ``s`` (supply node
        -> kg/s), ``residual`` (largest absolute residual) and ``converged``.

    Raises:
        ValueError: a specified node is not a supply node, is specified twice,
            or nothing sets the pressure level.
    """
    layout = gas_state_layout(network)
    s_set = {**{n: v for n, v in network.supply_kg_s.items() if n not in p_set},
             **(s_set or {})}
    for n in (*p_set, *s_set):
        if n not in layout.supply_nodes:
            raise ValueError(f"{n!r} is not a supply node (an entry of "
                             "network.supply_kg_s)")
    twice = set(p_set) & set(s_set)
    if twice:
        raise ValueError(f"nodes {sorted(twice)} have both a pressure and a flow")
    if not p_set and not any(callable(v) for v in s_set.values()):
        raise ValueError("nothing sets the pressure level: give p_set or a "
                         "pressure-dependent source")
    ip = {n: i for i, n in enumerate(layout.nodes)}
    i_s = {n: layout.slice_s.start + i for i, n in enumerate(layout.supply_nodes)}

    def fun(x, eps):
        rows = [network_residuals(x, network, layout, ratios=ratios,
                                  cv_drops_bar=cv_drops_bar, eps_flow=eps)]
        spec = [x[ip[n]] - v for n, v in p_set.items()]
        spec += [x[i_s[n]] - (v(x[ip[n]]) if callable(v) else v)
                 for n, v in s_set.items()]
        return jnp.concatenate([*rows, jnp.stack(spec)])

    p0 = (sum(jnp.asarray(v, float) for v in p_set.values()) / len(p_set)
          if p_set else jnp.asarray(50.0))
    x = jnp.zeros(layout.size).at[layout.slice_p].set(p0)
    x = jax.lax.stop_gradient(x)
    newton = optx.Newton(rtol=1e-12, atol=tol)
    # |q| -> sqrt(q^2 + eps^2): with eps far above the flows friction is linear
    for eps in (300.0, 100.0, 30.0, 10.0, 3.0, 0.3, EPS_FLOW):
        x = optx.root_find(fun, newton, jax.lax.stop_gradient(x), eps,
                           max_steps=max_steps, throw=False).value
    res = jnp.max(jnp.abs(fun(x, EPS_FLOW)))
    p, q, s, _ = layout.unpack(x)
    return {"p": p, "q": q, "s": s, "residual": res, "converged": res < 1e-5}
