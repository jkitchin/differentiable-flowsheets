r"""Raw (wet) gas pipes and networks with composition transport.

Raw gas from a field is a mixture whose composition changes with whichever
wells produce, and it carries a little condensate and water. This module adds
both to :mod:`difflow_gas.transient`: every pipe cell holds the **partial
densities** :math:`r_{k,i}` (kg of component *i* per m^3 of pipe), and every
node holds the composition of what passes through it.

* Component balance of a cell:
  :math:`V\,dr_{k,i}/dt = F_{k-1/2,i} - F_{k+1/2,i}`.
* Component flux, upwinded with a smooth split so that a flow may reverse:
  :math:`F_i = m^+ w_i^L + m^- w_i^R`,
  :math:`m^+ = (m + \sqrt{m^2+\epsilon^2})/2,\; m^- = m - m^+`.
* Pressure, **explicit** in the partial densities: the liquid components take
  up :math:`\alpha_L = \sum_{i\in L} r_i/\rho_{L,i}`, and the gas fills the rest
  as a Peng-Robinson fluid of molar volume
  :math:`(1-\alpha_L)/\sum_{i\in G}(r_i/M_i)`.
* Momentum: as for dry gas, with the density of the mixture.
* Nodes: perfect mixing, no volume (see :class:`MixingHeader`).

With one component and no liquid all of this is :class:`~difflow_gas.
transient.TransientGasNetwork`, equation by equation.

**What is left out.** Gas and liquid move at one velocity (homogeneous, no
slip) and never exchange mass (no flash). Real liquid lags behind the gas and
fills more of the pipe than :math:`\alpha_L` says. :func:`stratified_holdup`
and :func:`beggs_brill_holdup` estimate how much.

References:
    D.-Y. Peng and D. B. Robinson, "A New Two-Constant Equation of State",
    Ind. Eng. Chem. Fundam. 15 (1976) 59-64, doi:10.1021/i160057a011.
    Y. Brodskyi, V. Gyrya and A. Zlotnik, "Simulation of Gas Mixture Dynamics
    in a Pipeline Network using Explicit Staggered-Grid Discretization",
    arXiv:2404.04451 (2024).
    Y. Taitel and A. E. Dukler, "A model for predicting flow regime
    transitions in horizontal and near horizontal gas-liquid flow", AIChE J.
    22 (1976) 47-55, doi:10.1002/aic.690220105.
    G. Kim, C. Lourenco, D. Skipper and L. Xu, "Improved Mixing and Pressure
    Loss Formulations for Gas Network Optimization", arXiv:2501.11608 (2025).
    H. D. Beggs and J. P. Brill, "A Study of Two-Phase Flow in Inclined
    Pipes", J. Pet. Technol. 25 (1973) 607-617, doi:10.2118/4007-PA.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from difflow.database import get_critical_props
from difflow.eos import CriticalProperties, PengRobinson, eos_pressure_TV
from difflow.flowsheet import _concrete
from difflow.params_mixin import ParamsMixin
from difflow.streams import Stream
from difflow_gas.network import GasNetwork
from difflow_gas.physics import BAR_TO_PA, DEFAULT_TEMP_K, EPS_FLOW
from difflow_gas.transient import (
    PipeGeometry,
    TransientGasNetwork,
    _mass_rate,
    _PipeEnds,
)

__all__ = ["MixingHeader", "MixingHeaderParams", "RawGasMixture", "RawGasNetwork", "RawGasPipe",
           "beggs_brill_holdup", "split_flow", "stratified_holdup"]

_G = 9.80665


def split_flow(m, eps: float = EPS_FLOW):
    """Smooth forward and backward parts of a signed flow, ``m = m+ + m-``.

    ``m+ = (m + sqrt(m^2 + eps^2))/2 >= 0`` and ``m- = m - m+ <= 0``. At rest
    both are ``eps/2`` in size: neighbours exchange that much, which keeps a
    composition defined in a pipe where nothing flows.
    """
    r = jnp.sqrt(m * m + eps * eps)
    # the small part from the product m+ m- = -eps^2/4, not from a difference
    small = 0.5 * eps * eps / (jnp.abs(m) + r)
    big = 0.5 * (jnp.abs(m) + r)
    return jnp.where(m >= 0, big, small), jnp.where(m >= 0, -small, -big)


def _split_supply(s, eps):
    """Like :func:`split_flow` for a boundary flow, but with nothing exchanged
    at ``s = 0``: a shut supply must not swap composition with the network."""
    share = 0.5 * (1.0 + s / jnp.sqrt(s * s + eps * eps))
    return s * share, s * (1.0 - share)


class RawGasMixture:
    """Gas components in a Peng-Robinson phase plus incompressible liquids.

    Args:
        gas: gas components: difflow species names, or a dict name ->
            :class:`~difflow.eos.CriticalProperties` for others.
        liquids: liquid component -> density (kg/m^3), constant.
        k_ij: Peng-Robinson interaction parameters, ``{(a, b): value}``;
            default 0.

    Raises:
        ValueError: no gas component, a name used twice, or a nonpositive
            liquid density.

    Example:
        >>> mix = RawGasMixture(["methane", "ethane"], {"water": 1000.0})
        >>> w = mix.fractions({"methane": 0.8, "ethane": 0.19, "water": 0.01})
        >>> rho = mix.density(60e5, 300.0, w)            # kg/m^3 of mixture
        >>> float(mix.liquid_fraction(rho * w))          # no-slip holdup
        0.0004...
    """

    def __init__(self, gas, liquids: dict | None = None, k_ij=None):
        if isinstance(gas, Mapping):
            data = {k: CriticalProperties(k, v.Tc, v.Pc, v.omega, v.MW)
                    for k, v in gas.items()}
        else:
            data = {k: get_critical_props(k) for k in gas}
        liquids = dict(liquids or {})
        if not data:
            raise ValueError("a raw gas needs at least one gas component")
        if len(data) != (len(gas)) or set(data) & set(liquids):
            raise ValueError("component names must be unique")
        if any(not v > 0 for v in liquids.values()):
            raise ValueError("liquid densities must be positive")
        self.gas, self.liquids = list(data), list(liquids)
        #: component order of every composition array, gas first
        self.species = self.gas + self.liquids
        self.eos = PengRobinson(data, k_ij=k_ij)
        self.M = jnp.array([data[k].MW for k in self.gas]) * 1e-3  # kg/mol
        self.rho_L = jnp.array([float(v) for v in liquids.values()])

    def fractions(self, composition) -> jnp.ndarray:
        """Mass fractions as an array in :attr:`species` order.

        Args:
            composition: dict component -> mass fraction (missing ones are 0),
                or a source object with a ``composition`` parameter.
        """
        if hasattr(composition, "params"):
            composition = composition.params.composition
        unknown = set(composition) - set(self.species)
        if unknown:
            raise ValueError(f"components {sorted(unknown)} are not in the "
                             f"mixture {self.species}")
        w = jnp.array([jnp.asarray(composition.get(k, 0.0), float)
                       for k in self.species])
        total = jnp.sum(w)
        if not isinstance(total, jax.core.Tracer) and abs(float(total) - 1) > 1e-6:
            raise ValueError(f"mass fractions sum to {float(total)}, not 1")
        return w

    def liquid_fraction(self, r):
        """No-slip liquid volume fraction of partial densities ``r``
        (kg/m^3, components on the last axis)."""
        return jnp.sum(r[..., len(self.gas):] / self.rho_L, axis=-1)

    def _pressure(self, r, T):
        n = r[: len(self.gas)] / self.M
        c = jnp.sum(n)
        return eos_pressure_TV(self.eos, T, (1.0 - self.liquid_fraction(r)) / c,
                               n / c)

    def pressure(self, r, T):
        """Pressure (Pa) of partial densities ``r`` (..., components)."""
        r = jnp.asarray(r)
        flat = jnp.reshape(r, (-1, r.shape[-1]))
        return jnp.reshape(jax.vmap(lambda q: self._pressure(q, T))(flat),
                           r.shape[:-1])

    def gas_density(self, p, T, w):
        """Density of the gas phase (kg/m^3) at ``p`` (Pa) for mass fractions
        ``w`` (:attr:`species` order)."""
        n = w[: len(self.gas)] / self.M
        y = n / jnp.sum(n)
        return self.eos.density(T, p, y) * jnp.sum(y * self.M)

    def density(self, p, T, w):
        """No-slip mixture density (kg/m^3) at ``p`` (Pa), ``T`` (K)."""
        ng = len(self.gas)
        return 1.0 / (jnp.sum(w[:ng]) / self.gas_density(p, T, w)
                      + jnp.sum(w[ng:] / self.rho_L))


class RawGasNetwork(TransientGasNetwork):
    r"""Transient network that carries composition and a little liquid.

    The interface is :class:`~difflow_gas.transient.TransientGasNetwork`
    (``steady_state``, ``simulate``, ``solve_horizon``, ``optimize_horizon``,
    ``sources=``). What changes is the packed row,

    ``[p nodes (bar) | r cells x components (kg/m^3) | m faces | q other arcs
    | s supply | w nodes x (components - 1)]``,

    and that each supply node which can deliver needs a composition. Node
    compositions close on the last component, so they always sum to one.

    Args:
        network: the topology, as for the dry-gas network.
        geometry: pipe arc id -> :class:`PipeGeometry`.
        mixture: the :class:`RawGasMixture`.
        feeds: supply node -> composition (dict of mass fractions, or a source
            such as :class:`~difflow_gas.sources.GasWellCluster`). A supply
            node without one is a delivery point: whatever flows back in has
            the composition already there.
        n_cells: cells per pipe where the geometry does not say.
        eps_flow: smoothing of ``|m|`` and of the upwind split (kg/s).

    Raises:
        ValueError: ``feeds`` names a node that is not a supply node, or an
            unknown component.

    Note:
        First-order upwinding with implicit Euler smears a composition front
        by a numerical dispersion of about ``u dx/2 + u^2 dt/2``. Total mass
        and component mass are exact regardless.
    """

    _default_bounds = {"p": (1e-2, 1e19), "rho": (0.0, 1e19), "w": (0.0, 1.0)}
    # where nothing flows the steady equations leave the composition free; this
    # much storage (dt = 30 000 years) keeps the one the march ended on
    _steady_inv_dt = 1e-12

    def __init__(self, network: GasNetwork,
                 geometry: Mapping[str, PipeGeometry], mixture: RawGasMixture,
                 feeds: dict, n_cells: int = 4, eps_flow: float = EPS_FLOW):
        self.mixture = mixture
        self.nk = len(mixture.species)
        super().__init__(network, geometry, n_cells=n_cells, eps_flow=eps_flow)
        self.eos = mixture
        self._set_feeds(feeds)

    def _set_feeds(self, feeds):
        for n in feeds:
            if n not in self.supply_nodes:
                raise ValueError(f"{n!r} is not a supply node (an entry of "
                                 "network.supply_kg_s)")
        if not feeds:
            raise ValueError("at least one supply node needs a composition")
        w = {n: self.mixture.fractions(c) for n, c in feeds.items()}
        blank = jnp.zeros(self.nk)
        self._feed = jnp.stack([w.get(n, blank) for n in self.supply_nodes])
        self._has_feed = np.array([n in w for n in self.supply_nodes])
        self._w0 = sum(w.values()) / len(w)

    def with_feeds(self, feeds: dict) -> "RawGasNetwork":
        """The same network with other feed compositions (e.g. after a switch
        of wells); states of one can start a simulation of the other."""
        new = copy.copy(self)
        new._set_feeds(feeds)
        return new

    # -- layout ----------------------------------------------------------------

    def _index(self):
        super()._index()
        nk, nN = self.nk, self.n_nodes
        o = np.cumsum([0, nN, self.n_cells * nk, self.n_faces, self.n_others,
                       self.n_supply, nN * (nk - 1)])
        self.slices = {k: slice(int(o[i]), int(o[i + 1])) for i, k in
                       enumerate(["p", "rho", "m", "q", "s", "w"])}
        self.size = int(o[-1])
        self.n_equations = self.size - self.n_supply
        self._supply_at = np.array(
            [self.nodes.index(n) for n in self.supply_nodes], int)

    @property
    def names(self) -> list[str]:
        """Variable names of one time row, in packed order."""
        sp = self.mixture.species
        out = [f"p_{n}" for n in self.nodes]
        for a in self.pipes:
            out += [f"r_{a}_{k}_{c}" for k in range(self.cells[a]) for c in sp]
        out += [f"m_{a}_{k}" for a in self.pipes for k in range(self.cells[a] + 1)]
        out += [f"q_{a}" for a in self.others]
        out += [f"s_{n}" for n in self.supply_nodes]
        return out + [f"w_{n}_{c}" for n in self.nodes for c in sp[:-1]]

    # -- reading a row or a horizon ----------------------------------------------

    def partial_densities(self, x, arc: str | None = None):
        """Partial densities (kg/m^3), shape ``(..., cells, components)``."""
        r = jnp.asarray(x)[..., self.slices["rho"]]
        r = jnp.reshape(r, (*r.shape[:-1], self.n_cells, self.nk))
        if arc is None:
            return r
        c0 = self._cell_off[arc]
        return r[..., c0: c0 + self.cells[arc], :]

    def cell_composition(self, x, arc: str):
        """Mass fractions along a pipe, ``(..., cells, components)``."""
        r = self.partial_densities(x, arc)
        return r / jnp.sum(r, axis=-1, keepdims=True)

    def _node_w(self, x):
        w = jnp.asarray(x)[..., self.slices["w"]]
        w = jnp.reshape(w, (*w.shape[:-1], self.n_nodes, self.nk - 1))
        return jnp.concatenate([w, 1.0 - jnp.sum(w, -1, keepdims=True)], -1)

    def composition(self, x, node: str) -> dict:
        """Component -> mass fraction of what passes through a node."""
        w = self._node_w(x)[..., self.nodes.index(node), :]
        return {k: w[..., i] for i, k in enumerate(self.mixture.species)}

    def liquid_fraction(self, x, arc: str):
        """No-slip liquid volume fraction of each cell of a pipe. The true
        holdup is larger; see :func:`stratified_holdup`."""
        return self.mixture.liquid_fraction(self.partial_densities(x, arc))

    def line_pack(self, x, arc: str | None = None):
        """Total mass in the pipes (kg), or in one pipe."""
        return jnp.sum(self.component_line_pack(x, arc), axis=-1)

    def component_line_pack(self, x, arc: str | None = None):
        """Mass of each component in the pipes (kg), ``(..., components)``."""
        V = self._geom()["V"]
        if arc is not None:
            V = jnp.where(self._cell_pipe == self.pipes.index(arc), V, 0.0)
        return jnp.einsum("...ki,k->...i", self.partial_densities(x), V)

    def supply_components(self, x, node: str):
        """Component flows (kg/s, positive in) at a supply node."""
        i = self.supply_nodes.index(node)
        sp, sm = _split_supply(self.supply(x, node), self.eps_flow)
        w = self._node_w(x)[..., self._supply_at[i], :]
        feed = jnp.where(self._has_feed[i], self._feed[i], w)
        return sp[..., None] * feed + sm[..., None] * w

    # -- equations ---------------------------------------------------------------

    def _need_feeds(self, s):
        """Raise if a supply node without a composition delivers gas; ``s`` maps
        node -> flow. Unknown (traced, callable) flows are not judged."""
        bad = [n for n, f in zip(self.supply_nodes, self._has_feed) if not f
               and n in s and (_concrete(s[n]) or 0.0) > self.eps_flow]
        if bad:
            raise ValueError(f"supply nodes {bad} deliver gas but have no "
                             "composition: add them to feeds")

    def steady_state(self, p_set=None, s_set=None, ratios=None,
                     cv_drops_bar=None, guess=None, tol: float = 1e-9):
        """As :meth:`TransientGasNetwork.steady_state
        <difflow_gas.transient.TransientGasNetwork.steady_state>`. A pipe in
        which nothing flows keeps the composition of ``guess`` (by default the
        mean of the feeds).

        Raises:
            ValueError: also when a supply node that delivers gas has no
                composition in ``feeds``.
        """
        self._need_feeds(s_set or {})
        x = super().steady_state(p_set, s_set, ratios, cv_drops_bar, guess, tol)
        self._need_feeds({n: self.supply(x, n) for n in self.supply_nodes})
        return x

    def initial_guess(self, p_bar):
        """A packed row at rest at a uniform pressure (bar), filled with the
        mean of the feeds."""
        w = self._w0
        rho = self.mixture.density(jnp.asarray(p_bar) * BAR_TO_PA, self.T, w)
        return jnp.concatenate([
            jnp.full(self.n_nodes, jnp.asarray(p_bar, float)),
            jnp.tile(rho * w, self.n_cells),
            jnp.zeros(self.n_faces + self.n_others + self.n_supply),
            jnp.tile(w[:-1], self.n_nodes)])

    def step_residual(self, x, x_old, inv_dt, ratios=None, cv_drops_bar=None):
        """Residual of one implicit Euler step: component masses of the cells
        (kg/s), face momenta (bar), node mass balances (kg/s), the other arcs'
        relations (bar), node component balances (kg/s)."""
        sl, eps = self.slices, self.eps_flow
        g = self._geom()
        r = self.partial_densities(x)
        rho = jnp.sum(r, axis=-1)
        m, q, s = x[sl["m"]], x[sl["q"]], x[sl["s"]]
        W = self._node_w(x)
        left, right = self._face[0], self._face[1]
        lf = self._cell_lf

        w_all = jnp.concatenate([W, r / rho[:, None]])
        mp, mm = split_flow(m, eps)
        F = mp[:, None] * w_all[left] + mm[:, None] * w_all[right]
        mass = _mass_rate((r - self.partial_densities(x_old)) * inv_dt,
                          g["V"][:, None], F[lf], F[lf + 1])
        mom = self._momentum(m, (m - x_old[sl["m"]]) * inv_dt, rho,
                             self.mixture.pressure(r, self.T),
                             x[sl["p"]] * BAR_TO_PA, g)
        bal = self._node_balance(m, q, s)
        oth = self._other_arcs(x[sl["p"]], q, ratios or {}, cv_drops_bar or {})

        qp, qm = split_flow(q, eps)
        Fq = (qp[:, None] * W[self._other_from] + qm[:, None] * W[self._other_to])
        sp, sm = _split_supply(s, eps)
        W_s = W[self._supply_at]
        feed = jnp.where(self._has_feed[:, None], self._feed, W_s)
        Fs = sp[:, None] * feed + sm[:, None] * W_s
        n, c, sign = self._inc
        flux = jnp.concatenate([F, Fq, Fs])[c, :-1]
        mix = jnp.zeros((self.n_nodes, self.nk - 1)).at[n].add(sign[:, None] * flux)
        return jnp.concatenate([mass.ravel(), mom, bal, oth, mix.ravel()])


class RawGasPipe(_PipeEnds, RawGasNetwork):
    r"""A single raw-gas pipe between nodes ``"in"`` and ``"out"``.

    Everything of :class:`RawGasNetwork` applies; ``steady`` and ``run`` spell
    the boundary conditions as pipe ends.

    Args:
        geometry: the pipe's :class:`PipeGeometry`.
        mixture: the :class:`RawGasMixture`.
        feed: composition entering at ``"in"`` (mass fractions).
        feed_out: composition entering at ``"out"`` if the flow reverses;
            None takes what is already there.
        T: temperature (K).
        n_cells: finite volumes, where the geometry does not say.
        eps_flow: smoothing of the flow (kg/s).

    Example:
        >>> mix = RawGasMixture(["methane", "ethane"])
        >>> pipe = RawGasPipe(PipeGeometry(50e3, 0.6), mix,
        ...                   {"methane": 0.9, "ethane": 0.1}, n_cells=10)
        >>> x0 = pipe.steady(p_in=60e5, m_out=50.0)
        >>> rich = pipe.with_feeds({"in": {"methane": 0.7, "ethane": 0.3}})
        >>> res = rich.run(x0, dt=600.0, nt=36, p_in=60e5, m_out=50.0)
        >>> rich.composition(res.x, "out")["ethane"]     # the front arriving
    """

    symbol = "Raw gas pipe"

    def __init__(self, geometry: PipeGeometry, mixture: RawGasMixture,
                 feed: dict, feed_out: dict | None = None,
                 T: float = DEFAULT_TEMP_K, n_cells: int = 10,
                 eps_flow: float = EPS_FLOW):
        net = GasNetwork({"pipe": ("in", "out", "pipe")}, {"pipe": 1.0},
                         {"in": 0.0, "out": 0.0}, gas_temp_k=T)
        feeds = {"in": feed} if feed_out is None else {"in": feed, "out": feed_out}
        super().__init__(net, {"pipe": geometry}, mixture, feeds,
                         n_cells=n_cells, eps_flow=eps_flow)


# ---------------------------------------------------------------------------
# Mixing at a node
# ---------------------------------------------------------------------------


@dataclass
class MixingHeaderParams(ParamsMixin):
    """Parameters of a mixing header.

    Attributes:
        eps_flow: smoothing of the inflow/outflow split (kg/s)
    """

    eps_flow: float = EPS_FLOW


class MixingHeader:
    r"""Perfect mixing of any number of lines, each free to reverse.

    A header without holdup: what flows in leaves again at one composition.
    With flows :math:`m_a` signed positive **into** the header and
    :math:`w_a` the composition at the far side of line *a*,

    .. math::
        \sum_a \left(m_a^+ w_{a,i} + m_a^- w_i\right) = 0
        \quad\Rightarrow\quad
        w_i = \frac{\sum_a m_a^+ w_{a,i}}{\sum_a m_a^+},

    solved for all components but the last, which closes the sum to one.
    Only lines flowing in count; which ones those are is decided by the sign
    of each flow, through the same smooth split as the pipes
    (:func:`split_flow`; the unit weighs a line that is exactly shut with zero),
    so the composition and its gradient stay continuous
    when a line reverses. Every node of a :class:`RawGasNetwork` is such a
    header.

    As a flowsheet unit it takes streams of component mass flows
    (``{"F_methane": ..., "F_water": ..., "T", "P"}``, kg/s, all negative for
    a line that takes gas out) and returns the **net** flow at the header's
    composition.

    Args:
        eps_flow: smoothing of the split (kg/s).

    Example:
        >>> w = MixingHeader().mix(jnp.array([30.0, 10.0]),
        ...                        jnp.array([[1.0, 0.0], [0.6, 0.4]]))
        >>> [round(float(v), 6) for v in w]
        [0.9, 0.1]
    """

    symbol = "Header"
    equations = [r"\sum_a (m_a^+ w_{a,i} + m_a^- w_i) = 0",
                 r"\sum_i w_i = 1"]
    assumptions = ["Perfect mixing, no holdup.",
                   "One pressure and temperature: those of the first inlet."]
    references = [
        "G. Kim, C. Lourenco, D. Skipper and L. Xu, Improved Mixing and "
        "Pressure Loss Formulations for Gas Network Optimization, "
        "arXiv:2501.11608 (2025), Sec. 3.",
    ]
    parameter_units = {"eps_flow": "kg/s"}

    def __init__(self, eps_flow: float = EPS_FLOW):
        self.params = MixingHeaderParams(eps_flow=eps_flow)

    def mix(self, flows, compositions):
        """Header composition.

        Args:
            flows: signed flows into the header (kg/s), shape ``(lines,)``.
            compositions: mass fractions at the far side of each line,
                ``(lines, components)``; the rows of lines that flow out have
                no influence.

        Returns:
            Mass fractions ``(components,)`` that sum to one.
        """
        into, _ = split_flow(jnp.asarray(flows, float), self.params["eps_flow"])
        w = into @ jnp.asarray(compositions, float)[:, :-1] / jnp.sum(into)
        return jnp.append(w, 1.0 - jnp.sum(w))

    def __call__(self, *lines: Stream) -> Stream:
        """Net stream out of the header at the mixed composition."""
        if not lines:
            raise ValueError("a header needs at least one line")
        keys = [k for k in lines[0] if k.startswith("F_")]
        if any({k for k in s if k.startswith("F_")} != set(keys) for s in lines):
            raise ValueError("every line needs the same components")
        F = jnp.stack([jnp.stack([jnp.asarray(s[k], float) for k in keys])
                       for s in lines])
        m = jnp.sum(F, axis=1)
        # An empty line has no composition, so weigh its component flows and not
        # its composition: nothing at m = 0, but with the slope of an inflow.
        eps = self.params["eps_flow"]
        share = 0.5 * (1.0 + m / jnp.sqrt(m * m + eps * eps))
        into = share @ F
        total = jnp.sum(into)
        # without inflow, fall back smoothly on the mean of all lines
        size = jnp.sum(jnp.abs(F), axis=0)
        idle = jnp.sum(size) == 0.0
        mean = jnp.where(idle, 1.0 / len(keys),
                         size / jnp.where(idle, 1.0, jnp.sum(size)))
        rest = split_flow(-total, eps)[0]
        w = ((into + rest * mean) / (total + rest))[:-1]
        out = jnp.append(w, 1.0 - jnp.sum(w)) * jnp.sum(m)
        return {**{k: out[i] for i, k in enumerate(keys)},
                "T": lines[0]["T"], "P": lines[0]["P"]}


# ---------------------------------------------------------------------------
# What slip would do
# ---------------------------------------------------------------------------


def _fanning(rho, v, d, mu):
    """0.046 Re^-0.2 (turbulent) or 16/Re (laminar), whichever is larger."""
    re = rho * v * d / mu
    return jnp.maximum(0.046 * re**-0.2, 16.0 / re)


def stratified_holdup(v_sl, v_sg, rho_l, rho_g, diameter, mu_l=5e-4, mu_g=1.2e-5):
    r"""Liquid holdup and pressure gradient of stratified flow, horizontal pipe.

    The equilibrium stratified-flow model of Taitel and Dukler: the liquid
    runs along the bottom under a flat interface, and its depth is the one at
    which the momentum balances of gas and liquid give the same pressure
    gradient,

    .. math::
        \tau_G S_G/A_G - \tau_L S_L/A_L + \tau_i S_i (1/A_L + 1/A_G) = 0 ,

    with smooth-pipe friction :math:`f = \max(0.046\,Re^{-0.2},\,16/Re)` on
    each phase's hydraulic diameter and an interface as smooth as the wall
    (:math:`f_i = f_G`, gas velocity large against the liquid's). Mechanistic
    models of this kind are the ones recommended for wet-gas lines, which run
    mostly in stratified flow.

    Args:
        v_sl, v_sg: superficial velocities (m/s), positive.
        rho_l, rho_g: densities (kg/m^3).
        diameter: inner diameter (m).
        mu_l, mu_g: viscosities (Pa s).

    Returns:
        ``(holdup, dpdx)``: area fraction of liquid, and pressure gradient
        (Pa/m, positive along the flow). Differentiable.

    Example:
        >>> H, dpdx = stratified_holdup(0.02, 5.0, 750.0, 60.0, 0.5)
    """
    v_sl, v_sg, rho_l, rho_g, D, mu_l, mu_g = (
        jnp.asarray(v, float) for v in (v_sl, v_sg, rho_l, rho_g, diameter, mu_l, mu_g))
    A = math.pi * D**2 / 4.0

    def terms(phi, th):
        # phi: half angle of the wetted arc, 0 (dry) to pi (full)
        v_sl, v_sg, rho_l, rho_g, D, mu_l, mu_g, A = th
        AL = D**2 / 4.0 * (phi - jnp.sin(phi) * jnp.cos(phi))
        AG = A - AL
        SL, SG, Si = D * phi, D * (math.pi - phi), D * jnp.sin(phi)
        vL, vG = v_sl * A / AL, v_sg * A / AG
        fL = _fanning(rho_l, vL, 4 * AL / SL, mu_l)
        fG = _fanning(rho_g, vG, 4 * AG / (SG + Si), mu_g)
        tL, tG = fL * rho_l * vL**2 / 2, fG * rho_g * vG**2 / 2
        return AL / A, (tG * (SG + Si)) / AG, tL * SL / AL - tG * Si / AL

    th = (v_sl, v_sg, rho_l, rho_g, D, mu_l, mu_g, A)

    def imbalance(phi, th):                       # falls from +inf to -inf
        _, gas, liquid = terms(phi, th)
        return liquid - gas

    fixed = jax.lax.stop_gradient(th)

    def halve(_, ab):
        a, b = ab
        c = 0.5 * (a + b)
        up = imbalance(c, fixed) > 0
        return jnp.where(up, c, a), jnp.where(up, b, c)

    a, b = jax.lax.fori_loop(0, 60, halve, (jnp.asarray(1e-4), jnp.asarray(math.pi - 1e-4)))
    phi = 0.5 * (a + b)
    # one Newton step carries the derivative (implicit function theorem)
    slope = jax.lax.stop_gradient(jax.grad(imbalance)(phi, fixed))
    phi = phi - imbalance(phi, th) / slope
    H, gas, _ = terms(phi, th)
    return H, gas


def beggs_brill_holdup(v_sl, v_sg, diameter):
    r"""Horizontal liquid holdup of the Beggs and Brill correlation.

    :math:`H_L = a \lambda^b / Fr^c`, at least :math:`\lambda`, with the
    no-slip fraction :math:`\lambda = v_{sL}/v_m`, :math:`Fr = v_m^2/(gD)` and
    constants for segregated, intermittent and distributed flow (interpolated
    in the transition region). An empirical fit to air and water in 1 and 1.5
    inch pipe, given for comparison: tests at field-like conditions found it
    poor for wet-gas lines, where :func:`stratified_holdup` is preferred.

    Args:
        v_sl, v_sg: superficial velocities (m/s).
        diameter: inner diameter (m).

    Returns:
        The holdup, 0 to 1.
    """
    vm = jnp.asarray(v_sl, float) + v_sg
    lam = jnp.maximum(v_sl / vm, 1e-12)
    Fr = vm**2 / (_G * diameter)
    seg = 0.98 * lam**0.4846 / Fr**0.0868
    inter = 0.845 * lam**0.5351 / Fr**0.0173
    dist = 1.065 * lam**0.5824 / Fr**0.0609
    L1, L2 = 316.0 * lam**0.302, 9.252e-4 * lam**-2.4684
    L3, L4 = 0.10 * lam**-1.4516, 0.5 * lam**-6.738
    part = jnp.clip((L3 - Fr) / (L3 - L2), 0.0, 1.0)
    trans = part * seg + (1.0 - part) * inter
    upper = jnp.where(lam < 0.4, L1, L4)
    dense = jnp.where(Fr < L2, seg, jnp.where(Fr <= L3, trans,
                      jnp.where(Fr <= upper, inter, dist)))
    thin = jnp.where(Fr < L1, seg, dist)
    return jnp.clip(jnp.where(lam < 0.01, thin, dense), lam, 1.0)
