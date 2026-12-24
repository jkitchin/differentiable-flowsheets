r"""Transient isothermal gas pipes and networks: finite volumes on a staggered grid.

The model is the isothermal Euler system without its convective term and
without elevation, the usual form for transmission lines (gas velocity far
below the speed of sound):

.. math::

    A\,\partial_t \rho + \partial_x m = 0, \qquad
    \frac{1}{A}\partial_t m + \partial_x p
        + \frac{f\, m |m|}{2 D A^2 \rho} = 0

A pipe is cut into ``nc`` equal cells. Cells carry density, the ``nc + 1``
faces carry (signed) mass flow, and the two end faces see the node
pressures across half a cell. Each time step is implicit Euler.

* Mass, per cell: ``V (rho - rho_old)/dt + m_right - m_left = 0``. Every
  internal face enters one cell with each sign, so line pack changes by
  exactly what crosses the ends.
* Momentum, per face: ``dx [(m - m_old)/(dt A) + f m sqrt(m^2 + eps^2)
  / (2 D A^2 rho_face)] + p_right - p_left = 0``, with ``dx`` half a cell at
  the ends.
* ``rho_face`` is the mean of the two neighbouring densities. At an end face
  the node density is the cell's scaled by the pressure ratio, so the
  equation of state is only ever needed as ``p(rho)``. For a constant
  compressibility factor these means make the steady friction terms
  telescope: the steady state is the Weymouth law ``p1^2 - p2^2 = beta q|q|``
  *exactly*, for any number of cells.

Three ways to use it:

1. :class:`TransientGasNetwork` -- the residual of a whole network over a
   whole horizon (:meth:`~TransientGasNetwork.horizon_residual`), for
   simultaneous optimization; cyclic horizons included. Its Jacobian is
   sparse and :meth:`~TransientGasNetwork.jacobian_pattern` finds the
   structure.
2. :meth:`TransientGasNetwork.simulate` -- step-by-step implicit Euler,
   differentiable in every input.
3. :class:`DynamicGasPipe` -- the method-of-lines
   :class:`~difflow.dynamic.base.DynamicUnitBase` for the stiff integrators.

:class:`TransientGasPipe` is the one-pipe case of (1) and (2).

Units: mass flow kg/s, density kg/m^3, node pressures **bar** in the packed
state (as in :mod:`difflow_gas.residuals`), geometry in m, time in s.

References:
    V. Gyrya and A. Zlotnik, "An explicit staggered-grid method for numerical
    simulation of large-scale natural gas pipeline networks", Applied
    Mathematical Modelling 65 (2019) 34-51, doi:10.1016/j.apm.2018.07.051
    (the staggered layout and the single-pipe benchmarks).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from jax import Array

from difflow.dynamic.base import DynamicUnitBase
from difflow.dynamic.state import StateSpec, StateVar
from difflow.flowsheet import ConvergenceWarning, _concrete
from difflow.params_mixin import ParamsMixin

from difflow_gas.network import GasNetwork
from difflow_gas.physics import (
    BAR_TO_PA,
    DEFAULT_TEMP_K,
    EPS_FLOW,
    nikuradse_friction,
    specific_gas_constant,
)
from difflow_gas.streams import gas_flow, gas_stream

__all__ = [
    "CallableEOS",
    "DynamicGasPipe",
    "IdealGasEOS",
    "PapayEOS",
    "PipeGeometry",
    "TransientGasNetwork",
    "TransientGasPipe",
    "TransientResult",
    "solve_sparse",
]


# ---------------------------------------------------------------------------
# Equations of state: rho = eos(p, T), and its inverse
# ---------------------------------------------------------------------------


@dataclass
class IdealGasEOS(ParamsMixin):
    """``rho = p M / (z R T)`` with a constant compressibility factor.

    With ``z`` and ``molar_mass`` equal to those given to
    :func:`~difflow_gas.physics.isothermal_pipe_beta`, the steady transient
    pipe and the steady-state units agree exactly.

    Attributes:
        molar_mass: molar mass (kg/kmol)
        z: compressibility factor (1 for an ideal gas)
    """

    molar_mass: float = 18.0
    z: float = 1.0

    def __call__(self, p, T):
        """Density (kg/m^3) at pressure ``p`` (Pa) and temperature ``T`` (K)."""
        return p / (self.z * specific_gas_constant(self.molar_mass) * T)

    def pressure(self, rho, T):
        """Pressure (Pa) at density ``rho`` (kg/m^3)."""
        return rho * self.z * specific_gas_constant(self.molar_mass) * T


@dataclass
class PapayEOS(ParamsMixin):
    """Real gas with Papay's compressibility factor.

    ``z = 1 - 3.52 p_r exp(-2.26 T_r) + 0.274 p_r^2 exp(-1.878 T_r)``, the
    correlation the gas-network literature uses for natural gas up to about
    150 bar. It is quadratic in pressure, so ``p(rho)`` is closed-form.

    Attributes:
        molar_mass: molar mass (kg/kmol)
        T_pc: pseudocritical temperature (K)
        p_pc: pseudocritical pressure (Pa)
    """

    molar_mass: float = 18.0
    T_pc: float = 190.6
    p_pc: float = 45.99e5

    def _coefficients(self, T):
        Tr = T / self.T_pc
        return (3.52 * jnp.exp(-2.26 * Tr) / self.p_pc,
                0.274 * jnp.exp(-1.878 * Tr) / self.p_pc**2)

    def z(self, p, T):
        """Compressibility factor at ``p`` (Pa), ``T`` (K)."""
        b, c = self._coefficients(T)
        return 1.0 - b * p + c * p * p

    def __call__(self, p, T):
        """Density (kg/m^3) at pressure ``p`` (Pa) and temperature ``T`` (K)."""
        return p / (self.z(p, T) * specific_gas_constant(self.molar_mass) * T)

    def pressure(self, rho, T):
        """Pressure (Pa) at density ``rho``: the root of
        ``a c p^2 - (1 + a b) p + a = 0``, ``a = rho R_s T``, that tends to the
        ideal gas at low density."""
        b, c = self._coefficients(T)
        a = rho * specific_gas_constant(self.molar_mass) * T
        h = 1.0 + a * b
        return 2.0 * a / (h + jnp.sqrt(h * h - 4.0 * a * a * c))


@dataclass
class CallableEOS(ParamsMixin):
    """Any ``rho = fn(p, T)``, inverted for pressure by Newton's method.

    For an equation of state that is monotone in pressure and near-ideal
    enough for Newton from the ideal-gas guess (every pipeline-quality gas).
    ``fn`` must be elementwise and JAX-traceable.

    Attributes:
        fn: density (kg/m^3) from pressure (Pa) and temperature (K)
        p_scale: pressure at which the starting guess is exact (Pa)
        n_iter: fixed number of Newton iterations
    """

    fn: Callable
    p_scale: float = 50.0e5
    n_iter: int = 8

    def __call__(self, p, T):
        return self.fn(p, T)

    def pressure(self, rho, T):
        p = rho * self.p_scale / self.fn(jnp.asarray(self.p_scale), T)
        for _ in range(self.n_iter):
            r, dr = jax.jvp(lambda x: self.fn(x, T), (p,), (jnp.ones_like(p),))
            p = p - (r - rho) / dr
        return p


def _as_eos(eos):
    if eos is None:
        return IdealGasEOS()
    if not hasattr(eos, "pressure"):
        return CallableEOS(eos)
    return eos


# ---------------------------------------------------------------------------
# Geometry and the two discrete balances
# ---------------------------------------------------------------------------


@dataclass
class PipeGeometry(ParamsMixin):
    """Geometry of one pipe.

    Attributes:
        length: length (m)
        diameter: inner diameter (m)
        roughness: absolute roughness (m), for the fully rough (Nikuradse)
            friction factor; ignored when ``friction`` is given
        friction: Darcy friction factor (dimensionless); None computes it
            from ``roughness``
        n_cells: number of finite volumes; None takes the network's default
    """

    length: float
    diameter: float
    roughness: float = 5.0e-5
    friction: float | None = None
    n_cells: int | None = None

    @property
    def area(self):
        """Cross-section (m^2)."""
        return math.pi * self.diameter**2 / 4.0

    @property
    def darcy(self):
        """Darcy friction factor in use."""
        if self.friction is not None:
            return self.friction
        return nikuradse_friction(self.diameter, self.roughness)


def _mass_rate(drho, volume, m_left, m_right):
    """Cell mass balance (kg/s); ``drho`` is ``d rho/dt``."""
    return volume * drho + m_right - m_left


def _friction_gradient(m, rho_face, friction, diameter, area, eps):
    """``f m sqrt(m^2 + eps^2) / (2 D A^2 rho)`` in Pa/m."""
    return friction * m * jnp.sqrt(m * m + eps * eps) / (
        2.0 * diameter * area**2 * rho_face)


def _face_density(rho_cells_l, rho_cells_r, p_l, p_r, node_l, node_r):
    """Mean of the densities either side of a face.

    ``node_l``/``node_r`` flag a side that is a node: its density is the
    other side's cell density scaled by the pressure ratio.
    """
    rho_l = jnp.where(node_l, rho_cells_r * p_l / p_r, rho_cells_l)
    rho_r = jnp.where(node_r, rho_cells_l * p_r / p_l, rho_cells_r)
    return 0.5 * (rho_l + rho_r)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class TransientResult(ParamsMixin):
    """A solved horizon.

    Attributes:
        t: time of each row (s), row 0 being one step after the start
        x: packed states, shape ``(nt, layout.size)``
        residual: largest absolute residual of each row (bar, kg/s)
        converged: every row's residual is below the solver tolerance
    """

    t: Array
    x: Array
    residual: Array
    converged: Any


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------


def _per_step(value, nt):
    """A constant or a length-``nt`` profile, as a length-``nt`` array."""
    v = jnp.asarray(value, dtype=jnp.float64)
    if v.ndim == 0:
        return jnp.broadcast_to(v, (nt,))
    if v.shape != (nt,):
        raise ValueError(f"expected a scalar or a profile of length {nt}, "
                         f"got shape {v.shape}")
    return v


class TransientGasNetwork:
    """Transient model of a :class:`~difflow_gas.network.GasNetwork`.

    Every ``pipe`` arc of the network becomes a finite-volume pipe; the other
    arc kinds have no volume and keep their steady-state relation at every
    instant. The network's ``beta`` is used for resistors only: a pipe's
    friction comes from its :class:`PipeGeometry`.

    One time row packs, in order: node pressures (bar), cell densities
    (kg/m^3), pipe face flows (kg/s), the other arcs' flows (kg/s), and the
    boundary flow of each supply node (kg/s, positive into the network).

    Args:
        network: the topology. ``supply_kg_s`` names the boundary nodes (its
            values are not used); every other node is a plain junction.
        geometry: pipe arc id -> :class:`PipeGeometry`.
        eos: ``rho = eos(p, T)``; None is an ideal gas with M = 18.
        n_cells: cells per pipe where the geometry does not say.
        eps_flow: smoothing of ``|m|`` (kg/s).

    Example:
        >>> net = GasNetwork({"p": ("a", "b", "pipe")}, {"p": 1.0},
        ...                  {"a": 1.0, "b": -1.0})
        >>> tn = TransientGasNetwork(net, {"p": PipeGeometry(50e3, 0.6)})
        >>> x0 = tn.steady_state(p_set={"a": 60.0}, s_set={"b": -50.0})
        >>> res = tn.simulate(x0, dt=3600.0, nt=24, p_set={"a": 60.0},
        ...                   s_set={"b": -60.0})
    """

    #: variable block -> bounds used by :meth:`optimize_horizon`
    _default_bounds = {"p": (1e-2, 1e19), "rho": (1e-2, 1e19)}
    #: ``1/dt`` (1/s) of the last solve of :meth:`steady_state`
    _steady_inv_dt = 0.0

    def __init__(self, network: GasNetwork,
                 geometry: Mapping[str, PipeGeometry],
                 eos=None, n_cells: int = 4, eps_flow: float = EPS_FLOW):
        self.network = network
        self.eos = _as_eos(eos)
        self.eps_flow = eps_flow
        self.T = network.gas_temp_k
        arcs = network.arcs
        self.nodes = list(network.nodes)
        self.pipes = sorted(a for a in arcs if arcs[a].kind == "pipe")
        self.others = sorted(a for a in arcs if arcs[a].kind != "pipe")
        self.supply_nodes = sorted(network.supply_kg_s)
        missing = [a for a in self.pipes if a not in geometry]
        if missing:
            raise ValueError(f"no PipeGeometry for pipes {missing}")
        if not self.pipes:
            raise ValueError("a transient network needs at least one pipe")
        self.geometry = {a: geometry[a] for a in self.pipes}
        self.cells = {}
        for a in self.pipes:
            nc = self.geometry[a].n_cells or n_cells
            if int(nc) != nc or nc < 1:
                raise ValueError(f"pipe {a!r}: n_cells must be a positive "
                                 f"integer, got {nc}")
            self.cells[a] = int(nc)
        self._index()

    # -- layout ------------------------------------------------------------

    def _index(self):
        inode = {n: i for i, n in enumerate(self.nodes)}
        arcs = self.network.arcs
        nN = len(self.nodes)
        cell_off, face_off = {}, {}
        nC = nF = 0
        for a in self.pipes:
            cell_off[a], face_off[a] = nC, nF
            nC += self.cells[a]
            nF += self.cells[a] + 1
        self.n_nodes, self.n_cells, self.n_faces = nN, nC, nF
        self.n_others, self.n_supply = len(self.others), len(self.supply_nodes)
        self._cell_off, self._face_off = cell_off, face_off

        cell_pipe = np.concatenate(
            [np.full(self.cells[a], i) for i, a in enumerate(self.pipes)])
        face_pipe = np.concatenate(
            [np.full(self.cells[a] + 1, i) for i, a in enumerate(self.pipes)])
        # cell k lies between faces cell_lf[k] and cell_lf[k] + 1
        self._cell_lf = np.concatenate(
            [face_off[a] + np.arange(self.cells[a]) for a in self.pipes])
        # sides of a face, as positions in concat([node p, cell p])
        left, right, half = np.zeros(nF, int), np.zeros(nF, int), np.ones(nF)
        nl, nr = np.zeros(nF, bool), np.zeros(nF, bool)
        cl, cr = np.zeros(nF, int), np.zeros(nF, int)  # neighbour cells
        # node-balance incidence of flows: (node, column of [m, q], sign)
        inc = []
        for a in self.pipes:
            nc, c0, f0 = self.cells[a], cell_off[a], face_off[a]
            u, v = inode[arcs[a].from_node], inode[arcs[a].to_node]
            for j in range(nc + 1):
                f = f0 + j
                left[f] = u if j == 0 else nN + c0 + j - 1
                right[f] = v if j == nc else nN + c0 + j
                nl[f], nr[f] = j == 0, j == nc
                cl[f], cr[f] = c0 + max(j - 1, 0), c0 + min(j, nc - 1)
                if j in (0, nc):
                    half[f] = 0.5
            inc += [(u, f0, -1.0), (v, f0 + nc, 1.0)]
        for i, a in enumerate(self.others):
            inc += [(inode[arcs[a].from_node], nF + i, -1.0),
                    (inode[arcs[a].to_node], nF + i, 1.0)]
        for i, n in enumerate(self.supply_nodes):
            inc.append((inode[n], nF + self.n_others + i, 1.0))
        self._face = (left, right, nl, nr, cl, cr, half)
        self._cell_pipe, self._face_pipe = cell_pipe, face_pipe
        self._inc = (np.array([i[0] for i in inc]), np.array([i[1] for i in inc]),
                     np.array([i[2] for i in inc]))
        self._other_from = np.array(
            [inode[arcs[a].from_node] for a in self.others], int)
        self._other_to = np.array(
            [inode[arcs[a].to_node] for a in self.others], int)

        o = np.cumsum([0, nN, nC, nF, self.n_others, self.n_supply])
        self.slices = {k: slice(int(o[i]), int(o[i + 1])) for i, k in
                       enumerate(["p", "rho", "m", "q", "s"])}
        #: length of one packed time row
        self.size = int(o[-1])
        #: dynamic + algebraic equations per row (``size - n_supply``)
        self.n_equations = self.size - self.n_supply

    @property
    def names(self) -> list[str]:
        """Variable names of one time row, in packed order."""
        return ([f"p_{n}" for n in self.nodes]
                + [f"rho_{a}_{k}" for a in self.pipes for k in range(self.cells[a])]
                + [f"m_{a}_{k}" for a in self.pipes
                   for k in range(self.cells[a] + 1)]
                + [f"q_{a}" for a in self.others]
                + [f"s_{n}" for n in self.supply_nodes])

    def index(self, name: str) -> int:
        """Position of a named variable in a time row."""
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"{name!r} is not a variable of this network") from None

    def pressure(self, x, node: str):
        """Node pressure (bar); ``x`` is a row or a horizon."""
        return jnp.asarray(x)[..., self.nodes.index(node)]

    def supply(self, x, node: str):
        """Boundary flow (kg/s, positive in) at a supply node."""
        i = self.slices["s"].start + self.supply_nodes.index(node)
        return jnp.asarray(x)[..., i]

    def flow(self, x, arc: str):
        """Flow of an arc (kg/s): the inlet and outlet faces of a pipe
        (last axis of length 2), or the one flow of any other arc."""
        x = jnp.asarray(x)
        if arc in self._face_off:
            f0 = self.slices["m"].start + self._face_off[arc]
            return jnp.stack([x[..., f0], x[..., f0 + self.cells[arc]]], axis=-1)
        return x[..., self.slices["q"].start + self.others.index(arc)]

    # -- geometry arrays -----------------------------------------------------

    def _geom(self):
        g = [self.geometry[a] for a in self.pipes]
        L = jnp.stack([jnp.asarray(q.length, float) for q in g])
        D = jnp.stack([jnp.asarray(q.diameter, float) for q in g])
        f = jnp.stack([jnp.asarray(q.darcy, float) for q in g])
        A = math.pi * D**2 / 4.0
        dx = L / jnp.asarray([float(self.cells[a]) for a in self.pipes])
        cp, fp = self._cell_pipe, self._face_pipe
        return {"V": (A * dx)[cp], "A": A[fp], "D": D[fp], "f": f[fp],
                "dx": dx[fp] * self._face[-1]}

    def line_pack(self, x, arc: str | None = None):
        """Gas held in the pipes (kg), ``sum_k V_k rho_k``, of a row or a
        horizon; ``arc`` restricts it to one pipe."""
        rho = jnp.asarray(x)[..., self.slices["rho"]]
        V = self._geom()["V"]
        if arc is not None:
            V = jnp.where(self._cell_pipe == self.pipes.index(arc), V, 0.0)
        return jnp.sum(rho * V, axis=-1)

    # -- residuals -----------------------------------------------------------

    def _momentum(self, m, dmdt, rho, p_cell, p_node, geom):
        """Momentum balance of every face, in bar."""
        left, right, nl, nr, cl, cr, _ = self._face
        p = jnp.concatenate([p_node, p_cell])
        pl, pr = p[left], p[right]
        rho_f = _face_density(rho[cl], rho[cr], pl, pr, nl, nr)
        grad = dmdt / geom["A"] + _friction_gradient(
            m, rho_f, geom["f"], geom["D"], geom["A"], self.eps_flow)
        return (geom["dx"] * grad + pr - pl) / BAR_TO_PA

    def _node_balance(self, m, q, s):
        flows = jnp.concatenate([m, q, s])
        n, c, sign = self._inc
        return jnp.zeros(self.n_nodes).at[n].add(sign * flows[c])

    def _other_arcs(self, p_bar, q, ratios, drops):
        """Algebraic relation of every arc that is not a pipe (bar)."""
        out = []
        for i, a in enumerate(self.others):
            pu, pv = p_bar[self._other_from[i]], p_bar[self._other_to[i]]
            kind = self.network.arcs[a].kind
            if kind == "compressor":
                r = pv - ratios.get(a, 1.0) * pu
            elif kind == "control_valve":
                r = pu - pv - drops.get(a, 0.0)
            elif kind == "resistor":
                # xi q|q| = pu^2 - pv^2, divided by (pu + pv) to stay in bar
                r = pu - pv - self.network.beta[a] / BAR_TO_PA**2 * q[i] * jnp.sqrt(
                    q[i] ** 2 + self.eps_flow**2) / (pu + pv)
            else:
                r = pu - pv
            out.append(r)
        return jnp.stack(out) if out else jnp.zeros(0)

    def step_residual(self, x, x_old, inv_dt, ratios=None, cv_drops_bar=None):
        """Residual of one implicit Euler step.

        Args:
            x, x_old: packed rows at the new and the old time.
            inv_dt: ``1/dt`` (1/s); 0 gives the steady-state equations.
            ratios: compressor arc id -> pressure ratio (default 1).
            cv_drops_bar: control valve arc id -> pressure drop (bar).

        Returns:
            Array of length ``n_equations``: cell masses (kg/s), face momenta
            (bar), node balances (kg/s), the other arcs' relations (bar).
        """
        sl = self.slices
        g = self._geom()
        rho, m = x[sl["rho"]], x[sl["m"]]
        p_cell = self.eos.pressure(rho, self.T)
        lf = self._cell_lf
        mass = _mass_rate((rho - x_old[sl["rho"]]) * inv_dt, g["V"], m[lf], m[lf + 1])
        mom = self._momentum(m, (m - x_old[sl["m"]]) * inv_dt, rho, p_cell,
                             x[sl["p"]] * BAR_TO_PA, g)
        bal = self._node_balance(m, x[sl["q"]], x[sl["s"]])
        oth = self._other_arcs(x[sl["p"]], x[sl["q"]], ratios or {},
                               cv_drops_bar or {})
        return jnp.concatenate([mass, mom, bal, oth])

    def horizon_residual(self, X, dt, x0=None, *, cyclic: bool = False,
                         ratios=None, cv_drops_bar=None):
        """Residual of every time step at once, for simultaneous optimization.

        Args:
            X: states, shape ``(nt, size)`` or flat; row ``i`` is time
                ``(i + 1) dt``.
            dt: step (s), scalar or one per step.
            x0: the row before the first; required unless ``cyclic``.
            cyclic: the horizon wraps, ``state(0) = state(nt dt)``, so an
                optimizer cannot win by draining the pipes.
            ratios: compressor arc id -> ratio, scalar or profile.
            cv_drops_bar: control valve arc id -> drop, scalar or profile.

        Returns:
            Flat residual, ``nt * n_equations`` long. ``n_supply`` degrees of
            freedom per step remain (plus any ratios and drops): bound or fix
            the ``s_`` and ``p_`` entries of ``X``.
        """
        X = jnp.reshape(jnp.asarray(X), (-1, self.size))
        nt = X.shape[0]
        if cyclic == (x0 is not None):
            raise ValueError("give exactly one of x0 and cyclic=True")
        first = X[-1] if cyclic else jnp.asarray(x0)
        old = jnp.concatenate([first[None], X[:-1]])
        ratios = {k: _per_step(v, nt) for k, v in (ratios or {}).items()}
        drops = {k: _per_step(v, nt) for k, v in (cv_drops_bar or {}).items()}
        self._check_arcs(ratios, drops)
        return jax.vmap(self.step_residual)(
            X, old, 1.0 / _per_step(dt, nt), ratios, drops).ravel()

    def _check_arcs(self, ratios, drops):
        for given, kind in ((ratios, "compressor"), (drops, "control_valve")):
            for a in given:
                if a not in self.others or self.network.arcs[a].kind != kind:
                    raise ValueError(f"{a!r} is not a {kind} of this network")

    # -- boundary specifications ----------------------------------------------

    def _specification(self, p_set, s_set, nt):
        """Boundary equations ``spec(row, values)`` and the values, (nt, n_supply)."""
        p_set, s_set = p_set or {}, s_set or {}
        cols, vals, closures = [], [], []
        for n in set(p_set) | set(s_set):
            if n not in self.supply_nodes:
                raise ValueError(f"{n!r} is not a supply node (an entry of "
                                 "network.supply_kg_s)")
        for i, n in enumerate(self.supply_nodes):
            if (n in p_set) == (n in s_set):
                raise ValueError(f"supply node {n!r} needs exactly one of a "
                                 "pressure (p_set) and a flow (s_set)")
            if n in p_set:
                cols.append(self.nodes.index(n))
                vals.append(_per_step(p_set[n], nt))
            else:
                cols.append(self.slices["s"].start + i)
                fn = s_set[n]
                if callable(fn):
                    closures.append((len(vals), self.nodes.index(n), fn))
                    fn = 0.0
                vals.append(_per_step(fn, nt))
        cols = np.array(cols)

        def spec(x, v):
            """Boundary equations of one row, zero when satisfied."""
            r = x[cols] - v
            for k, ip, fn in closures:
                r = r.at[k].add(-fn(x[ip]))
            return r

        return spec, jnp.stack(vals, axis=1)

    def _solve_row(self, x_old, guess, inv_dt, spec, vals, ratios, drops,
                   tol, max_steps):
        def fun(x, args):
            x_old, vals, ratios, drops, inv_dt = args
            return jnp.concatenate([
                self.step_residual(x, x_old, inv_dt, ratios, drops),
                spec(x, vals)])

        args = (x_old, vals, ratios, drops, inv_dt)
        sol = optx.root_find(fun, optx.Newton(rtol=1e-10, atol=tol), guess, args,
                             max_steps=max_steps, throw=False)
        return sol.value, jnp.max(jnp.abs(fun(sol.value, args)))

    # -- solves ----------------------------------------------------------------

    def initial_guess(self, p_bar: float):
        """A packed row at rest at a uniform pressure (bar)."""
        rho = self.eos(jnp.asarray(p_bar * BAR_TO_PA), self.T)
        return jnp.concatenate([
            jnp.full(self.n_nodes, jnp.asarray(p_bar, float)),
            jnp.full(self.n_cells, rho),
            jnp.zeros(self.n_faces + self.n_others + self.n_supply)])

    def steady_state(self, p_set=None, s_set=None, ratios=None,
                     cv_drops_bar=None, guess=None, tol: float = 1e-9):
        """Steady packed row at constant boundary conditions.

        Marches implicit Euler steps of growing length from ``guess`` (gas at
        rest) and finishes on the steady equations, which is far more robust
        than Newton from a cold start. Differentiable (implicit function
        theorem at the last solve).

        Args:
            p_set: supply node -> pressure (bar); at least one is required.
            s_set: supply node -> flow (kg/s, positive into the network), or
                a function of the node pressure (bar), e.g. a wide-open well.
            ratios, cv_drops_bar: arc id -> value.
            guess: starting row; default is rest at the mean set pressure.
            tol: absolute Newton tolerance.

        Raises:
            ValueError: no pressure is set, or a node is over- or
                under-specified.

        Warns:
            ConvergenceWarning: the largest residual exceeds 1e-5, e.g. for a
                demand the pipes cannot deliver; the row is then not a steady
                state. Not raised under ``jit`` or ``grad``, where the
                residual has no value: check :meth:`step_residual` there.
        """
        x, res = self._steady_row(p_set, s_set, ratios, cv_drops_bar, guess, tol)
        r = _concrete(res)
        if r is not None and not r < 1e-5:
            warnings.warn(
                f"steady_state did not converge (largest residual {r:.3g}): the "
                "returned row is not a steady state. The boundary conditions may "
                "have none, e.g. a demand the pipes cannot deliver.",
                ConvergenceWarning, stacklevel=2)
        return x

    def _steady_row(self, p_set, s_set, ratios, cv_drops_bar, guess, tol=1e-9):
        """``(row, largest residual)`` of :meth:`steady_state`, unchecked."""
        if not p_set:
            raise ValueError("a steady state needs at least one pressure "
                             "(p_set): flows alone leave the line pack free")
        ratios = {k: jnp.asarray(v, float) for k, v in (ratios or {}).items()}
        drops = {k: jnp.asarray(v, float) for k, v in (cv_drops_bar or {}).items()}
        self._check_arcs(ratios, drops)
        spec, vals = self._specification(p_set, s_set, 1)
        if guess is None:
            p0 = sum(jnp.mean(jnp.asarray(v, float)) for v in p_set.values())
            guess = self.initial_guess(p0 / len(p_set))
        x = jax.lax.stop_gradient(jnp.asarray(guess))
        sg = jax.lax.stop_gradient
        march = (1 / 60.0, 1 / 600.0, 1 / 3600.0, 1 / 14400.0, 1 / 86400.0, 1e-6, 1e-8)
        inv = jnp.asarray(march)

        def body(x, inv_dt):
            new, _ = self._solve_row(x, x, inv_dt, spec, sg(vals[0]), sg(ratios),
                                     sg(drops), 1e-6, 30)
            return new, None

        x, _ = jax.lax.scan(body, x, jnp.repeat(inv, 3))
        x = sg(x)
        return self._solve_row(x, x, self._steady_inv_dt, spec, vals[0], ratios,
                               drops, tol, 30)

    def simulate(self, x0, dt, nt: int, p_set=None, s_set=None, ratios=None,
                 cv_drops_bar=None, tol: float = 1e-8, max_steps: int = 30):
        """March ``nt`` implicit Euler steps.

        Args:
            x0: packed row at time 0 (e.g. from :meth:`steady_state`).
            dt: step (s), scalar or one per step.
            nt: number of steps.
            p_set: supply node -> pressure (bar), scalar or a profile of
                length ``nt`` (values at the *end* of each step).
            s_set: supply node -> flow (kg/s, positive in), same forms, or a
                function of the node pressure (bar), e.g. a wide-open well.
            ratios, cv_drops_bar: arc id -> scalar or profile.
            tol: absolute Newton tolerance.
            max_steps: Newton iterations allowed per step.

        Returns:
            :class:`TransientResult`. Differentiable in every argument;
            ``converged`` is False if any step's residual exceeds 1e-5.
        """
        dts = _per_step(dt, nt)
        ratios = {k: _per_step(v, nt) for k, v in (ratios or {}).items()}
        drops = {k: _per_step(v, nt) for k, v in (cv_drops_bar or {}).items()}
        self._check_arcs(ratios, drops)
        spec, vals = self._specification(p_set, s_set, nt)

        def body(x, row):
            inv_dt, v, r, d = row
            new, res = self._solve_row(x, x, inv_dt, spec, v, r, d, tol, max_steps)
            return new, (new, res)

        _, (X, res) = jax.lax.scan(body, jnp.asarray(x0, float),
                                   (1.0 / dts, vals, ratios, drops))
        return TransientResult(t=jnp.cumsum(dts), x=X, residual=res,
                               converged=jnp.all(res < 1e-5))

    def jacobian_pattern(self, nt: int, cyclic: bool = True):
        """``(rows, cols)`` of the horizon residual's sparse Jacobian.

        Found from the computation graph (:mod:`difflow.solvers.sparsity`),
        so it holds at every point. Needs ``asdex``
        (``pip install difflow[solvers]``).
        """
        from difflow.solvers.sparsity import detect_jacobian_pattern

        row = self.initial_guess(50.0)
        X = jnp.tile(row, nt)
        kw = {"cyclic": True} if cyclic else {"x0": row}
        return detect_jacobian_pattern(
            lambda x: self.horizon_residual(x, 3600.0, **kw), X)

    def solve_horizon(self, dt, nt: int, p_set=None, s_set=None, ratios=None,
                      cv_drops_bar=None, x0=None, guess=None,
                      tol: float = 1e-8, max_iter: int = 50):
        """Solve all time rows simultaneously with a sparse Newton method.

        With ``x0`` this is the same answer as :meth:`simulate`; without it the
        horizon is **cyclic**, which no single forward march can deliver. Not
        traceable (SciPy's sparse LU).

        Args:
            dt, nt, p_set, s_set, ratios, cv_drops_bar: as :meth:`simulate`.
            x0: initial row, or None for a cyclic horizon.
            guess: starting row or horizon; default is the steady state at
                the time-averaged boundary data.
            tol: convergence tolerance on the largest residual.
            max_iter: Newton iterations.

        Returns:
            :class:`TransientResult`.
        """
        spec, vals = self._specification(p_set, s_set, nt)
        if guess is None:
            mean = lambda d: {  # noqa: E731
                k: v if callable(v) else jnp.mean(jnp.asarray(v, float))
                for k, v in (d or {}).items()}
            guess = x0 if x0 is not None else self._steady_row(
                mean(p_set), mean(s_set), mean(ratios), mean(cv_drops_bar), None)[0]
        X0 = jnp.broadcast_to(jnp.reshape(jnp.asarray(guess), (-1, self.size)),
                              (nt, self.size)).ravel()
        kw = {"cyclic": True} if x0 is None else {"x0": x0}

        def fun(z):
            r = self.horizon_residual(z, dt, ratios=ratios,
                                      cv_drops_bar=cv_drops_bar, **kw)
            b = jax.vmap(spec)(jnp.reshape(z, (nt, self.size)), vals)
            return jnp.concatenate([r, b.ravel()])

        z, res = solve_sparse(fun, X0, tol=tol, max_iter=max_iter)
        X = jnp.reshape(z, (nt, self.size))
        row = jnp.max(jnp.abs(jnp.reshape(fun(z)[:nt * self.n_equations],
                                          (nt, -1))), axis=1)
        return TransientResult(t=jnp.cumsum(_per_step(dt, nt)), x=X, residual=row,
                               converged=bool(res < tol))

    def optimize_horizon(self, objective, dt, nt: int, bounds, ratios=None,
                         cv_drops_bar=None, sources=None, inequality=None,
                         x0=None, guess=None, options=None):
        """Optimize a whole horizon with all states as variables.

        The dynamics (:meth:`horizon_residual`) are equality constraints; the
        controls are the boundary flows and pressures left free by ``bounds``
        plus any compressor ratios. Without ``x0`` the horizon is cyclic, so
        the optimum cannot live off the initial line pack. Uses pounce with the
        detected sparse structure (``pip install "pounce-solver[jax]"`` and
        ``difflow[solvers]``).

        Args:
            objective: ``f(X, controls) -> scalar`` to minimize; ``X`` is
                ``(nt, size)`` and ``controls`` maps each arc of ``ratios`` to
                its profile. Scale it to order one.
            dt, nt: step (s) and number of steps.
            bounds: variable name (:attr:`names`, e.g. ``"p_a"``, ``"s_b"``)
                -> ``(lo, hi)``, each a scalar or a profile. Equal values fix
                the variable. Unnamed pressures and densities are bounded
                below by a small positive number, flows not at all.
            ratios: compressor arc id -> ``(lo, hi)`` for a free ratio
                profile, or a scalar/profile to hold it fixed.
            cv_drops_bar: control valve arc id -> scalar or profile.
            sources: supply node -> source object
                (:mod:`difflow_gas.sources`): its rate becomes a control within
                its ``bounds`` and subject to its ``constraints``. An entry of
                ``bounds`` for the same flow narrows the source's own.
            inequality: ``c(X, controls) -> array``, feasible where ``<= 0``.
            x0: initial row; None makes the horizon cyclic.
            guess: starting row or horizon. A converged simulation or
                :meth:`solve_horizon` result is by far the best start.
            options: pounce options.

        Returns:
            ``(TransientResult, controls, info)``: ``info["status"] == 0`` is
            success, ``info["obj_val"]`` the optimum, ``info["mult_g"]`` the
            multipliers.
        """
        from difflow.solvers.nlp import Bounds
        from difflow.solvers.pounce_bridge import solve_with_pounce
        from difflow.solvers.sparsity import detect_patterns

        free = {a: v for a, v in (ratios or {}).items() if isinstance(v, tuple)}
        held = {a: v for a, v in (ratios or {}).items() if a not in free}
        n, N, big = self.size, self.size * nt, 1e19
        lb, ub = np.full((nt, n), -big), np.full((nt, n), big)
        for key, (lo, hi) in self._default_bounds.items():
            lb[:, self.slices[key]], ub[:, self.slices[key]] = lo, hi
        for name, (lo, hi) in bounds.items():
            i = self.index(name)
            lb[:, i], ub[:, i] = _per_step(lo, nt), _per_step(hi, nt)
        sources = sources or {}
        for node, src in sources.items():
            i = self.index(f"s_{node}")
            lo, hi = src.bounds(nt)
            lo, hi = np.maximum(lb[:, i], lo), np.minimum(ub[:, i], hi)
            if np.any(lo > hi + 1e-9):
                raise ValueError(f"bounds on 's_{node}' leave no rate that its "
                                 "source allows")
            lb[:, i], ub[:, i] = lo, np.maximum(lo, hi)
        clo = [np.asarray(_per_step(v[0], nt)) for v in free.values()]
        chi = [np.asarray(_per_step(v[1], nt)) for v in free.values()]
        lb = np.concatenate([lb.ravel(), *clo])
        ub = np.concatenate([ub.ravel(), *chi])
        kw = {"cyclic": True} if x0 is None else {"x0": x0}

        def split(z):
            u = jnp.reshape(z[N:], (len(free), nt))
            return jnp.reshape(z[:N], (nt, n)), {a: u[i] for i, a in enumerate(free)}

        def f(z):
            return objective(*split(z))

        def g(z):
            X, u = split(z)
            r = self.horizon_residual(X, dt, ratios={**held, **u},
                                      cv_drops_bar=cv_drops_bar, **kw)
            extra = [src.constraints(self.supply(X, node), self.pressure(X, node),
                                     dt, cyclic=x0 is None,
                                     s0=None if x0 is None else self.supply(x0, node))
                     for node, src in sources.items()]
            if inequality is not None:
                extra.append(jnp.ravel(inequality(X, u)))
            return jnp.concatenate([r, *extra])

        if guess is None:
            guess = x0 if x0 is not None else self.initial_guess(50.0)
        X0 = np.broadcast_to(np.reshape(np.asarray(guess), (-1, n)), (nt, n))
        z0 = np.concatenate([X0.ravel(), *[(a + b) / 2 for a, b in zip(clo, chi)]])
        z0 = jnp.asarray(np.clip(z0, lb, ub))
        m_eq = nt * self.n_equations
        m = int(jax.eval_shape(g, z0).shape[0])
        jac, hess = detect_patterns(f, g, z0, m)
        cl = np.concatenate([np.zeros(m_eq), np.full(m - m_eq, -big)])
        bd = Bounds(lb=lb, ub=ub, cl=cl, cu=np.zeros(m), x0=z0, p0=jnp.zeros(0),
                    var_names=[f"x{i}" for i in range(z0.size)],
                    con_names=[f"c{i}" for i in range(m)],
                    jac_pattern=jac, hess_pattern=hess, n_decisions=0,
                    layout=None, feeds={})
        z, info = solve_with_pounce(f, g, bd, sparse=True, options=options)
        X, u = split(jnp.asarray(z))
        row = jnp.max(jnp.abs(jnp.reshape(g(jnp.asarray(z))[:m_eq], (nt, -1))), axis=1)
        return (TransientResult(t=jnp.cumsum(_per_step(dt, nt)), x=X, residual=row,
                                converged=bool(info["status"] == 0)), u, info)


def solve_sparse(fun, x0, tol: float = 1e-8, max_iter: int = 50):
    """Newton's method with a coloured sparse Jacobian and a sparse LU.

    The structure comes from :func:`difflow.solvers.sparsity.
    detect_jacobian_pattern`; compressed Jacobian-vector products fill it, one
    per colour. The step is halved while it does not reduce the residual norm.

    Args:
        fun: square residual, ``fun(x) -> r`` with ``r.shape == x.shape``.
        x0: starting point.
        tol: stop when the largest residual is below this.
        max_iter: iteration limit.

    Returns:
        ``(x, largest residual)``. Check the second: no exception is raised at
        the iteration limit.
    """
    import asdex
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    from difflow.solvers.sparsity import detect_jacobian_pattern

    x = jnp.asarray(x0, float)
    n = x.size
    rows, cols = detect_jacobian_pattern(fun, x)
    pattern = asdex.SparsityPattern.from_coo(rows, cols, (n, n))
    colors, _ = asdex.color_cols(pattern)
    colors = np.asarray(colors)
    n_colors = int(colors.max()) + 1
    seeds = jnp.asarray((colors[None, :] == np.arange(n_colors)[:, None]), float)
    f = jax.jit(fun)
    compressed = jax.jit(
        lambda z: jax.vmap(lambda v: jax.jvp(fun, (z,), (v,))[1])(seeds))
    pick = (colors[cols], rows)
    r = f(x)
    for _ in range(max_iter):
        if float(jnp.max(jnp.abs(r))) < tol:
            break
        J = coo_matrix((np.asarray(compressed(x))[pick], (rows, cols)), (n, n))
        dx = jnp.asarray(splu(J.tocsc()).solve(np.asarray(-r)))
        norm, t = float(jnp.linalg.norm(r)), 1.0
        while True:
            trial = x + t * dx
            r_new = f(trial)
            nn = float(jnp.linalg.norm(r_new))
            if nn < norm or t < 1e-4:
                break
            t *= 0.5
        x, r = trial, r_new
    return x, float(jnp.max(jnp.abs(r)))


# ---------------------------------------------------------------------------
# One pipe
# ---------------------------------------------------------------------------


class _PipeEnds:
    """Boundary conditions spelled as pipe ends, for a network whose nodes are
    ``"in"`` and ``"out"``."""

    @staticmethod
    def _ends(p_in, p_out, m_in, m_out):
        if (p_in is None) == (m_in is None):
            raise ValueError("give exactly one of p_in and m_in")
        if (p_out is None) == (m_out is None):
            raise ValueError("give exactly one of p_out and m_out")
        p_set, s_set = {}, {}
        for node, p in (("in", p_in), ("out", p_out)):
            if p is not None:
                p_set[node] = jnp.asarray(p, float) / BAR_TO_PA
        if m_in is not None:
            s_set["in"] = jnp.asarray(m_in, float)
        if m_out is not None:
            s_set["out"] = -jnp.asarray(m_out, float)
        return p_set, s_set

    def steady(self, p_in=None, p_out=None, m_in=None, m_out=None, **kwargs):
        """Steady row; pressures in **Pa**, flows in kg/s along the pipe."""
        return self.steady_state(*self._ends(p_in, p_out, m_in, m_out), **kwargs)

    def run(self, x0, dt, nt, p_in=None, p_out=None, m_in=None, m_out=None,
            **kwargs):
        """:meth:`simulate` with one condition per end (Pa, kg/s; scalar or
        profile of length ``nt``)."""
        return self.simulate(x0, dt, nt, *self._ends(p_in, p_out, m_in, m_out),
                             **kwargs)

    def face_flow(self, x):
        """Mass flow at the faces (kg/s)."""
        return jnp.asarray(x)[..., self.slices["m"]]

    def outlet_pressure(self, x):
        """Pressure at the ``out`` end (Pa)."""
        return self.pressure(x, "out") * BAR_TO_PA


class TransientGasPipe(_PipeEnds, TransientGasNetwork):
    """A single transient gas pipe between nodes ``"in"`` and ``"out"``.

    Everything of :class:`TransientGasNetwork` applies; :meth:`run` and
    :meth:`steady` spell the boundary conditions as pipe ends.

    Args:
        geometry: the pipe's :class:`PipeGeometry`.
        eos: ``rho = eos(p, T)``; None is an ideal gas with M = 18.
        T: gas temperature (K).
        n_cells: finite volumes, where the geometry does not say.
        eps_flow: smoothing of ``|m|`` (kg/s).

    Example:
        >>> pipe = TransientGasPipe(PipeGeometry(50e3, 0.6), n_cells=6)
        >>> x0 = pipe.steady(p_in=60e5, m_out=50.0)
        >>> res = pipe.run(x0, dt=600.0, nt=36, p_in=60e5, m_out=70.0)
    """

    def __init__(self, geometry: PipeGeometry, eos=None,
                 T: float = DEFAULT_TEMP_K, n_cells: int = 4,
                 eps_flow: float = EPS_FLOW):
        net = GasNetwork({"pipe": ("in", "out", "pipe")}, {"pipe": 1.0},
                         {"in": 0.0, "out": 0.0}, gas_temp_k=T)
        super().__init__(net, {"pipe": geometry}, eos=eos, n_cells=n_cells,
                         eps_flow=eps_flow)

    def cell_density(self, x):
        """Densities of the cells (kg/m^3)."""
        return jnp.asarray(x)[..., self.slices["rho"]]


class DynamicGasPipe(DynamicUnitBase):
    r"""Transient gas pipe as an ODE (method of lines) for difflow's integrators.

    The same staggered finite volumes as :class:`TransientGasPipe`, with time
    left to the integrator. The states are the ``nc`` cell densities and the
    ``nc`` face flows upstream of the outlet face. The inlet stream supplies
    the upstream *pressure* and a second stream, ``"demand"``, the outlet mass
    flow; the inflow is a result of the solve. The outlet pressure follows
    from friction over the last half cell (its inertia, which would need the
    demand's time derivative, is left out).

    The system is stiff: sound crosses a cell in seconds and a daily demand
    swing takes hours. Use an implicit solver (``"diffrax:kvaerno5"``).

    Inputs: ``"inlet"`` (its ``P``, Pa) and ``"demand"`` (its gas flow, kg/s).
    Outputs: ``"outlet"`` and ``"inlet_flow"`` (the metered flow entering).

    Args:
        geometry: the pipe.
        eos: ``rho = eos(p, T)``; None is an ideal gas with M = 18.
        T: gas temperature (K).
        n_cells: finite volumes, where the geometry does not say.
        eps_flow: smoothing of ``|m|`` (kg/s).
        name: unit name.

    Attributes:
        length: pipe length (m)
        diameter: inner diameter (m)
        friction: Darcy friction factor
        T: gas temperature (K)
    """

    symbol = "Dynamic gas pipe"
    equations = [
        r"V\,\frac{d\rho_k}{dt} = m_{k-1/2} - m_{k+1/2}",
        r"\frac{\Delta x}{A}\frac{dm_{k+1/2}}{dt} = p_k - p_{k+1} - "
        r"\Delta x\,\frac{f\,m|m|}{2 D A^2 \rho_{k+1/2}}",
    ]
    assumptions = [
        "Isothermal, one-dimensional, horizontal pipe.",
        "Convective acceleration neglected (Mach number much below 1).",
        "Constant friction factor.",
    ]
    references = [
        "V. Gyrya and A. Zlotnik, Applied Mathematical Modelling 65 (2019) "
        "34-51, doi:10.1016/j.apm.2018.07.051.",
    ]
    parameter_units = {"length": "m", "diameter": "m", "friction": "-", "T": "K"}

    def __init__(self, geometry: PipeGeometry, eos=None,
                 T: float = DEFAULT_TEMP_K, n_cells: int = 4,
                 eps_flow: float = EPS_FLOW, name: str | None = None):
        nc = int(geometry.n_cells or n_cells)
        if nc < 1:
            raise ValueError(f"n_cells must be positive, got {nc}")
        super().__init__(params={"length": geometry.length,
                                 "diameter": geometry.diameter,
                                 "friction": geometry.darcy, "T": T}, name=name)
        self.nc = nc
        self.eos = _as_eos(eos)
        self.eps_flow = eps_flow

    def _build_state_spec(self) -> StateSpec:
        return StateSpec(
            [StateVar(f"rho_{k}", units="kg/m^3", description="cell density",
                      bounds=(0.0, None), scale=40.0, initial_value=40.0)
             for k in range(self.nc)]
            + [StateVar(f"m_{k}", units="kg/s", description="face mass flow",
                        scale=50.0, initial_value=0.0) for k in range(self.nc)])

    def _balances(self, state, inputs):
        P = self._params
        D, L, f, T = P["diameter"], P["length"], P["friction"], P["T"]
        A, dx = math.pi * D**2 / 4.0, L / self.nc
        y = state.values
        rho, m = y[: self.nc], y[self.nc:]
        p = self.eos.pressure(rho, T)
        m_all = jnp.append(m, gas_flow(inputs["demand"], "demand"))
        pl = jnp.concatenate([jnp.reshape(inputs["inlet"]["P"], (1,)), p[:-1]])
        node = np.arange(self.nc) == 0
        rho_l = jnp.concatenate([rho[:1], rho[:-1]])
        rho_f = _face_density(rho_l, rho, pl, p, node, np.zeros(self.nc, bool))
        h = dx * np.where(node, 0.5, 1.0)
        fric = _friction_gradient(m, rho_f, f, D, A, self.eps_flow)
        drho = -_mass_rate(0.0, 1.0, m_all[:-1], m_all[1:]) / (A * dx)
        dm = A * ((pl - p) / h - fric)
        return drho, dm, m_all, rho, p, (f, D, A, dx, T)

    def _derivatives(self, t, state, inputs):
        drho, dm, *_ = self._balances(state, inputs)
        return jnp.concatenate([drho, dm])

    def _outputs(self, t, state, inputs):
        _, _, m, rho, p, (f, D, A, dx, T) = self._balances(state, inputs)
        # half a cell of friction: with rho/p constant the drop is exact in p^2
        k = dx * _friction_gradient(m[-1], rho[-1], f, D, A, self.eps_flow) * p[-1]
        p_out = jnp.sqrt(jnp.maximum(p[-1] ** 2 - k, 1.0))
        return {"outlet": gas_stream(m[-1], T, p_out),
                "inlet_flow": gas_stream(m[0], T, inputs["inlet"]["P"])}

    def initial_state(self, inputs, params=None):
        """Steady state at the inlet pressure and demand of ``inputs``."""
        P = {**self._params, **(params or {})}
        pipe = TransientGasPipe(
            PipeGeometry(P["length"], P["diameter"], friction=P["friction"]),
            eos=self.eos, T=P["T"], n_cells=self.nc, eps_flow=self.eps_flow)
        x = pipe.steady(p_in=inputs["inlet"]["P"],
                        m_out=gas_flow(inputs["demand"], "demand"))
        return jnp.concatenate([pipe.cell_density(x), pipe.face_flow(x)[:-1]])

    def line_pack(self, state):
        """Gas in the pipe (kg) for a state or a trajectory of states."""
        P = self._params
        V = math.pi * P["diameter"] ** 2 / 4.0 * P["length"] / self.nc
        return V * jnp.sum(jnp.asarray(state)[..., : self.nc], axis=-1)
