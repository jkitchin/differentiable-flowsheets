"""Published gas networks, ready to build.

Only :func:`gaslib40` for now: the mid-size GasLib instance (40 nodes, 39
pipes, 6 compressor stations, three entries), with the geometry a transient
model needs next to the steady ``beta`` coefficients.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

from difflow.params_mixin import ParamsMixin

from difflow_gas.network import CompressorLimits, GasNetwork
from difflow_gas.physics import isothermal_pipe_beta
from difflow_gas.transient import PipeGeometry


@dataclass
class GasCase(ParamsMixin):
    """A network with its pipe geometry.

    Attributes:
        network: the :class:`~difflow_gas.network.GasNetwork` with its nomination
        geometry: pipe arc id -> :class:`~difflow_gas.transient.PipeGeometry`
        molar_mass: gas molar mass (kg/kmol)
        z: constant compressibility factor behind ``network.beta``
        positions: node id -> (x, y), for plotting
        source: where the data come from, and their license
    """

    network: GasNetwork
    geometry: dict
    molar_mass: float
    z: float
    positions: dict
    source: str


def gaslib40(z: float = 0.90) -> GasCase:
    """The GasLib-40 network and nomination.

    Data: M. Schmidt et al., "GasLib -- A Library of Gas Network Instances",
    Data 2(4):40 (2017), doi:10.3390/data2040040, CC BY 3.0. The nomination is
    the one the TRR 154 transient extension starts from (Gabriel and Krug,
    2022): 14.83 kg/s at each of 29 exits.

    Args:
        z: constant compressibility factor for the steady coefficients.

    Example:
        >>> case = gaslib40()
        >>> len(case.network.nodes), len(case.geometry)
        (40, 39)
    """
    text = (resources.files("difflow_gas") / "data" / "gaslib40.json").read_text(
        encoding="utf-8")
    d = json.loads(text)
    T, M = d["temperature_K"], d["molar_mass"]
    arcs, beta, geometry = {}, {}, {}
    for a, q in d["pipes"].items():
        L, D, k = q["length_km"] * 1e3, q["diameter_mm"] * 1e-3, q["roughness_mm"] * 1e-3
        arcs[a] = (q["from"], q["to"], "pipe")
        geometry[a] = PipeGeometry(L, D, k)
        beta[a] = float(isothermal_pipe_beta(L, D, k, T, M, z))
    limits = {}
    for a, q in d["compressors"].items():
        arcs[a] = (q["from"], q["to"], "compressor")
        limits[a] = CompressorLimits(q["p_in_min_bar"], q["p_out_max_bar"])
    nodes = d["nodes"]
    net = GasNetwork(
        arcs, beta,
        {n: v["supply_kg_s"] for n, v in nodes.items() if v["supply_kg_s"] is not None},
        gas_temp_k=T,
        pressure_bounds_bar={n: (v["p_min_bar"], v["p_max_bar"]) for n, v in nodes.items()},
        compressor_limits=limits)
    return GasCase(net, geometry, M, z,
                   {n: (v["x"], v["y"]) for n, v in nodes.items()}, d["_source"])
