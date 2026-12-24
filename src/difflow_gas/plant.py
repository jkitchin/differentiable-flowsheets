"""Reduced-order gas processing plant.

A gas network ends at a plant, and its operator cares about what the plant
makes of the gas: sales gas, natural gas liquids, condensate, and what that
costs. :class:`ReducedGasPlant` gives that with component balances, one
compressor formula and a cost line: cheap enough to sit inside a network
optimization, differentiable in everything.

The recoveries are **inputs**, not predictions. The defaults come from one
published simulation of a cryogenic (turboexpander) plant: US Patent
8,919,148 B2, Table III.

A plant is any function with the signature

    ``plant(params, F, xi, p_in, p_dis, price_power)
    -> (sales, ngl, liquids, cost)``

so a surrogate, a rigorous flowsheet or a contract formula can take its place.

References:
    J. D. Wilkinson et al., "Hydrocarbon Gas Processing", US Patent
    8,919,148 B2 (2014), Table III.
    U.S. Energy Information Administration, Natural Gas Plant Fuel Consumption
    and Natural Gas Plant Processing, 2024 data.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from difflow.database import get_critical_props, resolve_alias
from difflow.params_mixin import ParamsMixin
from difflow_gas.physics import R_UNIVERSAL

__all__ = ["DEFAULT_RECOVERIES", "ReducedGasPlant", "ReducedGasPlantParams"]

#: Fraction of each component that leaves with the liquids product. US
#: 8,919,148 B2, Table III (simulated): ethane 87.33 %, propane 99.36 %,
#: butanes and heavier 99.99 %; methane from the flows (135 of 53,228 kmol/h).
DEFAULT_RECOVERIES = {
    "methane": 135.0 / 53228.0, "ethane": 0.8733, "propane": 0.9936,
    "nitrogen": 0.0,
}
_C4_PLUS = 0.9999
_LIGHT = ("hydrogen", "helium", "oxygen", "argon", "carbon_monoxide")
_ACID = ("carbon_dioxide", "CO2", "hydrogen_sulfide", "H2S")
_MW_C4 = 56.0  # kg/kmol, just below the butenes



@dataclass
class ReducedGasPlantParams(ParamsMixin):
    """Parameters of the reduced gas plant. All may be traced by JAX.

    Attributes:
        recovery: fraction of each component recovered in the NGL product,
            in the plant's species order
        acid_removal: fraction of CO2 and H2S taken out by the amine unit
        fuel: fraction of the methane burned as plant fuel
        capacity: design feed rate (kg/s)
        c0: operating cost at zero load (USD per tonne of feed)
        c1: rise of the operating cost to full load (USD per tonne of feed)
        acid_gas_cost: cost of removing acid gas (USD per tonne removed)
        suction_ratio: pressure of the residue gas at the driven compressor
            over the inlet pressure; what the expander takes out and does not
            give back
        eta: adiabatic efficiency of the residue compressor
        kappa: heat capacity ratio of the residue gas
        z: compressibility factor at the residue compressor
        T: suction temperature (K)
        refrigeration: electricity for refrigeration (kWh per tonne of feed)
    """

    recovery: jnp.ndarray
    capacity: float
    c0: float
    c1: float
    acid_gas_cost: float
    acid_removal: float = 1.0
    fuel: float = 0.018
    suction_ratio: float = 0.476
    eta: float = 0.75
    kappa: float = 1.27
    z: float = 0.9
    T: float = 300.0
    refrigeration: float = 9.2


class ReducedGasPlant:
    r"""Gas processing plant with fixed component recoveries.

    In order: the inlet separator drops condensate and water; the amine unit
    takes out ``acid_removal`` of CO2 and H2S; ``fuel`` of the methane is
    burned; the cryogenic section sends the fraction ``recovery`` of each
    component to the NGL product and the rest is sales gas, compressed to the
    discharge pressure.

    .. math::
        W = n_{sales} \frac{Z R T}{\eta}\frac{\kappa}{\kappa-1}
        \left[\left(\frac{p_{dis}}{\sigma p_{in}}\right)^{(\kappa-1)/\kappa}
        - 1\right] + e_{ref} F

    .. math::
        cost = F\,(c_0 + c_1 F/F_{cap}) + c_{acid}\, m_{acid}
        + W\, price_{power}

    :math:`\sigma` (``suction_ratio``) is there because an expander plant
    lets the gas down to its column and compresses it again: compressing only
    from inlet to discharge pressure would give a twentieth of the work of the
    plant the defaults come from. ``suction_ratio=1`` gives that simpler form.

    Args:
        species: components, in the order of ``xi`` (e.g.
            ``RawGasMixture.species``).
        capacity: design feed rate (kg/s).
        c0, c1: operating cost, ``c0 + c1 F/capacity`` (USD per tonne).
        acid_gas_cost: USD per tonne of CO2 and H2S removed.
        recoveries: component -> fraction to NGL, over the defaults
            (:data:`DEFAULT_RECOVERIES`, and 0.9999 for C4 and heavier).
        liquids: components dropped by the inlet separator.
        acid_gases: components the amine unit removes.
        **params: any other field of :class:`ReducedGasPlantParams`.

    The three costs have no default: there is no value that would be right
    for a plant nobody described.

    Raises:
        ValueError: a recovery outside [0, 1] or for an unknown component, a
            component lighter than C4 with neither a default nor a given
            recovery, or a nonpositive capacity.

    Example:
        >>> plant = ReducedGasPlant(["methane", "ethane", "water"],
        ...     capacity=100.0, c0=5.0, c1=3.0, acid_gas_cost=30.0)
        >>> sales, ngl, liquids, cost = plant(
        ...     plant.params, 80.0, jnp.array([0.8, 0.19, 0.01]),
        ...     60e5, 70e5, 60.0)
        >>> float(ngl[1] / 80.0 / 0.19)
        0.8733
    """

    symbol = "Gas plant"
    equations = [
        r"m_{NGL,i} = R_i\, m_i",
        r"W = n\,\frac{ZRT}{\eta}\frac{\kappa}{\kappa-1}\left[\left("
        r"\frac{p_{dis}}{\sigma p_{in}}\right)^{(\kappa-1)/\kappa}-1\right]",
        r"cost = F(c_0 + c_1 F/F_{cap}) + c_{acid} m_{acid} + W\,price",
    ]
    assumptions = [
        "Recoveries are fixed inputs: they do not respond to load, "
        "composition or pressure.",
        "Fuel is methane; compression and refrigeration are bought power.",
    ]
    references = [
        "J. D. Wilkinson et al., US Patent 8,919,148 B2 (2014), Table III.",
        "U.S. EIA, Natural Gas Plant Fuel Consumption and Natural Gas Plant "
        "Processing, 2024.",
    ]
    parameter_units = {
        "recovery": "-", "acid_removal": "-", "fuel": "-", "capacity": "kg/s",
        "c0": "USD/t", "c1": "USD/t", "acid_gas_cost": "USD/t",
        "suction_ratio": "-", "eta": "-", "kappa": "-", "z": "-", "T": "K",
        "refrigeration": "kWh/t"}

    def __init__(self, species, capacity: float, c0: float, c1: float,
                 acid_gas_cost: float, recoveries: dict | None = None,
                 liquids: tuple = ("condensate", "water"),
                 acid_gases: tuple = _ACID, **params):
        self.species = list(species)
        keys = [resolve_alias(k) for k in self.species]
        liquids, acid_gases = {resolve_alias(k) for k in liquids}, {resolve_alias(k) for k in acid_gases}
        given = {resolve_alias(k): v for k, v in (recoveries or {}).items()}
        unknown = {k for k in (recoveries or {}) if resolve_alias(k) not in keys}
        if unknown:
            raise ValueError(f"recoveries for {sorted(unknown)}, which are not "
                             f"among the species {self.species}")
        if any(not 0 <= v <= 1 for v in given.values()):
            raise ValueError("recoveries are fractions in [0, 1]")
        if not capacity > 0:
            raise ValueError("capacity must be positive")
        table = {**dict.fromkeys(_LIGHT, 0.0), **DEFAULT_RECOVERIES, **given}
        # CO2 that slips past the amine unit stays with the gas by default
        table = {**dict.fromkeys(acid_gases, 0.0), **table}
        self._liquid = jnp.array([float(k in liquids) for k in keys])
        self._acid = jnp.array([float(k in acid_gases) for k in keys])
        self._fuel = jnp.array([float(k == "methane") for k in keys])
        # liquids never reach the compressor: their molar mass is not needed
        M = [1.0 if k in liquids else get_critical_props(name).MW
             for k, name in zip(keys, self.species)]
        self._M = jnp.array(M)
        unset = [name for k, name, mw in zip(keys, self.species, M)
                 if k not in table and k not in liquids and mw < _MW_C4]
        if unset:
            raise ValueError(f"no default recovery for {unset}: give one in "
                             "recoveries")
        rec = [table.get(k, _C4_PLUS) for k in keys]
        self.params = ReducedGasPlantParams(
            recovery=jnp.array(rec), capacity=capacity, c0=c0, c1=c1,
            acid_gas_cost=acid_gas_cost, **params)

    def detail(self, params, F, xi, p_in, p_dis, price_power) -> dict:
        """Everything the plant computes.

        Args: as for calling the plant.

        Returns:
            dict of component flows (kg/s, arrays) ``sales``, ``ngl``,
            ``liquids``, ``acid_gas``, ``fuel``; ``power`` (W); ``load``
            (feed over capacity); and ``cost`` with its parts ``cost_opex``,
            ``cost_acid_gas``, ``cost_power`` (USD/h).
        """
        P = self.params if params is None else params
        feed = F * jnp.asarray(xi)
        liquids = feed * self._liquid
        gas = feed - liquids
        acid = gas * self._acid * P["acid_removal"]
        gas = gas - acid
        fuel = gas * self._fuel * P["fuel"]
        gas = gas - fuel
        ngl = gas * P["recovery"]
        sales = gas - ngl

        a = (P["kappa"] - 1.0) / P["kappa"]
        ratio = jnp.maximum(p_dis / (P["suction_ratio"] * p_in), 1.0)
        kmol_s = jnp.sum(sales / self._M)
        power = kmol_s * P["z"] * R_UNIVERSAL * P["T"] / (a * P["eta"]) * (
            ratio**a - 1.0) + 3600.0 * P["refrigeration"] * F
        load = F / P["capacity"]
        t_h = 3.6                                       # kg/s -> t/h
        opex = t_h * F * (P["c0"] + P["c1"] * load)
        c_acid = t_h * jnp.sum(acid) * P["acid_gas_cost"]
        c_power = power / 1e6 * price_power
        return {"sales": sales, "ngl": ngl, "liquids": liquids,
                "acid_gas": acid, "fuel": fuel, "power": power, "load": load,
                "cost_opex": opex, "cost_acid_gas": c_acid,
                "cost_power": c_power, "cost": opex + c_acid + c_power}

    def __call__(self, params, F, xi, p_in, p_dis, price_power):
        """Products and cost of processing.

        Args:
            params: :class:`ReducedGasPlantParams` or a dict with the same
                keys; None for the plant's own (:attr:`params`).
            F: feed (kg/s).
            xi: feed mass fractions, in :attr:`species` order.
            p_in: inlet pressure (Pa).
            p_dis: discharge pressure of the sales gas (Pa).
            price_power: electricity price (USD/MWh).

        Returns:
            ``(sales, ngl, liquids, cost)``: component flows (kg/s, arrays in
            :attr:`species` order) and cost (USD/h). Acid gas and fuel, which
            close the balance, are in :meth:`detail`.
        """
        d = self.detail(params, F, xi, p_in, p_dis, price_power)
        return d["sales"], d["ngl"], d["liquids"], d["cost"]


ReducedGasPlantParams.register_as_pytree()
