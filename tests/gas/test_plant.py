"""Smoke tests for difflow_gas.plant (checks: tests/reference/gas_plant_check.py)."""

import jax
import jax.numpy as jnp
import pytest

import difflow_gas as dg

jax.config.update("jax_enable_x64", True)

SP = ["methane", "ethane", "propane", "carbon_dioxide", "condensate", "water"]
XI = jnp.array([0.75, 0.10, 0.06, 0.05, 0.03, 0.01])
KW = dict(capacity=100.0, c0=4.0, c1=3.0, acid_gas_cost=30.0)


def test_plant_runs():
    plant = dg.ReducedGasPlant(SP, **KW)
    sales, ngl, liquids, cost = plant(plant.params, 80.0, XI, 50e5, 70e5, 60.0)
    assert sales.shape == ngl.shape == liquids.shape == (6,) and jnp.isfinite(cost)
    d = plant.detail(None, 80.0, XI, 50e5, 70e5, 60.0)
    assert jnp.allclose(sum(d[k] for k in ("sales", "ngl", "liquids", "acid_gas", "fuel")), 80.0 * XI)


def test_plant_gradients_finite():
    plant = dg.ReducedGasPlant(SP, **KW)
    f = lambda F, x, p: plant(plant.params, F, x, 50e5, p, 60.0)[3]  # noqa: E731
    for F, p in ((80.0, 70e5), (0.0, 10e5)):         # also idle, and nothing to compress
        g = jax.grad(f, argnums=(0, 1, 2))(F, XI, p)
        assert all(jnp.isfinite(v).all() for v in g)


def test_plant_validation():
    with pytest.raises(ValueError, match="not among"):
        dg.ReducedGasPlant(SP, **KW, recoveries={"n_butane": 1.0})
    with pytest.raises(ValueError, match="fractions"):
        dg.ReducedGasPlant(SP, **KW, recoveries={"ethane": 1.1})
    with pytest.raises(ValueError, match="capacity"):
        dg.ReducedGasPlant(SP, **{**KW, "capacity": 0.0})
    with pytest.raises(ValueError, match="no default recovery"):
        dg.ReducedGasPlant(["methane", "ethylene"], **KW)


def test_species_names_are_read_like_the_database():
    p = dg.ReducedGasPlant(["Methane", "co2", "N-Butane"], **KW, recoveries={"n-butane": 0.5})
    q = dg.ReducedGasPlant(["methane", "carbon_dioxide", "n_butane"], **KW, recoveries={"n_butane": 0.5})
    assert jnp.array_equal(p.params.recovery, q.params.recovery)
    assert jnp.array_equal(p._acid, q._acid) and jnp.array_equal(p._fuel, q._fuel)
