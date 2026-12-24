"""Reduced gas plant (#559) against the published simulation it is built on.

    PYTHONPATH=src:. python -m pytest tests/reference/gas_plant_check.py -v -s

1. US Patent 8,919,148 B2, Table III (FIG. 3): products from the feed with the
   default recoveries, and residue compression power. ``suction_ratio`` was
   fitted to that one power, so the test of the formula is the other case.
2. Table I (FIG. 1, another process on the same feed): power with the same
   ``suction_ratio``.
3. The balance closes; every gradient the issue asks for is finite and equals
   central differences.
4. The default fuel fraction from EIA's 2024 numbers.
"""

import jax
import jax.numpy as jnp
import numpy as np

import difflow_gas as dg
from difflow.database import get_critical_props

jax.config.update("jax_enable_x64", True)

PSI = 6894.757293168
SP = ["methane", "ethane", "propane", "n_butane"]
M = np.array([get_critical_props(k).MW for k in SP])
FEED = np.array([53228.0, 6192.0, 3070.0, 2912.0])        # kmol/h, stream 31


def _run(recoveries=None):
    plant = dg.ReducedGasPlant(SP, capacity=400.0, c0=1.0, c1=1.0, acid_gas_cost=1.0,
                               recoveries=recoveries, fuel=0.0, refrigeration=0.0)
    m = FEED * M / 3600
    return plant.detail(None, m.sum(), m / m.sum(), 970 * PSI, 1015 * PSI, 60.0)


def test_patent_table_iii():
    d = _run()
    ngl, res = (np.asarray(d[k]) * 3600 / M for k in ("ngl", "sales"))
    print("NGL kmol/h    ", ngl.round(), "(published 135 5408 3050 2912)")
    print("residue kmol/h", res.round(), "(published 53093 784 20 0)")
    # the published residue total includes 329 kmol/h of non-hydrocarbons
    power = float(d["power"]) / 1e3 * 54222 / res.sum()
    print(f"residue compression {power:.0f} kW (published 38663)")
    np.testing.assert_allclose(ngl, [135, 5408, 3050, 2912], atol=1)
    np.testing.assert_allclose(res, [53093, 784, 20, 0], atol=1)
    assert abs(power / 38663 - 1) < 0.01


def test_patent_table_i():
    d = _run({"methane": 130 / 53228, "ethane": 0.8420, "propane": 0.9858, "n_butane": 0.9988})
    ngl, res = (np.asarray(d[k]) * 3600 / M for k in ("ngl", "sales"))
    power = float(d["power"]) / 1e3 * 54460 / res.sum()
    print("NGL kmol/h", ngl.round(), f"(published 130 5214 3026 2908); {power:.0f} kW (published 38855)")
    np.testing.assert_allclose(ngl, [130, 5214, 3026, 2908], atol=1)
    assert abs(power / 38855 - 1) < 0.01


def test_balance_and_gradients():
    sp = ["methane", "ethane", "propane", "n_butane", "nitrogen", "carbon_dioxide",
          "hydrogen_sulfide", "condensate", "water"]
    xi = np.array([0.66, 0.12, 0.08, 0.04, 0.01, 0.05, 0.005, 0.025, 0.01])
    plant = dg.ReducedGasPlant(sp, capacity=100.0, c0=4.0, c1=3.0, acid_gas_cost=30.0)
    d = plant.detail(None, 80.0, xi, 50e5, 70e5, 60.0)
    out = sum(d[k] for k in ("sales", "ngl", "liquids", "acid_gas", "fuel"))
    print(f"largest component imbalance {float(jnp.abs(out - 80 * xi).max()):.1e} kg/s")
    assert float(jnp.abs(out - 80 * xi).max()) < 1e-13

    price = np.array([0.15] * 9)

    def margin(F, x, p):
        s, n, liq, cost = plant(plant.params, F, x, 50e5, p, 60.0)
        return 3600 * (price @ s + 2.5 * price @ n + 3 * price @ liq) - cost

    g = jax.grad(margin, argnums=(0, 1, 2))(80.0, jnp.asarray(xi), 70e5)
    fd_F = (margin(80.001, xi, 70e5) - margin(79.999, xi, 70e5)) / 2e-3
    fd_p = (margin(80.0, xi, 70e5 + 10) - margin(80.0, xi, 70e5 - 10)) / 20
    fd_x = np.array([(margin(80.0, xi + e, 70e5) - margin(80.0, xi - e, 70e5)) / 2e-6
                     for e in 1e-6 * np.eye(9)])
    print(f"d margin/dF {float(g[0]):.3f} ({float(fd_F):.3f}), d/dp_dis {float(g[2]):.4e} ({float(fd_p):.4e})")
    np.testing.assert_allclose([g[0], g[2]], [fd_F, fd_p], rtol=1e-5)
    np.testing.assert_allclose(g[1], fd_x, rtol=1e-6)


def test_eia_fuel_fraction():
    f = 483791 / 26975755           # MMcf, 2024: plant fuel, natural gas processed
    print(f"plant fuel / gas processed, 2024: {f:.4f}")
    assert abs(f - dg.ReducedGasPlantParams.__dataclass_fields__["fuel"].default) < 5e-4
