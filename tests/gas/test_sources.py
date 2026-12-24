"""Smoke tests for difflow_gas.sources (checks: tests/reference/gas_sources_check.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import difflow_gas as dg

jax.config.update("jax_enable_x64", True)

WELL = dict(p_res=120e5, C=6e-11, n=0.85)


def _net():
    return dg.GasNetwork({"g": ("well", "hub", "pipe"), "t": ("hub", "plant", "pipe")},
                         {"g": 1e9, "t": 1e9}, {"well": 1.0, "plant": -1.0})


def _transient():
    geo = {"g": dg.PipeGeometry(20e3, 0.3), "t": dg.PipeGeometry(30e3, 0.4)}
    return dg.TransientGasNetwork(_net(), geo, n_cells=2)


def test_well_as_unit():
    w = dg.GasWellCluster(**WELL, composition={"methane": 0.9, "water": 0.1})
    out = w(dg.gas_stream(0.0, 300.0, 60e5))
    assert set(out) == {"F_gas", "T", "P"} and out["F_gas"] > 0
    assert set(w.component_flows(10.0)) == {"methane", "water"}
    assert w.flowing_pressure(10.0) < WELL["p_res"]
    assert w.open_flow_potential > out["F_gas"]


@pytest.mark.parametrize("p", [60e5, 120e5, 130e5])
def test_well_gradients_finite_up_to_and_past_shut_in(p):
    f = lambda pr, C: dg.GasWellCluster(pr, C, 0.85).max_rate(p)  # noqa: E731
    g = jax.grad(f, argnums=(0, 1))(120e5, 6e-11)
    h = jax.grad(lambda s, q: dg.GasWellCluster(**WELL).gap_bar2(s, q), argnums=(0, 1))(0.0, p / 1e5)
    assert all(jnp.isfinite(v) for v in (*g, *h))


def test_solve_network():
    w = dg.GasWellCluster(**WELL)
    r = dg.solve_network(_net(), {"plant": 40.0}, {"well": w.open_flow})
    assert r["converged"] and set(r["p"]) == {"well", "hub", "plant"}
    g = jax.grad(lambda p: dg.solve_network(
        _net(), {"plant": p}, {"well": w.open_flow})["s"]["well"])(40.0)
    assert jnp.isfinite(g)


def test_wide_open_well_in_a_transient_network():
    tn, w = _transient(), dg.GasWellCluster(**WELL)
    bc = dict(p_set={"plant": 40.0}, s_set={"well": w.open_flow})
    r = tn.simulate(tn.steady_state(**bc), 3600.0, 2, **bc)
    assert r.converged


def test_well_as_a_control():
    pytest.importorskip("asdex")
    pytest.importorskip("pounce")
    tn = _transient()
    w = dg.GasWellCluster(**WELL, s_max=30.0, ramp_max=1e-3)
    base = tn.solve_horizon(3600.0, 3, {"plant": 40.0}, {"well": 5.0})
    r, _, info = tn.optimize_horizon(
        lambda X, u: -jnp.mean(tn.supply(X, "well")), 3600.0, 3,
        {"p_plant": (40.0, 40.0)}, sources={"well": w}, guess=base.x)
    assert info["status"] == 0
    c = w.constraints(tn.supply(r.x, "well"), tn.pressure(r.x, "well"), 3600.0)
    assert c.shape == (9,) and float(c.max()) < 1e-5


def test_from_test_and_field_units():
    w = dg.GasWellCluster.from_test(120e5, [100e5, 80e5, 60e5], [10.0, 18.0, 23.0])
    assert 0.5 <= w.params.n <= 1.0
    assert dg.GasWellCluster.from_field_units(2000.0, 1e-5).max_rate(1e6) > 0


def test_validation():
    for bad in (dict(p_res=-1.0), dict(C=0.0), dict(n=1.2), dict(n=0.4),
                dict(composition={"a": 0.5}), dict(composition={"a": -1.0, "b": 2.0}),
                dict(s_max=0.0)):
        with pytest.raises(ValueError):
            dg.GasWellCluster(**{**WELL, **bad})
    with pytest.raises(ValueError, match="two"):
        dg.GasWellCluster.from_test(1e7, [5e6], [1.0])
    with pytest.raises(ValueError, match="p_wh < p_res"):
        dg.GasWellCluster.from_test(1e7, [5e6, 2e7], [1.0, 2.0])
    net = _net()
    with pytest.raises(ValueError, match="not a supply node"):
        dg.solve_network(net, {"hub": 40.0})
    with pytest.raises(ValueError, match="both"):
        dg.solve_network(net, {"plant": 40.0}, {"plant": 1.0})
    with pytest.raises(ValueError, match="pressure level"):
        dg.solve_network(net, {})
    assert np.isfinite(dg.GasWellCluster(**WELL).bounds(2)[1]).all()


def test_associated_gas_as_unit():
    x, m = dg.mass_fractions({"methane": 80.0, "ethane": 20.0})
    a = dg.AssociatedGasSource.from_oil_rate(
        1e4, 2000.0, m, composition={"gas": 0.98, "condensate": 0.02}, flex=0.1, setting=1.0)
    out = a(dg.gas_stream(0.0, 300.0, 60e5))
    assert set(out) == {"F_gas", "T", "P"} and out["F_gas"] > 0
    assert set(a.component_flows(1.0)) == {"gas", "condensate"} and set(x) == {"methane", "ethane"}
    g = jax.grad(lambda p, f: dg.AssociatedGasSource(p, f).rate(0.5), argnums=(0, 1))(10.0, 0.1)
    assert all(jnp.isfinite(v) for v in g)


def test_associated_gas_in_networks():
    pytest.importorskip("asdex")
    pytest.importorskip("pounce")
    src = dg.AssociatedGasSource(np.array([10.0, 14.0, 12.0]), flex=0.1, ramp_max=1e-3)
    r = dg.solve_network(_net(), {"plant": 40.0}, {"well": src.rate()[0]})
    assert r["converged"]
    tn = _transient()
    base = tn.solve_horizon(3600.0, 3, {"plant": 40.0}, {"well": src.rate()})
    _, _, info = tn.optimize_horizon(
        lambda X, u: -jnp.mean(tn.supply(X, "well")), 3600.0, 3,
        {"p_plant": (40.0, 40.0)}, sources={"well": src}, guess=base.x)
    assert info["status"] == 0


def test_associated_gas_validation():
    with pytest.raises(ValueError, match="negative"):
        dg.AssociatedGasSource([1.0, -1.0])
    with pytest.raises(ValueError, match="flex"):
        dg.AssociatedGasSource(1.0, flex=1.5)
    with pytest.raises(ValueError, match="all liquid"):
        dg.AssociatedGasSource.from_oil_rate(1.0, 1.0, 18.0, composition={"water": 1.0})


def test_well_alone_sets_the_pressure():
    """Newton from 50 bar ran off to infinite pressure."""
    def well_pressure(demand, p_res, s_max):
        w = dg.GasWellCluster(p_res, 6e-11, 0.85, s_max=s_max)
        r = dg.solve_network(_net(), {}, {"well": w.open_flow, "plant": -demand})
        return r["p"]["well"], r["converged"]

    p_res = jnp.array([120e5, 120e5, 45e5])
    (p, ok), g = jax.jit(jax.vmap(jax.value_and_grad(well_pressure, has_aux=True)))(
        jnp.array([10.0, 10.0, 2.0]), p_res, jnp.array([jnp.inf, 20.0, jnp.inf]))
    assert ok.all() and (p > 0).all() and (p < p_res / 1e5).all() and jnp.isfinite(g).all()


def test_ramp_from_the_initial_rate():
    w = dg.GasWellCluster(**WELL, ramp_max=1e-3)
    s, p = jnp.array([50.0, 50.0]), jnp.array([40.0, 40.0])
    c = w.constraints(s, p, 3600.0, cyclic=False, s0=5.0)
    assert c.shape == (6,) and c.max() > 0
    assert w.constraints(s, p, 3600.0, cyclic=False).max() <= 0


def test_user_bounds_and_initial_state_bind_a_source():
    pytest.importorskip("asdex")
    pytest.importorskip("pounce")
    tn = _transient()
    w = dg.GasWellCluster(**WELL, s_max=30.0, ramp_max=1e-3)
    x0 = tn.steady_state({"plant": 40.0}, {"well": 5.0})
    run = lambda b: tn.optimize_horizon(  # noqa: E731
        lambda X, u: -jnp.mean(tn.supply(X, "well")), 3600.0, 2,
        {"p_plant": (40.0, 40.0), "s_well": b}, sources={"well": w}, x0=x0)
    r, _, info = run((0.0, 10.0))
    s = tn.supply(r.x, "well")
    assert info["status"] == 0 and s[0] < 5.0 + 3.6 + 1e-4 and s.max() < 10.0 + 1e-4
    with pytest.raises(ValueError, match="no rate"):
        run((40.0, 50.0))
