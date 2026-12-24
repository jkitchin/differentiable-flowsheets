"""Smoke tests for difflow_gas.transient (benchmarks: tests/reference/gas_transient_check.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import difflow_gas as dg

jax.config.update("jax_enable_x64", True)

GEO = dg.PipeGeometry(50e3, 0.6)


def _network():
    net = dg.GasNetwork(
        {"p1": ("src", "a", "pipe"), "cs": ("a", "b", "compressor"),
         "p2": ("b", "c", "pipe"), "p3": ("b", "d", "pipe"),
         "cv": ("c", "e", "control_valve"), "r": ("e", "f", "resistor"),
         "v": ("d", "g", "valve")},
        {"p1": 1.0, "p2": 1.0, "p3": 1.0, "r": 1e7},
        {"src": 1.0, "f": -0.5, "g": -0.5})
    return dg.TransientGasNetwork(net, {k: GEO for k in ("p1", "p2", "p3")}, n_cells=2)


BC = dict(p_set={"src": 60.0}, s_set={"f": -20.0, "g": -30.0},
          ratios={"cs": 1.3}, cv_drops_bar={"cv": 2.0})


@pytest.mark.parametrize("eos", [
    None, dg.IdealGasEOS(18.0, 0.9), dg.PapayEOS(),
    lambda p, T: p * 18.0 / (8314.0 * T)])
def test_pipe_runs(eos):
    pipe = dg.TransientGasPipe(GEO, eos, n_cells=3)
    x0 = pipe.steady(p_in=60e5, m_out=50.0)
    r = pipe.run(x0, 3600.0, 4, p_in=60e5, m_out=jnp.array([50.0, 20.0, -20.0, 40.0]))
    assert r.converged and r.x.shape == (4, pipe.size)
    assert jnp.all(jnp.isfinite(pipe.line_pack(r.x)))
    assert pipe.outlet_pressure(r.x).shape == (4,)


def test_gradient_through_reversal_is_finite():
    pipe = dg.TransientGasPipe(GEO, n_cells=3)

    def pack(q, D):
        p = dg.TransientGasPipe(dg.PipeGeometry(50e3, D), n_cells=3)
        x0 = p.steady(p_in=60e5, m_out=50.0)
        r = p.run(x0, 3600.0, 3, p_in=60e5, m_out=jnp.stack([jnp.asarray(20.0), 0.0 * q, q]))
        return p.line_pack(r.x[-1]) + p.outlet_pressure(r.x[-1])

    assert pipe.size == 11
    g = jax.grad(pack, argnums=(0, 1))(-30.0, 0.6)
    assert all(jnp.isfinite(v) for v in g)


def test_network_simulate_and_horizon():
    tn = _network()
    assert len(tn.names) == tn.size == tn.n_equations + tn.n_supply
    x0 = tn.steady_state(**BC)
    r = tn.simulate(x0, 3600.0, 3, **BC)
    assert r.converged
    res = tn.horizon_residual(r.x, 3600.0, x0, ratios=BC["ratios"],
                              cv_drops_bar=BC["cv_drops_bar"])
    assert res.shape == (3 * tn.n_equations,) and float(jnp.abs(res).max()) < 1e-5
    assert tn.flow(r.x, "p1").shape == (3, 2) and tn.flow(r.x, "cs").shape == (3,)
    assert tn.line_pack(x0, "p1") < tn.line_pack(x0)
    assert jnp.isfinite(jax.grad(lambda k: tn.pressure(tn.steady_state(
        **{**BC, "ratios": {"cs": k}}), "g"))(1.3))


def test_cyclic_horizon_and_sparsity():
    pytest.importorskip("asdex")
    tn = _network()
    s = {"f": -20.0, "g": -30.0 + 10.0 * np.sin(np.arange(1, 7) * np.pi / 3)}
    r = tn.solve_horizon(14400.0, 6, **{**BC, "s_set": s})
    assert r.converged
    rows, _ = tn.jacobian_pattern(6)
    assert len(rows) < 0.1 * (6 * tn.size) * (6 * tn.n_equations)


def test_optimize_horizon():
    pytest.importorskip("asdex")
    pytest.importorskip("pounce")
    tn = _network()
    base = tn.solve_horizon(14400.0, 6, **BC)
    r, u, info = tn.optimize_horizon(
        lambda X, u: jnp.sum(u["cs"]), 14400.0, 6,
        {"p_src": (60.0, 60.0), "s_f": (-20.0, -20.0), "s_g": (-30.0, -30.0),
         "p_g": (50.0, 100.0)},
        ratios={"cs": (1.0, 1.8)}, cv_drops_bar=BC["cv_drops_bar"], guess=base.x,
        inequality=lambda X, u: tn.pressure(X, "b") - 90.0)
    assert r.converged and u["cs"].shape == (6,)


def test_dynamic_unit():
    unit = dg.DynamicGasPipe(GEO, n_cells=3)
    inp = {"inlet": dg.gas_stream(0.0, 283.15, 60e5),
           "demand": dg.gas_stream(50.0, 283.15, 1e5)}
    y0 = unit.initial_state(inp)
    dy = unit.derivatives(0.0, y0, inp)
    out = unit.outputs(0.0, y0, inp)
    assert y0.shape == dy.shape == (6,) and jnp.all(jnp.isfinite(dy))
    assert set(out) == {"outlet", "inlet_flow"}
    assert jnp.isfinite(unit.line_pack(y0))
    g = jax.grad(lambda D: jnp.sum(unit.derivatives(0.0, y0, inp, {"diameter": D})))(0.6)
    assert jnp.isfinite(g)


def test_gaslib40_case_builds():
    case = dg.gaslib40()
    tn = dg.TransientGasNetwork(case.network, case.geometry, n_cells=3)
    assert tn.size == 351


def test_validation():
    tn = _network()
    pipe = dg.TransientGasPipe(GEO)
    x0 = pipe.initial_guess(50.0)
    with pytest.raises(ValueError, match="PipeGeometry"):
        dg.TransientGasNetwork(tn.network, {})
    with pytest.raises(ValueError, match="at least one pipe"):
        dg.TransientGasNetwork(dg.GasNetwork({"v": ("a", "b", "valve")}, {}, {}), {})
    with pytest.raises(ValueError, match="n_cells"):
        dg.TransientGasPipe(dg.PipeGeometry(1e3, 0.5, n_cells=-1))
    with pytest.raises(ValueError, match="n_cells"):
        dg.DynamicGasPipe(GEO, n_cells=-1)
    with pytest.raises(ValueError, match="exactly one"):
        tn.simulate(tn.initial_guess(50.0), 60.0, 1, p_set={"src": 60.0})
    with pytest.raises(ValueError, match="not a supply node"):
        tn.simulate(tn.initial_guess(50.0), 60.0, 1, p_set={"a": 60.0})
    with pytest.raises(ValueError, match="not a compressor"):
        tn.steady_state(**{**BC, "ratios": {"cv": 1.0}})
    with pytest.raises(ValueError, match="at least one pressure"):
        tn.steady_state(s_set=BC["s_set"])
    with pytest.raises(ValueError, match="p_in and m_in"):
        pipe.steady(m_out=1.0)
    with pytest.raises(ValueError, match="p_out and m_out"):
        pipe.steady(p_in=1e5)
    with pytest.raises(ValueError, match="x0 and cyclic"):
        pipe.horizon_residual(x0, 60.0)
    with pytest.raises(ValueError, match="profile of length"):
        pipe.run(x0, 60.0, 3, p_in=60e5, m_out=jnp.ones(2))
    with pytest.raises(KeyError):
        pipe.index("nope")


def test_steady_state_differentiable_in_a_set_pressure():
    pipe = dg.TransientGasPipe(GEO, n_cells=2)
    assert jnp.isfinite(jax.grad(lambda p: pipe.outlet_pressure(pipe.steady(p_in=p, m_out=50.0)))(60e5))
    unit = dg.DynamicGasPipe(GEO, n_cells=2)
    g = jax.grad(lambda P: jnp.sum(unit.initial_state(
        {"inlet": dg.gas_stream(0.0, 283.15, P), "demand": dg.gas_stream(50.0, 283.15, 1e5)})))(60e5)
    assert jnp.isfinite(g)


def test_steady_state_warns_when_it_fails():
    from difflow.flowsheet import ConvergenceWarning

    with pytest.warns(ConvergenceWarning, match="not a steady state"):
        dg.TransientGasPipe(GEO, n_cells=2).steady(p_in=60e5, m_out=500.0)
