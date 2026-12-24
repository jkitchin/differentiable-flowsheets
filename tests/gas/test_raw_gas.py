"""Smoke tests for difflow_gas.raw_gas (checks: tests/reference/raw_gas_check.py)."""

import jax
import jax.numpy as jnp
import pytest

import difflow_gas as dg

jax.config.update("jax_enable_x64", True)

MIX = dg.RawGasMixture(["methane", "ethane"], {"water": 1000.0})
A = {"methane": 0.80, "ethane": 0.19, "water": 0.01}
B = {"methane": 0.60, "ethane": 0.38, "water": 0.02}
GEO = dg.PipeGeometry(20e3, 0.4)


def _net():
    net = dg.GasNetwork(
        {"a": ("w1", "hub", "pipe"), "b": ("w2", "hub", "pipe"),
         "k": ("hub", "x", "compressor"), "t": ("x", "plant", "pipe")},
        dict.fromkeys(["a", "b", "t"], 1.0), {"w1": 1.0, "w2": 1.0, "plant": -2.0})
    return dg.RawGasNetwork(net, dict.fromkeys(["a", "b", "t"], GEO), MIX,
                            {"w1": A, "w2": B}, n_cells=2)


def test_pipe_runs_and_reports():
    pipe = dg.RawGasPipe(GEO, MIX, A, n_cells=3)
    x0 = pipe.steady(p_in=60e5, m_out=20.0)
    r = pipe.with_feeds({"in": B}).run(x0, 600.0, 3, p_in=60e5, m_out=20.0)
    assert r.converged and r.x.shape == (3, pipe.size) and len(pipe.names) == pipe.size
    assert set(pipe.composition(r.x, "out")) == set(MIX.species)
    assert pipe.liquid_fraction(r.x, "pipe").shape == (3, 3)
    assert pipe.cell_composition(r.x, "pipe").shape == (3, 3, 3)
    assert pipe.supply_components(r.x, "in").shape == (3, 3)
    assert jnp.isfinite(pipe.line_pack(r.x, "pipe")).all()


def test_gradient_finite_through_reversal():
    pipe = dg.RawGasPipe(GEO, MIX, A, feed_out=B, n_cells=2)
    x0 = pipe.steady(p_in=60e5, m_out=20.0)
    g = jax.grad(lambda m: pipe.composition(pipe.run(
        x0, 600.0, 3, p_in=60e5, m_out=jnp.array([10.0, 0.0, -1.0]) * m).x, "in")["ethane"][-1])(2.0)
    assert jnp.isfinite(g)


def test_network_with_compressor_and_sources():
    rn = _net()
    x = rn.steady_state({"plant": 40.0}, {"w1": 20.0, "w2": 10.0}, ratios={"k": 1.1})
    assert jnp.isfinite(x).all() and x.shape == (rn.size,)
    wells = dg.GasWellCluster(120e5, 6e-11, 0.85, composition=A)
    assert rn.with_feeds({"w1": wells, "w2": B}).nk == 3


def test_optimize_horizon():
    pytest.importorskip("asdex")
    pytest.importorskip("pounce")
    pipe = dg.RawGasPipe(GEO, MIX, A, n_cells=2)
    x0 = pipe.steady(p_in=60e5, m_out=20.0)
    _, _, info = pipe.optimize_horizon(
        lambda X, u: jnp.mean(pipe.pressure(X, "in")) / 60, 3600.0, 2,
        {"p_out": (40.0, 80.0), "s_out": (-20.0, -20.0)}, guess=x0)
    assert info["status"] == 0


def test_slip_estimates():
    H, dpdx = dg.stratified_holdup(0.05, 5.0, 720.0, 55.0, 0.5)
    assert 0 < H < 1 and dpdx > 0
    assert 0 < dg.beggs_brill_holdup(0.05, 5.0, 0.5) < 1
    assert jnp.isfinite(jax.grad(lambda v: dg.stratified_holdup(v, 5.0, 720.0, 55.0, 0.5)[0])(0.05))


def test_validation():
    with pytest.raises(ValueError, match="at least one gas"):
        dg.RawGasMixture([])
    with pytest.raises(ValueError, match="unique"):
        dg.RawGasMixture(["water"], {"water": 1000.0})
    with pytest.raises(ValueError, match="positive"):
        dg.RawGasMixture(["methane"], {"water": 0.0})
    with pytest.raises(ValueError, match="not in the"):
        MIX.fractions({"propane": 1.0})
    with pytest.raises(ValueError, match="sum to"):
        MIX.fractions({"methane": 0.5})
    pipe = dg.RawGasPipe(GEO, MIX, A)
    with pytest.raises(ValueError, match="not a supply node"):
        pipe.with_feeds({"nowhere": A})
    with pytest.raises(ValueError, match="needs a composition"):
        pipe.with_feeds({})


def test_mixing_header():
    h = dg.MixingHeader()
    s = lambda a, b: {"F_methane": a, "F_water": b, "T": 300.0, "P": 5e6}  # noqa: E731
    out = h(s(30.0, 1.0), s(5.0, 5.0), s(-8.0, -1.0))
    assert set(out) == {"F_methane", "F_water", "T", "P"}
    f = lambda m: h.mix(jnp.array([10.0, m]), jnp.array([[1.0, 0.0], [0.5, 0.5]]))[1]  # noqa: E731
    assert all(jnp.isfinite(jax.grad(f)(m)) for m in (-1.0, 0.0, 1.0))
    g = jax.grad(lambda m: h(s(m, m), s(m, 0.0))["F_water"])(0.0)
    assert jnp.isfinite(g)
    with pytest.raises(ValueError, match="at least one"):
        h()
    with pytest.raises(ValueError, match="same components"):
        h(s(1.0, 1.0), {"F_gas": 1.0, "T": 300.0, "P": 5e6})


def test_header_with_a_shut_line():
    """A line at exactly zero flow had a zero gradient."""
    s = lambda a, b: {"F_methane": a, "F_water": b, "T": 300.0, "P": 5e6}  # noqa: E731
    f = lambda m: dg.MixingHeader()(s(0.0, m), s(10.0, 0.0))["F_water"]  # noqa: E731
    assert f(0.0) == 0.0 and jax.grad(f)(0.0) > 0
    out = dg.MixingHeader()(s(0.0, 0.0), s(0.0, 0.0))
    assert out["F_methane"] == 0.0 and out["F_water"] == 0.0


def test_steady_state_at_rest_is_finite():
    """Nothing fixes the composition of gas at rest: the solve gave NaN."""
    pipe = dg.RawGasPipe(GEO, MIX, A, n_cells=2)
    x = pipe.steady(p_in=60e5, m_out=0.0)
    assert jnp.isfinite(x).all()
    assert jnp.allclose(pipe.cell_composition(x, "pipe"), MIX.fractions(A), atol=1e-4)


def test_supplying_node_needs_a_feed():
    rn = _net().with_feeds({"w1": A})
    with pytest.raises(ValueError, match="w2.*no composition"):
        rn.steady_state({"plant": 40.0}, {"w1": 20.0, "w2": 10.0})
