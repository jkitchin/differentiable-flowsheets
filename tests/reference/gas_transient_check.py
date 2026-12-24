"""Transient gas pipe (#554), checked against Weymouth and published benchmarks.

    PYTHONPATH=src:. python -m pytest tests/reference/gas_transient_check.py -v -s

1. Steady limit equals ``GasPipe`` (Weymouth, same friction) to 1e-6.
2. Change of line pack equals integrated inflow minus outflow.
3. A demand that reverses the pipe's flow converges; its AD gradient matches a
   central difference.
4. Step-change benchmark: Gyrya and Zlotnik (2019), Sec. 5.2 "Fast transients",
   20 km pipe, outlet flux stepped 0 -> 1200 -> lower at 10 and 30 min. The
   reference values below were read off the vector graphics of their Fig. 5
   (arXiv:1803.00418v1). Tolerance 2% of the initial pressure and 3% of the
   step flux. Two notes. (a) The text gives phi0/10 after 30 min; the plotted
   outlet flux is phi0/20 (60 kg/m^2/s), and so is the settled inlet flux, so
   60 is what is simulated. (b) sqrt(p/rho) of the digitized ideal curves is
   337.3-338.0 m/s against the 338.25 stated, which bounds the reading error.
5. Implicit Euler against the method of lines (Kvaerno5): the error falls in
   proportion to the step.
6. GasLib-40 against the TRR 154 stationary state (Gabriel and Krug 2022).
   Their pressures come from an implicit-Euler march on a 5 km grid, which
   overestimates the drop where pressure is low: integrating their equation
   exactly moves the outlets by up to 3 bar. Marching our coefficients on
   their grid recovers their pressures to 1e-5 bar.
7. GasLib-40, 24 cyclic hourly steps: sparse structure and solve.
8. Discretization study: 24/48 steps, 3/6 cells.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import difflow_gas as dg

jax.config.update("jax_enable_x64", True)

DAY = 86400.0
GEO = dg.PipeGeometry(50e3, 0.6, 1e-4)
EOS = dg.IdealGasEOS(18.0, 0.9)


def test_steady_limit_is_weymouth():
    beta = dg.isothermal_pipe_beta(50e3, 0.6, 1e-4)
    for nc in (1, 3, 10):
        pipe = dg.TransientGasPipe(GEO, EOS, n_cells=nc)
        for q in (80.0, -40.0):
            x0 = pipe.steady(p_in=60e5, m_out=1.0)
            res = pipe.run(x0, 3600.0, 200, p_in=60e5, m_out=q)
            ref = float(dg.GasPipe(beta)(dg.gas_stream(q, 283.15, 60e5))["P"])
            err = float(pipe.outlet_pressure(res.x[-1])) / ref - 1.0
            print(f"cells {nc:2d}, q {q:6.1f}: p_out {ref / 1e5:.5f} bar, rel err {err:.1e}")
            assert abs(err) < 1e-6


def _swing(pipe, x0, amp, nt=48):
    t = np.arange(1, nt + 1) * DAY / nt
    return pipe.run(x0, DAY / nt, nt, p_in=60e5,
                    m_out=50.0 + amp * jnp.sin(2 * jnp.pi * t / DAY))


def test_mass_and_reversal():
    pipe = dg.TransientGasPipe(GEO, EOS, n_cells=6)
    x0 = pipe.steady(p_in=60e5, m_out=50.0)
    r = _swing(pipe, x0, 70.0)
    m = pipe.face_flow(r.x)
    assert r.converged and float(m[:, -1].min()) < 0 < float(m[:, -1].max())
    pack = float(pipe.line_pack(r.x[-1]) - pipe.line_pack(x0))
    net = float(jnp.sum(m[:, 0] - m[:, -1]) * DAY / 48)
    print(f"line pack change {pack:.6f} kg, inflow - outflow {net:.6f} kg")
    assert abs(pack - net) < 1e-6 * float(pipe.line_pack(x0))
    f = lambda a: pipe.outlet_pressure(_swing(pipe, x0, a).x).min()  # noqa: E731
    ad, fd = float(jax.grad(f)(70.0)), float((f(70.01) - f(69.99)) / 0.02)
    print(f"d min(p_out)/d amplitude: AD {ad:.4f}, FD {fd:.4f} Pa/(kg/s)")
    assert abs(ad / fd - 1) < 1e-4


T_MIN = np.array([12, 15, 20, 25, 29.9, 32, 35, 40, 55])
FIG5 = {  # outlet pressure (MPa), inlet flux (kg/m^2/s)
    "ideal": ([4.875, 4.071, 3.375, 3.014, 2.817, 5.261, 6.344, 6.490, 6.492],
              [670.8, 921.7, 1075.8, 1137.8, 1167.2, 1075.4, 447.0, 101.5, 63.1]),
    "nonideal": ([4.961, 4.132, 3.355, 2.911, 2.646, 5.145, 6.219, 6.478, 6.493],
                 [624.2, 880.0, 1046.3, 1116.3, 1151.3, 1092.7, 562.4, 54.2, 59.9]),
}


@pytest.mark.parametrize("model", ["ideal", "nonideal"])
def test_step_change_benchmark(model):
    T, p0, rho0, D = 288.706, 65e5, 56.816, 0.9144
    b1, b2 = 1.00300865, 2.96848838e-8            # their Eq. (44), Z = 1/(b1 + b2 p)
    if model == "ideal":
        eos = dg.IdealGasEOS(8314.462618 * T / (p0 / rho0))
    else:
        RsT = p0 * (b1 + b2 * p0) / rho0
        eos = dg.CallableEOS(lambda p, T: p * (b1 + b2 * p) / RsT, p_scale=p0)
    pipe = dg.TransientGasPipe(dg.PipeGeometry(20e3, D, friction=0.01), eos, T=T,
                               n_cells=80)
    dt, n, A = 1.5, 2400, math.pi * D**2 / 4
    t = np.arange(1, n + 1) * dt / 60
    r = pipe.run(pipe.initial_guess(65.0), dt, n, p_in=p0,
                 m_out=A * np.where(t <= 10, 0.0, np.where(t <= 30, 1200.0, 60.0)))
    p = np.interp(T_MIN, t, pipe.outlet_pressure(r.x)) / 1e6
    phi = np.interp(T_MIN, t, pipe.face_flow(r.x)[:, 0]) / A
    for row in zip(T_MIN, FIG5[model][0], p, FIG5[model][1], phi):
        print("t %5.1f min  p_out %.3f / %.3f MPa  inlet flux %7.1f / %7.1f" % row)
    assert r.converged
    assert np.abs(p - FIG5[model][0]).max() < 0.02 * 6.5
    assert np.abs(phi - FIG5[model][1]).max() < 0.03 * 1200


def test_implicit_euler_converges_to_method_of_lines():
    from difflow.dynamic.integrators import integrate

    unit = dg.DynamicGasPipe(GEO, EOS, n_cells=6)
    demand = lambda t: 50.0 + 70.0 * jnp.sin(2 * jnp.pi * t / DAY)  # noqa: E731
    inp = lambda t: {"inlet": dg.gas_stream(0.0, 283.15, 60e5),  # noqa: E731
                     "demand": dg.gas_stream(demand(t), 283.15, 1e5)}
    ts = jnp.arange(1, 25) * 3600.0
    sol = integrate(lambda t, y: unit.derivatives(t, y, inp(t)), unit.initial_state(inp(0.0)),
                    (0.0, DAY), "diffrax:kvaerno5", saveat=ts, max_steps=100000)
    ref = jnp.array([unit.outputs(t, y, inp(t))["outlet"]["P"]
                     for t, y in zip(ts, sol.trajectory.y)])
    pipe = dg.TransientGasPipe(GEO, EOS, n_cells=6)
    x0, err = pipe.steady(p_in=60e5, m_out=50.0), []
    for n in (24, 240, 2400):
        t = jnp.arange(1, n + 1) * DAY / n
        r = pipe.run(x0, DAY / n, n, p_in=60e5, m_out=demand(t))
        err.append(float(jnp.abs(pipe.outlet_pressure(r.x)[n // 24 - 1::n // 24] - ref).max()) / 1e5)
        print(f"{n:5d} steps/day: max |p_out - MOL| = {err[-1]:.4f} bar")
    assert err[2] < 0.02 * err[0]


def _gaslib(nc):
    case = dg.gaslib40()
    M, T = case.molar_mass, case.network.gas_temp_k
    eos = dg.IdealGasEOS(M, 340.0**2 * M / 8314.462618 / T)     # c = 340 m/s
    return case, dg.TransientGasNetwork(case.network, case.geometry, eos, n_cells=nc)


def _boundary(case, nt):
    t = np.arange(1, nt + 1) * DAY / nt
    s = {n: v * (1 + 0.1 * np.sin(2 * np.pi * t / DAY))
         for n, v in case.network.supply_kg_s.items() if v < 0}
    return ({n: 67.0 for n, v in case.network.supply_kg_s.items() if v > 0}, s,
            {a: 1.2 for a, k in case.network.arcs.items() if k.kind == "compressor"})


def test_gaslib40_state_grid_error():
    from tests.reference.gaslib40_state import PIPES

    ours, exact = [], []
    for L, D, k, q, p1, p2 in PIPES:
        A = math.pi * D**2 / 4
        C = float(dg.nikuradse_friction(D, k)) * 340.0**2 * q * abs(q) / (2 * D * A * A)
        n = max(1, math.ceil(L / 5000.0))
        p = p1 * 1e5
        for _ in range(n):
            p = 0.5 * (p + math.sqrt(p * p - 4 * L / n * C))
        ours.append(p / 1e5 - p2)
        exact.append(math.sqrt((p1 * 1e5) ** 2 - 2 * L * C) / 1e5 - p2)
    print(f"{len(PIPES)} pipes: max |dp| on their 5 km grid {max(map(abs, ours)):.1e} bar, "
          f"integrated exactly {max(map(abs, exact)):.2f} bar")
    assert max(map(abs, ours)) < 1e-5


def test_gaslib40_cyclic_day_is_sparse():
    case, tn = _gaslib(3)
    p, s, ratios = _boundary(case, 24)
    rows, _ = tn.jacobian_pattern(24)
    n, m = 24 * tn.size, 24 * tn.n_equations
    print(f"{n} unknowns, {m} equations, {len(rows)} nonzeros "
          f"({len(rows) / n / m:.2e} of dense)")
    assert len(rows) < 5 * n
    r = tn.solve_horizon(3600.0, 24, p, s, ratios)
    pack = tn.line_pack(r.x)
    print(f"cyclic day: residual {float(r.residual.max()):.1e}, "
          f"line pack {float(pack.min()) / 1e3:.0f}-{float(pack.max()) / 1e3:.0f} t")
    assert r.converged


def test_discretization_study():
    ref = None
    rows = []
    for nc, nt in ((12, 192), (3, 24), (3, 48), (6, 24), (6, 48)):
        case, tn = _gaslib(nc)
        r = tn.solve_horizon(DAY / nt, nt, *_boundary(case, nt))
        assert r.converged
        step = nt // 24
        P = np.asarray(r.x[step - 1::step, : tn.n_nodes])
        pack = np.asarray(tn.line_pack(r.x))[step - 1::step]
        if ref is None:
            ref = (P, pack)
            continue
        rows.append((nc, nt, nt * tn.size, np.abs(P - ref[0]).max(),
                     100 * (np.ptp(pack) / np.ptp(ref[1]) - 1)))
        print("%2d cells %3d steps %6d unknowns  max |dp| %.3f bar  pack swing %+.2f%%"
              % rows[-1])
