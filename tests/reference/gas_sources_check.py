"""Gas well deliverability (#555) and associated gas (#556), checked by hand.

    PYTHONPATH=src:. python -m pytest tests/reference/gas_sources_check.py -v -s

Wells:

1. ERCB (1975) / AER Directive 034, Example 3-1 (p. 3-18): q = C (pR^2 -
   pwf^2)^n with C = 0.00229 MMscf/d/psia^2n, n = 0.93, pR = 201 psia gives an
   absolute open flow of 44.0 MMscf/d; and refitting the three points the
   example keeps gives its n and C.
2. n = 1: the maximum rate is C (pR^2 - pwh^2) exactly.
3. The best rate through a network (wide-open well), and its AD gradient in
   p_res and C against central differences, steady (GasNetwork) and transient.
4. The NLP optimum equals the wide-open closure when nothing else binds.

Associated gas:

5. flex = 0 reproduces the fixed nomination: steady flowsheet, steady
   network, transient simulation and transient optimization.
6. With flex > 0 the optimum uses the band and never leaves it.
7. The gas rate behind EIA's Permian numbers for 2021: 4.7 million b/d at
   3,628 cf/b is 17.3 Bcf/d within the rounding of the oil rate (Today in Energy, id=67785).
"""

import jax
import jax.numpy as jnp
import numpy as np

import difflow_gas as dg
from difflow_gas.sources import PSI_TO_PA
from difflow_gas.verify import node_pressures_bar

jax.config.update("jax_enable_x64", True)

M = 18.0
MMSCFD = float(1e6 * 0.028316846592 * 14.65 * PSI_TO_PA * M / (8314.462618 * 288.706) / 86400)


def test_directive_034_example():
    w = dg.GasWellCluster.from_field_units(201.0, 0.00229, 0.93, M)
    aof = float(w.open_flow_potential) / MMSCFD
    pwf, q = np.array([196.0, 193.0, 190.0]), np.array([2.73, 4.44, 5.50])
    fit = dg.GasWellCluster.from_test(201 * PSI_TO_PA, pwf * PSI_TO_PA, q * MMSCFD)
    C = fit.params.C / MMSCFD * PSI_TO_PA ** (2 * fit.params.n)
    print(f"AOF {aof:.1f} (published 44.0) MMscf/d; refit n {fit.params.n:.2f} (0.93), "
          f"C {C:.5f} (0.00229), AOF {float(fit.open_flow_potential) / MMSCFD:.1f}")
    assert abs(aof - 44.0) < 0.2
    assert abs(fit.params.n - 0.93) < 0.03


def test_closed_form_n1():
    w = dg.GasWellCluster(120e5, 4e-13)
    for p in (0.0, 30e5, 90e5):
        assert abs(float(w.max_rate(p)) / (4e-13 * (120e5**2 - p**2)) - 1) < 1e-14
        assert abs(float(w.flowing_pressure(w.max_rate(p))) - max(p, 1.0)) < 1e-3 or p == 0


NET = {"arcs": {"g": ("well", "hub", "pipe"), "t": ("hub", "plant", "pipe")},
       "sup": {"well": 1.0, "plant": -1.0}}
GEO = {"g": dg.PipeGeometry(20e3, 0.3), "t": dg.PipeGeometry(30e3, 0.4)}


def _steady(p_res, C, n=0.85):
    beta = {a: float(dg.isothermal_pipe_beta(g.length, g.diameter, g.roughness, molar_mass_kg_kmol=M,
                                             z_factor=0.9))
            for a, g in GEO.items()}
    net = dg.GasNetwork(NET["arcs"], beta, NET["sup"])
    r = dg.solve_network(net, {"plant": 40.0}, {"well": dg.GasWellCluster(p_res, C, n).open_flow})
    return r["s"]["well"]


def _transient(p_res, C, n=0.85):
    net = dg.GasNetwork(NET["arcs"], {"g": 1.0, "t": 1.0}, NET["sup"])
    tn = dg.TransientGasNetwork(net, GEO, dg.IdealGasEOS(M, 0.9), n_cells=3)
    bc = dict(p_set={"plant": 40.0}, s_set={"well": dg.GasWellCluster(p_res, C, n).open_flow})
    x0 = tn.steady_state(**bc)
    r = tn.simulate(x0, 3600.0, 6, p_set={"plant": jnp.linspace(40.0, 60.0, 6)}, s_set=bc["s_set"])
    return tn.supply(x0, "well"), jnp.sum(tn.supply(r.x, "well"))


def test_gradients_of_the_best_rate():
    p0, C0 = 120e5, 6e-11
    s, st = float(_steady(p0, C0)), float(_transient(p0, C0)[0])
    print(f"steady network {s:.6f} kg/s, transient network at steady state {st:.6f}")
    assert abs(s / st - 1) < 1e-6
    for name, fn in (("steady", _steady), ("transient", lambda *a: _transient(*a)[1])):
        for k, x in enumerate((p0, C0)):
            args = [p0, C0]
            ad = float(jax.grad(fn, argnums=k)(*args))
            h = 1e-5 * x
            up, dn = list(args), list(args)
            up[k] += h
            dn[k] -= h
            fd = float(fn(*up) - fn(*dn)) / (2 * h)
            print(f"{name:9s} d rate/d {('p_res', 'C')[k]:5s} AD {ad:.6e} FD {fd:.6e}")
            assert abs(ad / fd - 1) < 1e-5


def test_nlp_reaches_the_wide_open_rate():
    net = dg.GasNetwork(NET["arcs"], {"g": 1.0, "t": 1.0}, NET["sup"])
    tn = dg.TransientGasNetwork(net, GEO, dg.IdealGasEOS(M, 0.9), n_cells=2)
    w = dg.GasWellCluster(120e5, 6e-11, 0.85, s_max=500.0)
    base = tn.solve_horizon(3600.0, 6, {"plant": 40.0}, {"well": 5.0})
    r, _, info = tn.optimize_horizon(lambda X, u: -jnp.mean(tn.supply(X, "well")), 3600.0, 6,
                                     {"p_plant": (40.0, 40.0)}, sources={"well": w}, guess=base.x)
    ref = float(_steady(120e5, 6e-11))
    got = np.asarray(tn.supply(r.x, "well"))
    print(f"NLP {got.round(5)} vs wide open {ref:.5f} kg/s, status {info['status']}")
    assert info["status"] == 0 and np.abs(got / ref - 1).max() < 1e-4


def test_flex_zero_is_the_nomination():
    beta = {a: float(dg.isothermal_pipe_beta(g.length, g.diameter, g.roughness, molar_mass_kg_kmol=M,
                                             z_factor=0.9)) for a, g in GEO.items()}
    src = dg.AssociatedGasSource(25.0)
    net = dg.GasNetwork(NET["arcs"], beta, {"well": 25.0, "plant": -25.0})
    fixed = dg.solve_network(net, {"plant": 40.0})
    got = dg.solve_network(net, {"plant": 40.0}, {"well": src.rate()})
    fs, dec = dg.build_network_flowsheet(net, root="well", p_slack_pa=float(got["p"]["well"]) * 1e5)
    p_fs = node_pressures_bar(fs.solve(tol=1e-10), dec)["plant"]
    tn = dg.TransientGasNetwork(net, GEO, dg.IdealGasEOS(M, 0.9), n_cells=3)
    prof = 25.0 + 5.0 * np.sin(2 * np.pi * np.arange(6) / 6)
    p_src = dg.AssociatedGasSource(prof)
    cyc = tn.solve_horizon(3600.0, 6, {"plant": 40.0}, {"well": prof})
    opt, _, info = tn.optimize_horizon(lambda X, u: -jnp.mean(tn.supply(X, "well")) / 25, 3600.0, 6,
                                       {"p_plant": (40.0, 40.0)}, sources={"well": p_src}, guess=cyc.x)
    d = float(jnp.max(jnp.abs(opt.x - cyc.x)))
    print(f"steady p_well {float(got['p']['well']):.9f} vs nomination {float(fixed['p']['well']):.9f}"
          f"; plant from the flowsheet {p_fs:.9f} (40); transient optimum - simulation {d:.1e}")
    assert float(abs(got["p"]["well"] - fixed["p"]["well"])) < 1e-12
    assert abs(p_fs - 40.0) < 1e-5
    assert info["status"] == 0 and d < 1e-4

    flex = dg.AssociatedGasSource(prof, flex=0.1)
    opt, _, info = tn.optimize_horizon(lambda X, u: -jnp.mean(tn.supply(X, "well")) / 25, 3600.0, 6,
                                       {"p_plant": (40.0, 40.0)}, sources={"well": flex}, guess=cyc.x)
    np.testing.assert_allclose(tn.supply(opt.x, "well"), 1.1 * prof, rtol=1e-6)


def test_eia_permian_2021():
    src = dg.AssociatedGasSource.from_oil_rate(4.7e6, 3628.0, 18.0)
    rho = 14.73 * PSI_TO_PA * 18.0 / (8314.462618 * 288.706)
    bcfd = float(src.params.plan) * 86400 / rho / 0.028316846592 / 1e9
    print(f"{bcfd:.2f} Bcf/d (EIA: 17.3)")
    assert abs(bcfd - 17.3) < 0.3
