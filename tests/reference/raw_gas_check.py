"""Raw gas pipes and networks (#557, #558) against exact and published results.

    PYTHONPATH=src:. python -m pytest tests/reference/raw_gas_check.py -v -s

1. One component and no liquid: the dry-gas network's states, steady and
   transient, to round-off.
2. A closed looped network (nothing in or out) relaxing from uneven pressure
   and composition conserves every component.
3. Advection: a tagged gas with the carrier's properties moves at the flow
   velocity exactly (its mass in the pipe is m t), its front arrives after the
   residence time, and its width is the numerical dispersion
   u dx/2 + u^2 dt/2.
4. Peng-Robinson density with k_ij = 0 against GERG-2008 (values from
   CoolProp 7, mixture model of Kunz and Wagner) for a rich raw gas.
5. The stratified-flow holdup against an independent solution of Taitel and
   Dukler's dimensionless equation, and how far the no-slip holdup is below it.
6. Gradients through a transient with a flow reversal.
7. The mixing header: two streams by hand; a line that reverses drops out of
   the mixture with a continuous composition and gradient; and every node of a
   solved network is such a header.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

import difflow_gas as dg
from difflow.database import get_critical_props

jax.config.update("jax_enable_x64", True)

GEO = dg.PipeGeometry(50e3, 0.6)
MIX = dg.RawGasMixture(["methane", "ethane", "propane"], {"condensate": 720.0, "water": 1000.0})
LEAN = {"methane": 0.85, "ethane": 0.09, "propane": 0.03, "condensate": 0.02, "water": 0.01}
RICH = {"methane": 0.62, "ethane": 0.22, "propane": 0.13, "condensate": 0.02, "water": 0.01}


class OneGas:
    """The mixture's own equation of state, handed to the dry-gas network."""

    def __init__(self, mix):
        self.mix = mix

    def __call__(self, p, T):
        return self.mix.density(p, T, jnp.ones(1))

    def pressure(self, rho, T):
        return self.mix.pressure(rho[..., None], T)


def test_single_component_is_the_dry_network():
    mix = dg.RawGasMixture(["methane"])
    raw = dg.RawGasPipe(GEO, mix, {"methane": 1.0}, n_cells=6)
    dry = dg.TransientGasPipe(GEO, OneGas(mix), n_cells=6)
    m_out = 50 + 20 * np.sin(2 * np.pi * np.arange(12) / 12)
    out = [p.run(p.steady(p_in=60e5, m_out=50.0), 1800.0, 12, p_in=60e5, m_out=m_out).x
           for p in (raw, dry)]
    d = float(jnp.max(jnp.abs(out[0] - out[1])))
    print(f"largest difference of any state: {d:.1e}")
    assert raw.names[:2] == dry.names[:2] and d < 1e-9


def test_closed_network_conserves_components():
    net = dg.GasNetwork({"a": ("1", "2", "pipe"), "b": ("2", "3", "pipe"), "c": ("1", "3", "pipe")},
                        dict.fromkeys("abc", 1.0), {"1": 0.0})
    geo = {k: dg.PipeGeometry(20e3, d) for k, d in zip("abc", (0.5, 0.4, 0.3))}
    rn = dg.RawGasNetwork(net, geo, MIX, {"1": LEAN}, n_cells=4)
    r = np.zeros((rn.n_cells, rn.nk))
    for a, w, p in (("a", LEAN, 70e5), ("b", RICH, 40e5), ("c", RICH, 55e5)):
        wv = MIX.fractions(w)
        c0 = rn._cell_off[a]
        r[c0: c0 + 4] = MIX.density(p, rn.T, wv) * wv
    x0 = rn.initial_guess(55.0).at[rn.slices["rho"]].set(r.ravel())
    res = rn.simulate(x0, 60.0, 60, s_set={"1": 0.0})
    a, b = rn.component_line_pack(x0), rn.component_line_pack(res.x)
    drift = float(jnp.max(jnp.abs(b - a) / a))
    move = float(jnp.max(jnp.abs(rn.flow(res.x, "a"))))
    print(f"converged {bool(res.converged)}, peak flow {move:.0f} kg/s, worst component drift {drift:.1e}")
    assert res.converged and move > 10 and drift < 1e-9


def test_front_travels_at_the_flow_velocity():
    ch4 = get_critical_props("methane")
    mix = dg.RawGasMixture({"plain": ch4, "tagged": ch4})
    m, dt = 60.0, 120.0
    for nc in (20, 40, 80):
        pipe = dg.RawGasPipe(GEO, mix, {"plain": 1.0}, n_cells=nc)
        x0 = pipe.steady(p_in=60e5, m_out=m)
        tag = pipe.with_feeds({"in": {"tagged": 1.0}})
        pack = float(pipe.line_pack(x0))
        tau = pack / m
        nt = int(1.8 * tau / dt)
        res = tag.run(x0, dt, nt, p_in=60e5, m_out=m)
        w = np.asarray(tag.composition(res.x, "out")["tagged"])
        t = np.asarray(res.t)
        early = nt // 15  # before the smeared front reaches the outlet
        inside = float(tag.component_line_pack(res.x[early])[1]) / (m * t[early])
        t50 = np.interp(0.5, w, t)
        dw = np.diff(np.concatenate([[0.0], w]))
        mean = np.sum(dw * t)
        sd = np.sqrt(np.sum(dw * (t - mean) ** 2))
        rho = pack / (GEO.length * np.pi * GEO.diameter**2 / 4)
        u = m / rho / (np.pi * GEO.diameter**2 / 4)
        D = u * GEO.length / nc / 2 + u * u * dt / 2
        print(f"{nc:3d} cells: tagged mass / (m t) = {inside:.9f}; mean arrival / residence "
              f"{mean / tau:.4f}, half-height {t50 / tau:.4f}; width {sd / tau:.4f} "
              f"(dispersion formula {np.sqrt(2 * D * GEO.length / u**3) / tau:.4f})")
        assert abs(inside - 1) < 1e-7 and abs(mean / tau - 1) < 0.03
    assert abs(t50 / tau - 1) < 0.01


def test_density_against_gerg_2008():
    mole = {"methane": 62.7, "ethane": 21.4, "propane": 11.4, "n_butane": 1.2, "carbon_dioxide": 0.9}
    w, _ = dg.mass_fractions(mole)
    mix = dg.RawGasMixture(list(w))
    for p, ref in ((40e5, 44.6516945564797), (60e5, 75.03208560432947), (80e5, 112.67505450133822)):
        rho = float(mix.density(p, 300.0, mix.fractions(w)))
        back = float(mix.pressure(rho * mix.fractions(w), 300.0))
        print(f"{p / 1e5:.0f} bar: {rho:.2f} kg/m3, GERG-2008 {ref:.2f} ({rho / ref - 1:+.1%})")
        assert abs(rho / ref - 1) < 0.05 and abs(back / p - 1) < 1e-10


def _taitel_dukler(X2, n=0.2):
    """h/D from X^2 F_L(h) = F_G(h), Taitel and Dukler (1976) Eq. 7 at Y = 0."""
    def f(h):
        c = 2 * h - 1
        AL = 0.25 * (np.pi - np.arccos(c) + c * np.sqrt(1 - c * c))
        AG = 0.25 * (np.arccos(c) - c * np.sqrt(1 - c * c))
        SL, SG, Si = np.pi - np.arccos(c), np.arccos(c), np.sqrt(1 - c * c)
        A = np.pi / 4
        uL, uG, DL, DG = A / AL, A / AG, 4 * AL / SL, 4 * AG / (SG + Si)
        return (X2 * (uL * DL) ** -n * uL**2 * SL / AL
                - (uG * DG) ** -n * uG**2 * (SG / AG + Si / AL + Si / AG)), AL / A
    h = brentq(lambda h: f(h)[0], 1e-6, 1 - 1e-6, xtol=1e-14)
    return f(h)[1]


def test_slip():
    D, rl, rg, ml, mg = 0.5, 720.0, 55.0, 5e-4, 1.2e-5
    fr = lambda r, v, mu: 0.046 * (r * v * D / mu) ** -0.2  # noqa: E731
    print("lambda   v_m   no-slip  stratified  Beggs-Brill |  dp/dx homogeneous / stratified")
    for lam in (0.001, 0.005, 0.01, 0.02):
        for vm in (3.0, 6.0, 12.0):
            vl, vg = lam * vm, (1 - lam) * vm
            H, dp = (float(v) for v in dg.stratified_holdup(vl, vg, rl, rg, D, ml, mg))
            X2 = fr(rl, vl, ml) * rl * vl**2 / (fr(rg, vg, mg) * rg * vg**2)
            ref = _taitel_dukler(X2)
            rm = lam * rl + (1 - lam) * rg
            hom = fr(rm, vm, mg) * 2 * rm * vm**2 / D
            print(f"{lam:6.3f} {vm:5.0f} {lam:9.4f} {H:11.4f} {float(dg.beggs_brill_holdup(vl, vg, D)):12.4f}"
                  f" | {hom / dp:8.2f}")
            assert abs(H / ref - 1) < 1e-6 and H > lam


def test_gradient_through_reversal():
    mix = dg.RawGasMixture(["methane", "ethane"], {"water": 1000.0})
    w = {"methane": 0.8, "ethane": 0.19, "water": 0.01}
    pipe = dg.RawGasPipe(dg.PipeGeometry(20e3, 0.5), mix, w,
                         {"methane": 0.6, "ethane": 0.4}, n_cells=4)
    x0 = pipe.steady(p_in=60e5, m_out=40.0)

    def f(a):
        r = pipe.run(x0, 600.0, 6, p_in=60e5, m_out=jnp.array([40, 10, -a, -a, a, 40.0]))
        return pipe.composition(r.x, "in")["ethane"][3] + 0.1 * pipe.composition(r.x, "out")["ethane"][5]

    ad, h = float(jax.grad(f)(30.0)), 1e-3
    fd = float(f(30.0 + h) - f(30.0 - h)) / (2 * h)
    print(f"AD {ad:.9f}, central difference {fd:.9f}")
    assert abs(ad / fd - 1) < 1e-5


def test_header_by_hand_and_through_reversal():
    h = dg.MixingHeader()
    w = np.array([[0.90, 0.08, 0.02], [0.60, 0.35, 0.05], [0.10, 0.10, 0.80]])
    got = h.mix(jnp.array([30.0, 10.0]), w[:2])
    np.testing.assert_allclose(got, [0.825, 0.1475, 0.0275], atol=1e-8)
    # line 3 goes from feeding the header to drawing from it
    f = lambda m: h.mix(jnp.array([30.0, 10.0, m]), w)[2]  # noqa: E731
    m = np.linspace(-1e-3, 1e-3, 2001)
    v, g = jax.vmap(jax.value_and_grad(f))(m)
    jump_v, jump_g = np.abs(np.diff(v)).max(), np.abs(np.diff(g)).max() / float(g.max())
    print(f"across the reversal: largest step in w {jump_v:.1e}, in dw/dm {jump_g:.1e} of its range; "
          f"slope {float(f(-1.0) - f(-2.0)):.1e} when drawing, "
          f"{float(jax.grad(f)(1.0)):.5f} when feeding (by hand {(0.8 - f(1.0)) / 41:.5f})")
    assert jump_g < 0.01 and abs(float(f(-1.0)) - 0.0275) < 1e-7
    fd = np.gradient(np.asarray(v), m)
    np.testing.assert_allclose(fd[5:-5], g[5:-5], atol=1e-3 * float(g.max()))


def test_network_nodes_are_headers():
    net = dg.GasNetwork({"a": ("1", "hub", "pipe"), "b": ("2", "hub", "pipe"), "c": ("hub", "3", "pipe"),
                         "d": ("hub", "4", "pipe")}, dict.fromkeys("abcd", 1.0),
                        {"1": 1.0, "2": 1.0, "3": -2.0, "4": 0.0})
    rn = dg.RawGasNetwork(net, dict.fromkeys("abcd", dg.PipeGeometry(20e3, 0.4)), MIX,
                          {"1": LEAN, "2": RICH, "4": {"methane": 1.0}}, n_cells=3)
    h = dg.MixingHeader()
    for s4 in (-8.0, 8.0):
        x = rn.steady_state({"3": 45.0}, {"1": 20.0, "2": 10.0, "4": s4})
        ends = jnp.stack([rn.flow(x, "a")[1], rn.flow(x, "b")[1], -rn.flow(x, "c")[0], -rn.flow(x, "d")[0]])
        far = jnp.stack([rn.cell_composition(x, a)[i] for a, i in zip("abcd", (-1, -1, 0, 0))])
        got = jnp.array(list(rn.composition(x, "hub").values()))
        by_hand = (20 * MIX.fractions(LEAN) + 10 * MIX.fractions(RICH)
                   + max(s4, 0) * MIX.fractions({"methane": 1.0})) / (30 + max(s4, 0))
        d1, d2 = (float(jnp.abs(got - v).max()) for v in (h.mix(ends, far), by_hand))
        print(f"line d at {s4:+.0f} kg/s: network node - header {d1:.1e}, - hand calculation {d2:.1e}")
        assert d1 < 1e-8 and d2 < 1e-7
