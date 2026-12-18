"""Why stage 2 of the two-stage hydrocracker is so steep in ``T_stage2``; not part of the suite.

Run from the repository root (about 35 minutes)::

    python tests/reference/two_stage_stage2_sensitivity_check.py

At the defaults (shared loop), stage 2 inlets of 355/360/365 C give 13/67/96 %
conversion per pass, though 5 K is only ~22 % in the rate constant. The script
separates the amplifiers:

A. one pass through stage 2's beds with the feed held at the converged 360 C
   recycle, adiabatic and isothermal (``bed_derivatives``' dT zeroed): the
   bed heat feedback within a pass;
B. one pass at 360 C with the recycle rate of the 355/365 C solutions, and
   with their recycle composition at the 360 C rate: throughput vs composition;
C. a reduced recycle loop, ``Hr = r_eff (H1 + (1 - x(Hr, T)) Hr)``, closed on
   the per-pass curve of A/B (r_eff from the 360 C solve): throughput feedback
   with and without the bed heat.

Recorded (2026-12-18): A gives 42/49/56 % isothermal and 56/67/79 % adiabatic;
B gives 15 % at the 355 C rate and 90 % at the 365 C rate, and 68/67 % for the
other compositions at the default rate; C gives 13/21/37 % isothermal and
19/67/96 % adiabatic against the full model's 13/67/96 %. The recycle
throughput feedback dominates, the bed heat roughly doubles it, composition
does nothing. Uses private hooks (``_solve_loops``, ``_crack_beds``).
"""

import sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
sys.path.insert(0, "tests/reference")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from two_stage_hydrocracker_check import case
from difflow_refinery.hydrocracking import TwoStageHydrocracker, TwoStageHydrocrackerParams
from difflow_refinery.hydrocracking.fractionator import cut_shares
import difflow_refinery.hydroprocessing.reactor as R

char, feed = case()
u = TwoStageHydrocracker(char, feed, TwoStageHydrocrackerParams())
lay = u.layout
th0 = u.theta(feed)
comps = u._comps(th0)
cst = u._crack_state(th0)
n0 = th0["num"]
above = cut_shares(th0["cut"]["Tb"], jnp.stack([n0["cut_points"][k] for k in range(4)]), n0["cut_width"])[:, -1]
heavy = lambda f: jnp.sum(f.cut_mass(lay) * above)
ng = lay.n_gas

def with_T(T):
    return dict(th0, num=dict(th0["num"], T_stage2=jnp.asarray(T)))

@jax.jit
def loops(th):
    o = u._solve_loops(th, comps, cst, jnp.asarray(0.0))
    rx3 = o["rx3"]
    return dict(uco=o["uco_in"], gas=o["gas"], T_gas=o["tear"].value[ng], first2=o["first2"],
                s2_in=o["stage2_in"], H1=heavy(o["rx2"].outlet), Hr=heavy(o["uco_in"]), H3=heavy(rx3.outlet),
                Hfeed=heavy(th["oil"]), T_in=jnp.stack([b.T_in for b in rx3.beds]),
                T_out=jnp.stack([b.T_out for b in rx3.beds]), quench=rx3.quench, steps=o["uco_sol"].steps,
                W=jnp.stack(o["W_s2"]), wabt=rx3.wabt)

res = {}
for T in (633.15, 628.15, 638.15):
    if T in res:
        continue
    t = time.time()
    r = jax.device_get(loops(with_T(T)))
    res[T] = r
    x = 1 - r["H3"] / r["Hr"]
    print(f"FULL T2 {T-273.15:.0f} C: per-pass {100*x:.1f} %, recycle heavy/fresh heavy {r['Hr']/r['Hfeed']:.2f}, "
          f"stage1 unconverted {r['H1']/r['Hfeed']:.3f}, bed dT {[round(float(v),1) for v in r['T_out']-r['T_in']]}, "
          f"WABT {float(r['wabt'])-273.15:.1f} C, steps {int(r['steps'])} ({time.time()-t:.0f} s)", flush=True)

# ---- stage 2 beds alone, feed held fixed -------------------------------------------
P = n0["P"]
cst2 = cst[1]

def beds(uco, gas, T_gas, first2, T_in, scale):
    s2_in = uco.scale(scale) + gas.scale(first2)
    rx = u._crack_beds(s2_in, gas, T_in, T_gas, P, list(base["W"]), comps, cst2,
                       kinetics=u.kinetics2, reactor=u.stage2_reactor)
    return 1 - heavy(rx.outlet) / heavy(uco.scale(scale)), jnp.stack([b.T_out - b.T_in for b in rx.beds])

base = res[633.15]
adi = jax.jit(beds)
orig = R.bed_derivatives
def iso_deriv(*a, **k):
    dF, dT = orig(*a, **k)
    return dF, 0.0 * dT
def beds_iso(*a):
    R.bed_derivatives = iso_deriv
    try:
        return beds(*a)
    finally:
        R.bed_derivatives = orig
iso = jax.jit(beds_iso)

def run(f, r, T, s=1.0):
    x, dT = f(r["uco"], base["gas"], base["T_gas"], base["first2"], jnp.asarray(T), jnp.asarray(s))
    return float(x), [round(float(v), 1) for v in dT]

print("\nA. one pass, feed = converged 360 C recycle, inlet T varied", flush=True)
for T in (628.15, 633.15, 638.15):
    xa, dTa = run(adi, base, T)
    xi, _ = run(iso, base, T)
    print(f"   T_in {T-273.15:.0f} C: adiabatic {100*xa:.1f} % (bed dT {dTa}), isothermal {100*xi:.1f} %", flush=True)

print("\nB. one pass at 360 C: feed rate and composition", flush=True)
for Tsrc in (628.15, 638.15):
    r = res[Tsrc]
    ratio = r["Hr"] / base["Hr"]
    xa, dTa = run(adi, base, 633.15, ratio)
    xi, _ = run(iso, base, 633.15, ratio)
    print(f"   base recycle x{ratio:.2f} (the {Tsrc-273.15:.0f} C rate): adiabatic {100*xa:.1f} % (dT {dTa}), isothermal {100*xi:.1f} %", flush=True)
    xa, dTa = run(adi, r, 633.15, 1 / ratio)
    xi, _ = run(iso, r, 633.15, 1 / ratio)
    print(f"   {Tsrc-273.15:.0f} C recycle at the base rate: adiabatic {100*xa:.1f} % (dT {dTa}), isothermal {100*xi:.1f} %", flush=True)

print("\nC. reduced recycle loop", flush=True)
for T, r in sorted(res.items()):
    print(f"T {T-273.15:.0f} C: effective recycle fraction Hr/(H1+H3) = {float(r['Hr']/(r['H1']+r['H3'])):.4f}")
r_eff = float(base["Hr"] / (base["H1"] + base["H3"]))
adi_c = jax.jit(lambda uco, T, s: beds(uco, base["gas"], base["T_gas"], base["first2"], T, s)[0])
iso_c = jax.jit(lambda uco, T, s: beds_iso(uco, base["gas"], base["T_gas"], base["first2"], T, s)[0])
adi, iso = adi_c, iso_c
scales = np.geomspace(0.4, 8.0, 41)
print(f"\nreduced loop with r_eff {r_eff:.4f}: Hr = r_eff (H1 + (1 - x(Hr, T)) Hr), x from the 360 C recycle composition")
for T in (628.15, 633.15, 638.15):
    H1 = float(res[T]["H1"])
    for kind, f in (("adiabatic", adi), ("isothermal", iso)):
        xs = np.array([float(f(base["uco"], jnp.asarray(T), jnp.asarray(s))) for s in scales])
        Hr = scales * float(base["Hr"])
        g = Hr - r_eff * (H1 + (1 - xs) * Hr)
        i = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
        out = []
        for j in i:
            a = g[j] / (g[j] - g[j + 1])
            out.append((scales[j] * (scales[j + 1] / scales[j]) ** a, xs[j] + a * (xs[j + 1] - xs[j])))
        full = res[T]
        print(f"  {T-273.15:.0f} C {kind:10s}: " + ("; ".join(f"per pass {100*x:.1f} %, recycle x{s:.2f}" for s, x in out) or "no root")
              + f"   [full model {100*(1-float(full['H3']/full['Hr'])):.1f} %, x{float(full['Hr']/base['Hr']):.2f}]", flush=True)
# loop gain at the default point
x0 = 1 - float(base["H3"] / base["Hr"])
print(f"\nloop gain at 360 C: r_eff (1 - x) = {r_eff*(1-x0):.3f}; recycle amplification 1/(1 - gain) = {1/(1-r_eff*(1-x0)):.2f}")
