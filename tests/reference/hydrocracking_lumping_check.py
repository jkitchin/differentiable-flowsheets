"""The continuous-lumping kinetics against a published bench test; not part of the suite.

Run from the repository root::

    python tests/reference/hydrocracking_lumping_check.py

Data: Ayafor, C. (2018), "Dynamic Modeling and Advanced Control of a
Refinery Hydrocracker Process", M.S. thesis, West Virginia University,
https://researchrepository.wvu.edu/etd/7157 -- Table 1 (p. 23): the feed
and product of a bench-scale hydrocracking test on Maya crude (API 21) at
400 C, 8.3 MPa, LHSV 0.5 1/h and H2/oil 5000 ft3/bbl, in 42 lumps by
initial boiling point (the data are Elizalde & Ancheyta's; the table's
columns are headed "cumulative" but hold each lump's weight fraction, and
each sums to 1). Ayafor fits the five continuous-lumping parameters at each
temperature (his Fig. 3.5); at 400 C (673 K) the plots read, approximately,
alpha 0.26, a0 1.33, a1 22.5 (his convention, inside the square), delta
3.4e-5 and ln k_max -0.6 (k_max in 1/h).

What this checks is our IMPLEMENTATION of the continuous-lumping forms --
``kinetics.continuous_distribution`` (the yield distribution p(k, K), the
species density, the bin integration) and the reactivity law -- by putting
it in Ayafor's isothermal plug-flow model (his Eq. 3.1, first order,
residence time 1/LHSV), with (1) his parameters as read off the plots
(a1 squared into our convention) and (2) the same parameters through
the module's PREVIOUS species density. If our forms match his, (1) should
land near the measured product and (2) should not. A five-parameter refit
was tried and is not kept: it is ill-posed on one test (a1 runs to 1e9,
i.e. a flat p(k, K), at the same residual), so it says nothing about the
forms. It does not exercise the unit
(H2, heat, inhibition, the hydrotreating network).

Lump boiling points: each lump runs from its IBP to the next lump's (the
last to the 704 C FBP); its representative TBP is the middle. theta is
normalized on the lowest IBP (-161.55 C) and the FBP, in kelvin (his
Eq. 2.3).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm

from difflow_refinery.hydrocracking.kinetics import continuous_distribution

jax.config.update("jax_enable_x64", True)

# Ayafor (2018) Table 1: lump IBP (C), feed and product weight fractions
IBP = [-161.55, -88.55, -59.65, -42.05, -0.45, 38, 52, 66, 79, 93, 107, 121, 135, 149, 163, 177, 191, 204,
       218, 232, 246, 260, 274, 288, 302, 316, 329, 343, 357, 371, 385, 399, 413, 427, 454, 482, 510, 538,
       566, 593, 621, 649]
FEED = [0, 0, 0, 0, 0, 0.0082, 0.0057, 0.006, 0.0065, 0.0069, 0.0075, 0.0083, 0.0097, 0.0125, 0.0157, 0.0161,
        0.0166, 0.0183, 0.019, 0.0202, 0.021, 0.0216, 0.0221, 0.0215, 0.0211, 0.0206, 0.02, 0.0199, 0.02,
        0.0201, 0.0205, 0.0209, 0.021, 0.0416, 0.0399, 0.0382, 0.0382, 0.0419, 0.0444, 0.0484, 0.0553, 0.2042]
PRODUCT = [0.0012, 0.0014, 0.0165, 0.0027, 0.0004, 0.0074, 0.002, 0.0026, 0.0038, 0.0051, 0.0191, 0.0149,
           0.0122, 0.0153, 0.0174, 0.0204, 0.0244, 0.0255, 0.0273, 0.0286, 0.0275, 0.0254, 0.0252, 0.025,
           0.0269, 0.0289, 0.0269, 0.0258, 0.0249, 0.0246, 0.025, 0.0254, 0.027, 0.0489, 0.0438, 0.0422,
           0.0412, 0.0409, 0.0406, 0.0404, 0.0404, 0.0748]
FBP = 704.0
# Table 1's commercial products: last lump index (1-based) of each
CLASSES = [("gases", 5), ("gasoline", 10), ("kerosene", 16), ("diesel", 23), ("fuel oil", 30), ("residue", 42)]
TAU = 1.0 / 0.5                    # h (LHSV 0.5 1/h)
AYAFOR_673 = dict(alpha=0.26, a0=1.33, a1_his=22.5, delta=3.4e-5, ln_kmax=-0.6)


def grid():
    edges = np.asarray(IBP + [FBP]) + 273.15
    lo, hi = edges[0], edges[-1]
    th = lambda T: (T - lo) / (hi - lo)
    t_lo, t_hi = th(edges[:-1]), th(edges[1:])
    return jnp.asarray(0.5 * (t_lo + t_hi)), jnp.asarray(t_lo), jnp.asarray(t_hi)


def product(alpha, a0, a1, delta, k_max, tau=TAU):
    """Weight fractions after ``tau`` hours of first-order continuous-lumping cracking (exact, matrix exponential)."""
    th_i, th_lo, th_hi = grid()
    # a parent cracks only into lighter lumps; the lightest lumps have nothing lighter to make and do not crack
    W = continuous_distribution(th_i, th_lo, th_hi, th_lo[0], alpha, a0, a1, delta)[:, 1:]   # (n, n): parent -> lump
    W = jnp.nan_to_num(W)          # the lightest lump has no lighter bin: its row is 0/0 (and it does not crack)
    k = k_max * th_i ** (1.0 / alpha)
    k = jnp.where(jnp.arange(th_i.size) == 0, 0.0, k)
    A = -jnp.diag(k) + (W * k[:, None]).T          # dC/dtau = A C, mass basis
    return expm(A * tau) @ jnp.asarray(FEED, dtype=float)


def classes(w):
    out, start = {}, 0
    for name, last in CLASSES:
        out[name] = float(np.sum(np.asarray(w)[start:last]))
        start = last
    return out


def report(tag, w):
    exp = np.asarray(PRODUCT)
    w = np.asarray(w)
    cum_err = np.max(np.abs(np.cumsum(w) - np.cumsum(exp)))
    print(f"\n{tag}: mass {w.sum():.6f}; max |cumulative error| {cum_err:.4f}")
    cm, ce, cf = classes(w), classes(exp), classes(FEED)
    print(f"   {'class':10s} {'feed':>7s} {'measured':>9s} {'model':>7s}")
    for n in cm:
        print(f"   {n:10s} {cf[n]:7.4f} {ce[n]:9.4f} {cm[n]:7.4f}")
    return cum_err


def main():
    print(f"Ayafor (2018) Table 1: feed sums to {sum(FEED):.4f}, product to {sum(PRODUCT):.4f}")
    p = AYAFOR_673
    ours = dict(alpha=p["alpha"], a0=p["a0"], a1=p["a1_his"] ** 2, delta=p["delta"], k_max=np.exp(p["ln_kmax"]))
    print("Ayafor's 400 C parameters (read from his Fig. 3.5; a1 squared into our convention):",
          {k: round(float(v), 6) for k, v in ours.items()})
    e1 = report("(1) his parameters, our implementation", product(**ours))
    # the species density the module used before the Ayafor correction, theta^(1/alpha^2 - 1)
    from difflow_refinery.hydrocracking import kinetics as K
    keep = K.species_density
    K.species_density = lambda t, a: jnp.asarray(t, dtype=float) ** (1.0 / a ** 2 - 1.0)
    try:
        e2 = report("(2) the same, with the OLD species density theta^(1/alpha^2 - 1)", product(**ours))
    finally:
        K.species_density = keep
    for f in (0.8, 1.25):          # how much the plot reading of k_max matters
        report(f"(3) as (1), k_max x {f}", product(**{**ours, "k_max": ours["k_max"] * f}))
    w0 = np.asarray(FEED)
    report("(0) no cracking (the feed itself)", w0)
    return e1, e2


if __name__ == "__main__":
    main()
