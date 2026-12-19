"""Series hydrocracker timings quoted in docs/unit-operations-refinery.md (run from the repository root, one mode per process).

Usage: PYTHONPATH=src python tests/reference/hydrocracker_timing_check.py once|uco|grad
"""
import dataclasses, resource, sys, time, warnings
sys.path.insert(0, "tests/reference")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import difflow_refinery as dr
from difflow_refinery.hydrocracking.unit import Hydrocracker, HydrocrackerParams
from difflow_refinery.hydrotreating.feed import select_cuts, straight_run_cut
from dynamic_hydrocracker_checks import TBP_PCT, TBP_C, VGO

a = dr.Assay(TBP_PCT, jnp.asarray([t + 273.15 for t in TBP_C]), sg=0.86,
             light_ends={"propane": 0.5, "n_butane": 1.0, "n_pentane": 1.5},
             heavy_end=dr.HeavyEnd(), sulfur_wt=1.8, nitrogen_wppm=1500.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    char = dr.characterize(a, composition=True)
feed = straight_run_cut(char, rate=50.0, cuts=select_cuts(char, *VGO))
mode = sys.argv[1]
mem = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
p = HydrocrackerParams(uco_recycle=0.5) if mode == "uco" else HydrocrackerParams()
t = time.time(); unit = Hydrocracker(char, feed, p); r = unit.solve(feed); r.outputs["conversion.per_pass"].block_until_ready()
print(f"{mode}: build+compile+first solve {time.time() - t:.1f} s, peak {mem():.1f} GB", flush=True)
for i in range(2):
    t = time.time(); r = unit.solve(feed); r.outputs["conversion.per_pass"].block_until_ready()
    print(f"{mode}: re-solve {time.time() - t:.2f} s", flush=True)
if mode == "grad":
    p0 = unit.params
    f = lambda T: unit.solve(feed, params=dataclasses.replace(p0, T_crack=T), warn=False).outputs["conversion.per_pass"]
    t = time.time(); g = jax.grad(f)(jnp.asarray(p0.T_crack)); g.block_until_ready()
    print(f"grad d(per-pass)/d(T_crack) = {float(g):.5e} /K in {time.time() - t:.1f} s, process peak {mem():.1f} GB", flush=True)
