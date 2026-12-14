"""Two-stage hydrocracker: input validation and one pass of each gas-loop layout.

The whole-unit solve compiles for minutes (as for the series-flow unit), so it
is not run here: one pass round the gas loop (one pretreat bed) covers the
stage 2 path and both loop layouts. The full solve and its gradient are checked
by hand in ``tests/reference/two_stage_hydrocracker_check.py``.
"""

from __future__ import annotations

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import difflow_refinery as dr
from difflow_refinery.hydrocracking import HCKineticParams, HydrocrackerParams
from difflow_refinery.hydrocracking.two_stage import TwoStageHydrocracker, TwoStageHydrocrackerParams
from difflow_refinery.hydrotreating.feed import select_cuts, straight_run_cut

jax.config.update("jax_enable_x64", True)

TBP_PCT = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
TBP_A = [60, 95, 150, 205, 260, 315, 370, 430, 500, 600, 680]
VGO_RANGE = (370 + 273.15, 560 + 273.15)
# one pretreat bed keeps the compile short; the cracking stages keep their default beds
# (a scan, so no dearer to compile): all the cracking catalyst in one unquenched bed runs away
SMALL = dict(pretreat_beds=(1.0,), quench_pretreat=())


@pytest.fixture(scope="module")
def char_feed():
    a = dr.Assay(TBP_PCT, jnp.asarray([t + 273.15 for t in TBP_A]), sg=0.86,
                 heavy_end=dr.HeavyEnd(), sulfur_wt=1.8, nitrogen_wppm=1500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        char = dr.characterize(a, composition=True)
    return char, straight_run_cut(char, rate=50.0, cuts=select_cuts(char, *VGO_RANGE))


@pytest.mark.parametrize("params, err", [
    (HydrocrackerParams(), TypeError),
    (TwoStageHydrocrackerParams(gas_loop="parallel"), ValueError),
    (TwoStageHydrocrackerParams(uco_recycle=0.0), ValueError),
    (TwoStageHydrocrackerParams(quench_crack=(0.1,) * 4), ValueError),
    (TwoStageHydrocrackerParams(P_stage2=120e5), ValueError),
    (TwoStageHydrocrackerParams(stage2_beds=()), ValueError),
])
def test_construction_rejects(params, err):
    # validation runs before the characterization is touched
    with pytest.raises(err):
        TwoStageHydrocracker(None, None, params)


@pytest.mark.parametrize("change", [
    dict(gas_loop="separate"),
    dict(stage2_beds=(0.5, 0.5)),
    dict(stage2_kinetics=HCKineticParams(scheme="discrete")),
    dict(stage2_kinetics=HCKineticParams(hdt=None)),
])
def test_solve_rejects_shape_changes(char_feed, change):
    char, feed = char_feed
    unit = TwoStageHydrocracker(char, feed, TwoStageHydrocrackerParams())
    with pytest.raises(ValueError):
        unit.solve(feed, params=dataclasses.replace(unit.params, **change), warn=False)


def test_solve_rejects_p_stage2_change(char_feed):
    char, feed = char_feed
    unit = TwoStageHydrocracker(char, feed, TwoStageHydrocrackerParams(gas_loop="separate"))
    with pytest.raises(ValueError):
        unit.solve(feed, params=dataclasses.replace(unit.params, P_stage2=120e5), warn=False)


@pytest.mark.parametrize("loop", ["shared", "separate"])
def test_one_gas_loop_pass(char_feed, loop):
    char, feed = char_feed
    unit = TwoStageHydrocracker(char, feed, TwoStageHydrocrackerParams(gas_loop=loop, **SMALL))
    th = unit.theta(feed)
    comps, cst = unit._comps(th), unit._crack_state(th)
    nu = unit.uco_index.size * (1 + unit.layout.n_attr)
    uco = unit._uco_flows(unit._uco_z0(th, nu))
    x0, _ = unit._gas_x0(th)
    f = jax.jit(lambda x, A: unit._evaluate(x, A)[0])
    x1 = f(x0, (th, comps, cst, uco, jnp.asarray(0.0)))
    assert x1.shape == x0.shape
    assert np.all(np.isfinite(np.asarray(x1)))
