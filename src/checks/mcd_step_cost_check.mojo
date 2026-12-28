# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MinCovDet's resident fit drains at most once a C-step (lane mcd-per-step-cost, 2026-11-14).

2000 x 16 fixture rows (splitmix64 draws mapped to [-1, 1)), sklearn's default support size, the
plan the binding computes (bindings/mcd_run.mojo). `fast_mcd_dev` returns the resident kit's drain
count (`DKit.sync`) and its C-step count (log determinants evaluated); the check asserts
drains <= C-steps + 3: one wait a C-step for the log determinant the loop branches on (the narrow
pinvh's status and the selections' NaN words ride that wait), plus the last refusal words. It also checks
the support holds h rows.

Scope: counts `DKit.sync` only. The wide (n > 32) eigh's per-sweep waits and the pool's trims run
`ctx.synchronize` directly and are not counted; at d = 16 the C-step runs neither. GPU build only;
no timing, no identity.
"""

from std.testing import TestSuite
from checks.fixture_rng import splitmix64_next
from x_decomp.kit import Mat
from x_decomp.kit_device import DKit, DMat, fast_mcd_dev, fast_mcd_groups_dev
from x_decomp.mcd import det_rose
from x_decomp.mcd_run import mcd_plan
from checks.native_tests.testsuite_cases import require


def test_mcd_step_cost() raises:
    var n = 2000
    var d = 16
    var h = (n + d + 2) // 2  # ceil(0.5 (n + d + 1)), sklearn's n_support
    var X = Mat(n, d)
    var state = UInt64(20261114)
    for i in range(n * d):
        var u = splitmix64_next(state) >> 40  # 24 bits
        X.d[i] = Float32(Float64(Int(u)) / 8388608.0 - 1.0)
    # the binding's plan (core/mcd_run.mojo mcd_fit_run, n > 500)
    var n_sub = n // 300
    var n_ss = n // n_sub
    var n_m = min(1500, n)
    var share = Float64(h) / Float64(n)
    var h_sub = Int(Float64(n_ss) * share)
    if Float64(h_sub) < Float64(n_ss) * share:
        h_sub += 1
    var h_m = Int(Float64(n_m) * share)
    if Float64(h_m) < Float64(n_m) * share:
        h_m += 1
    var plan: List[Int] = [n, d, h, 7, n_sub, n_ss, h_sub, max(10, 500 // n_sub), n_m, h_m, 10 if n > 1500 else 1]
    # X and the four answers in pool buffers, as the fit's kit holds them
    var k = DKit()
    var Xd = k.upload(X)
    k.sync()
    var loc = DMat(1, d)
    var cov = DMat(d, d)
    var sup = DMat(n, 1)
    var dist = DMat(n, 1)
    var steps = fast_mcd_dev(plan, Xd.id, loc.id, cov.id, sup.id, dist.id)
    var home = k.get(sup)
    k.sync()
    var support = 0
    for i in range(n):
        support += Int(home.d[i])
    print("MCD_STEP_COST n=", n, " d=", d, " h=", h, " csteps=", steps.csteps, " drains=", steps.drains,
          " support=", support)
    require(steps.csteps > 0, "no C-step counted (the FAST batched route ran, or the counter is not wired)")
    require(steps.drains <= steps.csteps + 3, "more than one drain a C-step: " + String(steps.drains)
            + " drains for " + String(steps.csteps) + " C-steps")
    require(support == h, "the support does not hold h rows")
    _ = Xd^
    _ = loc^
    _ = cov^
    _ = sup^
    _ = dist^
    print("MCD_STEP_COST drains_per_cstep=pass")


def test_mcd_runs_together_equal_runs_alone() raises:
    """`fast_mcd_groups_dev` of three runs of rows: each run's location and covariance are the words of a search of that
    run alone, at 40 rows a run (30 starts) and at 600 (subsets, then the merged rows)."""
    var d = 3
    for size in range(2):
        var n = 40 if size == 0 else 600
        var h = (n + d + 2) // 2
        var plan = mcd_plan(n, d, h, 7)
        var X = Mat(3 * n, d)
        var state = UInt64(20261228 + size)
        for i in range(3 * n * d):
            var u = splitmix64_next(state) >> 40  # 24 bits
            X.d[i] = Float32(Float64(Int(u)) / 8388608.0 - 1.0) * Float32(1 + i // (n * d))
        var k = DKit()
        var Xd = k.upload(X)
        k.sync()
        var locs = DMat(3, d)
        var covs = DMat(3 * d, d)
        _ = fast_mcd_groups_dev(plan, 3, Xd.id, locs.id, covs.id)
        var together = k.get(covs)
        var places = k.get(locs)
        k.sync()
        for g in range(3):
            var own = DMat(n, d)
            k.put(own, DMat(rows_of=Xd, row0=g * n, rows=n))
            k.sync()
            var loc = DMat(1, d)
            var cov = DMat(d, d)
            var sup = DMat(n, 1)
            var dist = DMat(n, 1)
            _ = fast_mcd_dev(plan, own.id, loc.id, cov.id, sup.id, dist.id)
            var alone = k.get(cov)
            var place = k.get(loc)
            k.sync()
            for j in range(d * d):
                require(alone.d[j] == together.d[g * d * d + j], "run " + String(g) + " of " + String(n)
                        + " rows: its covariance differs from its own search's")
            for j in range(d):
                require(place.d[j] == places.d[g * d + j], "run " + String(g) + " of " + String(n)
                        + " rows: its location differs from its own search's")
            _ = own^
            _ = loc^
            _ = cov^
            _ = sup^
            _ = dist^
        _ = Xd^
        _ = locs^
        _ = covs^


def test_mcd_determinant_rose() raises:
    """scikit-learn's order of questions at a C-step's end: two log determinants within 1e-5 + 1e-5 |before| are the same
    (the last step is kept), a larger one beyond that is a rise (the step before is), a smaller one never is. By hand:
    around -5 the bound is 6e-5, at 0 it is 1e-5."""
    require(not det_rose(1e-6, 0.0) and det_rose(1e-4, 0.0), "at 0 a rise of 1e-6 is rounding, one of 1e-4 is a rise")
    require(not det_rose(-4.99996, -5.0), "a rise of 4e-5 at -5 is within the bound")
    require(det_rose(-4.9999, -5.0), "a rise of 1e-4 at -5 is a rise")
    require(not det_rose(-5.1, -5.0) and not det_rose(-5.0, -5.0), "a fall or no change is no rise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
