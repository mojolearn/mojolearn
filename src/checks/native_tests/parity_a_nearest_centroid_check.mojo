# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NearestCentroid's log probabilities are the logarithm of its probabilities (audit parity-tests E, chunk 5).

Ported from the old package's bindings/mojolearn/tests/test_peer1_provider_boundary.py
`test_centroid_public_log_probabilities_are_finished_results` (last at e8b04101e1^): fitted on the six rows
[[0, 0], [1, 0], [0, 2], [3, 1], [4, 3], [6, 2]] with labels [0, 0, 1, 1, 1, 0] (euclidean, no shrinking, the
empirical priors 1/2 and 1/2), the two queries [[0, 0], [1, 0]] answer probabilities whose exponentiated log
probabilities agree to rtol 3e-6, atol 1e-7 (the old assertion `assert_allclose(exp(log_proba), proba)`), every
probability in [0, 1]. No value here is computed by a kernel and then asserted: the relation between the two routes
is the oracle.

    unit 0  the plan's log route (`NcQueryPlan.probabilities` mode 1, the descriptor's `log_softmax`)
    unit 1  the fused log route (`NcQueryPlan.fused("nc_proba", mode 1)`)

Both against `NcQueryPlan.probabilities` mode 0 (`softmax`). The column's own descriptor (host on the host column,
device on the device column), as nearest_centroid_native.mojo selects it. PARALLEL PLAN: the units are independent
(each fits its own plan), run across the host cores with `check_cases`.
"""
from std.math import exp
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD
from core.native_descriptor_abi import NativeDescriptorCall
from neighbors.nearest_centroid_plan import NcDriver, NcFitPlan, NcQueryPlan
from x_neighbors.native_descriptor_host import xn_native_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_v1_gpu

comptime PARITY_NC_UNITS = 2


def _entry() -> NativeDescriptorCall:
    comptime if CPU_COLUMN_BUILD:
        return xn_native_v1
    else:
        return xn_native_v1_gpu


def _close(got: Float64, want: Float64) -> Bool:
    return abs(got - want) <= 1.0e-7 + 3.0e-6 * abs(want)


def log_proba_unit(unit: Int) raises:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 1.0, 4.0, 3.0, 6.0, 2.0]
    var labels: List[Int32] = [0, 0, 1, 1, 1, 0]
    var stats = List[Float32](length=2, fill=0)
    var centers = List[Float32](length=4, fill=0)
    var deviations = List[Float32](length=4, fill=0)
    var driver = NcDriver(_entry())
    var plan = NcFitPlan(6, 2, 2, True)
    plan.count(driver, Int(labels.unsafe_ptr()))
    require(plan.counts[0] == 3 and plan.counts[1] == 3, "class counts")
    require(plan.statistics(driver, Int(x.unsafe_ptr()), Int(labels.unsafe_ptr()), Int(stats.unsafe_ptr())) == 0,
            "finite fit status")
    var summary = plan.median_std(driver, Int(stats.unsafe_ptr()))
    plan.shrink(driver, Int(x.unsafe_ptr()), Int(stats.unsafe_ptr()), Int(centers.unsafe_ptr()),
                Int(deviations.unsafe_ptr()), summary[0], 0.0)
    var q: List[Float32] = [0.0, 0.0, 1.0, 0.0]
    var priors: List[Float32] = [0.5, 0.5]
    var request = NcQueryPlan(Int(q.unsafe_ptr()), Int(centers.unsafe_ptr()), Int(stats.unsafe_ptr()),
                             Int(priors.unsafe_ptr()), 2, 2, 2)
    var proba = List[Float32](length=4, fill=-1.0)
    var log_proba = List[Float32](length=4, fill=1.0)
    request.probabilities(driver, Int(proba.unsafe_ptr()), 0)
    if unit == 0:
        request.probabilities(driver, Int(log_proba.unsafe_ptr()), 1)
    else:
        require(request.fused(driver, "nc_proba", Int(log_proba.unsafe_ptr()), 1) == 0, "fused log status")
    for i in range(4):  # small-loop: two query rows of two classes
        var p = Float64(proba[i])
        require(p >= 0.0 and p <= 1.0, "probability " + String(i) + " outside [0, 1]: " + String(p))
        var back = exp(Float64(log_proba[i]))
        require(_close(back, p), "exp(log_proba) cell " + String(i) + ": " + String(back) + " vs proba "
                + String(p))
    _ = x^
    _ = labels^
    _ = stats^
    _ = centers^
    _ = deviations^
    _ = plan^
    _ = q^
    _ = priors^
    _ = proba^
    _ = log_proba^


def test_log_proba_is_log_of_proba() raises:
    check_cases("nearest_centroid log_proba", PARITY_NC_UNITS, log_proba_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
