# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Actual variant provider fixtures with small, independent arithmetic oracles.

No Python, timing, seeded-output hashes or alternate numerical implementation.
Independent cases run in parallel; the two partial updates within one case
are necessarily ordered because the second consumes the first model state.
"""
from cluster.kmeans_variants_api import (
    KMeansVariantsDriver,
    VariantsSpan,
    VariantsResultSlot,
    MiniBatchFitRequest,
    MiniBatchPartialRequest,
    BisectFitRequest,
    BisectPredictRequest,
    VariantsQueryRequest,
)
from x_cluster.variants_host import kmeans_variants_host_v1
from x_cluster.variants_device import kmeans_variants_device_v1
from std.sys.compile import is_defined
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require


# The column this binary was built for (`-D MOJOLEARN_COLUMN_CPU=1` builds the host column).


# ---- The host column (was kmeans_variants_native_cpu_suite.mojo) ----
comptime KMEANS_VARIANTS_NATIVE_CPU_FIXTURES = 11


def span(values: List[Float32]) -> VariantsSpan:
    return VariantsSpan(Int(values.unsafe_ptr()), len(values))


def fit_case(driver: KMeansVariantsDriver, weighted: Bool) raises:
    # Each observation equals its supplied center. Random row selection can
    # change counts, but never these centers, predictions or zero objective.
    var x: List[Float32] = [1, 11]
    var auxiliary: List[Float32] = [1, 11]
    if weighted:
        auxiliary.append(1)
        auxiliary.append(3)
    var output = VariantsResultSlot()
    driver.minibatch_fit(MiniBatchFitRequest(span(x), span(auxiliary),
        2, 1, 2, 1, 2, 10, 2, 1, True, 7, False, weighted, False, 0, 0), output)
    require(output.storage[0].centers[0] == 1 and output.storage[0].centers[1] == 11,
            "exact initial centers remain fixed")
    require(output.storage[0].labels[0] == 0 and output.storage[0].labels[1] == 1
            and output.storage[0].inertia == 0, "fit labels and independent zero objective")
    require(output.storage[0].steps == 1 and output.storage[0].iterations == 1, "one full mini batch")
    _ = x^
    _ = auxiliary^


comptime FIT_LOOP_CAP = 3


def fit_loop_case(driver: KMeansVariantsDriver) raises:
    """`fit_loop_` (lane ab-loop-mode): a fit capped at FIT_LOOP_CAP passes
    with both early stops off (tol 0, max_no_improvement -1) and a batch of
    all rows runs FIT_LOOP_CAP steps; the fit loop reports exactly those
    steps and a non-negative time."""
    var x: List[Float32] = [1, 11]
    var auxiliary: List[Float32] = [1, 11]
    var output = VariantsResultSlot()
    driver.minibatch_fit(MiniBatchFitRequest(span(x), span(auxiliary),
        2, 1, 2, FIT_LOOP_CAP, 2, -1, 2, 1, True, 7, False, False, False, 0, 0), output)
    _ = x^
    _ = auxiliary^
    require(output.storage[0].steps == FIT_LOOP_CAP and output.storage[0].iterations == FIT_LOOP_CAP,
            "capped fit runs every step")
    require(output.storage[0].loop.recorded and output.storage[0].loop.iterations == output.storage[0].steps,
            "fit loop iterations are the executed steps")
    require(output.storage[0].loop.loop_ns >= 0 and output.storage[0].loop.milliseconds() >= 0.0,
            "fit loop time is not negative")


def partial_case(driver: KMeansVariantsDriver, kind: Int) raises:
    var x: List[Float32] = [1, 11]
    var auxiliary: List[Float32] = [0, 10]
    var weighted = kind != 0
    if weighted:
        x = [0, 2, 10, 14]
        auxiliary = [0, 10, 1, 3, 2, 2]
    var n = len(x)
    var output = VariantsResultSlot()
    driver.minibatch_partial(MiniBatchPartialRequest(span(x), span(auxiliary), n, 1, 2,
        True, 2, n, n, 0, 0, 7, weighted, 0, 0), output)  # the last: the weights follow the centers in the block
    if weighted:
        # Weighted means: (0+3*2)/4 = 1.5, (2*10+2*14)/4 = 12.
        # Objective: 1*1.5^2+3*0.5^2+2*2^2+2*2^2 = 19.
        require(output.storage[0].centers[0] == 1.5 and output.storage[0].centers[1] == 12,
                "weighted partial means")
        require(output.storage[0].counts[0] == 4 and output.storage[0].counts[1] == 4,
                "weighted partial counts")
        require(output.storage[0].inertia == 19, "weighted partial objective")
        require(output.storage[0].labels[0] == 0 and output.storage[0].labels[1] == 0
                and output.storage[0].labels[2] == 1 and output.storage[0].labels[3] == 1,
                "weighted partial partition")
        if kind == 2:
            # the weights at their own address this time, the block holding the centers and the counts alone
            var next_auxiliary: List[Float32] = [output.storage[0].centers[0], output.storage[0].centers[1],
                output.storage[0].counts[0], output.storage[0].counts[1]]
            var apart: List[Float32] = [1, 3, 2, 2]
            var request = MiniBatchPartialRequest(span(x), span(next_auxiliary), n, 1, 2,
                False, 2, n, n, output.storage[0].since_reassignment,
                output.storage[0].state_hi, output.storage[0].state_lo, True, 0, Int(apart.unsafe_ptr()))
            driver.minibatch_partial(request, output)
            _ = len(apart)  # read through its address by the step
            require(output.storage[0].counts[0] == 8 and output.storage[0].counts[1] == 8,
                    "second partial step consumes retained counts")
            require(output.storage[0].centers[0] == 1.5 and output.storage[0].centers[1] == 12
                    and output.storage[0].inertia == 19, "second identical batch preserves weighted means/objective")
            _ = next_auxiliary^
    else:
        require(output.storage[0].centers[0] == 1 and output.storage[0].centers[1] == 11
                and output.storage[0].counts[0] == 1 and output.storage[0].counts[1] == 1,
                "unweighted first step means and counts")
        require(output.storage[0].labels[0] == 0 and output.storage[0].labels[1] == 1
                and output.storage[0].inertia == 0, "unweighted first step labels/objective")
    _ = x^
    _ = auxiliary^


def bisect_case(driver: KMeansVariantsDriver, random_init: Bool) raises:
    var x: List[Float32] = [0, 1, 10, 11]
    var output = VariantsResultSlot()
    # Bisect delegates each split to KMeans, whose existing validator requires
    # positive tolerance. Use the public BisectingKMeans default; MiniBatch's
    # separate tolerance-zero contract does not apply to this algorithm.
    driver.bisect_fit(BisectFitRequest(span(x), VariantsSpan(0, 0),
        4, 1, 2, 1, random_init, 100, 7, random_init, 1e-4), output)
    var first_low = output.storage[0].centers[0] == 0.5
    require((first_low and output.storage[0].centers[1] == 10.5)
            or (output.storage[0].centers[0] == 10.5 and output.storage[0].centers[1] == 0.5),
            "bisect fitted means, independent of seed-dependent label order")
    var low = Int32(0 if first_low else 1)
    var high = Int32(1 if first_low else 0)
    require(output.storage[0].labels[0] == low and output.storage[0].labels[1] == low
            and output.storage[0].labels[2] == high and output.storage[0].labels[3] == high,
            "bisect labels agree with the separated partition")
    require(output.storage[0].inertia == 1, "four deviations of magnitude one half")
    require(len(output.storage[0].tree_centers) == 3 and len(output.storage[0].tree_nodes) == 9,
            "one split owns root plus two leaves")
    require(output.storage[0].tree_centers[0] == 5.5 and output.storage[0].tree_nodes[2] == -1,
            "the root's center is the data's mean, 22 / 4, and it is no leaf")
    var predicted = VariantsResultSlot()
    driver.bisect_predict(BisectPredictRequest(span(x), span(output.storage[0].tree_centers),
        VariantsSpan(Int(output.storage[0].tree_nodes.unsafe_ptr()), len(output.storage[0].tree_nodes)),
        4, 1), predicted)
    require(predicted.storage[0].labels[0] == low and predicted.storage[0].labels[1] == low
            and predicted.storage[0].labels[2] == high and predicted.storage[0].labels[3] == high,
            "native Int32 tree query preserves fit partition")
    _ = output^
    _ = x^


def query_case(driver: KMeansVariantsDriver, kind: Int) raises:
    var x: List[Float32] = [0, 5, 10]
    var centers: List[Float32] = [0, 10]
    var output = VariantsResultSlot()
    driver.query(VariantsQueryRequest(span(x), span(centers), 3, 2, 1, kind == 1), kind == 2, output)
    if kind == 2:
        require(len(output.storage[0].distances) == 6 and output.storage[0].distances[0] == 0
                and output.storage[0].distances[1] == 10 and output.storage[0].distances[2] == 5
                and output.storage[0].distances[3] == 5 and output.storage[0].distances[4] == 10
                and output.storage[0].distances[5] == 0, "transform remains Euclidean, not squared")
    else:
        require(output.storage[0].labels[0] == 0 and output.storage[0].labels[1] == 0
                and output.storage[0].labels[2] == 1, "nearest ties retain first center")
        require(output.storage[0].distances[0] == 0 and output.storage[0].distances[1] == 25
                and output.storage[0].distances[2] == 0, "nearest retains squared distances")
        require(output.storage[0].inertia == (Float64(25) if kind == 1 else Float64(0)),
                "optional score sum is preserved")
    _ = x^
    _ = centers^


def fixture(driver: KMeansVariantsDriver, unit: Int) raises:
    if unit < 2:
        fit_case(driver, unit == 1)
    elif unit < 5:
        partial_case(driver, unit - 2)
    elif unit < 7:
        bisect_case(driver, unit == 6)
    elif unit < 10:
        query_case(driver, unit - 7)
    else:
        fit_loop_case(driver)


def _host_fixture(unit: Int) raises:
    comptime if CPU_COLUMN_BUILD:
        fixture(KMeansVariantsDriver(kmeans_variants_host_v1), unit)


# ---- The device column (was kmeans_variants_native_gpu_suite.mojo) ----
# Actual device numerical fixtures, ordered within one GPU process.
#
# The shared DeviceContext concurrent-submit reproducer remains parked. This
# exercises existing numerical routes only; product operations remain
# unchanged and parallel. The host column runs its fixtures across the host cores.
def _device_fixtures_in_order() raises:
    comptime if not CPU_COLUMN_BUILD:
        var driver = KMeansVariantsDriver(kmeans_variants_device_v1)
        var failed = 0
        for unit in range(KMEANS_VARIANTS_NATIVE_CPU_FIXTURES):  # one shared device context; no concurrency qualification
            try:
                fixture(driver, unit)
            except problem:
                failed += 1
                print("FAIL kmeans_variants_native_gpu fixture", unit, String(problem))
        if failed:
            raise Error("native KMeans variants GPU failed " + String(failed) + " fixtures")


def test_fixtures() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("fixture", KMEANS_VARIANTS_NATIVE_CPU_FIXTURES, _host_fixture)
    else:
        _device_fixtures_in_order()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
