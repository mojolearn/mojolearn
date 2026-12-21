# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Actual HDBSCAN doors against independent separated-chain oracles.

Two unit-spaced chains have two components below their separating edge.
With min_samples=2, core distances are two at endpoints and one inside.
The three-point chains die at lambda=1/2; the sixty-point chains shed
endpoints at 1/2 and die at 1. These facts give labels and probabilities
without consulting another execution of the implementation. Exact interior
exemplars have one-hot membership. Existing random-blob Python oracles stay.
"""
from std.sys.compile import is_defined
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require
from core.host_parallel import host_parallelize
from cluster.kmeans_variants_api import VariantsSpan
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from hdbscan.hdbscan_fit_api import (
    HdbscanFitDriver,
    HdbscanFitOptions,
    HdbscanFitRequest,
    HdbscanFitPlan,
    HdbscanPredictionRequest,
    HdbscanPredictionPlan,
    HDBSCAN_FIT_HOST,
)
from hdbscan.hdbscan_query_api import (
    HdbscanQueryDriver,
    HdbscanQueryDimensions,
    HdbscanQueryBuffers,
    HdbscanQueryRequest,
    HdbscanQueryPlan,
    HDBSCAN_QUERY_APPROXIMATE,
    HDBSCAN_QUERY_MEMBERSHIP,
    HDBSCAN_QUERY_ALL_POINTS,
    HDBSCAN_QUERY_PREPARE,
)
from std.memory import bitcast
from hdbscan.native_fit_host import hdbscan_fit_host_v1
from hdbscan.native_query_host import hdbscan_query_host_v1
from hdbscan.native_fit_device import hdbscan_fit_device_v1
from hdbscan.native_query_device import hdbscan_query_device_v1
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL


# The column this binary was built for (`-D MOJOLEARN_COLUMN_CPU=1` builds the host column).


comptime HDBSCAN_NATIVE_CASES = 8


def _same_words(a: List[Float32], b: List[Float32], where: String) raises:
    require(len(a) == len(b), where + ": lengths differ")
    for i in range(len(a)):  # metadata: small fixture outputs compared word for word
        require(bitcast[DType.uint32](a[i]) == bitcast[DType.uint32](b[i]), where + ": word " + String(i) + " differs")


def _same_labels(a: List[Int32], b: List[Int32], where: String) raises:
    require(len(a) == len(b), where + ": lengths differ")
    for i in range(len(a)):  # metadata: small fixture outputs compared one label each
        require(a[i] == b[i], where + ": label " + String(i) + " differs")


def _query_oracle(operation: Int, nq: Int, row_start: Int, half: Int, wide: Bool, left: Int32, right: Int32,
                  labels: List[Int32], probabilities: List[Float32], membership: List[Float32], where: String) raises:
    """The analytic oracle of one query's outputs (module docstring): interior exemplars keep their label with
    strength 1, the far query is noise with strength 0; membership is one-hot at an exemplar, and at a wide chain's
    endpoint (not an exemplar) totals 1/2 with its own chain the larger share."""
    if operation == HDBSCAN_QUERY_APPROXIMATE:
        require(labels[0] == left and labels[1] == right and labels[2] == -1,
            where + ": exact interior exemplars retain labels and distant query is noise")
        require(abs(probabilities[0] - 1) < 0.000001 and abs(probabilities[1] - 1) < 0.000001
            and probabilities[2] == 0, where + ": approximate prediction strength oracle")
        return
    var mp = membership.unsafe_ptr()
    var verdicts = List[Int](length=nq, fill=0)
    var vp = verdicts.unsafe_ptr()
    var all_points = operation == HDBSCAN_QUERY_ALL_POINTS
    def check_membership(row: Int) {imm mp, imm vp, imm half, imm wide, imm left, imm right, imm row_start, imm all_points}:
        var source_row = row + row_start
        var label = (left if source_row < half else right) if all_points else (left if row == 0 else right)
        var own = mp[row * 2 + Int(label)]
        var other = mp[row * 2 + 1 - Int(label)]
        var endpoint = source_row % half == 0 or source_row % half == half - 1
        if all_points and wide and endpoint:
            # These endpoints are not exemplars; their total membership
            # is 1/2, and their own chain remains most probable.
            if abs(own + other - 0.5) > 0.00001 or own <= other or other < 0:
                vp[row] = 1
        elif abs(own - 1) > 0.00001 or abs(other) > 0.00001:
            vp[row] = 1
    host_parallelize(check_membership, nq)
    check_flags(verdicts, where + ": membership exact exemplars/endpoint probability")
    _ = verdicts


def _snapshot_columns(query_driver: HdbscanQueryDriver, request: HdbscanQueryRequest, operation: Int,
                      nq: Int, clusters: Int, labels: List[Int32], probabilities: List[Float32],
                      membership: List[Float32], half: Int, wide: Bool, left: Int32, right: Int32) raises:
    """Lane vdf-misc4: the device image's fitted-snapshot route (PREPARE once,
    then the query on the handle) and the CPU column (the host image's query
    on the same fitted arrays) write the per-call device route's bytes.

    That holds in an `identical` build only. In a `fast` build (lane w490, 2026-12-18; the 0.9.1 gate on the L40S:
    fixture row 5, CPU column membership word 117, an endpoint's share) the soft-clustering seams take the vendor's
    forms: `identical_exp` of the outlier membership (hdbscan/impl/detail/soft_clustering.mojo:364, :373),
    `identical_div` of the distance membership and the normalization (:236, :164), `identical_sqrt` of the exemplar
    distance (:222) and `identical_mul_add` of its folds (:187, :217) are libdevice / OCML on the device and the
    host libm on the CPU column, free to contract, so a share moves by ulps and in no fixed direction. `fast`
    promises the right answer, not the host's bits: each column then passes the same analytic oracle the per-call
    route passes (labels exact, strengths within 1e-6, memberships within 1e-5), which no ulp-level move reaches."""
    var approximate = operation == HDBSCAN_QUERY_APPROXIMATE
    var cells = nq if approximate else nq * clusters
    for column in range(2):  # metadata: two columns, the snapshot route then the CPU column
        var got_labels = List[Int32](length=nq, fill=-9)
        var got_probabilities = List[Float32](length=nq, fill=-9)
        var got_membership = List[Float32](length=max(cells, 1), fill=-9)
        var buffers = request.buffers.copy()
        if approximate:
            buffers.output = VariantsSpan(Int(got_labels.unsafe_ptr()), nq)
            buffers.probabilities = VariantsSpan(Int(got_probabilities.unsafe_ptr()), nq)
        else:
            buffers.output = VariantsSpan(Int(got_membership.unsafe_ptr()), cells)
        var r = HdbscanQueryRequest(request.dimensions.copy(), buffers^, request.query_rows, request.row_start,
                                    request.batch)
        var where = String("snapshot route") if column == 0 else String("CPU column")
        if column == 0:
            var prepare = HdbscanQueryPlan(r.copy(), HDBSCAN_QUERY_PREPARE, False, 0, operation)
            var handle = query_driver.run(prepare)
            require(handle != 0, "snapshot: PREPARE returns a handle")
            var plan = HdbscanQueryPlan(r.copy(), operation, False, handle)
            require(query_driver.run(plan) == nq, where + ": consumed row count")
            query_driver.release(handle)
            query_driver.release(handle)  # quiet for a released handle
            _ = prepare
            _ = plan
        else:
            var host_driver = HdbscanQueryDriver(hdbscan_query_host_v1)
            var plan = HdbscanQueryPlan(r.copy(), operation, True)
            require(host_driver.run(plan) == nq, where + ": consumed row count")
            _ = plan
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            if approximate:
                _same_labels(got_labels, labels, where + " labels vs the per-call device route")
                _same_words(got_probabilities, probabilities, where + " probabilities vs the per-call device route")
            else:
                var want = List[Float32](capacity=cells)
                var got = List[Float32](capacity=cells)
                for i in range(cells):  # metadata: the compared prefix of the per-call output
                    want.append(membership[i])
                    got.append(got_membership[i])
                _same_words(got, want, where + " membership vs the per-call device route")
        else:
            _query_oracle(operation, nq, request.row_start, half, wide, left, right, got_labels, got_probabilities,
                          got_membership, where + " (fast)")
        _ = got_labels
        _ = got_probabilities
        _ = got_membership


def _mst_oracle(fit: HdbscanFitPlan) raises:
    """(lane w530-t16) The minimum spanning tree a gen_min_span_tree fit keeps, on the two three-point chains (rows 0,
    1, 2 at 0, 1, 2 and rows 3, 4, 5 at 10, 11, 12; min_samples=2), worked by hand: the core distances are 2, 1, 2
    on each chain, so the mutual reachability max(core_a, core_b, d) is 2 for every pair inside a chain (a tie of
    three) and 8 for the bridge 2-3 (every other cross pair is farther). THE MST ORDER (weight, lower row, higher row)
    keeps 0-1 and 0-2 (1-2 closes the cycle), 3-4 and 3-5, then 2-3: from [0, 0, 3, 3, 2], to [1, 2, 4, 5, 3],
    distance [2, 2, 2, 2, 8], in that order. Exact: the distances are whole numbers."""
    ref s = fit.storage[0]
    var want_from: List[Int32] = [0, 0, 3, 3, 2]
    var want_to: List[Int32] = [1, 2, 4, 5, 3]
    var want_d: List[Float32] = [2.0, 2.0, 2.0, 2.0, 8.0]
    require(len(s.mst_from) == 5 and len(s.mst_to) == 5 and len(s.mst_distance) == 5,
        "the fit keeps n - 1 minimum spanning tree edges")
    for e in range(5):  # metadata: the five edges against the hand oracle
        require(s.mst_from[e] == want_from[e] and s.mst_to[e] == want_to[e] and s.mst_distance[e] == want_d[e],
            "minimum spanning tree edge " + String(e) + " differs from the hand oracle")


def check_flags(flags: List[Int], where: String) raises:
    var failed = 0
    for flag in flags:  # metadata: independent row verdicts
        failed += flag
    require(failed == 0, where + ": " + String(failed) + " rows differ from analytic oracle")


def fixture(fit_driver: HdbscanFitDriver, query_driver: HdbscanQueryDriver, unit: Int) raises:
    if unit == 6:
        var a: Array[Int, 1] = [0]
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        var caught = False
        try:
            _ = native_descriptor_call_fixed(query_driver.entry, HDBSCAN_QUERY_APPROXIMATE, a, p, f)
        except problem:
            require(String(problem) == "HDBSCAN query ABI: missing prepared owner", "missing-owner refusal")
            caught = True
        require(caught, "null query owner must refuse before any kernel")
        return
    var wide = unit == 4 or unit == 5
    var half = 60 if wide else 3
    var n = half * 2
    var d = 2 if wide else 1
    var gap = 600 if wide else 10
    var source = List[Float32](length=n * d, fill=0)
    var xp = source.unsafe_ptr()
    def fill(row: Int) {imm xp, imm half, imm d, imm gap}:
        xp[row * d] = Float32(row % half + (gap if row >= half else 0))
    host_parallelize(fill, n)
    var labels = List[Int32](length=n, fill=-9)
    var core = List[Float32](length=n, fill=-9)
    var probabilities = List[Float32](length=n, fill=-9)
    var lp = labels.unsafe_ptr()
    var cp = core.unsafe_ptr()
    var pp = probabilities.unsafe_ptr()
    var want_tree = unit != 0
    var options = HdbscanFitOptions(n, d, 2, 8 if wide else 2, 0, False,
        1 if unit == 2 else 0, 1, want_tree, 1, 0)
    var request = HdbscanFitRequest(VariantsSpan(Int(xp), n * d),
        VariantsSpan(Int(lp), n), VariantsSpan(Int(cp), n), VariantsSpan(Int(pp), n), options.copy())
    var fit = HdbscanFitPlan(want_tree)
    if unit == 7:
        # Deliberately wrong info layout is refused before source capture or
        # output pointers could reach either provider's numerical entry.
        fit.storage[0].info = List[Int32](length=4, fill=0)
        var caught = False
        try:
            _ = fit_driver.fit(request, fit)
        except problem:
            require(String(problem).find("info owner does not match") >= 0, "fit owner-mode refusal")
            caught = True
        require(caught, "wrong fit owner must refuse")
        _ = source
        _ = labels
        _ = core
        _ = probabilities
        return
    if want_tree:
        fit.storage[0].prepare_tree(n)
    var host = fit_driver.metadata(HDBSCAN_FIT_HOST) != 0
    if host:
        fit.capture_host_source(request)
    if not wide:
        # lane w530-t16 (gen_min_span_tree): the fit writes the mutual reachability MST it builds into these words
        fit.storage[0].ask_mst(n)
    var clusters = fit_driver.fit(request, fit)
    if not wide:
        _mst_oracle(fit)
    require(clusters == 2 and fit.storage[0].info[0] == 2 and fit.storage[0].info[1] == 0,
        "two separated chains produce two clusters without noise")
    var left = labels[1]
    var right = labels[half + 1]
    require(left >= 0 and right >= 0 and left != right, "cluster labels may permute but must separate chains")
    var flags = List[Int](length=n, fill=0)
    var fp = flags.unsafe_ptr()
    def check_fit(row: Int) {imm lp, imm cp, imm pp, imm fp, imm half, imm wide, imm left, imm right}:
        var endpoint = row % half == 0 or row % half == half - 1
        var expected_core = Float32(2) if endpoint else Float32(1)
        var expected_probability = Float32(0.5) if wide and endpoint else Float32(1)
        if lp[row] != (left if row < half else right) or abs(cp[row] - expected_core) > 0.000001 or abs(pp[row] - expected_probability) > 0.000001:
            fp[row] = 1
    host_parallelize(check_fit, n)
    check_flags(flags, "fit labels/core/probability")
    if want_tree:
        var edges = Int(fit.storage[0].info[4])
        var condensed = Int(fit.storage[0].info[3])
        var deaths = List[Float32](length=condensed, fill=0)
        var selected = List[Int32](length=clusters, fill=0)
        var offsets = List[Int32](length=clusters + 1, fill=0)
        var index_into = List[Int32](length=edges + 1, fill=0)
        var prediction = HdbscanPredictionPlan(n)
        var preparation = HdbscanPredictionRequest(VariantsSpan(Int(lp), n),
            VariantsSpan(Int(fit.storage[0].tree_parents.unsafe_ptr()), edges),
            VariantsSpan(Int(fit.storage[0].tree_children.unsafe_ptr()), edges),
            VariantsSpan(Int(fit.storage[0].tree_lambdas.unsafe_ptr()), edges),
            VariantsSpan(Int(fit.storage[0].tree_sizes.unsafe_ptr()), edges),
            VariantsSpan(Int(fit.storage[0].inverse.unsafe_ptr()), clusters),
            VariantsSpan(Int(deaths.unsafe_ptr()), condensed),
            VariantsSpan(Int(selected.unsafe_ptr()), clusters),
            VariantsSpan(Int(offsets.unsafe_ptr()), clusters + 1),
            VariantsSpan(Int(index_into.unsafe_ptr()), edges + 1), n, edges, condensed, clusters)
        prediction.storage[0].capture(preparation)
        var exemplars = fit_driver.prediction(preparation, prediction)
        require(exemplars >= 2 and offsets[0] == 0 and offsets[2] == Int32(exemplars)
            and offsets[1] > 0 and offsets[1] < Int32(exemplars), "both selected clusters own exemplars")
        prediction.storage[0].release_inputs()
        var query = List[Float32](length=3 * d, fill=0)
        query[0] = 1
        query[d] = Float32(gap + 1)
        query[2 * d] = 10000
        var output_labels = List[Int32](length=3, fill=-9)
        var output_probabilities = List[Float32](length=3, fill=-9)
        var output_membership = List[Float32](length=n * clusters, fill=-9)
        var buffers = HdbscanQueryBuffers(request.source, request.core_distances, request.labels,
            preparation.parents, preparation.lambdas, preparation.deaths, preparation.selected,
            preparation.index_into, VariantsSpan(Int(prediction.storage[0].exemplars.unsafe_ptr()), exemplars),
            preparation.offsets, VariantsSpan(Int(query.unsafe_ptr()), 3 * d),
            VariantsSpan(Int(output_labels.unsafe_ptr()), 3), VariantsSpan(Int(output_probabilities.unsafe_ptr()), 3))
        var dimensions = HdbscanQueryDimensions(n, d, edges, condensed, exemplars, clusters, 2)
        var operation = HDBSCAN_QUERY_APPROXIMATE
        var nq = 3
        var row_start = 0
        if unit == 2:
            operation = HDBSCAN_QUERY_MEMBERSHIP
            nq = 2
        elif unit == 3 or unit == 5:
            operation = HDBSCAN_QUERY_ALL_POINTS
            row_start = 1
            nq = n - 2
        if operation != HDBSCAN_QUERY_APPROXIMATE:
            buffers.output = VariantsSpan(Int(output_membership.unsafe_ptr()), nq * clusters)
        var query_request = HdbscanQueryRequest(dimensions.copy(), buffers.copy(), nq, row_start, 3)
        var plan = HdbscanQueryPlan(query_request, operation, host)
        require(query_driver.run(plan) == nq, "query returns consumed row count")
        if not host:
            _snapshot_columns(query_driver, query_request, operation, nq, clusters, output_labels,
                              output_probabilities, output_membership, half, wide, left, right)
        _query_oracle(operation, nq, row_start, half, wide, left, right, output_labels, output_probabilities,
                      output_membership, "query")
        _ = plan
        _ = query
        _ = output_labels
        _ = output_probabilities
        _ = output_membership
        _ = prediction
        _ = deaths
        _ = selected
        _ = offsets
        _ = index_into
    _ = source
    _ = labels
    _ = core
    _ = probabilities
    _ = fit


def _host_fixture(unit: Int) raises:
    fixture(HdbscanFitDriver(hdbscan_fit_host_v1), HdbscanQueryDriver(hdbscan_query_host_v1), unit)


def _device_fixture(unit: Int) raises:
    # Device column only: every module function is instantiated by TestSuite discovery, so the host build
    # must not reach the device route.
    comptime if not CPU_COLUMN_BUILD:
        fixture(HdbscanFitDriver(hdbscan_fit_device_v1), HdbscanQueryDriver(hdbscan_query_device_v1), unit)


def test_fixtures() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("fixture", HDBSCAN_NATIVE_CASES, _host_fixture)
    else:
        for unit in range(HDBSCAN_NATIVE_CASES):  # driver-loop: ordered shared-context numerical cases, not concurrency qualification
            try:
                _device_fixture(unit)
            except problem:
                raise Error("fixture row " + String(unit) + ": " + String(problem))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
