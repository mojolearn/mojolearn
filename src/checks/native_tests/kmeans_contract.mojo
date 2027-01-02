# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native KMeans wire and owner contracts, independently checking every slot."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require as _require
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from cluster.kmeans_native_api import (
    KMeansNativeKernels, KMeansNativeDriver, KMeansFoldStore, KMeansFitRequest,
    KMeansFitResult, KMeansQueryRequest, KMeansQueryResult, KMeansScoreRequest, KMeansScoreResult,
    kmeans_native_dispatch, KMEANS_FIT, KMEANS_QUERY, KMEANS_PREPARE, KMEANS_RELEASE, KMEANS_SCORE,
    KMEANS_FIT_MEMBERS, KMEANS_SCORE_MEMBERS, KMEANS_NATIVE_COUNT, kmeans_members_refusal,
    kmeans_fit_refusal, kmeans_query_refusal, kmeans_prepare_refusal, kmeans_release_refusal, kmeans_score_refusal,
)
from cluster.kmeans_owner_state import KMeansResidentState
from core.fit_loop_clock import FitLoop

comptime KMEANS_CONTRACT_FIXTURES = 30


struct WireOracle(KMeansNativeKernels):
    @staticmethod
    def mode() -> Int:
        return 1

    @staticmethod
    def capabilities() -> Int:
        return 15

    @staticmethod
    def fit(r: KMeansFitRequest) raises -> KMeansFitResult:
        _require(r.source == 11 and r.centers == 13 and r.labels == 17 and r.weights == 19,
            "fit input/output address slots")
        _require(r.rows == 29 and r.features == 31 and r.clusters == 37 and r.weight_count == 41,
            "fit shape/weight slots")
        _require(r.max_iter == 43 and r.seed == 47 and r.n_init == 53 and r.init == 59 and r.metric == 61,
            "fit algorithm option slots")
        _require(r.test_finite and r.tolerance == 0.125 and r.oversampling == 2.5,
            "fit finite/tolerance/oversampling slots")
        _require(r.distances == 0 or r.distances == 23, "fused transform output slot")
        # (audit w1151a) the labels' hand-off slot: named by the fused fixture alone, and never the history's word
        _require(r.labels_there == (-101 if r.distances == 23 else 0) and r.history == 0, "labels hand-off slot")
        if r.fold.active():
            _require(r.fold.base == 67 and r.fold.rows == 71 and r.fold.indices == 73 and r.fold.weights == 97,
                "fit fold identity slots")
        var route = Int(r.distances != 0) + 2 * Int(r.fold.active())
        return KMeansFitResult(-0.0, 79, 1.25, 2.5, -7, route, FitLoop(83, 89, True))

    @staticmethod
    def query(r: KMeansQueryRequest) raises -> KMeansQueryResult:
        _require(r.source == 11 and r.centers == 13 and r.dst == 17, "query address slots")
        _require(r.rows == 29 and r.features == 31 and r.clusters == 37 and r.metric == 61 and r.test_finite,
            "query option/shape slots")
        _require(r.handle == -1 or r.handle == 83, "query resident handle slot")
        if r.fold.active():
            _require(r.fold.base == 67 and r.fold.rows == 71 and r.fold.indices == 73, "query fold slots")
        return KMeansQueryResult(Int(r.transform) + 2 * Int(r.handle >= 0) + 4 * Int(r.fold.active()), r.rows)

    @staticmethod
    def score(r: KMeansScoreRequest) raises -> KMeansScoreResult:
        _require(r.source == 11 and r.centers == 13 and r.weights == 19, "score address slots")
        _require(r.rows == 29 and r.features == 31 and r.clusters == 37 and r.weight_count == 41
            and r.metric == 61 and r.test_finite, "score option/shape/weight slots")
        _require(r.handle == -1 or r.handle == 83, "score resident handle slot")
        if r.fold.active():
            _require(r.fold.base == 67 and r.fold.rows == 71 and r.fold.indices == 73 and r.fold.weights == 97,
                "score fold slots")
        return KMeansScoreResult(-0.0 if r.fold.active() else 1.5, 2 * Int(r.handle >= 0) + 4 * Int(r.fold.active()),
            r.rows)

    @staticmethod
    def prepare(centers: Int, clusters: Int, features: Int) raises -> Int:
        _require(centers == 13 and clusters == 37 and features == 31, "resident prepare slots")
        return 83

    @staticmethod
    def release(handle: Int) raises:
        _require(handle == 83, "resident release slot")

    @staticmethod
    def fit_members(address: Int) raises -> Int:
        _require(address == 103, "several members' request slot")
        return 1

    @staticmethod
    def score_members(address: Int) raises -> Int:
        _require(address == 107, "several members' scores' request slot")
        return 7


def wire_entry(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return kmeans_native_dispatch[WireOracle](operation, aa, na, pp, np, ff, nf, result, context, sink)


def _fixture(unit: Int) raises:
    var driver = KMeansNativeDriver(wire_entry)
    if unit == 0:
        _require(driver.metadata(0) == 1 and driver.metadata(1) == 15, "compiled metadata")
    elif unit < 4:
        var fold = KMeansFoldStore(67, 71, 73, 97) if unit == 3 else KMeansFoldStore()
        var result = driver.fit(KMeansFitRequest(11, 13, 17, 19, 23 if unit == 2 else 0,
            29, 31, 37, 41, 43, 47, 53, 59, 61, True, 0.125, 2.5, fold, 0, -101 if unit == 2 else 0))
        _require(bitcast[DType.uint64](result.inertia) == UInt64(0x8000000000000000), "fit result keeps signed zero")
        _require(result.iterations == 79 and result.sum_scale == 1.25 and result.weight_scale == 2.5
            and result.finite == -7 and result.range_error == unit - 1, "fit result wire layout")
        _require(result.loop.iterations == 83 and result.loop.loop_ns == 89 and result.loop.recorded,
            "fit loop wire words")
    elif unit < 10:
        var variant = unit - 4
        var fold = KMeansFoldStore(67, 71, 73) if variant >= 4 else KMeansFoldStore()
        var handle = 83 if variant == 2 or variant == 3 else -1
        var result = driver.query(KMeansQueryRequest(11, 13, 17, 29, 31, 37, 61,
            True, variant % 2 == 1, handle, fold))
        _require(result.finite == variant and result.range_error == 29, "query route and result slots")
    elif unit == 10:
        _require(driver.prepare(13, 37, 31) == 83, "prepare native result")
    elif unit == 11:
        driver.release(83)
    elif unit < 20:
        var variant = unit - 12
        var state = KMeansResidentState(101, 103, 107, 5, 37, 31, 83, driver.copy())
        if variant < 6:
            var matches = state.matches(109 if variant == 1 else 101,
                109 if variant == 2 else 103, 109 if variant == 3 else 107, 5,
                41 if variant == 4 else 37, 41 if variant == 5 else 31)
            _require(matches == (variant == 0), "resident ownership/buffer/provider/shape identity")
        elif variant == 6:
            _require(state.take_handle() == 83 and state.take_handle() == -1,
                "resident release transfers the handle exactly once")
            _require(not state.matches(101, 103, 107, 5, 37, 31), "retired owner cannot hit")
        else:
            _require(not state.matches(101, 103, 107, 6, 37, 31), "a different admitted provider cannot reuse the handle")
            _require(state.driver.metadata(0) == 1 and state.driver.prepare(13, 37, 31) == 83,
                "resident owner retains native provider dispatch")
    elif unit == 28:
        # KMEANS_FIT_MEMBERS (lane w1443): its one address and the entry's word
        _require(driver.fit_members(103) == 1, "several members' answer word")
        # KMEANS_SCORE_MEMBERS (lane w1445): the same form, and its refusal of a call without the address
        _require(driver.score_members(107) == 7, "several members' scores' answer word")
        var refused = False
        try:
            _ = driver.metadata(KMEANS_SCORE_MEMBERS)
        except error:
            refused = String(error) == kmeans_members_refusal()
        _require(refused, "several members' scores without their request are refused")
    elif unit == 29:
        var unknown = False
        try:
            _ = driver.metadata(KMEANS_NATIVE_COUNT)
        except error:
            unknown = String(error) == "KMeans native ABI: unknown operation"
        _require(unknown, "an operation past the table's count is refused")
    elif unit >= 26:
        # KMEANS_SCORE (lane mf-kmeans5): unit 26 a host score with the
        # resident handle, unit 27 a fold score; the inertia's bits and both
        # status words come back in their slots.
        var fold = KMeansFoldStore(67, 71, 73, 97) if unit == 27 else KMeansFoldStore()
        var handle = 83 if unit == 26 else -1
        var result = driver.score(KMeansScoreRequest(11, 13, 19, 29, 31, 37, 41, 61, True, handle, fold))
        if unit == 27:
            _require(bitcast[DType.uint64](result.inertia) == UInt64(0x8000000000000000),
                "score result keeps signed zero")
            _require(result.finite == 4, "score fold route slot")
        else:
            _require(result.inertia == 1.5 and result.finite == 2, "score inertia and resident route slots")
        _require(result.range_error == 29, "score range slot")
    else:
        var operation = unit - 18
        var expected = String("KMeans native ABI: unknown operation")
        # The refusal text of the admission's own counts (cluster/kmeans_native_api.mojo KMEANS_*_ADDRESSES /
        # _INTS / _FLOATS, the one definition the driver's arrays also read; lane w611: this fixture's
        # hand-written "6 addresses" predated the fit's seventh, the history)
        if operation == KMEANS_FIT:
            expected = kmeans_fit_refusal()
        elif operation == KMEANS_QUERY:
            expected = kmeans_query_refusal()
        elif operation == KMEANS_PREPARE:
            expected = kmeans_prepare_refusal()
        elif operation == KMEANS_RELEASE:
            expected = kmeans_release_refusal()
        elif operation == KMEANS_SCORE:
            expected = kmeans_score_refusal()
        elif operation == KMEANS_FIT_MEMBERS:
            expected = kmeans_members_refusal()
        var refused = False
        try:
            _ = driver.metadata(operation)
        except error:
            refused = String(error) == expected
        _require(refused, "malformed descriptor call refusal")


def test_fixtures() raises:
    check_cases("fixture", KMEANS_CONTRACT_FIXTURES, _fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
