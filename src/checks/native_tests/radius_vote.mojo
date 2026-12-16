# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The radius-neighbour vote and average (lane radius-est-1, 2026-11-29),
neighbors/radius_vote.mojo, through the host column the CPU image runs
(`radius_vote_host`, the row bodies the device kernels share), against
scikit-learn's own example (`RadiusNeighborsClassifier` docstring:
X = [[0], [1], [2], [3]], y = [0, 0, 1, 1], radius 1):

    query 1.0: neighbours 0, 1, 2 at 1, 0, 1 -> proba [2/3, 1/3], label 0;
      weights='distance': the zero distance takes the row -> [1, 0]
    query 1.5: neighbours 1, 2 at 0.5, 0.5 -> [1/2, 1/2], the tie to class 0
    query 9.0: no neighbour -> the outlier label's column (class 1) 1.0, label 1;
      an outlier label that is not a class -> all zero and its own value
    the regressor on y as targets: 1/3, 1/2, NaN; weighted 0, 1/2, NaN
    X=None: each point's own id left out of the vote, and the compaction of
      the 4 x 4 self-query CSR to 6 edges with its new row starts
    the two weight refusals (a negative distance; a kept row of underflowed
      weights) and the most-frequent class of a histogram.
"""
from std.memory import bitcast
from std.math import isnan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import ftz, identical_div
from neighbors.radius_vote import (
    RnVoteRequest, radius_vote_host, radius_compact_count_run, radius_compact_run, rn_weights_row,
    rn_most_frequent_code,
)


def _a(values: List[Int32]) -> Int:
    return Int(values.unsafe_ptr())


def _f(values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr())


def _l(values: List[Int64]) -> Int:
    return Int(values.unsafe_ptr())


def _bits(x: Float32) -> UInt32:
    return bitcast[DType.uint32](x)


def _classify(weighted: Bool, want_proba: Bool, outlier_col: Int, outlier_value: Int32,
              mut labels: List[Int32], mut proba: List[Float32], mut counts: List[Int32]) raises:
    var starts: List[Int32] = [0, 3, 5, 5]
    var ids: List[Int64] = [0, 1, 2, 1, 2]
    var dist: List[Float32] = [1.0, 0.0, 1.0, 0.5, 0.5]
    var codes: List[Int32] = [0, 0, 1, 1]
    var uniq: List[Int32] = [0, 1]
    var outliers: List[Int32] = [outlier_value]
    var n_classes: List[Int] = [2]
    var cols: List[Int] = [outlier_col]
    var req = RnVoteRequest(_a(starts), _l(ids), _f(dist), _a(codes), _a(labels), _f(proba), _a(counts), _a(uniq),
                            _a(outliers), 4, 3, 5, 1, want_proba, weighted, False, True, n_classes^, cols^)
    radius_vote_host(req, True)
    _ = starts^
    _ = ids^
    _ = dist^
    _ = codes^
    _ = uniq^
    _ = outliers^


def test_classifier_uniform() raises:
    var labels = List[Int32](length=3, fill=Int32(-7))
    var proba = List[Float32](length=6, fill=Float32(-1))
    var counts = List[Int32](length=3, fill=Int32(-1))
    _classify(False, True, 1, Int32(1), labels, proba, counts)
    var two_thirds = ftz(identical_div(Float32(2), Float32(3)))
    var third = ftz(identical_div(Float32(1), Float32(3)))
    require(_bits(proba[0]) == _bits(two_thirds) and _bits(proba[1]) == _bits(third), "query 1.0 is not [2/3, 1/3]")
    require(proba[2] == Float32(0.5) and proba[3] == Float32(0.5), "query 1.5 is not [1/2, 1/2]")
    require(proba[4] == Float32(0) and proba[5] == Float32(1), "the outlier row is not the outlier class")
    require(counts[0] == 3 and counts[1] == 2 and counts[2] == 0, "kept counts differ")
    _classify(False, False, 1, Int32(1), labels, proba, counts)
    require(labels[0] == 0 and labels[1] == 0 and labels[2] == 1, "labels are not [0, 0, 1]")
    _classify(False, False, -1, Int32(5), labels, proba, counts)
    require(labels[2] == 5, "an outlier label that is not a class is not returned as itself")


def test_classifier_distance() raises:
    var labels = List[Int32](length=3, fill=Int32(-7))
    var proba = List[Float32](length=6, fill=Float32(-1))
    var counts = List[Int32](length=3, fill=Int32(-1))
    _classify(True, True, 1, Int32(1), labels, proba, counts)
    require(proba[0] == Float32(1) and proba[1] == Float32(0), "a zero distance does not take the row")
    require(proba[2] == Float32(0.5) and proba[3] == Float32(0.5), "equal weights are not [1/2, 1/2]")


def _regress(weighted: Bool, skip: Bool, mut out: List[Float32]) raises:
    var starts: List[Int32] = [0, 3, 5, 5]
    var ids: List[Int64] = [0, 1, 2, 1, 2]
    var dist: List[Float32] = [1.0, 0.0, 1.0, 0.5, 0.5]
    var targets: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    var counts = List[Int32](length=3, fill=Int32(-1))
    var req = RnVoteRequest(_a(starts), _l(ids), _f(dist), _f(targets), _f(out), 0, _a(counts), 0, 0, 4, 3, 5, 1,
                            False, weighted, skip, False, List[Int](), List[Int]())
    radius_vote_host(req, False)
    _ = starts^
    _ = ids^
    _ = dist^
    _ = targets^
    _ = counts^


def test_regressor() raises:
    var out = List[Float32](length=3, fill=Float32(-1))
    _regress(False, False, out)
    var third = ftz(identical_div(Float32(1), Float32(3)))
    require(_bits(out[0]) == _bits(third) and out[1] == Float32(0.5) and isnan(out[2]), "uniform mean differs")
    _regress(True, False, out)
    require(out[0] == Float32(0) and out[1] == Float32(0.5) and isnan(out[2]), "weighted mean differs")
    # skip_self: row 0 drops id 0 (ids 1, 2 -> 1/2), row 1 drops id 1 (id 2 -> 1)
    _regress(False, True, out)
    require(out[0] == Float32(0.5) and out[1] == Float32(1), "the self entry is not left out")


def test_compaction() raises:
    # the 4 x 4 self-query CSR of X = [[0], [1], [2], [3]] at radius 1
    var starts: List[Int32] = [0, 2, 5, 8, 10]
    var ids: List[Int64] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3]
    var dist: List[Float32] = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    var new_starts = List[Int32](length=5, fill=Int32(-1))
    var nnz = radius_compact_count_run(_a(starts), _l(ids), 4, True, _a(new_starts))
    require(nnz == 6, "the compacted CSR does not hold 6 edges")
    require(new_starts[0] == 0 and new_starts[1] == 1 and new_starts[2] == 3 and new_starts[3] == 5
            and new_starts[4] == 6, "the compacted row starts differ")
    var out_ids = List[Int32](length=6, fill=Int32(-1))
    var out_data = List[Float32](length=6, fill=Float32(-1))
    radius_compact_run(_a(starts), _l(ids), _f(dist), 4, True, _a(new_starts), _a(out_ids), False, _f(out_data), True)
    var want: List[Int32] = [1, 0, 2, 1, 3, 2]
    for e in range(6):  # small-loop: the six edges
        require(out_ids[e] == want[e] and out_data[e] == Float32(1), "compacted edge " + String(e) + " differs")
    var keep = List[Int32](length=5, fill=Int32(-1))
    require(radius_compact_count_run(_a(starts), _l(ids), 4, False, _a(keep)) == 10, "no-skip count differs")
    _ = starts^
    _ = ids^
    _ = dist^
    _ = new_starts^
    _ = keep^


def test_weight_refusals_and_mode() raises:
    var starts: List[Int32] = [0, 1]
    var ids: List[Int64] = [3]
    var neg: List[Float32] = [-0.0]
    var w = List[Float32](length=1, fill=Float32(0))
    var sp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=_a(starts))
    var ip = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=_l(ids))
    var wp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=_f(w))
    var dneg = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=_f(neg))
    require(rn_weights_row(0, sp, ip, dneg, wp, 0) == 1, "a negative zero distance (1/d = -inf) is not refused")
    var huge: List[Float32] = [bitcast[DType.float32](UInt32(0x7F7FFFFF))]
    var dh = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=_f(huge))
    require(rn_weights_row(0, sp, ip, dh, wp, 0) == 2, "an underflowed weight row is not refused")
    var codes: List[Int32] = [2, 0, 2, 1, 2, 0]
    require(rn_most_frequent_code(_a(codes), 6, 3) == 2, "the most frequent class is not 2")
    var tie: List[Int32] = [1, 0, 1, 0]
    require(rn_most_frequent_code(_a(tie), 4, 2) == 0, "a tie does not go to the lowest class")
    _ = starts^
    _ = ids^
    _ = neg^
    _ = w^
    _ = huge^
    _ = codes^
    _ = tie^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
