# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CONFORMAL MEMBER'S NATIVE CHECK (lane misc-a2, 2026-12-07): SplitConformalRegressor made by name the way the C
library makes it (core/member_state_ops.mojo `member_state_new_named`: the nested LinearRegression copied by the
construction, its handle bits in NEW word 1), then its admit methods through the core's host call
(core/member_host_door.mojo `member_host_call`), on the host column, against values that follow from the mathematics:

  fit on y = 2 x0 + 1 (six rows, x1 = 0: the least-squares line is exact to float32); conformalize on four rows lying
  1, 2, 3, 4 above it (the scores [1, 2, 3, 4]); each interval is the line -/+ the ceil((m + 1) c)-th smallest score:
  3, 4, 4 for the levels 0.5, 0.7, 0.9 (the last clipped to the largest), in a rank-3 field of shape (6, 2, 3).

The fault arm misca2-conformal-scores (tools/identity_lanes/native_faults.checks) hands the interval request one score
fewer; test_scr_intervals_are_the_score_order_statistics reads the widths. Cost: one six-row fit; serial by nature.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, MEMBER_F32
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR
from core.member_state_ops import member_state_new_named, member_state_free, member_state_nested_of
from core.member_state_table import member_state_find
from core.member_host_door import member_host_call
from core.result_store import ResultArray

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _estimator_value(handle: Int) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_ESTIMATOR, Float64(handle), Int64(handle), String(""))
    v.handles.append(Int64(handle))
    v.nested.append(member_state_nested_of(Int64(handle)))
    return v^


def _call(handle: Int, query: Int, x: List[Float32], rows: Int, y: List[Float32]) raises -> List[ResultArray]:
    """One admit method of the state: X (rows x 2) and, when `y` is not empty, y (rows) as the array block."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = query
    var arrays: List[Int] = [Int(x.unsafe_ptr())]
    var ranks: List[Int64] = [2]
    var dtypes: List[Int64] = [Int64(MEMBER_F32)]
    var x_shape: List[Int64] = [Int64(rows), 2]
    var y_shape: List[Int64] = [Int64(rows)]
    var shapes: List[Int] = [Int(x_shape.unsafe_ptr())]
    if len(y) > 0:
        arrays.append(Int(y.unsafe_ptr()))
        ranks.append(1)
        dtypes.append(Int64(MEMBER_F32))
        shapes.append(Int(y_shape.unsafe_ptr()))
    call.arrays = Int(arrays.unsafe_ptr())
    call.array_count = len(arrays)
    call.array_ranks = Int(ranks.unsafe_ptr())
    call.array_shapes = Int(shapes.unsafe_ptr())
    call.array_dtypes = Int(dtypes.unsafe_ptr())
    var result = List[ResultArray]()
    member_host_call(entry[].plan, entry[].record, MEMBER_OP_PREDICT, call, List[String](), List[SchemaValue](),
                     MemberMatrix(), result)
    _ = len(arrays)
    _ = len(ranks)
    _ = len(dtypes)
    _ = len(x_shape)
    _ = len(y_shape)
    _ = len(shapes)
    _ = len(x)
    _ = len(y)
    return result^


def test_scr_intervals_are_the_score_order_statistics() raises:
    # fit on y = 2 x0 + 1 exactly (six rows: the line is recovered to float32); conformalize on four rows whose y sit
    # 1, 2, 3, 4 above the line: the scores are [1, 2, 3, 4]. Half-widths: the ceil((m + 1) c)-th smallest score,
    # m = 4: c = 0.5 -> 3rd = 3, c = 0.7 -> 4th = 4, c = 0.9 -> 5th > m: the largest, 4 (allow_infinite_bounds False)
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0]
    var y: List[Float32] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
    var xc: List[Float32] = [0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0]
    var yc: List[Float32] = [2.0, 5.0, 8.0, 11.0]
    var lr = member_state_new_named(schema_find(String("LinearRegression")), List[String](), List[SchemaValue]())
    var keys: List[String] = [String("estimator"), String("confidence_level"), String("prefit")]
    var values = List[SchemaValue]()
    values.append(_estimator_value(lr))
    var levels: List[Float64] = [0.5, 0.7, 0.9]
    values.append(SchemaValue(levels^))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    var scr = member_state_new_named(schema_find(String("SplitConformalRegressor")), keys, values)
    member_state_free(member_state_find(lr)[].family, lr)  # the state holds its own copy
    try:
        _ = _call(scr, 1, x, 6, y)    # fit
        _ = _call(scr, 2, xc, 4, yc)  # conformalize
        var out = _call(scr, 3, x, 6, List[Float32]())  # predict_interval
        require(len(out) == 2, "predict_interval answers y_pred and y_pred_intervals, got " + String(len(out)))
        ref iv = out[1]
        require(iv.name == "y_pred_intervals", "the second field is " + iv.name)
        require(iv.rank == 3 and len(iv.shape) == 3, "the intervals are rank 3")
        require(iv.shape[0] == 6 and iv.shape[1] == 2 and iv.shape[2] == 3, "the intervals' shape is (6, 2, 3)")
        var widths: List[Float64] = [3.0, 4.0, 4.0]
        var p = _F64P(unsafe_from_address=Int(iv.data.unsafe_ptr()))
        for r in range(6):
            var line = 2.0 * Float64(r) + 1.0
            for l in range(3):
                var lo = p[r * 6 + l]
                var hi = p[r * 6 + 3 + l]
                require(abs(lo - (line - widths[l])) < 1e-3 and abs(hi - (line + widths[l])) < 1e-3,
                        "row " + String(r) + " level " + String(l) + " is [" + String(lo) + ", " + String(hi)
                        + "], not the line " + String(line) + " -/+ " + String(widths[l]))
        # lane fix-trees-meta (native checks 193a89cbe1: "row 0 level 0 is [4.8e-310, 4.0]"): `p` reads the
        # result's words through an address, so the result is named again here; it was freed at its last named use
        # (`out[1]` above) and the allocator's free-list word overwrote the first interval bound (AGENTS.md part 6)
        _ = len(out)
    finally:
        member_state_free(member_state_find(scr)[].family, scr)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
