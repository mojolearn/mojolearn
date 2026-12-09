# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE RUNTIME-DECISIONS NATIVE CHECK (lane runtime-decisions, 2026-12-09): the decisions the hand-written Python
runtime (python_capi/mojolearn_capi/_runtime.py) used to make after the core answered, now made by the core for every
adapter, checked on the host column through the core bodies the C library calls:

  the staged answer (schema "staged_by"; was `_rank3`): a fitted RandomForestRegressor(n_estimators=3)'s
  staged_predict is presented at rank 3 (rows, 3, outputs) by mojolearn_member_output_form's body
  (core/member_present_entry.mojo `member_present_output`), a DecisionTreeRegressor's at (rows, 1, outputs), and a
  plain predict keeps its vector or matrix rank;
  the shaped draw (an output's "shape_block"; was `_shaped`): a field is laid out at the extents an integer block holds
  (rank 2, rank 3, rank 0 for none) and extents that do not cover its values are refused
  (core/member_result.mojo `member_result_shaped_by`).

Fault arm (tools/identity_lanes/native_faults.checks): runtime-decisions-stages (`_stages_of` answers no stage count:
the staged answer falls back to the matrix rank, test_staged_answer_is_rank3 fails).
Cost: two eight-row fits. Serial: each test makes and frees states in the one process-wide member state table.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I64, MEMBER_OP_PREDICT
from core.member_result import member_result_shaped_by
from core.result_store import ResultArray
from core.member_schema import schema_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT
from core.member_state_ops import member_state_new_named, member_state_free, member_state_fit
from core.member_state_table import member_state_find
from core.member_present_entry import member_present_output

#: the trees' staged_predict query (src/core/schema/forest.json, tree.json: "query": 77)
comptime _Q_STAGED = 77


def _fitted(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """A state of class `name` fitted on eight rows of two features (a regression target)."""
    var x: List[Float32] = [0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 1.0, 5.0, 0.0, 6.0, 1.0, 7.0, 0.0]
    var y: List[Float32] = [1.0, 3.5, 5.0, 7.5, 9.0, 11.5, 13.0, 15.5]
    var h = member_state_new_named(schema_find(name), keys, values)
    var entry = member_state_find(h)
    var fit = MemberCall(entry[].plan.route, entry[].state)
    fit.x = MemberMatrix(Int(x.unsafe_ptr()), 8, 2, MEMBER_F32)
    fit.y = MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F32)
    member_state_fit(entry, fit, 0, 8, 2, List[String](), List[SchemaValue]())
    _ = len(x)
    _ = len(y)
    return h


def _staged_form(h: Int, query: Int) raises -> List[Int]:
    """[rows, cols, dtype, rank, extent0, extent1, extent2, call form] of a coming 4-row call of (PREDICT, query)."""
    var entry = member_state_find(h)
    return member_present_output(entry[].plan, entry[].record, entry[].state, MEMBER_OP_PREDICT, query, False, 0, 4,
                                 2, 0, -1)


def test_staged_answer_is_rank3() raises:
    var keys: List[String] = [String("n_estimators")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, 3.0, Int64(3), String("")))
    var forest = _fitted(String("RandomForestRegressor"), keys, values)
    try:
        var form = _staged_form(forest, _Q_STAGED)
        require(form[3] == 3, "the forest's staged answer has rank " + String(form[3]) + ", not 3")
        require(form[4] == 4 and form[5] == 3, "the staged extents are (" + String(form[4]) + ", " + String(form[5])
                + ", ...), not (4, 3, ...)")
        require(form[5] * form[6] == form[1], "rank-3 extents " + String(form[5]) + " x " + String(form[6])
                + " do not cover the " + String(form[1]) + " columns")
        var plain = _staged_form(forest, -1)
        require(plain[3] == 1 or plain[3] == 2, "the forest's plain predict has rank " + String(plain[3]))
    finally:
        member_state_free(member_state_find(forest)[].family, forest)


def test_single_tree_stage_count_is_one() raises:
    var tree = _fitted(String("DecisionTreeRegressor"), List[String](), List[SchemaValue]())
    try:
        var form = _staged_form(tree, _Q_STAGED)
        require(form[3] == 3 and form[5] == 1, "the tree's staged answer is rank " + String(form[3]) + " with "
                + String(form[5]) + " stages, not rank 3 with 1")
        require(form[6] == form[1], "one stage holds every column")
    finally:
        member_state_free(member_state_find(tree)[].family, tree)


def _field_of(count: Int) -> ResultArray:
    """A float32 vector field of `count` values (as an export block's copy makes it)."""
    var data = List[UInt8](length=4 * count, fill=UInt8(0))
    return ResultArray(String("values"), MEMBER_F32, 1, count, 0, data^)


def test_shape_block_lays_out_the_field() raises:
    # (2, 3): rank 2; (2, 1, 3): rank 3 with every extent kept; no extents: rank 0 (Python's scalar for size=None)
    var two: List[Int64] = [2, 3]
    var field = _field_of(6)
    member_result_shaped_by(field, MemberMatrix(Int(two.unsafe_ptr()), 1, 2, MEMBER_I64))
    require(field.rank == 2 and field.rows == 2 and field.cols == 3, "(2, 3) laid out as rank " + String(field.rank)
            + " " + String(field.rows) + " x " + String(field.cols))
    var three: List[Int64] = [2, 1, 3]
    var cube = _field_of(6)
    member_result_shaped_by(cube, MemberMatrix(Int(three.unsafe_ptr()), 1, 3, MEMBER_I64))
    require(cube.rank == 3 and cube.extent(0) == 2 and cube.extent(1) == 1 and cube.extent(2) == 3,
            "(2, 1, 3) laid out as rank " + String(cube.rank))
    var none = List[Int64]()
    var one = _field_of(1)
    member_result_shaped_by(one, MemberMatrix(Int(none.unsafe_ptr()), 0, 0, MEMBER_I64))
    require(one.rank == 0, "no extents laid out as rank " + String(one.rank) + ", not 0")
    var short: List[Int64] = [4]
    var wrong = _field_of(6)
    var refused = False
    try:
        member_result_shaped_by(wrong, MemberMatrix(Int(short.unsafe_ptr()), 1, 1, MEMBER_I64))
    except:
        refused = True
    require(refused, "extents of 4 values were taken for a field of 6")
    _ = len(two)
    _ = len(three)
    _ = len(none)
    _ = len(short)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
