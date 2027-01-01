# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RUNTIME-DECISIONS NATIVE CHECK (lane runtime-decisions, 2026-12-09): the decisions the hand-written Python
runtime (python_capi/mojolearn_capi/_runtime.py) used to make after the core answered, now made by the core for every
adapter, checked on the host column through the core bodies the C library calls:

  the staged answer (schema "staged_by"; was `_rank3`): a fitted RandomForestRegressor(n_estimators=3)'s
  staged_predict is presented at rank 3 (rows, 3, outputs) by mojolearn_member_output_form's body
  (core/member_present_entry.mojo `member_present_output`), a DecisionTreeRegressor's at (rows, 1, outputs), and a
  plain predict keeps its vector or matrix rank;
  the shaped draw (an output's "shape_block"; was `_shaped`): a field is laid out at the extents an integer block holds
  (rank 2, rank 3, rank 0 for none) and extents that do not cover its values are refused
  (core/member_result.mojo `member_result_shaped_by`);
  the regressors (was `_exog_rows` / `_series_of`): a forecaster's exog given by name is its X, its float32 words
  copied once in its own rows x cols and the keyword taken out (core/member_call_forms.mojo `member_call_exog`), and
  any of Python's ranks laid out (series * steps) x n_exog by origin/main's leading-axis rules, a wrong shape left
  for the member's refusal (tsa/forecast_member.mojo `forecast_exog_rows`).

Fault arm (tools/identity_lanes/native_faults.checks): runtime-decisions-stages (`_stages_of` answers no stage count:
the staged answer falls back to the matrix rank, test_staged_answer_is_rank3 fails).
Cost: two eight-row fits. Serial: each test makes and frees states in the one process-wide member state table.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_OP_PREDICT, MEMBER_OP_FIT
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.member_result import member_result_shaped_by, member_result_negative, member_result_list_by
from core.result_store import ResultNesting
from core.result_store import ResultArray
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import SCHEMA_VALUE_ARRAY
from core.member_call_forms import member_call_exog, member_call_columns
from core.member_dtypes import MEMBER_F64, MEMBER_NONE
from metrics.metrics_fn_out import FnOut
from tsa.exog_rows import forecast_exog_rows
from core.device_route import DeviceRoute, DEVICE_CPU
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


def test_exog_layout_from_any_rank() raises:
    # (series 2, n_obs 3, n_exog 2) as the X_STEPS rows 2 x 6 and (series 2, n_obs 3) as 2 x 3 are re-read as
    # (series * steps) rows; (1, 3, 2) of one series as 3 x 2; (n, e) and (n,) already n rows are kept; a (6, 1)
    # regressor of three observations is NOT re-read (origin/main refused it: audit runtime-decisions)
    var words = List[Float32](length=12, fill=Float32(0.0))
    var cube = forecast_exog_rows(MemberMatrix(Int(words.unsafe_ptr()), 2, 6, MEMBER_F32), 6, 2)
    require(cube.rows == 6 and cube.cols == 2 and cube.stride == 2, "(2, 3, 2) laid out as " + String(cube.rows)
            + " x " + String(cube.cols))
    var batch = forecast_exog_rows(MemberMatrix(Int(words.unsafe_ptr()), 2, 3, MEMBER_F32), 6, 2)
    require(batch.rows == 6 and batch.cols == 1, "(2, 3) of two series laid out as " + String(batch.rows) + " x "
            + String(batch.cols))
    var single = forecast_exog_rows(MemberMatrix(Int(words.unsafe_ptr()), 1, 6, MEMBER_F32), 3, 1)
    require(single.rows == 3 and single.cols == 2, "(1, 3, 2) of one series laid out as " + String(single.rows)
            + " x " + String(single.cols))
    var matrix = forecast_exog_rows(MemberMatrix(Int(words.unsafe_ptr()), 3, 2, MEMBER_F32), 3, 1)
    require(matrix.rows == 3 and matrix.cols == 2, "(3, 2) was not kept")
    var wrong = forecast_exog_rows(MemberMatrix(Int(words.unsafe_ptr()), 6, 1, MEMBER_F32), 3, 1)
    require(wrong.rows == 6 and wrong.cols == 1, "a (6, 1) regressor of three observations was re-read as "
            + String(wrong.rows) + " x " + String(wrong.cols))
    _ = len(words)


def test_exog_by_name_is_the_regressors() raises:
    var index = schema_find(String("ARIMA"))
    ref e = schema_estimator_ref(index)[]
    var keys: List[String] = [String("exog")]
    var values = List[SchemaValue]()
    var cells: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    values.append(SchemaValue(SCHEMA_VALUE_ARRAY, cells^, 2, List[String]()))
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held = List[Float32]()
    member_call_exog(e, MEMBER_OP_FIT, 0, True, call, keys, values, held)
    require(len(keys) == 0 and len(values) == 0, "the exog keyword was left among the keywords")
    require(call.x.rows == 3 and call.x.cols == 2 and call.x.dtype == MEMBER_F32, "the (3, 2) regressors came as "
            + String(call.x.rows) + " x " + String(call.x.cols))
    require(len(held) == 6 and held[5] == Float32(6.0), "the regressors' words were not copied in order")
    # a method that does not declare the exog input keeps its "exog" keyword (MixedLM.predict's param)
    var other: List[String] = [String("exog")]
    var other_values = List[SchemaValue]()
    var more: List[Float64] = [1.0]
    other_values.append(SchemaValue(SCHEMA_VALUE_ARRAY, more^, 0, List[String]()))
    var plain = MemberCall(DeviceRoute(DEVICE_CPU))
    var none_held = List[Float32]()
    member_call_exog(e, MEMBER_OP_PREDICT, 99, False, plain, other, other_values, none_held)
    require(len(other) == 1 and plain.x.rows == 0, "a method without the exog input took the keyword")


def test_columns_are_stacked_by_the_core() raises:
    # audit runtime-decisions (was python_capi `_columns` / `_structured_y`): NonlinearMixedEffects.fit(ID, TIME) as
    # "X.0" / "X.1" and a structured y's two fields as "y.0" / "y.1": one row-major float64 block each, the keywords
    # taken out; a missing column refused in origin/main's words; unequal lengths refused
    var index = schema_find(String("NonlinearMixedEffects"))
    ref e = schema_estimator_ref(index)[]
    var ids: List[Float64] = [1.0, 1.0, 2.0]
    var times: List[Float64] = [0.0, 0.5, 0.0]
    var events: List[Float64] = [1.0, 0.0, 1.0]
    var durations: List[Float64] = [3.0, 4.5, 6.0]
    var keys: List[String] = [String("X.1"), String("X.0"), String("y.0"), String("y.1")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_ARRAY, times^, 0, List[String]()))
    values.append(SchemaValue(SCHEMA_VALUE_ARRAY, ids^, 0, List[String]()))
    values.append(SchemaValue(SCHEMA_VALUE_ARRAY, events^, 0, List[String]()))
    values.append(SchemaValue(SCHEMA_VALUE_ARRAY, durations^, 0, List[String]()))
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held_x = List[Float64]()
    var held_y = List[Float64]()
    member_call_columns(e, MEMBER_OP_FIT, 0, True, call, keys, values, held_x, held_y)
    require(len(keys) == 0 and len(values) == 0, "the column keywords were left among the keywords")
    require(call.x.rows == 3 and call.x.cols == 2 and call.x.dtype == MEMBER_F64, "X's columns came as "
            + String(call.x.rows) + " x " + String(call.x.cols))
    require(held_x[0] == 1.0 and held_x[1] == 0.0 and held_x[4] == 2.0 and held_x[5] == 0.0,
            "X's columns were not stacked row-major in their order (X.0 first)")
    require(call.y.rows == 3 and call.y.cols == 2 and held_y[2] == 0.0 and held_y[3] == 4.5,
            "y's fields were not stacked as (event, time) rows")
    var gap_keys: List[String] = [String("X.1")]
    var gap_values = List[SchemaValue]()
    var one: List[Float64] = [0.0, 0.5]
    gap_values.append(SchemaValue(SCHEMA_VALUE_ARRAY, one^, 0, List[String]()))
    var gap_call = MemberCall(DeviceRoute(DEVICE_CPU))
    var gx = List[Float64]()
    var gy = List[Float64]()
    var refused = False
    try:
        member_call_columns(e, MEMBER_OP_FIT, 0, True, gap_call, gap_keys, gap_values, gx, gy)
    except error:
        refused = String(error).find("ID, TIME are given together") >= 0
    require(refused, "TIME without ID was not refused in origin/main's words")
    var odd_keys: List[String] = [String("y.0"), String("y.1")]
    var odd_values = List[SchemaValue]()
    var three: List[Float64] = [1.0, 0.0, 1.0]
    var two: List[Float64] = [3.0, 4.5]
    odd_values.append(SchemaValue(SCHEMA_VALUE_ARRAY, three^, 0, List[String]()))
    odd_values.append(SchemaValue(SCHEMA_VALUE_ARRAY, two^, 0, List[String]()))
    var odd_call = MemberCall(DeviceRoute(DEVICE_CPU))
    var ox = List[Float64]()
    var oy = List[Float64]()
    var unequal = False
    try:
        member_call_columns(e, MEMBER_OP_FIT, 0, True, odd_call, odd_keys, odd_values, ox, oy)
    except:
        unequal = True
    require(unequal, "columns of 3 and 2 values were stacked")


def test_list_of_arrays_form() raises:
    # audit runtime-decisions (THE LIST-OF-ARRAYS RESULT FORM; was the adapters' `_split_cols` / `_split_by`): a 2 x 5
    # float32 answer cut by columns into (2, 2) and (2, 3) parts "proba.0" / "proba.1" with "@nesting" a LIST of 2; the
    # same values cut by rows (1 + 1); sizes that do not cover the answer refused
    var words = List[UInt8](length=40, fill=UInt8(0))
    var f = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(10):  # small-loop(the fixture's ten values)
        f[i] = Float32(i)
    var result = List[ResultArray]()
    result.append(ResultArray(String("proba"), MEMBER_F32, 2, 2, 5, words.copy()))
    var nesting = ResultNesting()
    var sizes: List[Int] = [2, 3]
    member_result_list_by(result, 0, sizes, True, nesting)
    require(len(result) == 2 and result[0].name == "proba.0" and result[1].name == "proba.1",
            "the parts are not proba.0, proba.1")
    require(result[0].rows == 2 and result[0].cols == 2 and result[1].cols == 3, "the parts' shapes are wrong")
    var p1 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(result[1].data.unsafe_ptr()))
    require(p1[0] == Float32(2.0) and p1[3] == Float32(7.0), "part 1 does not hold columns 2 .. 4 of each row")
    var declared = nesting.fields()
    require(len(declared) == 3, "the list was not declared in @nesting")
    var by_rows = List[ResultArray]()
    by_rows.append(ResultArray(String("groups"), MEMBER_F32, 2, 2, 5, words.copy()))
    var row_nesting = ResultNesting()
    var halves: List[Int] = [1, 1]
    member_result_list_by(by_rows, 0, halves, False, row_nesting)
    var r1 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(by_rows[1].data.unsafe_ptr()))
    require(by_rows[1].rows == 1 and by_rows[1].cols == 5 and r1[0] == Float32(5.0), "the second row part is wrong")
    var short = List[ResultArray]()
    short.append(ResultArray(String("proba"), MEMBER_F32, 2, 2, 5, words.copy()))
    var short_nesting = ResultNesting()
    var four: List[Int] = [2, 2]
    var refused = False
    try:
        member_result_list_by(short, 0, four, True, short_nesting)
    except error:
        refused = String(error).find("cover 4 of the answer's 5 columns") >= 0
    require(refused, "sizes covering 4 of 5 columns were not refused in the SPLIT rule's words")
    _ = len(words)
    # (lane cxc-checks, 2026-12-11) p1 and r1 read the parts after their lists' last named use: named here (AGENTS.md
    # part 6; ASAP destruction runs after every sub-expression)
    _ = result^
    _ = by_rows^


def test_absent_answer_is_none() raises:
    # audit runtime-decisions (was python_capi `_undefined_as`): an undefined cohen_kappa_score with no number to
    # replace it is the explicit absent field (MOJOLEARN_DTYPE_NONE, nothing stored), never a NaN for an adapter to test
    var res = FnOut()
    res.absent(String("score"))
    res.f64(String("other"), 0.5)
    require(len(res.fields) == 2 and res.fields[0].dtype == MEMBER_NONE and res.fields[0].count() == 0,
            "the absent answer is not a NONE field of no values")
    require(res.fields[1].dtype == MEMBER_F64 and res.fields[1].count() == 1, "a number beside it was disturbed")


def test_negative_word_is_none() raises:
    # a schedule's total_steps -1 is Python's None (an output's "none_negative"); 0 and 8 are numbers
    var words: List[Int64] = [-1, 0, 8]
    require(member_result_negative(MemberMatrix(Int(words.unsafe_ptr()), 1, 1, MEMBER_I64)), "-1 was not None")
    require(not member_result_negative(MemberMatrix(Int(words.unsafe_ptr()) + 8, 1, 1, MEMBER_I64)), "0 was None")
    require(not member_result_negative(MemberMatrix(Int(words.unsafe_ptr()) + 16, 1, 1, MEMBER_I64)), "8 was None")
    require(not member_result_negative(MemberMatrix(Int(words.unsafe_ptr()), 1, 3, MEMBER_I64)),
            "a block of three values was read as one word")
    _ = len(words)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
