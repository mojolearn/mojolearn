# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CORE11 NATIVE CHECK (lane core11, 2026-12-09): the core sides of lane py-thin's items (py-thin-RESULT.md "FOR
core"), one test per mechanism, expected values from the definitions:

  R2      an X taken AS GIVEN admits rank 1 (one column), a plain method still takes rank 2 / 3 only.
  sizing  a refused X rank answers the ADMISSION's words (the 1-D reshape hint), the same text the call raises.
  R3      a method's array block takes a DESCRIBED entry (`mojolearn_strided`): by pointer when dense in a declared
          dtype, converted once otherwise (int16 -> int64), refused by the block's own rank words after admission.
  R3/R6   the label sets take described samples (a strided one copied in order); an EMPTY described sample's dtype is
          never read (a bool / datetime word of extent 0 is no refusal).
  R7      an ARRAY LIST item given as no array (NULL data) is refused in the list's `none_item_text` (signal.waverec;
          needs the regenerated function table: tools/ops/gen_function_schema.py).

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.admission_array import (
    admission_x_ranks, admission_rank_text, ADMIT_RANK_1, ADMIT_RANK_2, ADMIT_LAYOUT_STRIDED, ADMIT_STRIDED_WORDS,
)
from core.member_schema_types import METHOD_X_VECTOR_ROW, METHOD_X_IMAGES
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_array_block import member_array_block
from core.member_call_forms import member_call_label_sets
from core.member_abi import MemberCall, MEMBER_I64, MEMBER_F64
from core.member_abi import MEMBER_BOOL, MEMBER_U8  # lane core-audit3: the flag field's digest
from core.device_route import DeviceRoute, DEVICE_CPU
from core.function_call import FunctionView, function_admit_lists, function_list_none_items, _nest_outputs
from core.function_digest import function_digest_text, function_digest_field
from core.result_store import ResultArray
from core.member_schema_types import SCHEMA_DTYPE_TEXT, SchemaValue, SCHEMA_VALUE_INT
from core.member_abi import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED
from core.member_state_ops import member_state_new_named, member_state_free
from core.member_state_table import member_state_find
from core.function_route import function_find, function_plan_at

#: capi/mojolearn_core.h words a descriptor carries (core/admission_array.mojo ADMIT_DTYPE_*)
comptime _DT_I16 = 17
comptime _DT_BOOL = 16


def _descriptor(data: Int, dtype: Int, extents: List[Int], strides: List[Int]) -> List[Int64]:
    """A `mojolearn_strided` descriptor (core/admission_array.mojo THE DESCRIPTOR): data, dtype, rank, unit 0, flags 0,
    count 0, the extents, the BYTE strides."""
    var d = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    d[0] = Int64(data)
    d[1] = Int64(dtype)
    d[2] = Int64(len(extents))
    for a in range(len(extents)):  # small-loop(one array's axes)
        d[6 + a] = Int64(extents[a])
        d[14 + a] = Int64(strides[a])
    return d^


def test_given_x_admits_rank_1() raises:
    # R2: a given X's rank 1 (bit 1 << 1) beside 2 and 3; a plain method's ranks 2 and 3 only
    require((admission_x_ranks(0, True) & ADMIT_RANK_1) != 0, "a given X admits rank 1 (one column)")
    require((admission_x_ranks(0, False) & ADMIT_RANK_1) == 0, "a plain X does not admit rank 1")
    require(admission_x_ranks(0, False) == (ADMIT_RANK_2 | 8), "a plain X is rank 2 or 3")
    require((admission_x_ranks(METHOD_X_VECTOR_ROW, False) & ADMIT_RANK_1) != 0, "a row method admits rank 1")
    require((admission_x_ranks(METHOD_X_IMAGES, True) & 16) != 0 and (admission_x_ranks(METHOD_X_IMAGES, True)
            & ADMIT_RANK_1) == 0, "images: rank 4, and no rank 1 even for a given kind (the form decides first)")


def test_sizing_refusal_is_the_admissions_words() raises:
    # the 1-D X of predict: scikit-learn's hint, the text `_strided_in` raises for the call itself
    var text = admission_rank_text("X", 1, admission_x_ranks(0, False))
    require(text.startswith("ValueError: Expected a 2D array for X, got a 1D array instead"), "the hint: " + text)
    var five = admission_rank_text("X", 5, admission_x_ranks(0, False))
    require(five == "ValueError: X must have 2 or 3 dimensions, got 5", "rank 5: " + five)


def _check_method() raises -> Int:
    var index = schema_find("CausalLM")
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, "check")
    require(m >= 0 and len(e.methods[m].arrays) == 1, "CausalLM.check declares one array (ids: I32 / I64, rank 2)")
    return index


def test_block_takes_a_described_entry_by_pointer() raises:
    var index = _check_method()
    ref e = schema_estimator_ref(index)[]
    ref m = e.methods[schema_method_find(e, "check")]
    var ids = List[Int64](length=6, fill=Int64(4))
    var desc = _descriptor(Int(ids.unsafe_ptr()), MEMBER_I64, [2, 3], [24, 8])
    var data: List[Int] = [Int(desc.unsafe_ptr())]
    var ranks: List[Int64] = [2]
    var shapes: List[Int] = [0]
    var dtypes: List[Int64] = [Int64(MEMBER_I64 | ADMIT_LAYOUT_STRIDED)]
    var block = member_array_block(m, e.name, 1, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                                   Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    require(not block.through, "a described entry is the block's own words")
    require(len(block.ptrs) == 1 and block.ptrs[0] == Int(ids.unsafe_ptr()), "a dense int64 entry is taken by pointer")
    require(block.ranks[0] == 2 and block.dtypes[0] == Int64(MEMBER_I64), "rank 2, dtype int64 (no strided bit)")
    require(len(block.admitted) == 1 and len(block.admitted[0]) == 0, "nothing copied")
    var extents = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=block.shapes[0])
    require(extents[0] == 2 and extents[1] == 3, "the extents are the descriptor's words")
    _ = len(data)
    _ = len(ids)
    _ = len(desc)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_block_converts_a_described_int16_entry() raises:
    var index = _check_method()
    ref e = schema_estimator_ref(index)[]
    ref m = e.methods[schema_method_find(e, "check")]
    var words: List[Int16] = [1, -2, 3, 4]
    var desc = _descriptor(Int(words.unsafe_ptr()), _DT_I16, [2, 2], [4, 2])
    var data: List[Int] = [Int(desc.unsafe_ptr())]
    var ranks: List[Int64] = [2]
    var shapes: List[Int] = [0]
    var dtypes: List[Int64] = [Int64(_DT_I16 | ADMIT_LAYOUT_STRIDED)]
    var block = member_array_block(m, e.name, 1, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                                   Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    require(block.dtypes[0] == Int64(MEMBER_I64), "int16 converted once to int64 (the declaration's integer dtype)")
    var got = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=block.ptrs[0])
    require(got[0] == 1 and got[1] == -2 and got[2] == 3 and got[3] == 4, "the values in C order")
    require(len(block.admitted) == 1 and len(block.admitted[0]) > 0, "the copy is the block's")
    _ = len(data)
    _ = len(words)
    _ = len(desc)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_block_refuses_a_described_rank_in_its_words() raises:
    var index = _check_method()
    ref e = schema_estimator_ref(index)[]
    ref m = e.methods[schema_method_find(e, "check")]
    var ids = List[Int64](length=8, fill=Int64(1))
    var desc = _descriptor(Int(ids.unsafe_ptr()), MEMBER_I64, [2, 2, 2], [32, 16, 8])
    var data: List[Int] = [Int(desc.unsafe_ptr())]
    var ranks: List[Int64] = [3]
    var shapes: List[Int] = [0]
    var dtypes: List[Int64] = [Int64(MEMBER_I64 | ADMIT_LAYOUT_STRIDED)]
    var refused = String("")
    try:
        _ = member_array_block(m, e.name, 1, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                               Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    except error:
        refused = String(error)
    require(refused.byte_length() > 0, "a rank-3 entry is refused")
    require(refused.find("must have") < 0, "in the block's words, not the admission's: " + refused)
    _ = len(data)
    _ = len(ids)
    _ = len(desc)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_label_sets_take_described_samples() raises:
    # {3, 1} dense int64; {} an EMPTY bool descriptor (its dtype never read); {7, 9} int64 at a 16-byte stride (copied)
    var a: List[Int64] = [3, 1]
    var spaced: List[Int64] = [7, 0, 9, 0]
    var nothing = List[UInt8](length=1, fill=UInt8(0))
    var da = _descriptor(Int(a.unsafe_ptr()), MEMBER_I64, [2], [8])
    var db = _descriptor(Int(nothing.unsafe_ptr()), _DT_BOOL, [0], [1])
    var dc = _descriptor(Int(spaced.unsafe_ptr()), MEMBER_I64, [2], [16])
    var datas: List[Int] = [Int(da.unsafe_ptr()), Int(db.unsafe_ptr()), Int(dc.unsafe_ptr())]
    var ranks: List[Int64] = [1, 1, 1]
    var shapes: List[Int] = [0, 0, 0]
    var dtypes: List[Int64] = [Int64(MEMBER_I64 | ADMIT_LAYOUT_STRIDED), Int64(_DT_BOOL | ADMIT_LAYOUT_STRIDED),
                               Int64(MEMBER_I64 | ADMIT_LAYOUT_STRIDED)]
    var call = MemberCall(DeviceRoute(DEVICE_CPU))
    var held_x = List[Float32]()
    var held_y = List[UInt8]()
    var took = member_call_label_sets(String("MultiLabelBinarizer"), 3, 0, Int(datas.unsafe_ptr()),
                                      Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()),
                                      call, held_x, held_y)
    require(took, "the label sets took the block")
    require(call.y.rows == 4 and call.y.dtype == MEMBER_I64, "four int64 labels")
    var y = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.y.data)
    require(y[0] == 3 and y[1] == 1 and y[2] == 7 and y[3] == 9, "the labels in sample order, the strided one in order")
    require(held_x[0] == 2.0 and held_x[1] == 0.0 and held_x[2] == 2.0, "the counts 2, 0, 2")
    _ = len(datas)
    _ = len(a)
    _ = len(spaced)
    _ = len(nothing)
    _ = len(da)
    _ = len(db)
    _ = len(dc)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)
    _ = len(held_x)
    _ = len(held_y)


def test_array_list_none_item_refused() raises:
    # R7: signal.waverec's coefficients, one item given as no array
    var plan = function_plan_at(function_find(String("signal.waverec")))
    var keys: List[String] = ["coeffs", "coeffs"]
    var items = function_admit_lists(plan[], keys)
    var c = List[Float64](length=4, fill=1.0)
    var arrays = List[FunctionView]()
    arrays.append(FunctionView(Int(c.unsafe_ptr()), 4, 0, MEMBER_F64))
    arrays.append(FunctionView.no_array())  # lane core12: the None mark (capi `_c_views`), not `data == 0`
    var refused = String("")
    try:
        function_list_none_items(plan[], items, arrays)
    except error:
        refused = String(error)
    require(refused == "ValueError: mojolearn.signal.waverec: a detail coefficient of None is not available",
            "a None coefficient in the schema's words: " + refused)
    var whole = List[FunctionView]()
    whole.append(FunctionView(Int(c.unsafe_ptr()), 4, 0, MEMBER_F64))
    whole.append(FunctionView(Int(c.unsafe_ptr()), 4, 0, MEMBER_F64))
    function_list_none_items(plan[], items, whole)  # every item an array: nothing refused
    _ = len(c)


def _f64_field(name: String, values: List[Float64]) -> ResultArray:
    var bytes = List[UInt8](length=len(values) * 8, fill=UInt8(0))
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a few check values)
        w[i] = values[i]
    return ResultArray(name.copy(), MEMBER_F64, 1, len(values), 0, bytes^)


def _text_field(name: String, text: String) -> ResultArray:
    var bytes = List[UInt8]()
    var b = text.as_bytes()
    for i in range(len(b)):  # small-loop(one text's bytes)
        bytes.append(b[i])
    bytes.append(UInt8(0))
    return ResultArray(name.copy(), SCHEMA_DTYPE_TEXT, 1, 1, 0, bytes^)


def test_digest_outputs() raises:
    # item 2: the digest of named fields, in name order whatever the listed order, an absent name left out, a changed
    # value a changed digest; the field is ONE str (TEXT rank 0) of 64 hex digits
    var fields = List[ResultArray]()
    fields.append(_f64_field("x", [1.0, 2.0]))
    fields.append(_text_field("message", "Optimization terminated successfully."))
    var ab: List[String] = ["x", "message"]
    var ba: List[String] = ["message", "x", "jac"]
    var one = function_digest_text(String("minimize"), fields, ab)
    var two = function_digest_text(String("minimize"), fields, ba)
    require(one.byte_length() == 64 and one == two, "the same digest in any listed order, jac absent: " + one)
    var other = List[ResultArray]()
    other.append(_f64_field("x", [1.0, 2.5]))
    other.append(_text_field("message", "Optimization terminated successfully."))
    require(function_digest_text(String("minimize"), other, ab) != one, "a changed value changes the digest")
    var field = function_digest_field(String("digest_"), one)
    require(field.rank == 0 and field.dtype == SCHEMA_DTYPE_TEXT and len(field.data) == 65, "one NUL-ended str")


def test_digest_of_a_flag_field() raises:
    # lane core-audit3: linprog's / minimize's `success` is a BOOL field ("text": "bool"): hashed as numpy's bool
    # ("|b1"), never refused, and told from the same bytes as uint8 ("|u1"); a scalar flag (rank 0) too
    var flags: List[UInt8] = [1, 0]
    var as_bool = List[ResultArray]()
    as_bool.append(ResultArray(String("success"), MEMBER_BOOL, 1, 2, 0, flags.copy()))
    var as_u8 = List[ResultArray]()
    as_u8.append(ResultArray(String("success"), MEMBER_U8, 1, 2, 0, flags.copy()))
    var names: List[String] = ["success"]
    var b = function_digest_text(String("linprog"), as_bool, names)
    var u = function_digest_text(String("linprog"), as_u8, names)
    require(b.byte_length() == 64 and u.byte_length() == 64 and b != u, "bool and uint8 hash apart: " + b)
    var one_flag = List[ResultArray]()
    var flag: List[UInt8] = [1]
    one_flag.append(ResultArray(String("success"), MEMBER_BOOL, 0, 1, 0, flag^))
    require(function_digest_text(String("minimize"), one_flag, names).byte_length() == 64, "a scalar flag is hashed")


def test_resample_one_item_is_itself() raises:
    # item 3 (needs the regenerated function table: resample's "one_item_itself"): one unnamed array answers
    # "resampled" itself; two answer "resampled.0", "resampled.1" listed as a LIST in "@nesting"
    var plan = function_plan_at(function_find(String("resample.resample")))
    var one_items = List[List[Int]]()
    var first: List[Int] = [0]
    one_items.append(first^)
    var fields = List[ResultArray]()
    fields.append(_f64_field("resampled.0", [3.0, 1.0, 2.0]))
    _nest_outputs(plan[], one_items, fields)
    var found = False
    for i in range(len(fields)):  # small-loop(the RESULT's fields)
        found = found or fields[i].name == "resampled"
        require(fields[i].name != "@nesting", "one array is no list")
    require(found, "one array is answered as itself")
    var two_items = List[List[Int]]()
    var both: List[Int] = [0, 1]
    two_items.append(both^)
    var pair = List[ResultArray]()
    pair.append(_f64_field("resampled.0", [3.0, 1.0]))
    pair.append(_f64_field("resampled.1", [4.0, 5.0]))
    _nest_outputs(plan[], two_items, pair)
    var listed = False
    for i in range(len(pair)):  # small-loop(the RESULT's fields)
        if pair[i].name == "@nesting":
            listed = True
    require(listed, "two arrays are a LIST in the RESULT's nesting")


def _mask_of(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """The kind-exact mask of a state made by name (made, read, freed)."""
    var h = member_state_new_named(schema_find(name), keys, values)
    var entry = member_state_find(h)
    var mask = entry[].record.mask
    var family = entry[].family
    member_state_free(family, h)
    return mask


def test_item6_traced_kinds_off_the_process_lock() raises:
    # item 6: the recurrent models and the CNN layers that keep no other state's words run under their own lock; the
    # CNN layers that keep a session tensor's words for a later backward (Conv, BatchNorm, BasicBlock) stay
    var both = MEMBER_GIL_FREE | MEMBER_STATE_LOCKED
    var none_keys = List[String]()
    var none_values = List[SchemaValue]()
    var free: List[String] = ["LSTMRegressor", "LSTMClassifier", "Dropout2d"]
    for k in range(len(free)):  # small-loop(the freed kinds)
        require((_mask_of(free[k], none_keys, none_values) & both) == both, free[k] + " carries both bits")
    var pool_keys: List[String] = ["kernel_size"]
    var pool_values = List[SchemaValue]()
    pool_values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
    require((_mask_of(String("MaxPool2d"), pool_keys, pool_values) & both) == both, "MaxPool2d carries both bits")
    var conv_keys: List[String] = ["in_channels", "out_channels", "kernel_size"]
    var conv_values = List[SchemaValue]()
    for _ in range(3):  # small-loop(three ones)
        conv_values.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")))
    require((_mask_of(String("Conv2d"), conv_keys, conv_values) & MEMBER_STATE_LOCKED) == 0,
            "Conv2d stays on the process lock (its kept session tensor words)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
