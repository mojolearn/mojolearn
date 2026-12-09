# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE THIN5-CORE NATIVE CHECK (lane thin5-core, 2026-12-09, D3): the last decisions of the Python adapter's runtime
(python_capi/mojolearn_capi/_runtime.py `_chains`, `_unchain`, `_per_key`, `_contain` / `.one`) now made by the core,
checked on the host column through the core bodies the C library calls:

  FOLD_TAIL (was `_chains`): bayes.rhat's data taken at rank 2, 3 and 4, the axes past the second folded into k.
  TAIL_OF (was `_unchain`): its answer sized in data's axes past the second (rank 0 for a (chain, draw) array), by
  mojolearn_function_outputs and in the RESULT.
  PER_KEY (was `_per_key`): a dict of arrays given as "data.<key>" items is one call per key, var_names selecting
  the keys in its order; sized rank -1 (the RESULT only); a name not given, a dict beside one array and a dst are
  refused in words; each key's answer equals the call of that key's array alone (the same bytes, moved).
  A METHOD OUTPUT'S CONTAINER (was `_contain` / `.one`: Session.shape a tuple of ints, learning_rates a list of
  floats): `member_result_container` writes the items and the nesting; a TEXT field refused; an absent one untouched.

Cost: no state, no fit: arrays built in memory, a few small calls. The tests are independent units, run by TestSuite
(each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MEMBER_F64, MEMBER_I64, MEMBER_NONE
from core.function_call import FunctionView
from core.function_route import function_find, function_sizes, function_run
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_CONTAINER_TUPLE, SCHEMA_CONTAINER_LIST, SCHEMA_ITEM_FLOAT,
)
from core.result_store import ResultArray, result_at, result_release, RESULT_DTYPE_TEXT
from core.member_container_result import member_result_container


def _draws(n: Int) -> List[Float64]:
    """n deterministic draws (no generator: a fixed pattern of 101 values)."""
    var out = List[Float64](capacity=n)
    for i in range(n):  # small-loop(the fixture's values)
        out.append(Float64((i * 7919) % 101) / 10.0 + Float64(i % 3))
    return out^


def _view(data: List[Float64], shape: List[Int64]) raises -> FunctionView:
    """`data` as a ranked float64 view of `shape` (the caller keeps both alive past the call)."""
    return FunctionView.ranked(Int(data.unsafe_ptr()), len(shape), Int(shape.unsafe_ptr()), MEMBER_F64)


def test_fold_tail_and_tail_of_sizes() raises:
    var id = function_find(String("bayes.rhat"))
    var data = _draws(2 * 5 * 6)
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var akeys: List[String] = [String("data")]
    var shape4: List[Int64] = [2, 5, 2, 3]
    var shape3: List[Int64] = [2, 5, 6]
    var shape2: List[Int64] = [2, 30]
    var arrays = List[FunctionView]()
    arrays.append(_view(data, shape4))
    var s4 = function_sizes(id, no_keys, no_values, akeys, arrays)
    require(s4[0] == 2 and s4[2] == 2 and s4[3] == 3, "rhat of a (2, 5, 2, 3) array is not sized (2, 3)")
    arrays[0] = _view(data, shape3)
    var s3 = function_sizes(id, no_keys, no_values, akeys, arrays)
    require(s3[0] == 1 and s3[2] == 6, "rhat of a (2, 5, 6) array is not sized (6,)")
    arrays[0] = _view(data, shape2)
    var s2 = function_sizes(id, no_keys, no_values, akeys, arrays)
    require(s2[0] == 0, "rhat of a (chain, draw) array is not one value (rank 0)")
    _ = len(data)  # read through the views above
    _ = len(shape4)
    _ = len(shape3)
    _ = len(shape2)


def test_tail_of_call_lays_the_answer_out() raises:
    var id = function_find(String("bayes.rhat"))
    var data = _draws(2 * 8 * 6)
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var no_dsts = List[FunctionView]()
    var akeys: List[String] = [String("data")]
    var shape4: List[Int64] = [2, 8, 2, 3]
    var shape2: List[Int64] = [2, 48]
    var arrays = List[FunctionView]()
    arrays.append(_view(data, shape4))
    var h4 = function_run(id, no_keys, no_values, akeys, arrays, no_dsts, 0, 0)
    var ok4 = False
    var r4 = result_at(h4)
    for f in range(len(r4[].arrays)):  # small-loop(the answer's fields)
        if r4[].arrays[f].name == "rhat":
            ok4 = r4[].arrays[f].rank == 2 and r4[].arrays[f].extent(0) == 2 and r4[].arrays[f].extent(1) == 3
    result_release(h4)
    require(ok4, "rhat of a (2, 5, 2, 3) array is not answered at (2, 3)")
    arrays[0] = _view(data, shape2)
    var h2 = function_run(id, no_keys, no_values, akeys, arrays, no_dsts, 0, 0)
    var ok2 = False
    var r2 = result_at(h2)
    for f in range(len(r2[].arrays)):  # small-loop(the answer's fields)
        if r2[].arrays[f].name == "rhat":
            ok2 = r2[].arrays[f].rank == 0 and r2[].arrays[f].count() == 1
    result_release(h2)
    require(ok2, "rhat of a (chain, draw) array is not one value (rank 0)")
    _ = len(data)  # read through the views above
    _ = len(shape4)
    _ = len(shape2)


def test_per_key_sizes_and_refusals() raises:
    var id = function_find(String("bayes.rhat"))
    var data = _draws(2 * 5 * 3)
    var shape: List[Int64] = [2, 5, 3]
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var akeys: List[String] = [String("data.a"), String("data.b")]
    var arrays = List[FunctionView]()
    arrays.append(_view(data, shape))
    arrays.append(_view(data, shape))
    var sizes = function_sizes(id, no_keys, no_values, akeys, arrays)
    require(sizes[0] == -1, "a dict of arrays' answer is not sized after the call (rank -1)")
    # a name not in the dict
    var names: List[String] = [String("var_names")]
    var picked = List[SchemaValue]()
    picked.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("zz")))
    var no_dsts = List[FunctionView]()
    var said = String("")
    try:
        _ = function_run(id, names, picked, akeys, arrays, no_dsts, 0, 0)
    except e:
        said = String(e)
    require(said.find("var_names names zz, which is not in the data") >= 0, "an unknown key was not refused: " + said)
    # one array beside the dict
    var both: List[String] = [String("data"), String("data.a")]
    said = String("")
    try:
        _ = function_run(id, no_keys, no_values, both, arrays, no_dsts, 0, 0)
    except e:
        said = String(e)
    require(said.find("both as one array and as a dict of arrays") >= 0, "data given twice was not refused: " + said)
    # a dst
    var cell = List[Float64](length=3, fill=0.0)
    var dsts = List[FunctionView]()
    dsts.append(FunctionView(Int(cell.unsafe_ptr()), 3, 0, MEMBER_F64))
    said = String("")
    try:
        _ = function_run(id, no_keys, no_values, akeys, arrays, dsts, 0, 0)
    except e:
        said = String(e)
    require(said.find("pass no dst") >= 0, "a dst for a dict of arrays was not refused: " + said)
    _ = len(data)  # read through the views above
    _ = len(shape)
    _ = len(cell)


def _field_bytes(handle: Int, name: String) raises -> List[UInt8]:
    """A copy of RESULT `handle`'s field `name` (its element bytes), empty when absent."""
    var out = List[UInt8]()
    var r = result_at(handle)
    for f in range(len(r[].arrays)):  # small-loop(the answer's fields)
        if r[].arrays[f].name == name:
            var n = r[].arrays[f].byte_count()
            for b in range(n):  # small-loop(one small field's bytes)
                out.append(r[].arrays[f].data[b])
    return out^


def test_per_key_call_answers_each_key_as_its_own_call() raises:
    var id = function_find(String("bayes.rhat"))
    var a_data = _draws(2 * 8 * 6)
    var b_data = _draws(2 * 8)
    for i in range(len(b_data)):  # small-loop(the fixture's values)
        b_data[i] = b_data[i] * 2.0 + 1.0
    var a_shape: List[Int64] = [2, 8, 2, 3]
    var b_shape: List[Int64] = [2, 8]
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var no_dsts = List[FunctionView]()
    # the dict {"b": ..., "a": ...}, var_names ["a", "b"]: the answer in var_names' order
    var akeys: List[String] = [String("data.b"), String("data.a")]
    var arrays = List[FunctionView]()
    arrays.append(_view(b_data, b_shape))
    arrays.append(_view(a_data, a_shape))
    var names: List[String] = [String("var_names")]
    var picked = List[SchemaValue]()
    var sel = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("a\x1fb"))
    sel.texts = [String("a"), String("b")]
    picked.append(sel^)
    var h = function_run(id, names, picked, akeys, arrays, no_dsts, 0, 0)
    var order = List[String]()
    var a_rank = -1
    var b_rank = -1
    var r = result_at(h)
    for f in range(len(r[].arrays)):  # small-loop(the answer's fields)
        if r[].arrays[f].name.startswith("@"):
            continue
        order.append(r[].arrays[f].name.copy())
        if r[].arrays[f].name == "a":
            a_rank = r[].arrays[f].rank
        elif r[].arrays[f].name == "b":
            b_rank = r[].arrays[f].rank
    var got_a = _field_bytes(h, String("a"))
    var got_b = _field_bytes(h, String("b"))
    result_release(h)
    require(len(order) == 2 and order[0] == "a" and order[1] == "b", "the keys are not answered in var_names' order")
    require(a_rank == 2 and b_rank == 0, "a key's answer is not in its own array's parameter shape")
    # each key alone
    var one: List[String] = [String("data")]
    var alone = List[FunctionView]()
    alone.append(_view(a_data, a_shape))
    var ha = function_run(id, no_keys, no_values, one, alone, no_dsts, 0, 0)
    var want_a = _field_bytes(ha, String("rhat"))
    result_release(ha)
    alone[0] = _view(b_data, b_shape)
    var hb = function_run(id, no_keys, no_values, one, alone, no_dsts, 0, 0)
    var want_b = _field_bytes(hb, String("rhat"))
    result_release(hb)
    require(len(got_a) == len(want_a) and len(got_a) == 48, "key a's answer is not its own call's 6 values")
    require(len(got_b) == len(want_b) and len(got_b) == 8, "key b's answer is not its own call's one value")
    for i in range(len(got_a)):  # small-loop(the answer's bytes)
        require(got_a[i] == want_a[i], "key a's answer differs from its own call at byte " + String(i))
    for i in range(len(got_b)):  # small-loop(the answer's bytes)
        require(got_b[i] == want_b[i], "key b's answer differs from its own call at byte " + String(i))
    _ = len(a_data)  # read through the views above
    _ = len(b_data)
    _ = len(a_shape)
    _ = len(b_shape)


def _i64_field(name: String, values: List[Int64]) -> ResultArray:
    var bytes = List[UInt8](length=max(len(values) * 8, 8), fill=UInt8(0))
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(the field's values)
        p[i] = values[i]
    return ResultArray(name.copy(), MEMBER_I64, 1, len(values), 0, bytes^)


def _index_of(result: List[ResultArray], name: String) -> Int:
    for f in range(len(result)):  # small-loop(the answer's fields)
        if result[f].name == name:
            return f
    return -1


def test_method_output_container() raises:
    # Session.shape: an int64 (3, 4) answered as the TUPLE of two int items under "shape"
    var result = List[ResultArray]()
    var dims: List[Int64] = [3, 4]
    result.append(_i64_field(String("shape"), dims))
    var no_types = List[Int]()
    member_result_container(result, String("shape"), SCHEMA_CONTAINER_TUPLE, no_types, False)
    require(_index_of(result, String("shape")) < 0, "the container's own field is still in the RESULT")
    var s0 = _index_of(result, String("shape.0"))
    var s1 = _index_of(result, String("shape.1"))
    require(s0 >= 0 and s1 >= 0 and result[s0].rank == 0 and result[s0].dtype == MEMBER_I64,
            "the items are not rank-0 int64 fields shape.0, shape.1")
    require(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(result[s1].data.unsafe_ptr()))[] == 4,
            "shape.1 is not 4")
    require(_index_of(result, String("@nesting")) >= 0 and _index_of(result, String("@read_dtype")) >= 0,
            "the container declares no @nesting / @read_dtype")
    # learning_rates: a list of float items; an empty list keeps its nesting (an empty Python list)
    var rates = List[ResultArray]()
    var no_values = List[Int64]()
    rates.append(_i64_field(String("learning_rates"), no_values))
    rates[0].rows = 0
    var floats: List[Int] = [SCHEMA_ITEM_FLOAT]
    member_result_container(rates, String("learning_rates"), SCHEMA_CONTAINER_LIST, floats, False)
    require(_index_of(rates, String("learning_rates")) < 0 and _index_of(rates, String("@nesting")) >= 0,
            "an empty list output is not declared an empty list")
    # an absent output and Python's None are left as they are; a TEXT field is refused in words
    var none = List[ResultArray]()
    none.append(ResultArray(String("shape"), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
    member_result_container(none, String("shape"), SCHEMA_CONTAINER_TUPLE, no_types, False)
    member_result_container(none, String("other"), SCHEMA_CONTAINER_TUPLE, no_types, False)
    require(len(none) == 1 and none[0].dtype == MEMBER_NONE, "None or an absent output was changed")
    var text = List[ResultArray]()
    var word: List[UInt8] = [UInt8(97), UInt8(0)]
    text.append(ResultArray(String("shape"), RESULT_DTYPE_TEXT, 1, 1, 0, word^))
    var said = String("")
    try:
        member_result_container(text, String("shape"), SCHEMA_CONTAINER_TUPLE, no_types, False)
    except e:
        said = String(e)
    require(said.find("container of numbers only") >= 0, "a TEXT output was not refused: " + said)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
