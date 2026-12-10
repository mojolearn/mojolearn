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
  Lane core-audit added: a dict of one key and of none, a container of one, an empty and a (2, 3) rows container, a
  strided BOOL32 descriptor refused.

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
# lane core-audit: the nesting the added cases read, the int32 rows and the strided BOOL32 refusal
from core.result_store import (
    RESULT_NESTING, RESULT_NESTING_FORMS, RESULT_NESTING_COUNTS, RESULT_FORM_LIST, RESULT_FORM_TUPLE,
)
from core.member_abi import MEMBER_I32, MEMBER_BOOL32
from core.admission_array import admission_array, ADMIT_STRIDED_WORDS, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2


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


def _nested(fields: List[ResultArray], path: String) raises -> Tuple[Int, Int]:
    """(form, count) the "@nesting" fields declare for `path`; (0, -1) when not listed (lane core-audit)."""
    var p = _index_of(fields, String(RESULT_NESTING))
    var f = _index_of(fields, String(RESULT_NESTING_FORMS))
    var c = _index_of(fields, String(RESULT_NESTING_COUNTS))
    if p < 0 or f < 0 or c < 0:
        return (0, -1)
    var text = fields[p].data.copy()
    var start = 0
    var k = 0
    for b in range(len(text)):  # small-loop(the listed paths' bytes)
        if text[b] == 0:
            var span = Span(unsafe_ptr=text.unsafe_ptr() + start, length=b - start)
            if String(StringSlice(unsafe_from_utf8=span)) == path:
                var forms = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[f].data.unsafe_ptr()))
                var counts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[c].data.unsafe_ptr()))
                return (Int(forms[k]), Int(counts[k]))
            start = b + 1
            k += 1
    return (0, -1)


def test_per_key_one_key_and_none() raises:
    """Lane core-audit: a dict of ONE array answers that one key ("<key>"), the same bytes as its own call; a dict of
    NO arrays sends no item (the C form has no empty dict), so the call is the plain one with `data` missing, refused
    in Python's words (bayes.rhat's `data` is a required positional argument)."""
    var id = function_find(String("bayes.rhat"))
    var data = _draws(2 * 8 * 3)
    var shape: List[Int64] = [2, 8, 3]
    var no_keys = List[String]()
    var no_values = List[SchemaValue]()
    var no_dsts = List[FunctionView]()
    var akeys: List[String] = [String("data.only")]
    var arrays = List[FunctionView]()
    arrays.append(_view(data, shape))
    var h = function_run(id, no_keys, no_values, akeys, arrays, no_dsts, 0, 0)
    var got = _field_bytes(h, String("only"))
    var public = 0
    var r = result_at(h)
    for f in range(len(r[].arrays)):  # small-loop(the answer's fields)
        if not r[].arrays[f].name.startswith("@"):
            public += 1
    result_release(h)
    var one: List[String] = [String("data")]
    var ha = function_run(id, no_keys, no_values, one, arrays, no_dsts, 0, 0)
    var want = _field_bytes(ha, String("rhat"))
    result_release(ha)
    require(public == 1 and len(got) == 24 and len(got) == len(want), "a dict of one key is not answered as that key")
    for i in range(len(got)):  # small-loop(the answer's bytes)
        require(got[i] == want[i], "the one key's answer differs from its own call at byte " + String(i))
    var none_keys = List[String]()
    var none_arrays = List[FunctionView]()
    var said = String("")
    try:
        _ = function_run(id, no_keys, no_values, none_keys, none_arrays, no_dsts, 0, 0)
    except e:
        said = String(e)
    require(said.find("missing 1 required positional argument") >= 0 and said.find("data") >= 0,
            "a dict of no arrays is not refused as data missing: " + said)
    _ = len(data)  # read through the views above
    _ = len(shape)


def test_method_container_of_one_and_rows() raises:
    """Lane core-audit: a container of ONE item is a 1-tuple (never the bare item); an empty rows container is an empty
    LIST; a (2, 3) int32 field with `rows` is a LIST of two LIST rows of three int32 items (the read's class)."""
    var one = List[ResultArray]()
    var five: List[Int64] = [5]
    one.append(_i64_field(String("shape"), five))
    var no_types = List[Int]()
    member_result_container(one, String("shape"), SCHEMA_CONTAINER_TUPLE, no_types, False)
    var root = _nested(one, String("shape"))
    require(root[0] == RESULT_FORM_TUPLE and root[1] == 1 and _index_of(one, String("shape.0")) >= 0,
            "a container of one is not a TUPLE of 1")
    var empty = List[ResultArray]()
    var nothing = List[Int64]()
    empty.append(_i64_field(String("rows"), nothing))
    empty[0].rows = 0
    member_result_container(empty, String("rows"), SCHEMA_CONTAINER_LIST, no_types, True)
    var e_root = _nested(empty, String("rows"))
    require(e_root[0] == RESULT_FORM_LIST and e_root[1] == 0, "an empty rows container is not an empty LIST")
    var grid = List[ResultArray]()
    var words = List[UInt8](length=24, fill=UInt8(0))
    for i in range(6):  # small-loop(six int32 values)
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))[i] = Int32(i)
    grid.append(ResultArray(String("g"), MEMBER_I32, 2, 2, 3, words^))
    member_result_container(grid, String("g"), SCHEMA_CONTAINER_LIST, no_types, True)
    var g_root = _nested(grid, String("g"))
    var g_row = _nested(grid, String("g.1"))
    var last = _index_of(grid, String("g.1.2"))
    require(g_root[0] == RESULT_FORM_LIST and g_root[1] == 2 and g_row[0] == RESULT_FORM_LIST and g_row[1] == 3,
            "a (2, 3) rows container is not a LIST of two LIST rows of 3")
    require(last >= 0 and grid[last].dtype == MEMBER_I32 and grid[last].rank == 0
            and MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(grid[last].data.unsafe_ptr()))[] == 5,
            "g.1.2 is not the int32 item 5")


def test_bool32_strided_refused() raises:
    """Lane core-audit (thin5-core D2 e): R's 4-byte logical travels as a DENSE y only; a STRIDED descriptor of BOOL32
    (here every other row of a 4 x 2 block) is refused in words naming it, never read as int32 or float."""
    var words = List[Int32](length=8, fill=Int32(1))
    var desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    desc[0] = Int64(Int(words.unsafe_ptr()))
    desc[1] = Int64(MEMBER_BOOL32)
    desc[2] = 2
    desc[6] = 2  # two rows (every other one of four)
    desc[7] = 2
    desc[14] = 16  # byte stride of a row: two rows of 2 x 4 bytes
    desc[15] = 4
    var held = List[UInt64]()
    var said = String("")
    try:
        _ = admission_array(Int(desc.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, String("y"), False, False,
                            held)
    except e:
        said = String(e)
    require(said.find("bool32 (4-byte logical)") >= 0, "a strided BOOL32 descriptor was not refused in words: " + said)
    _ = len(words)  # read through the descriptor's address above
    _ = len(desc)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
