# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE12 NATIVE CHECK (lane core12, 2026-12-10): the core sides of the last adapter pass's "FOR the next core
lane" items (last-py, last-g1, last-g2, last-g3, core11 R1), one test per mechanism the core can drive without a
state or a device, expected values from the definitions:

  none item     a None item of an ARRAY LIST (FunctionView.no_array: NULL data, rank 0) refused in the list's own
                words (signal.waverec) and, for a list with none, in the core's default words (resample); an EMPTY
                array (data 0, rank 1, no rows) is given and never refused.
  no list       a function without an ARRAY LIST answers no list of items; a named list's keys ("<list>.<item>").
  the lock      which part of a function's call holds the process lock: its entry alone, or the whole call of a function
                that may be given a state (lane w1382).
  R1            the ONNX problems refusal carries the class word UnsupportedModel.
  closed        a class with no closed_text: "RuntimeError: this <Class> has been closed".
  dict TREE     one TREE dict node read as the DICT value (text keys); mixed keys / a non-number value refused.
  per-output    "output<k>" fields answered as the LIST "<name>" of "<name>.<k>" with "@nesting".
  sparse parts  a CSR whose parts are strided descriptors: the plain COUNTED descriptor, dense parts by pointer, a
                strided part converted in order.
  ids X         a uint32 ids X admitted exactly as int64 (no float32 rounding of 2^24 + 1).
  BOOL32        R's 4-byte logical: 4 bytes an element, taken by pointer by a y that takes it.

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.admission_array import (
    admission_array, admission_item_bytes, ADMIT_RANK_1, ADMIT_RANK_1_OR_2, ADMIT_ACCEPT_CORE_REALS,
    ADMIT_ACCEPT_GIVEN, ADMIT_STRIDED_WORDS,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_BOOL32, MEMBER_U32
from core.function_call import FunctionView, function_admit_lists, function_list_none_items, function_list_owner
from core.function_call import FunctionPlan, function_admit_keys  # lane w1382: the keys' admission, in any order
# lane w40-heavy-import (2026-12-12): the lists' readers need the function's schema only: its plan without a route
# (checks/native_tests/function_plan_kit.mojo); was core/function_route.mojo `function_plan_at`, whose plan build imports
# every function family (this check's program: 4,336 s, 25.3 GB, job 0101)
from checks.native_tests.function_plan_kit import schema_plan
from core.process_lock import process_lock_at, process_lock_owned  # lane w1382: which part of a call holds the lock
from autograd.import_refusal import import_problems_text
from core.member_schema import schema_find, _tree_dict
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import (
    schema_closed_text, SchemaValue, SCHEMA_VALUE_DICT, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_DICT_NAMES,
)
from core.member_result import member_result_per_output_list
from core.result_store import ResultArray
from core.sparse_strided_parts import sparse_strided_parts, sparse_parts_described, SPARSE_STRIDED_PARTS
from core.sparse_counts import SPARSE_COUNTED, SPARSE_COUNT_WORD

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE / TREE_DICT (restated: a check reads the words)
comptime _TREE = 16
comptime _TREE_DICT = 22


def _descriptor(data: Int, dtype: Int, extents: List[Int], strides: List[Int]) -> List[Int64]:
    """A `mojolearn_strided` descriptor: data, dtype, rank, unit 0, flags 0, count 0, the extents, the BYTE strides."""
    var d = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    d[0] = Int64(data)
    d[1] = Int64(dtype)
    d[2] = Int64(len(extents))
    for a in range(len(extents)):  # small-loop(one array's axes)
        d[6 + a] = Int64(extents[a])
        d[14 + a] = Int64(strides[a])
    return d^


def test_none_item_in_the_lists_words() raises:
    var plan = schema_plan(String("signal.waverec"))
    var keys: List[String] = ["coeffs", "coeffs"]
    var items = function_admit_lists(plan, keys)
    var c = List[Float64](length=4, fill=1.0)
    var arrays = List[FunctionView]()
    arrays.append(FunctionView(Int(c.unsafe_ptr()), 4, 0, MEMBER_F64))
    arrays.append(FunctionView.no_array())
    var refused = String("")
    try:
        function_list_none_items(plan, items, arrays)
    except error:
        refused = String(error)
    require(refused == "ValueError: mojolearn.signal.waverec: a detail coefficient of None is not available",
            "a None coefficient in the schema's words: " + refused)
    # an EMPTY item (the Mojo API's address 0 for no elements: rank 1, 0 rows) is an array, never a None
    var empty = List[FunctionView]()
    empty.append(FunctionView(Int(c.unsafe_ptr()), 4, 0, MEMBER_F64))
    empty.append(FunctionView(0, 0, 0, MEMBER_F64))
    function_list_none_items(plan, items, empty)
    _ = len(c)


def test_none_item_in_the_default_words() raises:
    # resample's `arrays` list states no none_item_text: the core's default words name the list and the item
    var plan = schema_plan(String("resample.resample"))
    var keys: List[String] = ["arrays", "arrays"]
    var items = function_admit_lists(plan, keys)
    var c = List[Float64](length=3, fill=2.0)
    var arrays = List[FunctionView]()
    arrays.append(FunctionView(Int(c.unsafe_ptr()), 3, 0, MEMBER_F64))
    arrays.append(FunctionView.no_array())
    var refused = String("")
    try:
        function_list_none_items(plan, items, arrays)
    except error:
        refused = String(error)
    require(refused.startswith("TypeError: ") and refused.find("'arrays' item 1 is None, not an array") >= 0,
            "a None item of a list with no words of its own, in the core's default words: " + refused)
    _ = len(c)


def test_a_function_without_a_list_has_none() raises:
    # audit w1374 (lane w1351's two hoists in the function call). A function with no ARRAY LIST answers NO list of items,
    # and every reader takes that as "no item"; one with a list answers one entry an array, the list's own holding its
    # items in the caller's order, the other arrays' empty
    var none = schema_plan(String("metrics.r2_score"))
    var two: List[String] = ["y_true", "y_pred"]
    var no_items = function_admit_lists(none, two)
    require(len(no_items) == 0, "r2_score has no array list")
    var c = List[Float64](length=3, fill=2.0)
    var arrays = List[FunctionView]()
    arrays.append(FunctionView(Int(c.unsafe_ptr()), 3, 0, MEMBER_F64))
    arrays.append(FunctionView.no_array())
    function_list_none_items(none, no_items, arrays)  # (no list: nothing to refuse, a None array is not its question)
    var plan = schema_plan(String("resample.resample"))
    var at = function_list_owner(plan, String("arrays"))
    var beside = function_list_owner(plan, String("stratify"))
    require(at >= 0 and beside >= 0 and at != beside, "the list and the array beside it are found by their names")
    var keys: List[String] = ["arrays", "stratify", "arrays"]
    var items = function_admit_lists(plan, keys)
    require(len(items) == len(plan.layout.arrays), "one entry an array of a function with a list")
    require(len(items[at]) == 2 and items[at][0] == 0 and items[at][1] == 2 and len(items[beside]) == 0,
            "the list's items in the caller's order, none for the array beside it")
    # a NAMED list's key is "<list>.<item>", an empty item name included; a longer word that begins with the list's name
    # names nothing (the '.' is tested in place, where the text "<list>." was built and compared)
    require(function_list_owner(plan, String("arrays.age")) == at, "a named item")
    require(function_list_owner(plan, String("arrays.")) == at, "an item of the empty name")
    require(function_list_owner(plan, String("arraysage")) < 0, "no '.' behind the list's name: no item")
    require(function_list_owner(plan, String("array")) < 0, "a part of the list's name: no item")
    require(function_list_owner(plan, String("arroys.age")) < 0, "another word with a '.' at that place: no item")
    _ = len(c)


def test_which_part_of_a_call_holds_the_process_lock() raises:
    # lane w1382 (core/function_call.mojo `function_plan_make` THE TWO HOLDS). Exactly one of a plan's two words is the
    # process lock's address. A function that can be given no state (fft.rfft: a union of None and a spelling, an
    # ignored flag, a number, a refused plan, the device) holds it across its ENTRY alone; one that takes an estimator
    # (cross_val_score), and one with a param that can name a state though it is no estimator (check_cv's cv: a
    # splitter's handle), hold it across the WHOLE call, as every function did. The wrong form, every function
    # holding it for its entry alone, would read a given state's record with no lock: refused here
    var at = process_lock_at()
    var plain = schema_plan(String("fft.rfft"))
    require(plain.entry_lock == at and plain.process_lock == 0,
            "fft.rfft can be given no state: its entry alone holds the process lock")
    # lane w1410: a plan no call has used says nothing of the host door, so its first call publishes the door's entry
    require(plain.door_seen == 0, "a plan just made has not seen the host door's entry published")
    var given = schema_plan(String("model_selection.cross_val_score"))
    require(given.process_lock == at and given.entry_lock == 0,
            "cross_val_score takes an estimator: its whole call holds the process lock")
    var split = schema_plan(String("model_selection.check_cv"))
    require(split.process_lock == at and split.entry_lock == 0,
            "check_cv's cv may be a splitter's handle: its whole call holds the process lock")
    # audit w1389: a state read by a UNION's form (SCHEMA_ACCEPT_ESTIMATOR: the function of optimize.minimize_scalar,
    # a saved program's state) is a state all the same; the plan reads its own forms, beside the schema's takes_estimator
    var by_form = schema_plan(String("optimize.minimize_scalar"))
    require(by_form.process_lock == at and by_form.entry_lock == 0,
            "minimize_scalar's function may be a state, read by a union's form: its whole call holds the process lock")
    require(not process_lock_owned(at), "a plan's making takes no lock")


def _refusal_of_keys(plan: FunctionPlan, keys: List[String], arrays: List[String]) -> String:
    """The refusal `function_admit_keys` raises for these keys ("" when it admits them)."""
    var given_at = List[Int]()
    try:
        _ = function_admit_keys(plan, keys, arrays, given_at)
    except error:
        return String(error)
    return String("")


def test_keys_found_in_any_order() raises:
    # lane w1382 (core/function_call.mojo `function_admit_keys`, which had no check of its own): keys in the schema's
    # order and against it name the same params; a key given twice and a key of no param are refused in Python's words
    # whatever their place
    var plan = schema_plan(String("fft.rfft"))
    var norm_at = -1
    var workers_at = -1
    for j in range(len(plan.params.params)):  # small-loop(rfft's params)
        if plan.params.params[j].name == "norm":
            norm_at = j
        if plan.params.params[j].name == "workers":
            workers_at = j
    require(norm_at >= 0 and workers_at > norm_at, "rfft's schema has norm before workers")
    var arrays: List[String] = ["x"]
    var in_order: List[String] = ["norm", "workers"]
    var against: List[String] = ["workers", "norm"]
    var a = List[Int]()
    var b = List[Int]()
    _ = function_admit_keys(plan, in_order, arrays, a)
    _ = function_admit_keys(plan, against, arrays, b)
    require(len(a) == len(plan.params.params) and a[norm_at] == 0 and a[workers_at] == 1,
            "keys in the schema's order: each param's value is found")
    require(len(b) == len(plan.params.params) and b[norm_at] == 1 and b[workers_at] == 0,
            "keys against the schema's order: each param's value is found")
    for j in range(len(a)):  # small-loop(rfft's params: the ones not given)
        if j != norm_at and j != workers_at:
            require(a[j] == -1 and b[j] == -1, "a param that is not given has no value")
    var twice: List[String] = ["workers", "norm", "workers"]
    require(_refusal_of_keys(plan, twice, arrays).find("got multiple values for argument 'workers'") >= 0,
            "a key given twice is refused, the second time behind another key")
    var unknown: List[String] = ["workers", "nope", "norm"]
    require(_refusal_of_keys(plan, unknown, arrays).find("got an unexpected keyword argument 'nope'") >= 0,
            "a key of no param is refused")


def test_import_problems_carry_the_class_word() raises:
    var names: List[String] = ["n1"]
    var ops: List[String] = ["Foo"]
    var has_op: List[Bool] = [True]
    var whys: List[String] = ["no rule"]
    var text = import_problems_text(names, ops, has_op, whys, String("/m/net.onnx"))
    require(text == "UnsupportedModel: 1 node of net.onnx cannot be imported:\n  n1 (Foo): no rule",
            "the problems refusal's class word: " + text)


def test_closed_words_default() raises:
    ref e = schema_estimator_ref(schema_find("KMeans"))[]
    require(schema_closed_text(e) == "RuntimeError: this KMeans has been closed", "the default closed words")


def _dict_tree(second_key_int: Bool, second_value_text: Bool) -> SchemaValue:
    """{"a": 5, <"b" or 7>: <2.5 or "x">} as one TREE dict node (core/member_param_tree.mojo's words)."""
    var tree = SchemaValue(_TREE, 5.0, Int64(5), String("{...}"))
    var words: List[Int64] = [Int64(_TREE_DICT | (2 << 8)), 0, Int64(SCHEMA_VALUE_TEXT), 0, Int64(SCHEMA_VALUE_INT), 5]
    words.append(Int64(SCHEMA_VALUE_INT if second_key_int else SCHEMA_VALUE_TEXT))
    words.append(Int64(7))
    words.append(Int64(SCHEMA_VALUE_TEXT if second_value_text else SCHEMA_VALUE_FLOAT))
    words.append(Int64(0))
    tree.exact = words^
    var doubles: List[Float64] = [0.0, 0.0, 5.0, 7.0, 2.5]
    tree.numbers = doubles^
    var texts: List[String] = ["", "a", "", "b", "x"]
    tree.texts = texts^
    return tree^


def test_dict_tree_read_as_a_dict() raises:
    var as_dict = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var refusal = _tree_dict(_dict_tree(False, False), String("weights"), as_dict)
    require(refusal == "", "a dict of text keys and numbers is read: " + refusal)
    require(as_dict.kind == SCHEMA_VALUE_DICT and len(as_dict.keys) == 2 and as_dict.keys[0] == "a"
            and as_dict.keys[1] == "b", "its keys in order")
    require(len(as_dict.numbers) == 2 and as_dict.numbers[0] == 5.0 and as_dict.numbers[1] == 2.5, "its values")
    var mixed = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(_dict_tree(True, False), String("weights"), mixed)
            == "ValueError: weights: a dict parameter's keys are all strings or all numbers", "mixed keys refused")
    var text_value = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(_dict_tree(False, True), String("weights"), text_value) == "",
            "a text value under text keys is the C DICT's text form")
    require(len(text_value.texts) == 2 and text_value.texts[1] == "x", "the text value kept in `texts`")
    # lane core-audit3: a text value's number is NaN, as the C DICT's "\x1e" form decodes it (lean.c `ml_pack_dict`)
    require(text_value.numbers[1] != text_value.numbers[1], "a text value is NaN in the numbers")


def test_dict_tree_names_mark() raises:
    # lane w80-r-adapter (capi/mojolearn_core.h "A DICT NODE'S KEYS"): a dict node whose word 2 is 1 holds the
    # language's NAMES (an R named list): the DICT is marked SCHEMA_DICT_NAMES, so a class_weight name spelling a number
    # names that numeric class (core/member_host_door.mojo `_cw_key_is`); word 2 = 0 (a Python dict's str keys) leaves
    # it unmarked, a str key naming no numeric class. Fail-proof: mark every text-keyed dict in `_tree_dict` (the
    # unmarked read below fails), or none (the marked one fails)
    var names = _dict_tree(False, False)
    names.exact[1] = 1
    var named = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(names, String("class_weight"), named) == "" and named.kind == SCHEMA_VALUE_DICT
            and named.integer == SCHEMA_DICT_NAMES, "a dict of R's names is marked")
    var chosen = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(_dict_tree(False, False), String("class_weight"), chosen) == ""
            and chosen.kind == SCHEMA_VALUE_DICT and chosen.integer == 0, "a dict of str keys is not")


def test_dict_tree_takes_bool_values() raises:
    # lane core-audit3 (del-g3 FOR core): {"a": 5, "b": true} as one TREE dict node reads as {"a": 5.0, "b": 1.0} (a
    # bool is the number 1 / 0, as Python's int and every adapter's C DICT carry it)
    var tree = _dict_tree(False, False)
    tree.exact[8] = Int64(SCHEMA_VALUE_BOOL)
    tree.numbers[4] = 1.0
    var as_dict = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var refusal = _tree_dict(tree, String("weights"), as_dict)
    require(refusal == "", "a dict of a bool value is read: " + refusal)
    require(len(as_dict.numbers) == 2 and as_dict.numbers[0] == 5.0 and as_dict.numbers[1] == 1.0, "true is 1")
    require(len(as_dict.texts) == 0, "no text value: the plain DICT (the C decode takes it as one)")
    # an EMPTY dict node is the empty DICT, as Python's `_pack_dict` of {} sends it
    var empty = SchemaValue(_TREE, 1.0, Int64(1), String("{}"))
    var words: List[Int64] = [Int64(_TREE_DICT), 0]
    empty.exact = words^
    var doubles: List[Float64] = [0.0]
    empty.numbers = doubles^
    var texts: List[String] = [""]
    empty.texts = texts^
    var none_read = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(empty, String("weights"), none_read) == "" and none_read.kind == SCHEMA_VALUE_DICT
            and len(none_read.numbers) == 0, "an empty dict node is the empty DICT")


def test_dict_tree_tuple_values_only_for_a_dict_param() raises:
    # The one rule (core/member_schema.mojo `_tree_dict`'s `tuples`): {"x": (3, 4)} is refused without `tuples` (the C
    # boundary's decode, so a param_grid {"alpha": [0.5, 1.0]} stays the TREE the grid takes) and read as the dotted
    # entries "x.0", "x.1" with it (the reader of a param that takes a DICT: import_model's shapes)
    var tree = SchemaValue(_TREE, 5.0, Int64(5), String("{'x': (3, 4)}"))
    var words: List[Int64] = [Int64(_TREE_DICT | (1 << 8)), 0, Int64(SCHEMA_VALUE_TEXT), 0, Int64(21 | (2 << 8)), 0,
                              Int64(SCHEMA_VALUE_INT), 3, Int64(SCHEMA_VALUE_INT), 4]
    tree.exact = words^
    var doubles: List[Float64] = [0.0, 0.0, 0.0, 3.0, 4.0]
    tree.numbers = doubles^
    var texts: List[String] = ["", "x", "", "", ""]
    tree.texts = texts^
    var at_boundary = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(tree, String("param_grid"), at_boundary)
            == "ValueError: param_grid: a dict parameter maps keys to numbers", "a tuple value stays a TREE at the boundary")
    var read = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    require(_tree_dict(tree, String("shapes"), read, True) == "", "a DICT param reads a text key's tuple")
    require(read.kind == SCHEMA_VALUE_DICT and len(read.keys) == 2 and read.keys[0] == "x.0" and read.keys[1] == "x.1"
            and len(read.numbers) == 2 and read.numbers[0] == 3.0 and read.numbers[1] == 4.0, "as x.0 = 3, x.1 = 4")


def _field(name: String) -> ResultArray:
    var data = List[UInt8](length=4, fill=UInt8(0))
    return ResultArray(name.copy(), MEMBER_F32, 1, 1, 0, data^)


def test_per_output_fields_are_a_list() raises:
    var result = List[ResultArray]()
    result.append(_field(String("output0")))
    result.append(_field(String("other")))
    result.append(_field(String("output1")))
    member_result_per_output_list(result, String("outputs"))
    require(result[0].name == "outputs.0" and result[2].name == "outputs.1", "the fields renamed in k's order")
    require(result[1].name == "other", "another field kept")
    var nesting = False
    for f in range(len(result)):  # small-loop(the fields)
        nesting = nesting or result[f].name == "@nesting"
    require(nesting, "\"outputs\" declared a LIST")
    # lane core-audit3 (the edge cases): no "output0" field: nothing renamed, nothing declared
    var none = List[ResultArray]()
    none.append(_field(String("output1")))
    member_result_per_output_list(none, String("outputs"))
    require(len(none) == 1 and none[0].name == "output1", "no output0: the RESULT as it was")
    var empty = List[ResultArray]()
    member_result_per_output_list(empty, String("outputs"))
    require(len(empty) == 0, "an empty RESULT stays empty")


def test_sparse_parts_described() raises:
    # a 2 x 3 CSR [[1, 0, 2], [0, 3, 0]]: data float64 given every OTHER element (stride 16: converted in order),
    # indices int32 dense (by pointer), indptr int64 dense (by pointer)
    var data_words: List[Float64] = [1.0, -1.0, 2.0, -1.0, 3.0, -1.0]
    var indices: List[Int32] = [0, 2, 1]
    var indptr: List[Int64] = [0, 2, 3]
    var e3: List[Int] = [3]
    var s16: List[Int] = [16]
    var s4: List[Int] = [4]
    var e3b: List[Int] = [3]
    var s8: List[Int] = [8]
    var d_data = _descriptor(Int(data_words.unsafe_ptr()), MEMBER_F64, e3, s16)
    var d_idx = _descriptor(Int(indices.unsafe_ptr()), MEMBER_I32, e3b, s4)
    var d_ptr = _descriptor(Int(indptr.unsafe_ptr()), MEMBER_I64, e3.copy(), s8)
    var sparse = List[Int64](length=12, fill=Int64(0))
    sparse[0] = 1
    sparse[1] = 2
    sparse[2] = 3
    sparse[3] = 3
    sparse[4] = Int64(Int(d_data.unsafe_ptr()))
    sparse[6] = Int64(Int(d_idx.unsafe_ptr()))
    sparse[8] = Int64(Int(d_ptr.unsafe_ptr()))
    sparse[10] = Int64(SPARSE_STRIDED_PARTS)
    require(sparse_parts_described(Int(sparse.unsafe_ptr())), "the flag is read")
    var held = List[List[UInt64]]()
    var at = sparse_strided_parts(Int(sparse.unsafe_ptr()), String("X"), held)
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
    require(Int(w[0]) == 1 and Int(w[1]) == 2 and Int(w[2]) == 3 and Int(w[3]) == 3, "the shape and nnz kept")
    require((Int(w[10]) & SPARSE_STRIDED_PARTS) == 0 and (Int(w[10]) & SPARSE_COUNTED) != 0, "a plain COUNTED one")
    require(Int(w[6]) == Int(indices.unsafe_ptr()) and Int(w[7]) == MEMBER_I32, "dense indices by pointer")
    require(Int(w[8]) == Int(indptr.unsafe_ptr()) and Int(w[9]) == MEMBER_I64, "dense indptr by pointer")
    require(Int(w[SPARSE_COUNT_WORD]) == 3 and Int(w[SPARSE_COUNT_WORD + 1]) == 3
            and Int(w[SPARSE_COUNT_WORD + 2]) == 3, "the parts' counts")
    var values = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(w[4]))
    require(Int(w[5]) == MEMBER_F64 and values[0] == 1.0 and values[1] == 2.0 and values[2] == 3.0,
            "the strided data laid out once in order")
    _ = len(held)
    _ = len(data_words)
    _ = len(indices)
    _ = len(indptr)
    _ = len(d_data)
    _ = len(d_idx)
    _ = len(d_ptr)
    _ = len(sparse)


def test_ids_x_admitted_exactly() raises:
    # uint32 ids (no dtype the core takes as given): the ids admission (integer_to, no float32 step: capi `_strided_in`
    # given `ids`) answers int64 2^24 + 1 exactly; the plain X admission would have rounded it through float32
    var words: List[UInt32] = [16777217, 3]
    var e2: List[Int] = [2]
    var s4: List[Int] = [4]
    var desc = _descriptor(Int(words.unsafe_ptr()), MEMBER_U32, e2, s4)
    var held = List[UInt64]()
    var a = admission_array(Int(desc.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, String("X"), True, False,
                            held)
    require(a.copied and (a.dtype & 255) == MEMBER_I64, "an ids X of uint32 goes to int64")
    require(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[0] == 16777217, "exactly")
    var rounded = List[UInt64]()
    var b = admission_array(Int(desc.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, String("X"), False, True,
                            rounded)
    require((b.dtype & 255) == MEMBER_F32, "the plain X admission's float32 (what an ids X no longer meets)")
    _ = len(held)
    _ = len(rounded)
    _ = len(words)
    _ = len(desc)


def test_bool32_y_taken_as_given() raises:
    require(admission_item_bytes(MEMBER_BOOL32) == 4, "R's logical is 4 bytes an element")
    var labels: List[Int32] = [0, 1, 1, 0]
    var e4: List[Int] = [4]
    var s4: List[Int] = [4]
    var desc = _descriptor(Int(labels.unsafe_ptr()), MEMBER_BOOL32, e4, s4)
    var held = List[UInt64]()
    var a = admission_array(Int(desc.unsafe_ptr()), ADMIT_ACCEPT_GIVEN | (1 << MEMBER_BOOL32), ADMIT_RANK_1_OR_2,
                            String("y"), True, False, held)
    require(not a.copied and (a.dtype & 255) == MEMBER_BOOL32 and a.address == Int(labels.unsafe_ptr()),
            "a dense BOOL32 y by pointer in its own dtype")
    _ = len(held)
    _ = len(labels)
    _ = len(desc)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
