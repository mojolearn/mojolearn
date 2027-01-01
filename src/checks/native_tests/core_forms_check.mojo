# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE-FORMS NATIVE CHECK (audit of lane core-forms, 2026-12-10; ~/mojolearn-evidence/briefs-20261210/
core-forms-AUDIT.md): the five forms the member cases cannot state yet (the case language has no word for a grid
TREE construct, an untyped strided value, a two-plane descriptor, a method-description read or a function's handle
value), each checked here on the core body the C entry calls, so each can fail:

  B3  a ParameterGrid candidate answered as its VALUES (core/answer_fields.mojo `answer_grid_candidates`): Python's
      {entries[j][0]: entries[j][1][row[j]] for j in order if row[j] >= 0}, a LIST of them for __iter__
  B5  an UNTYPED container read by the parameter's stated type (core/member_untyped.mojo `untyped_resolve`): a real
      array given to a mask is the float array (the old package's '<f8' refusal), whole reals to an "integers" param
      its exact integers, a logical array to a mask the BOOLS mask, one text to a "texts" param a list of one
  B7  a complex array as TWO PLANES (core/admission_array.mojo MOJOLEARN_STRIDED_IMAG_PLANE in, core/result_store.mojo
      `result_copy_planes` out): the (re, im) pairs in C order, and back into float32 planes
  T1  the row-independence word (SchemaMethod.rows_independent): true for RandomForestClassifier.predict_proba and
      StandardScaler.transform, false for KMeans.predict (not stated) and LinearRegression.predict
  R17 the given handle marked (core/function_call.mojo `_given_marks`): "@given.<output>" only when the output's
      handle is the one the caller gave as that parameter
  and the dotted grammar's KEY SEGMENTS and empty mapping (core/result_store.mojo; `answer_value_fields`).

Cost: no state, no fit: values built in memory, a few elements each. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_I64, MEMBER_F64, MEMBER_C64, MEMBER_C128
from core.member_schema_types import (
    SchemaValue, SchemaParam, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_OBJECT, SCHEMA_INTEGERS_BOOLS, SCHEMA_UNTYPED_ARRAY,
    SCHEMA_UNTYPED_INTEGERS, SCHEMA_UNTYPED_BOOLS_MASK, SCHEMA_UNTYPED_TEXTS,
)
from core.member_untyped import untyped_resolve, UNTYPED_MARK, UNTYPED_BOOLS_MARK
from core.answer_fields import answer_grid_candidates, answer_value_fields, ANSWER_DTYPE_ESTIMATOR
from core.answer_fields import answer_key_numbers, answer_key_texts
from core.member_schema_run import SchemaAttributeRead
from core.result_store import ResultArray, ResultNesting, RESULT_FORM_LIST, RESULT_FORM_MAPPING, result_copy_planes
from core.admission_array import admission_array, ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1, ADMIT_STRIDED_WORDS
from core.admission_array import ADMIT_STRIDED_IMAG_PLANE
from core.member_schema_table import SCHEMA_ESTIMATOR_COUNT, schema_estimator_name, schema_estimator
from core.function_call import FunctionLayout, FunctionOutputSpec, FUNCTION_OUTPUT_STATE, _given_marks, _field_at


def _f64(field: ResultArray) -> Float64:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))[]


def _i64(field: ResultArray) -> Int64:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))[]


def _grid() -> List[SchemaValue]:
    """alpha: [0.1, 1.0, 10.0], max_iter: [10, 20], back to back."""
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.1, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 10.0, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(10), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(20), String("")))
    return values^


def test_b3_grid_candidates_are_their_values() raises:
    var keys: List[String] = [String("alpha"), String("max_iter")]
    var counts: List[Int] = [3, 2]
    var values = _grid()
    var order: List[Int] = [0, 1]
    # two candidates: (alpha 10.0, max_iter 20) and (alpha 0.1, max_iter 10)
    var choices: List[Int] = [2, 1, 0, 0]
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    answer_grid_candidates(keys, counts, values, choices, order, 2, True, fields, nesting)
    var a0 = _field_at(fields, String("0.alpha"))
    var m0 = _field_at(fields, String("0.max_iter"))
    var a1 = _field_at(fields, String("1.alpha"))
    var m1 = _field_at(fields, String("1.max_iter"))
    require(a0 >= 0 and m0 >= 0 and a1 >= 0 and m1 >= 0, "a candidate's parameter field is missing")
    require(fields[a0].dtype == MEMBER_F64 and _f64(fields[a0]) == 10.0, "candidate 0's alpha is not 10.0")
    require(fields[m0].dtype == MEMBER_I64 and _i64(fields[m0]) == 20, "candidate 0's max_iter is not the int 20")
    require(_f64(fields[a1]) == 0.1 and _i64(fields[m1]) == 10, "candidate 1 is not (0.1, 10)")
    require(len(nesting.paths) == 1 and nesting.paths[0] == "" and nesting.forms[0] == RESULT_FORM_LIST
            and nesting.counts[0] == 2, "the iteration is not a LIST of two at the root")
    # one candidate whose second entry belongs to another dict (-1): only alpha, at the root
    var one = List[ResultArray]()
    var one_nesting = ResultNesting()
    var pick: List[Int] = [1, -1]
    answer_grid_candidates(keys, counts, values, pick, order, 1, False, one, one_nesting)
    require(len(one) == 1 and one[0].name == "alpha" and _f64(one[0]) == 1.0, "getitem's candidate is not {alpha: 1.0}")
    # a position past its entry's list is refused, never read
    var past: List[Int] = [3, 0]
    var refused = False
    var none = List[ResultArray]()
    var none_nesting = ResultNesting()
    try:
        answer_grid_candidates(keys, counts, values, past, order, 1, False, none, none_nesting)
    except:
        refused = True
    require(refused, "a pick past its entry's three values was read")
    # an entry of estimators (python_capi/tests/test_runtime.py, git history,
    # test_parameter_grid_answers_an_estimator_candidate_as_the_callers_object: ParameterGrid({"estimator": [a, b]})):
    # each candidate answers the handle the caller GAVE, an ESTIMATOR field, never a new state, so the adapter reads it
    # back as the caller's own object (test_stub_forms.py test_a_grid_candidate_estimator_is_read_back_as_the_callers_
    # object)
    var est_keys: List[String] = [String("estimator")]
    var est_counts: List[Int] = [2]
    var est_values = List[SchemaValue]()
    var first = SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(1001), String(""))
    first.kind = SCHEMA_VALUE_ESTIMATOR
    est_values.append(first^)
    var second = SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(2002), String(""))
    second.kind = SCHEMA_VALUE_ESTIMATOR
    est_values.append(second^)
    var est_order: List[Int] = [0]
    var est_choices: List[Int] = [0, 1]
    var est_fields = List[ResultArray]()
    var est_nesting = ResultNesting()
    answer_grid_candidates(est_keys, est_counts, est_values, est_choices, est_order, 2, True, est_fields, est_nesting)
    var e0 = _field_at(est_fields, String("0.estimator"))
    var e1 = _field_at(est_fields, String("1.estimator"))
    require(e0 >= 0 and e1 >= 0, "an estimator candidate's field is missing")
    require(est_fields[e0].dtype == ANSWER_DTYPE_ESTIMATOR and _i64(est_fields[e0]) == 1001,
            "candidate 0's estimator is not the handle given first, as an ESTIMATOR field")
    require(est_fields[e1].dtype == ANSWER_DTYPE_ESTIMATOR and _i64(est_fields[e1]) == 2002,
            "candidate 1's estimator is not the handle given second, as an ESTIMATOR field")
    var est_one = List[ResultArray]()
    var est_one_nesting = ResultNesting()
    var est_pick: List[Int] = [1]
    answer_grid_candidates(est_keys, est_counts, est_values, est_pick, est_order, 1, False, est_one, est_one_nesting)
    require(len(est_one) == 1 and est_one[0].name == "estimator" and _i64(est_one[0]) == 2002,
            "getitem 1's estimator is not the handle given second")


def _untyped_array(var numbers: List[Float64], mark: Int64) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, 0, List[String]())
    v.integer = mark
    return v^


def test_b5_untyped_containers_read_by_the_stated_type() raises:
    var mask = SchemaParam(String("columns"), 0)
    mask.untyped_parts = SCHEMA_UNTYPED_ARRAY | SCHEMA_UNTYPED_INTEGERS | SCHEMA_UNTYPED_BOOLS_MASK
    mask.positions = True
    var reals: List[Float64] = [0.0, 2.0]
    var real_mask = untyped_resolve(mask, _untyped_array(reals^, UNTYPED_MARK))
    require(real_mask.kind == SCHEMA_VALUE_ARRAY and len(real_mask.exact) == 0 and real_mask.integer == 0,
            "a real array given to a mask was turned into indices (the old package refused it: '<f8')")
    var flags: List[Float64] = [1.0, 0.0, 1.0]
    var bool_mask = untyped_resolve(mask, _untyped_array(flags^, UNTYPED_BOOLS_MARK))
    require(bool_mask.integer == Int64(SCHEMA_INTEGERS_BOOLS), "a logical array given to a mask is not the BOOLS mask")
    var ints = SchemaParam(String("k"), 0)
    ints.untyped_parts = SCHEMA_UNTYPED_INTEGERS
    var whole: List[Float64] = [1.0, 3.0]
    var as_ints = untyped_resolve(ints, _untyped_array(whole^, UNTYPED_MARK))
    require(len(as_ints.exact) == 2 and as_ints.exact[0] == 1 and as_ints.exact[1] == 3,
            "whole reals given to an integers param are not its exact integers")
    var half: List[Float64] = [1.5]
    var not_whole = untyped_resolve(ints, _untyped_array(half^, UNTYPED_MARK))
    require(not_whole.kind == SCHEMA_VALUE_OBJECT, "1.5 given to an integers param was not refused")
    var texts = SchemaParam(String("input_features"), 0)
    texts.untyped_parts = SCHEMA_UNTYPED_TEXTS
    var one_text = untyped_resolve(texts, SchemaValue(SCHEMA_VALUE_TEXT, 0.0, UNTYPED_MARK, String("a")))
    require(len(one_text.texts) == 1 and one_text.texts[0] == "a" and one_text.integer == 0,
            "one text given to a texts param is not a list of one")


def _desc(data: Int, dtype: Int, n: Int, stride: Int, imag: Int) -> List[Int64]:
    """A rank-1 `mojolearn_strided` of two planes (MOJOLEARN_STRIDED_IMAG_PLANE; word 5 the imaginary plane)."""
    var w = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    w[0] = Int64(data)
    w[1] = Int64(dtype)
    w[2] = Int64(1)
    w[4] = Int64(ADMIT_STRIDED_IMAG_PLANE)
    w[5] = Int64(imag)
    w[6] = Int64(n)
    w[14] = Int64(stride)
    return w^


def test_b7_complex_two_planes_in_and_out() raises:
    var re: List[Float64] = [1.0, 2.0, 3.0]
    var im: List[Float64] = [4.0, 5.0, 6.0]
    var d = _desc(Int(re.unsafe_ptr()), MEMBER_C128, 3, 8, Int(im.unsafe_ptr()))
    var held = List[UInt64]()
    var got = admission_array(Int(d.unsafe_ptr()), ADMIT_ACCEPT_GIVEN, ADMIT_RANK_1, String("X"), False, False, held)
    _ = d^
    require(got.dtype == MEMBER_C128 and got.copied, "two C128 planes are not read into C128 pairs")
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=got.address)
    require(p[0] == 1.0 and p[1] == 4.0 and p[2] == 2.0 and p[3] == 5.0 and p[4] == 3.0 and p[5] == 6.0,
            "the pairs are not (re, im) in C order")
    _ = held
    _ = re
    _ = im
    # out: a C128 field written into two float32 planes
    var bytes = List[UInt8](length=3 * 16, fill=UInt8(0))
    var q = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(3):  # small-loop(three test values)
        q[2 * k] = Float64(k + 1)
        q[2 * k + 1] = -Float64(k + 1)
    var field = ResultArray(String("z"), MEMBER_C128, 1, 3, 0, bytes^)
    var out_re = List[Float32](length=3, fill=Float32(0))
    var out_im = List[Float32](length=3, fill=Float32(0))
    var od = _desc(Int(out_re.unsafe_ptr()), MEMBER_C64, 3, 4, Int(out_im.unsafe_ptr()))
    result_copy_planes(field, Int(od.unsafe_ptr()))
    require(out_re[0] == 1.0 and out_re[2] == 3.0 and out_im[0] == -1.0 and out_im[2] == -3.0,
            "a complex field is not written into its two planes")
    _ = od


def _rows_independent(cls: String, method: String) raises -> Bool:
    for i in range(SCHEMA_ESTIMATOR_COUNT):  # small-loop(the schema's estimators, once)
        if schema_estimator_name(i) == cls:
            var e = schema_estimator(i)
            for m in range(len(e.methods)):  # small-loop(the estimator's methods)
                if e.methods[m].name == method:
                    return e.methods[m].rows_independent
            raise Error(cls + " has no method " + method)
    raise Error("no estimator " + cls)


def test_t1_row_independence_is_stated_only_where_proven() raises:
    require(_rows_independent(String("RandomForestClassifier"), String("predict_proba")),
            "RandomForestClassifier.predict_proba is not stated row independent")
    require(_rows_independent(String("StandardScaler"), String("transform")),
            "StandardScaler.transform is not stated row independent")
    require(not _rows_independent(String("KMeans"), String("predict")), "KMeans.predict is stated without a proof")
    require(not _rows_independent(String("LinearRegression"), String("predict")),
            "LinearRegression.predict is stated without a proof")


def _layout() -> FunctionLayout:
    var lay = FunctionLayout(String("check_cv"), String("model_selection.check_cv"), String("t"), 0, 0, 0, 0, 0)
    var o = FunctionOutputSpec(String("cv"), FUNCTION_OUTPUT_STATE, MEMBER_I64, 0, 0)
    o.given_param = String("cv")
    lay.outputs.append(o^)
    lay.has_given = True
    return lay^


def _handle_field(h: Int64) -> ResultArray:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = h
    return ResultArray(String("cv"), MEMBER_I64, 0, 1, 0, bytes^)


def test_r17_the_given_handle_is_marked() raises:
    var lay = _layout()
    var keys: List[String] = [String("cv")]
    var given: List[Int64] = [Int64(77)]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, given^, List[String]()))
    var same = List[ResultArray]()
    same.append(_handle_field(77))
    _given_marks(lay, keys, values, same)
    var at = _field_at(same, String("@given.cv"))
    require(at >= 0 and len(same[at].data) == 3 and same[at].data[0] == 99 and same[at].data[1] == 118,
            "the caller's own handle answered is not marked \"@given.cv\" = \"cv\"")
    var other = List[ResultArray]()
    other.append(_handle_field(78))
    _given_marks(lay, keys, values, other)
    require(_field_at(other, String("@given.cv")) < 0, "a new state was marked as the caller's")


def test_key_segments_and_the_empty_mapping() raises:
    var keys: List[String] = [String("a.b"), String("12"), String("x%y")]
    var numbers: List[Float64] = [1.0, 2.0, 3.0]
    var texted = SchemaValue(SCHEMA_VALUE_DICT, numbers^, 0, keys^)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    answer_value_fields(texted, String("p"), False, fields, nesting)
    require(_field_at(fields, String("p.a%2Eb")) >= 0, "a '.' in a text key was not written %2E")
    require(_field_at(fields, String("p.%s12")) >= 0, "a text key of digits was not marked %s")
    require(_field_at(fields, String("p.x%25y")) >= 0, "a '%' in a text key was not written %25")
    var pairs: List[Float64] = [0.5, -1.0, 7.0, 8.0]  # numeric keys 0.5 and -1, then their values
    var numeric = SchemaValue(SCHEMA_VALUE_DICT, pairs^, 0, List[String]())
    answer_value_fields(numeric, String("q"), False, fields, nesting)
    require(_field_at(fields, String("q.%r0%2E5")) >= 0, "the float key 0.5 is not '%r0%2E5'")
    require(_field_at(fields, String("q.%i-1")) >= 0, "the int key -1 is not '%i-1'")
    var empty = SchemaValue(SCHEMA_VALUE_DICT, List[Float64](), 0, List[String]())
    answer_value_fields(empty, String("r"), False, fields, nesting)
    var listed = -1
    for k in range(len(nesting.paths)):  # small-loop(the listed paths)
        if nesting.paths[k] == "r":
            listed = k
    require(listed >= 0 and nesting.forms[listed] == RESULT_FORM_MAPPING and nesting.counts[listed] == 0,
            "an empty dict is not listed as an empty mapping")


def test_keyed_states_numeric_keys_travel_as_numbers() raises:
    """Lane w712: "@keys" beside the key names. Hand answers: causes 1, 2 are int64 1, 2 and the texts "1", "2"; 0.5, 2
    are float64 0.5, 2; text keys have no "@keys" (a text "7" stays a text)."""
    var whole = SchemaAttributeRead(_key_words(1.0, 2.0), MEMBER_F64)
    var fields = List[ResultArray]()
    answer_key_numbers(whole, fields)
    require(len(fields) == 1 and fields[0].name == "@keys" and fields[0].dtype == MEMBER_I64 and fields[0].rank == 1
            and fields[0].count() == 2, "whole keys are not one int64 vector '@keys'")
    var at = Int(fields[0].data.unsafe_ptr())
    require(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[0] == 1
            and MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[1] == 2, "whole keys are not 1, 2")
    var names = answer_key_texts(whole)
    require(len(names) == 2 and names[0] == "1" and names[1] == "2", "whole keys' names are not '1', '2'")
    var mixed = SchemaAttributeRead(_key_words(0.5, 2.0), MEMBER_F64)
    answer_key_numbers(mixed, fields)
    require(len(fields) == 2 and fields[1].dtype == MEMBER_F64 and _f64(fields[1]) == 0.5,
            "a key that is not whole did not keep float64")
    var texts = SchemaAttributeRead(_key_words(0.5, 2.0), MEMBER_F64)
    texts.text = True
    answer_key_numbers(texts, fields)
    require(len(fields) == 2, "text keys were answered as numbers")
    # (lane w712a: 2^53 + 1, which no float64 holds, stored as an int64: its own word and digits)
    var stored: List[UInt64] = [UInt64(9007199254740993), UInt64(7)]
    var wide = SchemaAttributeRead(stored^, MEMBER_I64)
    answer_key_numbers(wide, fields)
    var wide_at = Int(fields[2].data.unsafe_ptr())
    require(fields[2].dtype == MEMBER_I64
            and MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=wide_at)[0] == 9007199254740993,
            "an int64 key above 2^53 changed")
    var wide_names = answer_key_texts(wide)
    require(wide_names[0] == "9007199254740993" and wide_names[1] == "7", "an int64 key's digits changed: " + wide_names[0])
    _ = len(fields)  # read through its addresses above


def _key_words(a: Float64, b: Float64) -> List[UInt64]:
    var words = List[UInt64](length=2, fill=UInt64(0))
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    p[0] = a
    p[1] = b
    return words^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
