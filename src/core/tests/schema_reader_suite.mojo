# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEMA READER'S NATIVE CASES (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md 3.3 step 7): one
case per capability C2, C3, C5, C10, C11 (the call and value stages), C15, C18, C25, run by
core/tests/core_member_smoke.mojo `main` (`run_checks`). Each case builds its own small SchemaEstimator by hand (the
spec's section 2.2 fields), so it reads the READER and nothing the generator emits; the expected values are the
spec's (Python's int() / float() of a str, a str's characters, a union's forms, R^2 of a stated vector).

No Python; serial (a handful of parameters per case).
"""
from std.memory import bitcast
from core.member_schema import schema_check_at, schema_words_on, schema_words_staged_on, SchemaAt
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaEstimator, SchemaCond, SchemaForm, SchemaGate,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_DICT,
    SCHEMA_NUMBER, SCHEMA_NUMBERS, SCHEMA_ARRAY, SCHEMA_UNION, SCHEMA_ENUM, SCHEMA_IGNORED, SCHEMA_TRUTHY,
    SCHEMA_PACK_WORD, SCHEMA_PACK_WORDS, SCHEMA_PACK_MATRIX_WORDS,
    SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_FIT_DATA, SCHEMA_STAGE_CALL,
    SCHEMA_COND_IN, SCHEMA_COND_NONE, SCHEMA_COND_GT, SCHEMA_COND_ANY, SCHEMA_COND_ALL, SCHEMA_COND_INPUT_Y,
    SCHEMA_COND_BELOW_ROWS, SCHEMA_COND_CODES,
    SCHEMA_ACCEPT_SPELLING, SCHEMA_ACCEPT_NUMBER, SCHEMA_FORM_WORD_CODE, SCHEMA_FORM_WORD_VALUE,
)
from core.trees_dart_words import dart_schema_finish
from metricsfn.member_score import member_score_accuracy, member_score_r2_weighted
from core.member_schema_text import schema_float_repr, schema_float32_repr, schema_float_fixed, schema_parse_float
from core.float_text import decimal_float64, decimal_read, numpy_float32_str
from core.json_schema_value import json_number_value
from core.native_json_value import JsonDoc, json_add_float, json_float_text
from core.cluster_member_words import member_words_take_f32


def _require(ok: Bool, message: String) raises:
    if not ok:
        raise Error("schema_reader_suite: " + message)


def _refuses(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], stage: Int, at: SchemaAt,
             expected: String) raises:
    """The stage refuses with exactly `expected`."""
    var raised = String("")
    try:
        schema_check_at(e, keys, values, stage, True, at)
    except error:
        raised = String(error)
    _require(raised == expected, "expected the refusal '" + expected + "', got '" + raised + "'")


def _one(name: String) -> List[String]:
    var keys: List[String] = [name]
    return keys^


def _value(var v: SchemaValue) -> List[SchemaValue]:
    var values = List[SchemaValue]()
    values.append(v^)
    return values^


def numeric_string_case() raises:
    """C2: a C path's str of a float param is read by Python's float(): ' 1.5 ' packs 1.5, '1_0.5' packs 10.5,
    'x' is refused with the str kind text (Python: float(' 1.5 ') == 1.5, float('1_0.5') == 10.5, float('x') raises
    "could not convert string to float: 'x'"; the doors' float() point: bindings/svc_kernel_params_unpack.mojo:125-163)."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 1)
    var p = SchemaParam(String("tol"), SCHEMA_NUMBER)
    p.text_read = 2
    p.kind_texts[SCHEMA_VALUE_TEXT] = String("ValueError: could not convert string to float: {repr}")
    p.pack = SCHEMA_PACK_WORD
    p.index = 0
    p.stage = SCHEMA_STAGE_CONSTRUCT
    p.default_value = SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String(""))
    e.params.append(p^)
    var packed = schema_words_staged_on(e, _one("tol"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(" 1.5 "))))
    _require(packed.words[0] == 1.5, "' 1.5 ' did not pack 1.5")
    packed = schema_words_staged_on(e, _one("tol"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("1_0.5"))))
    _require(packed.words[0] == 10.5, "'1_0.5' did not pack 10.5")
    _refuses(e, _one("tol"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("x"))), SCHEMA_STAGE_CONSTRUCT,
             SchemaAt(), String("ValueError: could not convert string to float: 'x'"))


def str_sequence_case() raises:
    """C3: hidden_layer_sizes='64' is the characters (6, 4) (Python iterates the str: tuple(int(c) for c in '64');
    bindings/xseq_neural_native_door.mojo:683)."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var p = SchemaParam(String("hidden_layer_sizes"), SCHEMA_NUMBERS)
    p.seq_element = 1
    p.length = 2
    p.pack = SCHEMA_PACK_WORDS
    p.index = 0
    p.stage = SCHEMA_STAGE_CONSTRUCT
    var defaults: List[Float64] = [100.0, 100.0]
    p.default_value = SchemaValue(defaults^)
    e.params.append(p^)
    var packed = schema_words_staged_on(e, _one("hidden_layer_sizes"),
                                        _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("64"))))
    _require(packed.words[0] == 6.0 and packed.words[1] == 4.0, "'64' did not read as (6, 4)")


def array_case() raises:
    """C5: an ARRAY packed by MATRIX_WORDS as KMeans packs an array given as init (bindings/
    member_kmeans_boundary_door.mojo:184-187: 1.0, rows, cols, then the elements as float32 TWO PER WORD,
    `member_words_append_f32`; the member reads them back with `member_words_take_f32`): 3 + 2 words for a 2 x 2
    array, the elements float32-rounded (lane AUDIT-READER: the expectation was one float64 word per element, which
    is not what the door or the member does)."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 3)
    var p = SchemaParam(String("init"), SCHEMA_ARRAY)
    p.pack = SCHEMA_PACK_MATRIX_WORDS
    p.index = 0
    p.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(p^)
    var elements: List[Float64] = [1.0, 2.0, 3.0, 0.1]
    var packed = schema_words_on(e, _one("init"),
                                 _value(SchemaValue(SCHEMA_VALUE_ARRAY, elements^, 2, List[String]())))
    _require(len(packed.words) == 5, "the matrix words are 3 + 2 (four float32 elements, two per word)")
    _require(packed.words[0] == 1.0 and packed.words[1] == 2.0 and packed.words[2] == 2.0, "given / rows / cols")
    var back = member_words_take_f32(Int(packed.words.unsafe_ptr()), 3, 4)
    _require(back[0] == 1.0 and back[1] == 2.0 and back[2] == 3.0 and back[3] == Float32(0.1),
             "the elements read back as the member reads them, rounded to float32")
    _ = len(packed.words)


def cond_case() raises:
    """C10: b is refused (refuse_when) when a is 'x', accepted otherwise; the cond reads a's final value."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var a = SchemaParam(String("a"), SCHEMA_ENUM)
    var spellings: List[String] = ["x", "y"]
    a.spellings = spellings^
    var codes: List[Float64] = [0.0, 1.0]
    a.codes = codes^
    a.default_value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("y"))
    a.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(a^)
    var b = SchemaParam(String("b"), SCHEMA_NUMBER)
    b.default_value = SchemaValue(SCHEMA_VALUE_INT, 0.0, String(""))
    b.stage = SCHEMA_STAGE_CONSTRUCT
    var cond = SchemaCond(SCHEMA_COND_IN, 0)
    cond.texts.append(String("x"))
    e.conds.append(cond^)
    b.refuse_conds.append(0)
    b.refuse_cond_texts.append(String("b is not read when a is 'x'"))
    e.params.append(b^)
    var keys: List[String] = ["a", "b"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("x")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 3.0, String("")))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String("b is not read when a is 'x'"))
    values[0] = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("y"))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String(""))


def stage_case() raises:
    """C11: a param whose kind stage is fit and value stage fit_xy passes its range at fit and is refused at fit_xy;
    a call-stage param is refused at the call stage against the fitted rows (fitted_rows_text)."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var p = SchemaParam(String("alpha"), SCHEMA_NUMBER)
    p.stage = SCHEMA_STAGE_FIT
    p.value_stage = SCHEMA_STAGE_FIT_XY
    p.has_low = True
    p.low = 0.0
    p.low_text = String("alpha must be >= 0, got {repr}")
    p.default_value = SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String(""))
    e.params.append(p^)
    var q = SchemaParam(String("n_neighbors"), SCHEMA_NUMBER)
    q.stage = SCHEMA_STAGE_CALL
    q.fitted_rows_text = String("Expected n_neighbors <= n_samples_fit, but n_neighbors = {repr}, "
        + "n_samples_fit = {n_samples_fit}")
    q.default_value = SchemaValue(SCHEMA_VALUE_INT, 5.0, String(""))
    e.params.append(q^)
    var keys: List[String] = ["alpha", "n_neighbors"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, -1.0, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 9.0, String("")))
    _refuses(e, keys, values, SCHEMA_STAGE_FIT, SchemaAt(), String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_FIT_XY, SchemaAt(), String("alpha must be >= 0, got -1.0"))
    var fitted = SchemaAt()
    fitted.n_samples_fit = 4
    _refuses(e, keys, values, SCHEMA_STAGE_CALL, fitted,
             String("Expected n_neighbors <= n_samples_fit, but n_neighbors = 9, n_samples_fit = 4"))


def union_case() raises:
    """C15: gamma 'scale' packs its code into word 0 and a flag word 1; a number packs itself into word 0."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var p = SchemaParam(String("gamma"), SCHEMA_UNION)
    p.stage = SCHEMA_STAGE_CONSTRUCT
    p.default_value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("scale"))
    var spelled = SchemaForm(SCHEMA_ACCEPT_SPELLING)
    spelled.spellings.append(String("scale"))
    spelled.codes.append(-1.0)
    spelled.enum_text = String("gamma={repr} is not 'scale'")
    spelled.word_index.append(0)
    spelled.word_what.append(SCHEMA_FORM_WORD_CODE)
    spelled.word_const.append(0.0)
    p.forms.append(spelled^)
    var number = SchemaForm(SCHEMA_ACCEPT_NUMBER)
    number.word_index.append(0)
    number.word_what.append(SCHEMA_FORM_WORD_VALUE)
    number.word_const.append(0.0)
    p.forms.append(number^)
    e.params.append(p^)
    var packed = schema_words_staged_on(e, _one("gamma"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("scale"))))
    _require(packed.words[0] == -1.0, "'scale' did not pack its code")
    packed = schema_words_staged_on(e, _one("gamma"), _value(SchemaValue(SCHEMA_VALUE_FLOAT, 0.25, String(""))))
    _require(packed.words[0] == 0.25, "0.25 did not pack itself")
    _refuses(e, _one("gamma"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("auto"))), SCHEMA_STAGE_CONSTRUCT,
             SchemaAt(), String("gamma='auto' is not 'scale'"))


def finish_case() raises:
    """C18: DART's finish turns the raw signature-order words into the member's words (kind word, n_estimators, and
    the node cap 2 * num_leaves - 1 the door derives: bindings/trees_public_dart_door.mojo:106-134 with
    bindings/member_dart_boundary_door.mojo:125-175, whose word layout core/trees_dart_words.mojo `dart_new_words`
    is)."""
    var raw = List[Float64](length=24, fill=0.0)
    raw[0] = 1.0
    raw[1] = 7.0       # n_estimators
    raw[2] = 0.1       # learning_rate
    raw[3] = 31.0      # num_leaves
    raw[4] = -1.0      # max_depth
    raw[5] = 20.0      # min_child_samples
    raw[7] = 255.0     # max_bin
    raw[8] = 0.1       # drop_rate
    raw[9] = 50.0      # max_drop
    raw[10] = 0.5      # skip_drop
    raw[13] = 4.0      # drop_seed
    raw[17] = 1.0      # colsample_bytree
    raw[18] = 1.0      # subsample
    raw[20] = 2.0      # feature_fraction_seed
    raw[21] = 3.0      # bagging_seed
    dart_schema_finish(1, raw)
    _require(raw[0] == 1.0 and raw[1] == 7.0, "the DART finish's kind and n_estimators words")
    _require(raw[2] == 61.0, "the DART node cap is 2 * num_leaves - 1")


def score_case() raises:
    """C25 (scikit-learn's own definitions, which the doors reproduce): accuracy_score of codes [0, 1, 1, -1] against
    [0, 1, 0, 0] is 0.5 (a label the fit did not see, code -1, is a miss: bindings/classical_labels_door.mojo:1826);
    r2_score of y [1, 2, 3, 4] against [1, 2, 3, 5] is 1 - 1 / 5 = 0.8 to float64's last digit; a constant y predicted
    exactly scores 1.0, predicted otherwise 0.0 (force_finite). Each other number is worked beside its call."""
    var y_codes: List[Int32] = [0, 1, 1, -1]
    var predicted: List[Int32] = [0, 1, 0, 0]
    var accuracy = member_score_accuracy(Int(y_codes.unsafe_ptr()), Int(predicted.unsafe_ptr()), 4)
    _require(accuracy == 0.5, "accuracy " + String(accuracy) + " is not 0.5")
    var y: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var p: List[Float32] = [1.0, 2.0, 3.0, 5.0]
    var y_at = Int(y.unsafe_ptr())
    var r2 = member_score_r2_weighted(y_at, Int(p.unsafe_ptr()), 4, 1, 0)
    _require(r2 == 0.8, "R^2 " + String(r2) + " is not 0.8 in float64")
    # float64 predictions: 1/8 off in one row, 1 - (1/64) / 5
    var fine: List[Float64] = [1.0, 2.0, 3.0, 4.125]
    var r2f = member_score_r2_weighted(y_at, Int(fine.unsafe_ptr()), 4, 1, 0, True)
    _require(r2f == Float64(1.0) - Float64(0.015625) / Float64(5.0), "R^2 of float64 predictions " + String(r2f))
    # weights 3, 1, 1, 3: the mean is 20 / 8 = 2.5, the total 3 (2.25) 2 + 0.25 2 = 14, the residual 3
    var w: List[Float32] = [3.0, 1.0, 1.0, 3.0]
    var r2w = member_score_r2_weighted(y_at, Int(p.unsafe_ptr()), 4, 1, Int(w.unsafe_ptr()))
    _require(r2w == Float64(1.0) - Float64(3.0) / Float64(14.0), "weighted R^2 " + String(r2w) + " is not 11/14")
    # two targets, y's rows (1, 2), (3, 4): each has the total 2; residuals 0 and 1: the mean of 1 and 1/2
    var pairs: List[Float32] = [1.0, 2.0, 3.0, 5.0]
    _require(member_score_r2_weighted(y_at, Int(pairs.unsafe_ptr()), 2, 2, 0) == 0.75, "two targets' uniform average")
    # two predictions of the one y = 1, 2: exact, and off by 1 in the second row (the total is 1/2)
    var stages: List[Float32] = [1.0, 1.0, 2.0, 3.0]
    var each: List[Float64] = [0.0, 0.0]
    _ = member_score_r2_weighted(y_at, Int(stages.unsafe_ptr()), 2, 2, 0, False, Int(each.unsafe_ptr()))
    _require(each[0] == 1.0 and each[1] == -1.0, "a score a column of the predictions")
    # more rows than one chunk: y = 0, 1 in turn over 10000 rows, the total 2500; one row of the last chunk off by 1
    var many = List[Float32](length=10000, fill=0.0)
    for i in range(1, 10000, 2):
        many[i] = 1.0
    var other = many.copy()
    other[9998] = 1.0
    var long = member_score_r2_weighted(Int(many.unsafe_ptr()), Int(other.unsafe_ptr()), 10000, 1, 0)
    _require(long == Float64(1.0) - Float64(1.0) / Float64(2500.0), "R^2 over three chunks " + String(long))
    var flat: List[Float32] = [2.0, 2.0, 2.0]
    var near: List[Float32] = [2.0, 2.0, 2.5]
    var flat_at = Int(flat.unsafe_ptr())
    _require(member_score_r2_weighted(flat_at, flat_at, 3, 1, 0) == 1.0, "a constant y, exact: 1.0")
    _require(member_score_r2_weighted(flat_at, Int(near.unsafe_ptr()), 3, 1, 0) == 0.0, "a constant y, missed: 0.0")
    var alone = member_score_r2_weighted(flat_at, flat_at, 1, 1, 0)
    _require(alone != alone, "one row has no R^2: NaN")
    near[0] = alone.cast[DType.float32]()
    var refused = False
    try:
        _ = member_score_r2_weighted(flat_at, Int(near.unsafe_ptr()), 3, 1, 0)
    except:
        refused = True
    _require(refused, "a prediction that is NaN is refused")
    _ = len(fine)
    _ = len(w)
    _ = len(pairs)
    _ = len(stages)
    _ = len(many)
    _ = len(other)
    _ = len(y_codes)
    _ = len(predicted)
    _ = len(y)
    _ = len(p)
    _ = len(flat)
    _ = len(near)


def _f64(bits: UInt64) -> Float64:
    return bitcast[DType.float64](bits)


def _bits(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


def _repr_is(x: Float64, expected: String) raises:
    var shown = schema_float_repr(x)
    _require(shown == expected, "repr: expected " + expected + ", got " + shown)


def _fixed_is(x: Float64, places: Int, expected: String) raises:
    var shown = schema_float_fixed(x, places)
    _require(shown == expected, "'%." + String(places) + "f': expected " + expected + ", got " + shown)


def _parses_to(text: String, bits: UInt64) raises:
    var parsed = schema_parse_float(text)
    _require(parsed.ok and _bits(parsed.number) == bits, "float('" + text + "'): not the expected double")


def float_repr_case() raises:
    """A1 / spec Q1: Python's repr(float) (CPython's documented 'r' layout: shortest round-trip digits, exponent
    form below 1e-4 and from 1e16): each expectation is what `repr(x)` prints in CPython 3.

    0.1 + 0.2 is built from its IEEE bits (0x3FD3333333333334) and as a runtime Float64 sum: a Mojo float LITERAL
    expression (`0.1 + 0.2`) is folded at compile time in the literal's own precision, so it is exactly 0.3 and
    prints "0.3" (the likely cause of the first core-only failure, lane CFIX-2)."""
    _require(schema_float_repr(1e-05) == "1e-05", "repr(1e-05): " + schema_float_repr(1e-05))
    var tenth = Float64(0.1)
    var fifth = Float64(0.2)
    var summed = tenth + fifth
    _require(_bits(summed) == UInt64(0x3FD3333333333334), "Float64(0.1) + Float64(0.2) is not the IEEE sum")
    _repr_is(summed, "0.30000000000000004")
    _repr_is(_f64(UInt64(0x3FD3333333333334)), "0.30000000000000004")
    _repr_is(_f64(UInt64(0x3FD3333333333333)), "0.3")
    _repr_is(0.1, "0.1")
    _repr_is(1.0, "1.0")
    _repr_is(2.5, "2.5")
    _repr_is(0.001, "0.001")
    _repr_is(0.00001, "1e-05")
    _repr_is(1.5e-05, "1.5e-05")
    _repr_is(123456789.123, "123456789.123")
    _repr_is(1e22, "1e+22")
    _repr_is(_f64(UInt64(1)), "5e-324")  # the smallest subnormal
    _repr_is(_f64(UInt64(0x7FEFFFFFFFFFFFFF)), "1.7976931348623157e+308")  # the largest double
    _repr_is(_f64(UInt64(0x0010000000000000)), "2.2250738585072014e-308")  # the smallest normal
    _repr_is(_f64(UInt64(0x4340000000000000)), "9007199254740992.0")  # 2**53: decpt 16, fixed
    _repr_is(-1.5, "-1.5")
    # float32 shown as Python shows float(np.float32(x)): the float64 repr of the float32's exact value
    var f32 = bitcast[DType.float32](UInt32(0x3DCCCCCD))  # np.float32(0.1)
    _require(schema_float32_repr(f32) == "0.10000000149011612", "repr(float(np.float32(0.1))): " + schema_float32_repr(f32))
    _require(schema_float32_repr(Float32(0.5)) == "0.5", "repr(float(np.float32(0.5)))")
    # '%.Nf' (format(x, '.Nf')): the exact binary value rounded half to even
    _fixed_is(0.1, 6, "0.100000")
    _fixed_is(2.5, 0, "2")  # an exact tie: to even
    _fixed_is(3.5, 0, "4")
    _fixed_is(0.125, 2, "0.12")  # an exact tie: to even
    _fixed_is(0.375, 2, "0.38")
    _fixed_is(2.675, 2, "2.67")  # 2.675 is 2.67499999... in binary (the Python tutorial's example)
    _fixed_is(-0.000000001, 6, "-0.000000")  # the sign stays on a zero
    _fixed_is(-0.0, 6, "-0.000000")
    _fixed_is(1e20, 6, "100000000000000000000.000000")
    _fixed_is(1.5, 3, "1.500")
    # Python's float() of a str, correctly rounded (C2, read by the same exact conversion)
    _parses_to("0.1", UInt64(0x3FB999999999999A))
    _parses_to("0.30000000000000004", UInt64(0x3FD3333333333334))
    _parses_to("5e-324", UInt64(1))
    _parses_to("2.4703282292062328e-324", UInt64(1))  # just above half the smallest subnormal: rounds up
    _parses_to("2.4703282292062327e-324", UInt64(0))  # just below it: rounds to zero
    _parses_to("1.7976931348623157e308", UInt64(0x7FEFFFFFFFFFFFFF))
    _parses_to("1.7976931348623159e308", UInt64(0x7FF0000000000000))  # past max + half an ulp: inf
    _parses_to("1e400", UInt64(0x7FF0000000000000))
    _parses_to("9007199254740993", UInt64(0x4340000000000000))  # 2**53 + 1: a tie, to even
    _parses_to("-0", UInt64(0x8000000000000000))
    _parses_to("000.000123e2", _bits(0.0123))
    _parses_to("0.0000000000000000000000000000001e331", _bits(1e300))  # leading zeros carry no digit: 1e-31 * 1e331
    _parses_to("1e-400", UInt64(0))
    _require(schema_float_repr(1e16) == "1e+16", "repr(1e16): " + schema_float_repr(1e16))
    _require(schema_float_repr(1e15) == "1000000000000000.0", "repr(1e15): " + schema_float_repr(1e15))
    _require(schema_float_repr(0.0001) == "0.0001", "repr(0.0001): " + schema_float_repr(0.0001))
    _require(schema_float_repr(-1.0) == "-1.0", "repr(-1.0): " + schema_float_repr(-1.0))
    # NumPy's str of a float32: the shortest digits that name the float32 (two neighbours are 2^-23 of the value apart, so
    # one third, 0.333333343..., needs eight), in the same layout; the float32 nearest 0.0001 is 9.99999975e-05, below the
    # 1e-4 from which NumPy writes no exponent
    var singles: List[Float32] = [0.1, 2.5, 100.0, 16777216.0, Float32(1.0) / Float32(3.0), 1e-05, 1e16, 3.4028235e38, -0.2,
                                  0.0001, 0.0002]
    var texts: List[String] = ["0.1", "2.5", "100.0", "16777216.0", "0.33333334", "1e-05", "1e+16", "3.4028235e+38", "-0.2",
                               "1e-04", "0.0002"]
    for k in range(len(singles)):  # small-loop(the cases)
        _require(numpy_float32_str(singles[k]) == texts[k], "str(float32 " + texts[k] + "): " + numpy_float32_str(singles[k]))
    _require(schema_float_repr(-0.0) == "-0.0", "repr(-0.0): " + schema_float_repr(-0.0))
    _require(schema_float_repr(100.0) == "100.0", "repr(100.0): " + schema_float_repr(100.0))
    _require(schema_float_repr(123456789.125) == "123456789.125", "repr(123456789.125)")
    _require(schema_float_repr(2.5e-300) == "2.5e-300", "repr(2.5e-300): " + schema_float_repr(2.5e-300))
    _require(schema_float_repr(1.7976931348623157e308) == "1.7976931348623157e+308", "repr(max float)")
    var big = Float64(1.0e308)
    _require(schema_float_repr(big * 10.0) == "inf" and schema_float_repr(-(big * 10.0)) == "-inf", "repr(inf)")
    _require(schema_float_repr(big * 10.0 - big * 10.0) == "nan", "repr(nan)")


def _comes_back(x: Float64, expected: String) raises:
    """A float64 written into a JSON document (`json_add_float`) and read out of it (`json_number_value`, what every reader
    of an argument, a recipe or an option calls) has the bits it had. `expected`: the token itself, "" for not stated."""
    var doc = JsonDoc()
    var node = json_add_float(doc, x)
    var token = doc.text[node].copy()
    _require(expected.byte_length() == 0 or token == expected, "JSON float: expected " + expected + ", got " + token)
    var parsed = schema_parse_float(token)
    _require(parsed.ok and _bits(parsed.number) == _bits(x), "JSON float " + token + " names another float64 (the writer)")
    _require(_bits(json_number_value(token)) == _bits(x), "JSON float " + token + " is read as another float64 (the reader)")


def json_float_round_trip_case() raises:
    """Every float64 written as JSON is read back bit for bit: decimals with no exact binary form, whole numbers past
    2^53, both signs, both zeros, the smallest and the largest subnormal, the smallest normal, the largest finite, the
    infinities, and 512 bit patterns of a 64-bit xorshift (every exponent alike, so subnormals too). The tokens stated are
    Python's repr of the same values. The runtime's own text of a float64, which this replaced, lost the last place of about
    one pattern in a thousand."""
    _comes_back(0.1, String("0.1"))
    _comes_back(_f64(UInt64(0x3FD3333333333334)), String("0.30000000000000004"))  # 0.1 + 0.2
    _comes_back(-2.675, String("-2.675"))
    _comes_back(1e-05, String("1e-05"))
    _comes_back(1e22, String("1e+22"))
    _comes_back(_f64(UInt64(0x4340000000000001)), String("9007199254740994.0"))  # the float64 after 2^53
    _comes_back(0.0, String("0.0"))
    _comes_back(_f64(UInt64(0x8000000000000000)), String("-0.0"))
    _comes_back(_f64(UInt64(1)), String("5e-324"))  # the smallest subnormal
    _comes_back(_f64(UInt64(0x000FFFFFFFFFFFFF)), String("2.225073858507201e-308"))  # the largest subnormal
    _comes_back(_f64(UInt64(0x0010000000000000)), String("2.2250738585072014e-308"))  # the smallest normal
    _comes_back(_f64(UInt64(0x7FEFFFFFFFFFFFFF)), String("1.7976931348623157e+308"))  # the largest finite
    _comes_back(_f64(UInt64(0x7FF0000000000000)), String("Infinity"))
    _comes_back(_f64(UInt64(0xFFF0000000000000)), String("-Infinity"))
    _require(json_float_text(_f64(UInt64(0x7FF8000000000000))) == "NaN", "a NaN's JSON text")
    var state = UInt64(0x9E3779B97F4A7C15)
    for _ in range(512):  # small-loop(the bit patterns: one short conversion each)
        state = state ^ (state << UInt64(13))
        state = state ^ (state >> UInt64(7))
        state = state ^ (state << UInt64(17))
        if (state >> UInt64(52)) & UInt64(0x7FF) != UInt64(0x7FF):  # (an infinity or a NaN: above)
            _comes_back(_f64(state), String(""))
        # the same digits as a subnormal
        _comes_back(_f64(state & UInt64(0x000FFFFFFFFFFFFF)), String(""))
        # and between 2^-9 and 2^50, where the reader and the writer go the short way (core/float_text.mojo): the token
        # written out with twenty zeros more has too many digits for it, and the long way reads the same float64
        var middle = _f64((state & UInt64(0x000FFFFFFFFFFFFF)) | (UInt64(1014) + state % UInt64(59)) << UInt64(52))
        _comes_back(middle, String(""))
        var longer = json_float_text(middle) + "00000000000000000000"
        _require(_bits(decimal_float64(longer)) == _bits(middle), "the two ways of the reader part at " + longer)
    # HALFWAY between two float64s: to the even one; a digit more, above it (worked by hand: 2^52 + 1/2 and 2^52 + 3/2,
    # 2^53 + 1 and 2^53 + 3, and 1 + 2^-53 written out, which has more digits than the short way takes)
    var halfway: List[String] = [
        "4503599627370496.5", "4503599627370497.5", "4503599627370496.51", "-4503599627370497.5", "9007199254740993.0",
        "9007199254740995.0", "1.00000000000000011102230246251565404236316680908203125",
        "1.000000000000000111022302462515654042363166809082031251",
    ]
    var nearest: List[UInt64] = [
        UInt64(0x4330000000000000), UInt64(0x4330000000000002), UInt64(0x4330000000000001), UInt64(0xC330000000000002),
        UInt64(0x4340000000000000), UInt64(0x4340000000000002), UInt64(0x3FF0000000000000), UInt64(0x3FF0000000000001),
    ]
    for k in range(len(halfway)):  # small-loop(the cases)
        _require(_bits(json_number_value(halfway[k])) == nearest[k], "halfway: " + halfway[k])
    # what spells no number is refused
    var words: List[String] = ["", "-", ".", "1e", "1e+", "1_0", "1.2.3", "0x10", "one"]
    for k in range(len(words)):  # small-loop(the cases)
        var number = Float64(7.0)
        _require(not decimal_read(words[k].as_bytes(), number) and number == 7.0, "'" + words[k] + "' was read as a number")


def gate_default_case() raises:
    """C10 (lane AUDIT-READER): a "when" gate checks a parameter that was NOT given against another's value, as
    Python checks the default: LogisticRegression(penalty='elasticnet') with l1_ratio left None is refused with the
    gate's None text (bindings/logistic_config_boundary_unpack.mojo; scikit-learn's own check); with penalty 'l2'
    the default passes."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var penalty = SchemaParam(String("penalty"), SCHEMA_ENUM)
    var spellings: List[String] = ["l2", "elasticnet"]
    penalty.spellings = spellings^
    var codes: List[Float64] = [0.0, 1.0]
    penalty.codes = codes^
    penalty.default_value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2"))
    penalty.stage = SCHEMA_STAGE_FIT
    e.params.append(penalty^)
    var l1 = SchemaParam(String("l1_ratio"), SCHEMA_NUMBER)
    l1.stage = SCHEMA_STAGE_FIT
    var cond = SchemaCond(SCHEMA_COND_IN, 0)
    cond.texts.append(String("elasticnet"))
    e.conds.append(cond^)
    var gate = SchemaGate(0)
    gate.check.kind_texts[SCHEMA_VALUE_NONE] = String("l1_ratio has to be specified for loss='elasticnet'")
    l1.gates.append(gate^)
    e.params.append(l1^)
    _refuses(e, _one("penalty"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("elasticnet"))), SCHEMA_STAGE_FIT,
             SchemaAt(), String("l1_ratio has to be specified for loss='elasticnet'"))
    _refuses(e, _one("penalty"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2"))), SCHEMA_STAGE_FIT,
             SchemaAt(), String(""))


def nested_cond_case() raises:
    """C10: a refuse_when cond ALL[a in ['x'], ANY[b is None, b > 3]] over a children-first table (the generator's
    order, spec 2.2): refused for (a='x', b=None) and (a='x', b=5), accepted for (a='x', b=2) and (a='y', b=5)."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var a = SchemaParam(String("a"), SCHEMA_IGNORED)
    a.default_value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("y"))
    a.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(a^)
    var c0 = SchemaCond(SCHEMA_COND_IN, 0)
    c0.texts.append(String("x"))
    e.conds.append(c0^)
    e.conds.append(SchemaCond(SCHEMA_COND_NONE, 1))
    var c2 = SchemaCond(SCHEMA_COND_GT, 1)
    c2.numbers.append(3.0)
    e.conds.append(c2^)
    var either = SchemaCond(SCHEMA_COND_ANY, -1)
    either.children.append(1)
    either.children.append(2)
    e.conds.append(either^)
    var every = SchemaCond(SCHEMA_COND_ALL, -1)
    every.children.append(0)
    every.children.append(3)
    e.conds.append(every^)
    var b = SchemaParam(String("b"), SCHEMA_IGNORED)
    b.stage = SCHEMA_STAGE_CONSTRUCT
    b.refuse_conds.append(4)
    b.refuse_cond_texts.append(String("refused"))
    e.params.append(b^)
    var keys: List[String] = ["a", "b"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("x")))
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String("refused"))
    values[1] = SchemaValue(SCHEMA_VALUE_INT, 5.0, String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String("refused"))
    values[1] = SchemaValue(SCHEMA_VALUE_INT, 2.0, String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String(""))
    values[0] = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("y"))
    values[1] = SchemaValue(SCHEMA_VALUE_INT, 5.0, String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String(""))


def requires_range_case() raises:
    """C34 / C44: RobustScaler(unit_variance=True) needs 0 < q_min < q_max < 100 (bindings/
    member_prep_boundary_door.mojo:118 `prep_robust_fill`): (25.0, 75.0) passes, (0.0, 75.0) is refused;
    unit_variance=False never reads the range."""
    var e = SchemaEstimator(String("RobustScaler"), 0, 0, 6)
    var q = SchemaParam(String("quantile_range"), SCHEMA_IGNORED)
    q.stage = SCHEMA_STAGE_FIT_XY
    var dq: List[Float64] = [25.0, 75.0]
    q.default_value = SchemaValue(dq^)
    e.params.append(q^)
    var uv = SchemaParam(String("unit_variance"), SCHEMA_TRUTHY)
    uv.stage = SCHEMA_STAGE_FIT_XY
    uv.default_value = SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String(""))
    uv.req_param = 0
    uv.req_low = 0.0
    uv.req_high = 100.0
    uv.req_increasing = True
    uv.req_text = String("needs 0 < q_min < q_max < 100")
    e.params.append(uv^)
    var keys: List[String] = ["quantile_range", "unit_variance"]
    var values = List[SchemaValue]()
    var good: List[Float64] = [25.0, 75.0]
    values.append(SchemaValue(good^))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
    _refuses(e, keys, values, SCHEMA_STAGE_FIT_XY, SchemaAt(), String(""))
    var edge: List[Float64] = [0.0, 75.0]
    values[0] = SchemaValue(edge^)
    _refuses(e, keys, values, SCHEMA_STAGE_FIT_XY, SchemaAt(), String("needs 0 < q_min < q_max < 100"))
    values[1] = SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_FIT_XY, SchemaAt(), String(""))


def dict_unserved_case() raises:
    """C5 (lane AUDIT-READER): RandomForestClassifier(class_weight={0: 1.0, 1: 2.0}) on the C path: its member
    reads no class-weight tail before pass 2, so the C path refuses it in words at its stage instead of silently
    fitting unweighted (AGENTS.md "Parameters are what people expect")."""
    var e = SchemaEstimator(String("RandomForestClassifier"), 0, 0, 1)
    var cw = SchemaParam(String("class_weight"), SCHEMA_ENUM)
    var spellings: List[String] = ["balanced"]
    cw.spellings = spellings^
    var codes: List[Float64] = [0.0]
    cw.codes = codes^
    cw.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(cw^)
    var both: List[Float64] = [0.0, 1.0, 1.0, 2.0]
    var raised = String("")
    try:
        schema_check_at(e, _one("class_weight"), _value(SchemaValue(SCHEMA_VALUE_DICT, both^, 0, List[String]())),
                        SCHEMA_STAGE_CONSTRUCT, True, SchemaAt())
    except error:
        raised = String(error)
    _require(raised.startswith("NotImplementedError: mojolearn: class_weight=") and raised.endswith("(a dict) is not supported"),
             "a dict class_weight on the C path: " + raised)


def read_when_data_case() raises:
    """C10 / C11 (lane AUDIT-CFIX): a parameter read only when the fit is given y (UMAP's target_metric, word 16,
    core/schema/manifold.json) packs the value the caller GAVE into the NEW words at construction, before any data
    exists (the member reads the word only with a y: core/manifold_member.mojo `_target`), while its check stays at
    its stage under the cond: refused at fit_data with y, silent without. A parameter read only below X's rows
    (QuantileTransformer's random_state under subsample, core/schema/prep.json) packs its given value too."""
    var e = SchemaEstimator(String("UMAP"), 0, 0, 2)
    e.conds.append(SchemaCond(SCHEMA_COND_INPUT_Y, -1))
    var t = SchemaParam(String("target_metric"), SCHEMA_ENUM)
    var spellings: List[String] = ["categorical", "l2"]
    t.spellings = spellings^
    var codes: List[Float64] = [0.0, 1.0]
    t.codes = codes^
    t.enum_text = String("target_metric={repr} is not implemented")
    t.default_value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("categorical"))
    t.pack = SCHEMA_PACK_WORD
    t.index = 0
    t.stage = SCHEMA_STAGE_FIT_DATA
    t.read_when = 0
    e.params.append(t^)
    var s = SchemaParam(String("subsample"), SCHEMA_IGNORED)
    s.default_value = SchemaValue(SCHEMA_VALUE_INT, 5.0, String(""))
    s.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(s^)
    var below = SchemaCond(SCHEMA_COND_BELOW_ROWS, 1)
    e.conds.append(below^)
    var r = SchemaParam(String("random_state"), SCHEMA_NUMBER)
    r.default_value = SchemaValue(SCHEMA_VALUE_INT, 0.0, String(""))
    r.pack = SCHEMA_PACK_WORD
    r.index = 1
    r.stage = SCHEMA_STAGE_FIT_XY
    r.read_when = 1
    e.params.append(r^)
    var keys: List[String] = ["target_metric", "random_state"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 42.0, String("")))
    var packed = schema_words_staged_on(e, keys, values)
    _require(packed.words[0] == 1.0, "target_metric='l2' was not packed at construction (word 0 = "
             + String(packed.words[0]) + ")")
    _require(packed.words[1] == 42.0, "random_state=42 was not packed at construction (word 1 = "
             + String(packed.words[1]) + ")")
    packed = schema_words_on(e, keys, values)
    _require(packed.words[0] == 1.0 and packed.words[1] == 42.0, "schema_words_on packs the given values too")
    # the check stays under its cond: a bad target_metric is refused at fit_data with y, silent without
    values[0] = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("cosine"))
    var with_y = SchemaAt()
    with_y.input_y = True
    _refuses(e, keys, values, SCHEMA_STAGE_FIT_DATA, with_y, String("target_metric='cosine' is not implemented"))
    _refuses(e, keys, values, SCHEMA_STAGE_FIT_DATA, SchemaAt(), String(""))
    # a refused value packs its default on the staged path
    packed = schema_words_staged_on(e, keys, values)
    _require(packed.words[0] == 0.0, "a refused target_metric packs its default")


def cond_text_read_case() raises:
    """C2 / C10 (lane AUDIT-CFIX): a cond on a `text_read` param reads the str as Python's int() reads it: with
    a='3' (AdditiveChi2Sampler's sample_steps given as a str on the C path) the cond `a codes [3]` holds, as it
    holds for a=3; with a='x' it does not (the str's own refusal is the kind phase's)."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 2)
    var a = SchemaParam(String("a"), SCHEMA_NUMBER)
    a.text_read = 1
    a.default_value = SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String(""))
    a.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(a^)
    var cond = SchemaCond(SCHEMA_COND_CODES, 0)
    cond.numbers.append(3.0)
    e.conds.append(cond^)
    var b = SchemaParam(String("b"), SCHEMA_IGNORED)
    b.stage = SCHEMA_STAGE_CONSTRUCT
    b.refuse_conds.append(0)
    b.refuse_cond_texts.append(String("a is 3"))
    e.params.append(b^)
    var keys: List[String] = ["a", "b"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("3")))
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String("a is 3"))
    values[0] = SchemaValue(SCHEMA_VALUE_INT, 3.0, Int64(3), String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String("a is 3"))
    values[0] = SchemaValue(SCHEMA_VALUE_INT, 4.0, Int64(4), String(""))
    _refuses(e, keys, values, SCHEMA_STAGE_CONSTRUCT, SchemaAt(), String(""))


def run_checks() raises:
    read_when_data_case()
    cond_text_read_case()
    numeric_string_case()
    str_sequence_case()
    array_case()
    cond_case()
    stage_case()
    union_case()
    finish_case()
    score_case()
    float_repr_case()
    json_float_round_trip_case()
    gate_default_case()
    nested_cond_case()
    requires_range_case()
    dict_unserved_case()
