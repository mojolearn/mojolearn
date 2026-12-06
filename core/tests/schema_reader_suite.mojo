# SPDX-License-Identifier: Apache-2.0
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
    SchemaValue, SchemaParam, SchemaEstimator, SchemaCond, SchemaForm,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY,
    SCHEMA_NUMBER, SCHEMA_NUMBERS, SCHEMA_ARRAY, SCHEMA_UNION, SCHEMA_ENUM,
    SCHEMA_PACK_WORD, SCHEMA_PACK_WORDS, SCHEMA_PACK_MATRIX_WORDS,
    SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_CALL,
    SCHEMA_COND_IN, SCHEMA_ACCEPT_SPELLING, SCHEMA_ACCEPT_NUMBER, SCHEMA_FORM_WORD_CODE, SCHEMA_FORM_WORD_VALUE,
)
from core.trees_dart_words import dart_schema_finish
from core.member_score import member_score_accuracy, member_score_r2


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
    'x' is refused with the str kind text."""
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
    """C3: hidden_layer_sizes='64' is the characters (6, 4)."""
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
    """C5: an ARRAY packed by MATRIX_WORDS: given 1, rows 2, cols 2, then the float32-rounded elements."""
    var e = SchemaEstimator(String("Probe"), 0, 0, 3)
    var p = SchemaParam(String("init"), SCHEMA_ARRAY)
    p.pack = SCHEMA_PACK_MATRIX_WORDS
    p.index = 0
    p.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(p^)
    var elements: List[Float64] = [1.0, 2.0, 3.0, 0.1]
    var packed = schema_words_on(e, _one("init"),
                                 _value(SchemaValue(SCHEMA_VALUE_ARRAY, elements^, 2, List[String]())))
    _require(len(packed.words) == 7, "the matrix words are 3 + 4")
    _require(packed.words[0] == 1.0 and packed.words[1] == 2.0 and packed.words[2] == 2.0, "given / rows / cols")
    _require(packed.words[6] == Float64(Float32(0.1)), "the elements are rounded to float32")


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
    """C18: DART's finish turns the raw signature-order words into the member's words (kind word, n_estimators)."""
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
    """C25: accuracy of codes [0, 1, 1, -1] against [0, 1, 0, 0] is 0.5; R^2 of y [1, 2, 3, 4] against the
    predictions [1, 2, 3, 5] is 1 - 1 / 5 = 0.8."""
    var y_codes: List[Int32] = [0, 1, 1, -1]
    var predicted: List[Int32] = [0, 1, 0, 0]
    var accuracy = member_score_accuracy(Int(y_codes.unsafe_ptr()), Int(predicted.unsafe_ptr()), 4)
    _require(accuracy == 0.5, "accuracy " + String(accuracy) + " is not 0.5")
    var y: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var p: List[Float32] = [1.0, 2.0, 3.0, 5.0]
    var r2 = member_score_r2(Int(y.unsafe_ptr()), Int(p.unsafe_ptr()), 4, 1)
    _require(r2 > 0.7999999 and r2 < 0.8000001, "R^2 " + String(r2) + " is not 0.8")
    _ = len(y_codes)
    _ = len(predicted)
    _ = len(y)
    _ = len(p)


def run_checks() raises:
    numeric_string_case()
    str_sequence_case()
    array_case()
    cond_case()
    stage_case()
    union_case()
    finish_case()
    score_case()
