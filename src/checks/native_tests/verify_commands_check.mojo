# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane core-verify-commands' bodies (the old verify subcommands in core): the fixtures of the loaded-
model captures (core/verify_lm_capture.mojo `_lcg`: bindings/mojolearn/_causal_lm_fixtures.py `_lcg_floats`, stated
here once more by its rule), the commitment, challenge and bump of the evidence documents (core/verify_documents.mojo)
and the expected answer of a verify test (core/verify_run.mojo `_answer_check`: the old oracle's form and the C runner's
rule for a case's stated outputs).

Every expectation is stated by rule, never taken from this code's output: the LCG is the old fixture's (x = x * A + C
mod 2^64 after one seeding step, u = (x >> 11) / 2^53, lo + (hi - lo) * u stored as float32); a challenge is the same
for both orders of its two commitments; a challenge whose first eight hex digits are 0 gives the bump 1, 0x100 gives 2
(1 + v mod 255); a commitment moves when one cell's digest moves and not when nothing moves; an oracle within its atol
passes and one value outside it is refused naming it; a stated output is judged by capi/tests/function_smoke.c's rule
(tolerance 0 the same float64 bits, a NaN any NaN, the count equal, a dtype, a text, a contained text, an extent), and
the answer tamper makes a right answer wrong.

Light fixtures (a few values); the tests run in order, each a few single calls: nothing to split.
The fault arms (tools/identity_lanes/native_faults.checks): core/sabotage/verify_lm_lcg_step.patch (the LCG's increment
dropped: test_lcg_rule fails), core/sabotage/verify_challenge_bump.patch (the bump off by one: test_challenge_bump fails)
and core/sabotage/verify_oracle_atol.patch (the oracle's comparison made inclusive: test_oracle fails),
core/sabotage/verify_answer_bits.patch (a tolerance-0 expectation compared by value: test_answer_values fails); lane fault-arms:
core/sabotage/fa_evidence_activity_key.patch (the activity record written under another key: test_show_paths_record);
lane w872: core/sabotage/w872_tamper_first_word_only.patch (a tampered test moves its first word by one unit and nothing
else: test_tamper_reaches_the_answer fails).
"""
from std.testing import TestSuite
from std.math import nan
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray, RESULT_DTYPE_TEXT
from core.result_array import result_ran_on_cpu  # lane w933: the where-it-ran word (test_where_it_ran_is_not_hashed)
from core.member_digest import result_digest_hex
from core.verify_types import VerifyLane, VERIFY_KIND_ESTIMATOR, VERIFY_KIND_FUNCTION
from core.verify_types import (
    VERIFY_EXPECT_VALUES, VERIFY_EXPECT_LEADING, VERIFY_EXPECT_TEXT, VERIFY_EXPECT_CONTAINS, VERIFY_EXPECT_DTYPE,
    VERIFY_EXPECT_SHAPE, VERIFY_EXPECT_FINITE, VERIFY_EXPECT_RANGE, VERIFY_EXPECT_ROWS_SUM, VERIFY_EXPECT_IN_SET,
    VERIFY_EXPECT_ABSENT, VERIFY_EXPECT_COLUMN_ZEROS, VERIFY_EXPECT_EIGENVECTORS, VERIFY_EXPECT_TEXT_IN,
    VERIFY_EXPECT_RELATION, VERIFY_EXPECT_FILE, VERIFY_EXPECT_FILE_SHA256,
)
from core.verify_scratch import verify_scratch_write, verify_scratch_remove  # lane w1035: test_answer_of_a_file
# the expected answer of a verify test (2026-12-14: core/verify_run.mojo `_answer_check`, which replaced the oracle's
# `_expect_check`)
from core.verify_run import _answer_check
# lane w872: the word a tampered test moves (core/verify_probe.mojo) and the two movers that take the choice
from core.member_dtypes import MEMBER_I32
from core.verify_probe import (
    probe_letter, probe_moved, VERIFY_PROBE_LAST, VERIFY_PROBE_RULES, VERIFY_PROBE_STEP,
)
from core.verify_run import _bump_bytes, _bump_f32
from transformer.verify_lm_capture import _lcg
from core.verify_documents import challenge_of, verify_challenge_bump, commitment_of
# lane fault-arms: test_show_paths_record
from core.verify_documents import VerifyRun, evidence_document
from core.verify_text import verify_text_list as _text_list
from core.split_verify import VerifyOutcome
from core.verify_types import VERIFY_OUTCOME_MATCHED
from core.native_json_value import (
    JsonDoc, json_add_object, json_add_array, json_add_string, json_add_int, json_put, json_push,
    json_parse, json_member, json_count, json_item, json_string,
)
from checks.native_tests.testsuite_cases import require


def _rule(n: Int, seed: Int, lo: Float64, hi: Float64) -> List[Float32]:
    """The old fixture's LCG, stated by its rule (bindings/mojolearn/_causal_lm_fixtures.py `_lcg_floats`)."""
    var a = UInt64(6364136223846793005)
    var c = UInt64(1442695040888963407)
    var x = UInt64(seed) * a + c
    var out = List[Float32]()
    for _ in range(n):
        x = x * a + c
        var u = (x >> 11).cast[DType.float64]() / Float64(9007199254740992.0)
        out.append((lo + (hi - lo) * u).cast[DType.float32]())
    return out^


def test_lcg_rule() raises:
    var shape: List[Int] = [3, 4]
    var got = _lcg(shape, 11, -0.5, 0.5)
    var want = _rule(12, 11, -0.5, 0.5)
    require(len(got) == 12, "_lcg gave " + String(len(got)) + " values for a (3, 4) shape")
    for i in range(12):
        require(got[i] == want[i], "_lcg value " + String(i) + " is " + String(got[i]) + ", the rule gives "
            + String(want[i]))
        require(got[i] >= Float32(-0.5) and got[i] < Float32(0.5), "_lcg value " + String(i) + " outside [lo, hi)")
    var other = _lcg(shape, 12, -0.5, 0.5)
    require(other[0] != got[0], "two seeds gave the same first value")


def test_challenge_bump() raises:
    var zero = String("0000000000000000000000000000000000000000000000000000000000000000")
    var one = String("0000010000000000000000000000000000000000000000000000000000000000")
    require(verify_challenge_bump(zero) == 1, "a challenge of zeros gives bump " + String(verify_challenge_bump(zero)))
    require(verify_challenge_bump(one) == 2, "a challenge starting 0x00000100 gives bump "
        + String(verify_challenge_bump(one)))
    var a = String("1111111111111111111111111111111111111111111111111111111111111111")
    var b = String("2222222222222222222222222222222222222222222222222222222222222222")
    require(challenge_of(a, b) == challenge_of(b, a), "the challenge depends on the order of its commitments")
    require(challenge_of(a, b) != challenge_of(a, a), "two pairs of commitments gave one challenge")
    var bump = verify_challenge_bump(challenge_of(a, b))
    require(bump >= 1 and bump <= 255, "a bump outside 1 .. 255: " + String(bump))


def _document(digest: String, mut doc: JsonDoc) -> Int:
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String("mojolearn.core-verify-evidence.v1")))
    json_put(doc, root, String("nonce"), json_add_string(doc, String("00112233")))
    var prov = json_add_object(doc)
    json_put(doc, prov, String("version"), json_add_string(doc, String("0.0.0")))
    json_put(doc, root, String("provenance"), prov)
    json_put(doc, root, String("contract"), json_add_string(doc, String("c")))
    var cells = json_add_array(doc)
    var cell = json_add_object(doc)
    json_put(doc, cell, String("lane"), json_add_string(doc, String("LinearRegression")))
    json_put(doc, cell, String("kind"), json_add_int(doc, 0))
    json_put(doc, cell, String("outcome"), json_add_string(doc, String("MATCHED")))
    json_put(doc, cell, String("digest"), json_add_string(doc, digest))
    json_put(doc, cell, String("expected"), json_add_string(doc, digest))
    json_push(doc, cells, cell)
    json_put(doc, root, String("cells"), cells)
    json_put(doc, root, String("verdict"), json_add_string(doc, String("VERIFIED")))
    return root


def test_commitment() raises:
    var d1 = String("aa00000000000000000000000000000000000000000000000000000000000000")
    var d2 = String("ab00000000000000000000000000000000000000000000000000000000000000")
    var first = JsonDoc()
    var r1 = _document(d1, first)
    var again = JsonDoc()
    var r2 = _document(d1, again)
    var moved = JsonDoc()
    var r3 = _document(d2, moved)
    var c1 = commitment_of(first, r1)
    require(c1.byte_length() == 64, "a commitment is not 64 hex digits: " + c1)
    require(commitment_of(again, r2) == c1, "the same document gave two commitments")
    require(commitment_of(moved, r3) != c1, "a moved digest left the commitment")


def _f32_field(name: String, values: List[Float32]) -> ResultArray:
    """A rank-1 float32 field holding `values` (its bytes copied)."""
    var n = len(values)
    var data = List[UInt8](length=4 * n, fill=UInt8(0))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    for i in range(4 * n):
        data[i] = src[i]
    _ = len(values)
    return ResultArray(name.copy(), MEMBER_F32, 1, n, 0, data^)


def _f64_scalar(name: String, value: Float64) -> ResultArray:
    """A visible scalar as `_function_c` writes one: a rank-0 float64 field."""
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = value
    return ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^)


def _text_field(name: String, text: String) -> ResultArray:
    """A TEXT field of one value (its bytes and one NUL)."""
    var data = List[UInt8]()
    var raw = text.as_bytes()
    for i in range(len(raw)):
        data.append(raw[i])
    data.append(UInt8(0))
    return ResultArray(name.copy(), RESULT_DTYPE_TEXT, 1, 1, 0, data^)


def _expect(mut lane: VerifyLane, name: String, form: Int, values: List[Float64], tol: Float64, text: String,
            dtype: Int, shape: List[Int]):
    """One expectation appended as tools/ops/gen_verify_table.py `expectation_lines` writes it."""
    lane.expect_names.append(name.copy())
    lane.expect_forms.append(form)
    lane.expect_counts.append(len(values))
    for i in range(len(values)):
        lane.expect_values.append(values[i])
    lane.expect_tolerances.append(tol)
    lane.expect_texts.append(text.copy())
    lane.expect_dtypes.append(dtype)
    lane.expect_ranks.append(len(shape) if (form & VERIFY_EXPECT_SHAPE) != 0 else -1)
    if (form & VERIFY_EXPECT_SHAPE) != 0:
        for a in range(len(shape)):
            lane.expect_extents.append(shape[a])


def _wrong(lane: VerifyLane, scalars: List[ResultArray], fields: List[ResultArray]) -> String:
    """The words `_answer_check` refuses the answer in ("" when it holds)."""
    try:
        _answer_check(lane, scalars, fields)
    except problem:
        return String(problem)
    return String("")


def test_oracle() raises:
    # the old oracle's form (name "", VERIFY_EXPECT_LEADING): the first numeric field's leading values, exact or within
    # the tolerance; the arm core/sabotage/verify_oracle_atol.patch (the comparison exclusive) refuses the exact answer
    var lane = VerifyLane(String("graph.case"), VERIFY_KIND_ESTIMATOR, String(""), False)
    var none = List[Int]()
    var within: List[Float64] = [2.0, 0.0]
    _expect(lane, String(""), VERIFY_EXPECT_LEADING, within, 0.0, String(""), -1, none)
    var values: List[Float32] = [2.0, 0.0, 6.0]
    var kept = List[ResultArray]()
    kept.append(_f32_field(String("output0"), values))
    var scalars = List[ResultArray]()
    require(_wrong(lane, scalars, kept) == "", "an answer on the oracle was refused: " + _wrong(lane, scalars, kept))
    lane.expect_values = [2.0, 0.5]
    var got = _wrong(lane, scalars, kept)
    require(got.find("'output0'[1] is 0.0, the oracle says 0.5") >= 0, "an answer off the oracle gave '" + got + "'")
    # a call whose RESULT holds no field answers its value word (Sequential.evaluate, Session.equal): that word is
    # judged; a RESULT's numeric field still comes before it, and a call that answers neither is refused in words
    var word_lane = VerifyLane(String("nn.word"), VERIFY_KIND_ESTIMATOR, String(""), False)
    var loss: List[Float64] = [6.0]
    _expect(word_lane, String(""), VERIFY_EXPECT_LEADING, loss, 0.0, String(""), -1, none)
    var empty = List[ResultArray]()
    var word = List[ResultArray]()
    word.append(_f64_scalar(String("loss"), 6.0))
    got = _wrong(word_lane, word, empty)
    require(got == "", "a value word on the oracle was refused: " + got)
    got = _wrong(word_lane, word, kept)
    require(got.find("'output0'[0] is 2.0, the oracle says 6.0") >= 0, "the RESULT's field was not judged first: '" + got + "'")
    got = _wrong(word_lane, scalars, empty)
    require(got.find("no numeric field for the oracle") >= 0, "a call that answers nothing gave '" + got + "'")
    word_lane.expect_values = [3.0]
    got = _wrong(word_lane, word, empty)
    require(got.find("'loss'[0] is 6.0, the oracle says 3.0") >= 0, "a value word off the oracle gave '" + got + "'")


def test_answer_values() raises:
    # the C runner's rule (capi/tests/function_smoke.c replay_case), stated by rule: a tolerance-0 expectation is the
    # same float64 bits (-0.0 is not 0.0), a tolerance compares |got - want|, a NaN matches any NaN, the count must be
    # equal, a visible scalar is found by name before the RESULT's fields. The arm core/sabotage/verify_answer_bits.patch
    # (a tolerance-0 compare by value) passes -0.0 for 0.0 and fails this test
    var none = List[Int]()
    var scalars = List[ResultArray]()
    scalars.append(_f64_scalar(String("score"), 0.75))
    var fields = List[ResultArray]()
    var vec: List[Float32] = [1.0, -0.0, 0.25]
    fields.append(_f32_field(String("x"), vec))
    var lane = VerifyLane(String("f.case"), VERIFY_KIND_FUNCTION, String(""), False)
    var score: List[Float64] = [0.7500001]
    _expect(lane, String("score"), VERIFY_EXPECT_VALUES, score, 1e-6, String(""), -1, none)
    var x_bits: List[Float64] = [1.0, -0.0, 0.25]
    _expect(lane, String("x"), VERIFY_EXPECT_VALUES | VERIFY_EXPECT_DTYPE, x_bits, 0.0, String(""), MEMBER_F32, none)
    require(_wrong(lane, scalars, fields) == "", "a right answer was refused: " + _wrong(lane, scalars, fields))
    lane.expect_values[2] = 0.0  # x[0] stays 1.0; x[1] is now stated +0.0 against the answer's -0.0
    var bits = _wrong(lane, scalars, fields)
    require(bits.find("'x'[1]") >= 0 and bits.find("the same float64 bits") >= 0,
            "-0.0 against a stated 0.0 at tolerance 0 gave '" + bits + "'")
    lane.expect_values[2] = -0.0
    lane.expect_values[0] = 0.751  # outside 1e-6
    require(_wrong(lane, scalars, fields).find("'score'[0]") >= 0, "a scalar off its tolerance was not refused")
    lane.expect_values[0] = 0.75
    lane.expect_dtypes[1] = MEMBER_F64
    require(_wrong(lane, scalars, fields).find("has dtype") >= 0, "a stated dtype that differs was not refused")
    lane.expect_dtypes[1] = MEMBER_F32
    lane.expect_counts[1] = 2  # two values stated for a three-element output (the third read as the next entry's)
    require(_wrong(lane, scalars, fields).find("holds 3 elements, its case states 2") >= 0,
            "a count that differs was not refused")
    lane.expect_counts[1] = 3
    lane.expect_names[0] = String("absent")
    require(_wrong(lane, scalars, fields).find("no output named 'absent'") >= 0, "an absent output was not refused")
    lane.expect_names[0] = String("score")
    var nan_lane = VerifyLane(String("f.nan"), VERIFY_KIND_FUNCTION, String(""), False)
    var nan_fields = List[ResultArray]()
    nan_fields.append(_f64_scalar(String("v"), nan[DType.float64]()))
    var any_nan: List[Float64] = [nan[DType.float64]()]
    _expect(nan_lane, String("v"), VERIFY_EXPECT_VALUES, any_nan, 0.0, String(""), -1, none)
    require(_wrong(nan_lane, List[ResultArray](), nan_fields) == "", "a NaN answer against a stated NaN was refused")


def test_answer_text_shape_tamper() raises:
    # a TEXT field's exact value, a text it contains (its NULs read as newlines), a field's extents; and THE ANSWER
    # TAMPER (VerifyLane.tamper_answer): the first expectation moved, so a right answer reads wrong
    var none = List[Int]()
    var fields = List[ResultArray]()
    fields.append(_text_field(String("name"), String("ridge")))
    fields.append(_text_field(String("report"), String("line one")))
    var vec: List[Float32] = [1.0, 2.0, 3.0]
    fields.append(_f32_field(String("y"), vec))
    var lane = VerifyLane(String("f.text"), VERIFY_KIND_FUNCTION, String(""), False)
    var no_values = List[Float64]()
    _expect(lane, String("name"), VERIFY_EXPECT_TEXT, no_values, 0.0, String("ridge"), -1, none)
    _expect(lane, String("report"), VERIFY_EXPECT_CONTAINS, no_values, 0.0, String("one"), -1, none)
    var three: List[Int] = [3]
    var y: List[Float64] = [1.0, 2.0, 3.0]
    _expect(lane, String("y"), VERIFY_EXPECT_VALUES | VERIFY_EXPECT_SHAPE, y, 0.0, String(""), -1, three)
    var scalars = List[ResultArray]()
    require(_wrong(lane, scalars, fields) == "", "a right answer was refused: " + _wrong(lane, scalars, fields))
    lane.expect_extents[0] = 4
    require(_wrong(lane, scalars, fields).find("has extent 3 on axis 0") >= 0, "a stated extent that differs passed")
    lane.expect_extents[0] = 3
    lane.expect_texts[0] = String("ridg")
    require(_wrong(lane, scalars, fields).find("is the text 'ridge'") >= 0, "a text that differs passed")
    lane.expect_texts[0] = String("ridge")
    lane.expect_texts[1] = String("two")
    require(_wrong(lane, scalars, fields).find("lacks the text 'two'") >= 0, "a text not contained passed")
    lane.expect_texts[1] = String("one")
    lane.tamper_answer = True
    require(_wrong(lane, scalars, fields).find("'name'") >= 0, "the answer tamper left a right answer right")
    var values_first = VerifyLane(String("f.values"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(values_first, String("y"), VERIFY_EXPECT_VALUES, y, 0.0, String(""), -1, none)
    values_first.tamper_answer = True
    require(_wrong(values_first, scalars, fields).find("'y'[0]") >= 0, "the answer tamper did not move a value")


def test_answer_member_checks() raises:
    # a joined estimator lane's member-case checks (capi/tests/member_cases_run.h `mc_expect`, stated by rule): an
    # expectation of "" reads the call's one public field (a form field "@..." is not one); a shape extent -1 is any
    # extent; finite, range [lo, hi], rows_sum (a rank-2 field's rows) within the tolerance, in_set; and the answer
    # tamper of a first expectation that states no value (finite) moves its name, so a right answer reads wrong
    var proba: List[Float32] = [0.25, 0.75, 0.5, 0.5]
    var data = List[UInt8](length=16, fill=UInt8(0))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(proba.unsafe_ptr()))
    for i in range(16):
        data[i] = src[i]
    _ = len(proba)
    var fields = List[ResultArray]()
    fields.append(_text_field(String("@form"), String("x")))
    fields.append(ResultArray(String("predict_proba"), MEMBER_F32, 2, 2, 2, data^))  # a 2 x 2 matrix
    var lane = VerifyLane(String("GaussianNB"), VERIFY_KIND_ESTIMATOR, String(""), False)
    var none = List[Int]()
    var no_values = List[Float64]()
    _expect(lane, String(""), VERIFY_EXPECT_FINITE, no_values, 0.0, String(""), -1, none)
    var any_rows: List[Int] = [-1, 2]
    _expect(lane, String(""), VERIFY_EXPECT_SHAPE | VERIFY_EXPECT_DTYPE, no_values, 0.0, String(""), MEMBER_F32,
            any_rows)
    var unit: List[Float64] = [0.0, 1.0]
    _expect(lane, String(""), VERIFY_EXPECT_RANGE, unit, 0.0, String(""), -1, none)
    var one: List[Float64] = [1.0]
    _expect(lane, String(""), VERIFY_EXPECT_ROWS_SUM, one, 1e-6, String(""), -1, none)
    var quarters: List[Float64] = [0.25, 0.5, 0.75]
    _expect(lane, String(""), VERIFY_EXPECT_IN_SET, quarters, 0.0, String(""), -1, none)
    var scalars = List[ResultArray]()
    require(_wrong(lane, scalars, fields) == "", "a right answer was refused: " + _wrong(lane, scalars, fields))
    lane.expect_values[1] = 0.6  # the range [0, 0.6]: 0.75 is outside
    require(_wrong(lane, scalars, fields).find("outside [0.0, 0.6]") >= 0, "an element outside its range passed")
    lane.expect_values[1] = 1.0
    lane.expect_values[2] = 0.9  # each row sums to 1, not 0.9
    require(_wrong(lane, scalars, fields).find("row 0 sums to 1.0") >= 0, "a row sum off its tolerance passed")
    lane.expect_values[2] = 1.0
    lane.expect_values[5] = 0.7  # {0.25, 0.5, 0.7}: 0.75 is in none
    require(_wrong(lane, scalars, fields).find("in none of the 3 values") >= 0, "an element outside its set passed")
    lane.expect_values[5] = 0.75
    lane.expect_extents[1] = 3
    require(_wrong(lane, scalars, fields).find("has extent 2 on axis 1") >= 0, "a stated extent that differs passed")
    lane.expect_extents[1] = 2
    lane.tamper_answer = True
    require(_wrong(lane, scalars, fields).find("answers no output named") >= 0,
            "the answer tamper left a right answer right (finite first: its name moved)")
    lane.tamper_answer = False
    var two_public = List[ResultArray]()
    two_public.append(_f32_field(String("a"), proba))
    two_public.append(_f32_field(String("b"), proba))
    require(_wrong(lane, scalars, two_public).find("no one output for ''") >= 0,
            "an expectation of '' read a call that answers two outputs")


def test_answer_column_zeros() raises:
    # lane w701b (nn.init.sparse_): each column of a matrix holds exactly the stated count of zeros; another count and a
    # vector are refused
    var values: List[Float32] = [0.0, 3.0, 2.0, 0.0, -1.0, 4.0]  # 3 x 2: one zero in each column
    var data = List[UInt8](length=24, fill=UInt8(0))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    for i in range(24):
        data[i] = src[i]
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("result"), MEMBER_F32, 2, 3, 2, data^))
    var lane = VerifyLane(String("f.zeros"), VERIFY_KIND_FUNCTION, String(""), False)
    var none = List[Int]()
    var one: List[Float64] = [1.0]
    _expect(lane, String("result"), VERIFY_EXPECT_COLUMN_ZEROS, one, 0.0, String(""), -1, none)
    var scalars = List[ResultArray]()
    require(_wrong(lane, scalars, fields) == "", "a right answer was refused: " + _wrong(lane, scalars, fields))
    lane.expect_values[0] = 2.0
    require(_wrong(lane, scalars, fields).find("column 0 holds 1 zeros") >= 0, "a count of zeros off by one passed")
    lane.expect_values[0] = 1.0
    var vector = List[ResultArray]()
    vector.append(_f32_field(String("result"), values))
    require(_wrong(lane, scalars, vector).find("is no matrix") >= 0, "a vector passed for a matrix")
    lane.tamper_answer = True
    require(_wrong(lane, scalars, fields).find("answers no output named") >= 0,
            "the answer tamper left a right answer right")


def test_answer_eigenvectors() raises:
    # lane w801: the columns of V are eigenvectors of the stated matrix for the stated eigenvalues, whatever basis a
    # repeated one was given; a column that is none, and one that is not of length 1, are refused
    var values: List[Float32] = [0.6, -0.8, 0.8, 0.6]
    var data = List[UInt8](length=16, fill=UInt8(0))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    for i in range(16):
        data[i] = src[i]
    _ = len(values)  # read through its pointer above
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("v"), MEMBER_F32, 2, 2, 2, data^))
    var lane = VerifyLane(String("f.eigen"), VERIFY_KIND_FUNCTION, String(""), False)
    var none = List[Int]()
    # w = (1, 1), then the identity
    var stated: List[Float64] = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    _expect(lane, String("v"), VERIFY_EXPECT_EIGENVECTORS, stated, 1e-6, String(""), -1, none)
    var scalars = List[ResultArray]()
    require(_wrong(lane, scalars, fields) == "", "a right basis was refused: " + _wrong(lane, scalars, fields))
    lane.expect_values[1] = 2.0
    require(_wrong(lane, scalars, fields).find("column 1 is no eigenvector for 2.0") >= 0, "a wrong eigenvalue passed")
    # the zero matrix: every V satisfies A V = V diag(0), only an orthonormal one V^H V = I
    for i in range(6):
        lane.expect_values[i] = 0.0
    require(_wrong(lane, scalars, fields) == "", "a right basis was refused: " + _wrong(lane, scalars, fields))
    var long_ones: List[Float32] = [1.0, 0.0, 0.0, 2.0]
    var bytes = List[UInt8](length=16, fill=UInt8(0))
    var long_src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(long_ones.unsafe_ptr()))
    for i in range(16):
        bytes[i] = long_src[i]
    _ = len(long_ones)  # read through its pointer above
    var longer = List[ResultArray]()
    longer.append(ResultArray(String("v"), MEMBER_F32, 2, 2, 2, bytes^))
    require(_wrong(lane, scalars, longer).find("columns 1 and 1 are not orthonormal") >= 0, "a column of length 2 passed")


def test_answer_text_in() raises:
    # lane w863: a text is one of a stated set, a stated text that ends in '*' a beginning; any other text, a text that
    # only holds one of them, and a field of numbers are refused
    var lane = VerifyLane(String("f.arch"), VERIFY_KIND_FUNCTION, String(""), False)
    var none = List[Int]()
    var no_values = List[Float64]()
    _expect(lane, String("value"), VERIFY_EXPECT_TEXT_IN, no_values, 0.0, String("null|\"sm_*"), -1, none)
    var scalars = List[ResultArray]()
    var right: List[String] = [String("null"), String("\"sm_89\"")]
    for k in range(len(right)):  # small-loop(two right answers)
        var fields = List[ResultArray]()
        fields.append(_text_field(String("value"), right[k]))
        require(_wrong(lane, scalars, fields) == "", "a right text was refused: " + _wrong(lane, scalars, fields))
    var wrong: List[String] = [String("\"cpu\""), String("not null"), String("nullable"), String("")]
    for k in range(len(wrong)):  # small-loop(four wrong answers)
        var fields = List[ResultArray]()
        fields.append(_text_field(String("value"), wrong[k]))
        require(_wrong(lane, scalars, fields).find("none of the texts its case states") >= 0,
                "a text outside the set passed: " + wrong[k])
    var one: List[Float32] = [1.0]
    var numbers = List[ResultArray]()
    numbers.append(_f32_field(String("value"), one))
    require(_wrong(lane, scalars, numbers).find("its case states a TEXT field") >= 0, "a number passed for a text")
    lane.tamper_answer = True
    var given = List[ResultArray]()
    given.append(_text_field(String("value"), String("null")))
    require(_wrong(lane, scalars, given).find("answers no output named") >= 0,
            "the answer tamper left a right answer right")


def _matrix(name: String, values: List[Float32], cols: Int) -> ResultArray:
    """A rank-2 float32 field of `cols` columns holding `values`, row by row."""
    return ResultArray(name.copy(), MEMBER_F32, 2, len(values) // cols, cols, _f32_field(name, values).data.copy())


def _related(text: String, stated: List[Float64], tol: Float64, fields: List[ResultArray]) -> String:
    """What a relation of the output "a" is refused in ("" when it holds)."""
    var lane = VerifyLane(String("f.relation"), VERIFY_KIND_FUNCTION, String(""), False)
    var none = List[Int]()
    _expect(lane, String("a"), VERIFY_EXPECT_RELATION, stated, tol, text, -1, none)
    return _wrong(lane, List[ResultArray](), fields)


def test_answer_relations_of_sides() raises:
    # lane w1035: a split of the rows 0 .. 5 whose sides are drawn: every row once over both, the stated sizes, the
    # stated count of a class, groups kept whole; each refused on a split that breaks it
    var rows: List[Float64] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var groups: List[Float64] = [7.0, 7.0, 8.0, 8.0, 9.0, 9.0]
    var nothing = List[Float64]()
    var four: List[Float64] = [4.0]
    var two_of_first: List[Float64] = [2.0, 0.0, 1.0, 2.0]
    var train: List[Float32] = [4.0, 1.0, 5.0, 0.0]
    var test: List[Float32] = [3.0, 2.0]
    var good = List[ResultArray]()
    good.append(_f32_field(String("a"), train))
    good.append(_f32_field(String("b"), test))
    require(_related(String("disjoint|b"), nothing, 0.0, good) == "", "disjoint sides were refused")
    require(_related(String("union-is|b"), rows, 0.0, good) == "", "sides of every row once were refused")
    require(_related(String("size-is"), four, 0.0, good) == "", "a side of the stated size was refused")
    require(_related(String("count-in"), two_of_first, 0.0, good) == "", "the stated count of a class was refused")
    require(_related(String("whole-groups"), groups, 0.0, good) == "", "whole groups were refused")
    # row 5 twice and row 0 never: still six values, and still four and two
    var repeated: List[Float32] = [3.0, 5.0]
    var bad = List[ResultArray]()
    bad.append(_f32_field(String("a"), train))
    bad.append(_f32_field(String("b"), repeated))
    require(_related(String("disjoint|b"), nothing, 0.0, bad).find("shares 5.0 with 'b'") >= 0, "a shared row passed")
    require(_related(String("union-is|b"), rows, 0.0, bad).find("not as often") >= 0, "a row tested and trained passed")
    var short_side: List[Float32] = [3.0]
    var fewer = List[ResultArray]()
    fewer.append(_f32_field(String("a"), train))
    fewer.append(_f32_field(String("b"), short_side))
    require(_related(String("union-is|b"), rows, 0.0, fewer).find("holds 5 values") >= 0, "a row left out passed")
    var parted: List[Float32] = [4.0, 1.0, 5.0, 2.0]
    var apart = List[ResultArray]()
    apart.append(_f32_field(String("a"), parted))
    apart.append(_f32_field(String("b"), List[Float32]()))
    require(_related(String("whole-groups"), groups, 0.0, apart).find("parts the group 7.0") >= 0, "a parted group passed")
    require(_related(String("disjoint|b"), nothing, 0.0, apart).find("is empty") >= 0, "an empty side passed as disjoint")
    # audit w1035a: every group is whole in a side of nothing and in one of every row; and a row held twice is no side
    var none_of_them = List[ResultArray]()
    none_of_them.append(_f32_field(String("a"), List[Float32]()))
    require(_related(String("whole-groups"), groups, 0.0, none_of_them).find("states one side") >= 0, "an empty side passed")
    var every: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var all_of_them = List[ResultArray]()
    all_of_them.append(_f32_field(String("a"), every))
    require(_related(String("whole-groups"), groups, 0.0, all_of_them).find("states one side") >= 0, "every row passed")
    var doubled: List[Float32] = [4.0, 5.0, 4.0]
    var twice = List[ResultArray]()
    twice.append(_f32_field(String("a"), doubled))
    require(_related(String("whole-groups"), groups, 0.0, twice).find("holds row 4 twice") >= 0, "a row held twice passed")
    require(_related(String("size-is"), two_of_first, 0.0, apart).find("holds 4 values") >= 0, "a wrong size passed")
    var three_of_first: List[Float64] = [3.0, 0.0, 1.0, 2.0]
    require(_related(String("count-in"), three_of_first, 0.0, apart).find("holds 2 of") >= 0, "a wrong count passed")
    require(_related(String("union-is|c"), rows, 0.0, good).find("no output named 'c'") >= 0, "an output not answered passed")
    require(_related(String("nearly"), rows, 0.0, good).find("no relation 'nearly'") >= 0, "a word of no meaning passed")


def test_answer_relations_of_values() raises:
    # lane w1035: an order, a permutation, a statistic between bounds, products of rows, a grouping, a column's sign; each
    # held by an answer that differs from the stated one only as the relation allows, and broken by one that does not
    var nothing = List[Float64]()
    var rising: List[Float32] = [1.0, 2.0, 2.0, 3.0]
    var sorted_ones = List[ResultArray]()
    sorted_ones.append(_f32_field(String("a"), rising))
    var mixed: List[Float32] = [2.0, 3.0, 1.0, 2.0]
    var mixed_ones = List[ResultArray]()
    mixed_ones.append(_f32_field(String("a"), mixed))
    var stated: List[Float64] = [1.0, 2.0, 2.0, 3.0]
    require(_related(String("sorted"), nothing, 0.0, sorted_ones) == "", "an order was refused")
    require(_related(String("sorted"), nothing, 0.0, mixed_ones).find("below 3.0 before it") >= 0, "a descent passed")
    require(_related(String("permutation-of"), stated, 0.0, mixed_ones) == "", "a permutation was refused")
    var others: List[Float64] = [1.0, 2.0, 3.0, 3.0]
    require(_related(String("permutation-of"), others, 0.0, mixed_ones).find("not as often") >= 0, "other values passed")
    # by hand: the sum is 8 and the mean 2
    var near_two: List[Float64] = [1.5, 2.5]
    require(_related(String("within|mean"), near_two, 0.0, mixed_ones) == "", "a mean within its bounds was refused")
    require(_related(String("within|sum"), near_two, 0.0, mixed_ones).find("its sum is 8.0, outside") >= 0,
            "a sum outside its bounds passed")
    # by hand: of the pairs of rows (0, 1), (0, 2), (1, 2) two agree in both columns' order and one does not: tau is 1 / 3
    var pairs: List[Float32] = [0.1, 0.2, 0.4, 0.9, 0.7, 0.5]
    var drawn = List[ResultArray]()
    drawn.append(_matrix(String("a"), pairs, 2))
    var third: List[Float64] = [0.3, 0.4]
    var higher: List[Float64] = [0.4, 1.0]
    require(_related(String("within|kendall"), third, 0.0, drawn) == "", "a rank correlation of 1 / 3 was refused")
    require(_related(String("within|kendall"), higher, 0.0, drawn).find("its kendall is 0.333") >= 0,
            "a rank correlation below its bounds passed")
    require(_related(String("within|kendall"), third, 0.0, mixed_ones).find("is no matrix") >= 0, "a vector's tau passed")
    # audit w1035a: the least of 0.1, 0.2, 0.4, 0.9, 0.7, 0.5 is 0.1 and the greatest 0.9; a NaN has no place in either
    var low: List[Float64] = [0.0, 0.15]
    var high: List[Float64] = [0.85, 1.0]
    require(_related(String("within|min"), low, 0.0, drawn) == "", "a least value within its bounds was refused")
    require(_related(String("within|max"), high, 0.0, drawn) == "", "a greatest value within its bounds was refused")
    require(_related(String("within|min"), high, 0.0, drawn).find("its min is 0.1") >= 0, "a least value outside passed")
    require(_related(String("within|max"), low, 0.0, drawn).find("its max is 0.89") >= 0, "a greatest value outside passed")
    pairs[5] = nan[DType.float32]()
    var broken = List[ResultArray]()
    broken.append(_matrix(String("a"), pairs, 2))
    require(_related(String("within|kendall"), third, 0.0, broken).find("[5] is no number") >= 0, "a NaN's rank passed")
    require(_related(String("within|max"), high, 0.0, broken).find("[5] is no number") >= 0, "a NaN passed by the others")
    # rows (1, 2) and (3, -1): products 5, 1, 1, 10; the rows turned by a right angle, (-2, 1) and (1, 3), have the same
    var turned: List[Float32] = [-2.0, 1.0, 1.0, 3.0]
    var projected = List[ResultArray]()
    projected.append(_matrix(String("a"), turned, 2))
    var products: List[Float64] = [5.0, 1.0, 1.0, 10.0]
    require(_related(String("gram|2"), products, 1e-6, projected) == "", "a turned answer was refused")
    # (a column of zeros more has the same products)
    var padded: List[Float32] = [-2.0, 1.0, 0.0, 1.0, 3.0, 0.0]
    var wider = List[ResultArray]()
    wider.append(_matrix(String("a"), padded, 3))
    require(_related(String("gram|3"), products, 1e-6, wider) == "", "an answer of three columns was refused")
    require(_related(String("gram|2"), products, 1e-6, wider).find("has 3 columns") >= 0, "an answer too wide passed")
    products[1] = 1.5
    require(_related(String("gram|2"), products, 1e-6, projected).find("the product of rows 0 and 1 is 1.0") >= 0,
            "other products passed")
    var labels: List[Float32] = [3.0, 3.0, 0.0, 1.0]
    var clusters = List[ResultArray]()
    clusters.append(_f32_field(String("a"), labels))
    var grouped: List[Float64] = [0.0, 0.0, 1.0, 2.0]
    var merged: List[Float64] = [0.0, 0.0, 1.0, 1.0]
    require(_related(String("partition"), grouped, 0.0, clusters) == "", "clusters numbered otherwise were refused")
    require(_related(String("partition"), merged, 0.0, clusters).find("in one group") >= 0, "a cluster cut in two passed")
    # each column up to its own sign: ((1, 2), (3, -1)) with the second column turned
    var signed: List[Float32] = [1.0, -2.0, 3.0, 1.0]
    var vectors = List[ResultArray]()
    vectors.append(_matrix(String("a"), signed, 2))
    var columns: List[Float64] = [1.0, 2.0, 3.0, -1.0]
    require(_related(String("column-signs|2"), columns, 1e-6, vectors) == "", "a turned column was refused")
    require(_related(String("column-signs|1"), columns, 1e-6, vectors).find("has 2 columns") >= 0, "another shape passed")
    columns[3] = 1.0  # one value of the column turned alone
    require(_related(String("column-signs|2"), columns, 1e-6, vectors).find("column 1 is") >= 0, "a sign within a column passed")


def test_answer_of_a_file() raises:
    # lane w1035: a scratch file's text, exact and in part, and an output that is the file's SHA-256. The file holds abc,
    # whose SHA-256 is FIPS 180-4's first worked example
    var written = List[String]()
    var abc: List[UInt8] = [UInt8(97), UInt8(98), UInt8(99)]
    written.append(verify_scratch_write(String("w1035-abc.txt"), abc))
    var path = String("{verify_dir}/w1035-abc.txt")
    var none = List[Int]()
    var no_values = List[Float64]()
    var scalars = List[ResultArray]()
    var nothing = List[ResultArray]()
    var whole = VerifyLane(String("f.file"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(whole, path, VERIFY_EXPECT_FILE | VERIFY_EXPECT_TEXT, no_values, 0.0, String("abc"), -1, none)
    require(_wrong(whole, scalars, nothing) == "", "a file's text was refused: " + _wrong(whole, scalars, nothing))
    whole.tamper_answer = True
    require(_wrong(whole, scalars, nothing).find("holds 'abc', its case states 'abc") >= 0,
            "the answer tamper left a right file right")
    var other = VerifyLane(String("f.file"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(other, path, VERIFY_EXPECT_FILE | VERIFY_EXPECT_TEXT, no_values, 0.0, String("ab"), -1, none)
    require(_wrong(other, scalars, nothing).find("holds 'abc', its case states 'ab'") >= 0, "a longer file passed")
    var part = VerifyLane(String("f.file"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(part, path, VERIFY_EXPECT_FILE | VERIFY_EXPECT_CONTAINS, no_values, 0.0, String("bc"), -1, none)
    require(_wrong(part, scalars, nothing) == "", "a part of a file's text was refused")
    part.expect_texts[0] = String("cb")
    require(_wrong(part, scalars, nothing).find("lacks the text 'cb'") >= 0, "a text the file does not hold passed")
    var hashed = VerifyLane(String("f.digest"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(hashed, String("sha256"), VERIFY_EXPECT_FILE_SHA256, no_values, 0.0, path, -1, none)
    var right = List[ResultArray]()
    right.append(_text_field(String("sha256"), String("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")))
    require(_wrong(hashed, scalars, right) == "", "a file's own SHA-256 was refused: " + _wrong(hashed, scalars, right))
    var wrong = List[ResultArray]()
    wrong.append(_text_field(String("sha256"), String("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ae")))
    require(_wrong(hashed, scalars, wrong).find("the SHA-256 of the file it wrote is ba7816bf") >= 0, "another digest passed")
    verify_scratch_remove(written)
    require(_wrong(whole, scalars, nothing).byte_length() > 0, "a file that is not there passed")


def test_answer_relation_tamper() raises:
    # the answer tamper makes a relation that holds read wrong
    var values: List[Float32] = [1.0, 2.0]
    var fields = List[ResultArray]()
    fields.append(_f32_field(String("a"), values))
    var lane = VerifyLane(String("f.relation"), VERIFY_KIND_FUNCTION, String(""), False)
    var none = List[Int]()
    _expect(lane, String("a"), VERIFY_EXPECT_RELATION, List[Float64](), 0.0, String("sorted"), -1, none)
    var scalars = List[ResultArray]()
    require(_wrong(lane, scalars, fields) == "", "an order was refused")
    lane.tamper_answer = True
    require(_wrong(lane, scalars, fields).find("answers no output named") >= 0,
            "the answer tamper left a right answer right")


def test_answer_absent_and_moved_extent() raises:
    # the structure the schema implies for a call (tools/ops/gen_verify_table.py `schema_expectations`), stated by rule:
    # an output its `when` leaves out is answered under no name (neither a visible scalar nor a RESULT field; the
    # "@present" form field is no output); and the answer tamper flips a first absence and moves a first stated extent
    # by one, so a right answer reads wrong
    var vec: List[Float32] = [1.0, 2.0, 3.0]
    var fields = List[ResultArray]()
    fields.append(_text_field(String("@present"), String("x")))
    fields.append(_f32_field(String("indices"), vec))
    var scalars = List[ResultArray]()
    scalars.append(_f64_scalar(String("n"), 3.0))
    var none = List[Int]()
    var no_values = List[Float64]()
    var lane = VerifyLane(String("f.absent"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(lane, String("distances"), VERIFY_EXPECT_ABSENT, no_values, 0.0, String(""), -1, none)
    var three: List[Int] = [3]
    _expect(lane, String("indices"), VERIFY_EXPECT_SHAPE | VERIFY_EXPECT_DTYPE, no_values, 0.0, String(""), MEMBER_F32,
            three)
    require(_wrong(lane, scalars, fields) == "", "a right answer was refused: " + _wrong(lane, scalars, fields))
    lane.expect_names[0] = String("indices")
    require(_wrong(lane, scalars, fields).find("answers 'indices', which its schema leaves out") >= 0,
            "an output stated absent was answered and passed")
    lane.expect_names[0] = String("n")
    require(_wrong(lane, scalars, fields).find("answers 'n'") >= 0, "a visible scalar stated absent passed")
    lane.expect_names[0] = String("@present")
    require(_wrong(lane, scalars, fields) == "", "the form field '@present' was read as an output")
    lane.expect_names[0] = String("distances")
    lane.tamper_answer = True
    require(_wrong(lane, scalars, fields).find("which the moved expectation states present") >= 0,
            "the answer tamper left an absence right")
    var shape_first = VerifyLane(String("f.shape"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(shape_first, String("indices"), VERIFY_EXPECT_SHAPE, no_values, 0.0, String(""), -1, three)
    require(_wrong(shape_first, scalars, fields) == "", "a right shape was refused: "
        + _wrong(shape_first, scalars, fields))
    shape_first.tamper_answer = True
    require(_wrong(shape_first, scalars, fields).find("has extent 3 on axis 0, its case states 4") >= 0,
            "the answer tamper did not move the first stated extent")
    var scalar_first = VerifyLane(String("f.scalar"), VERIFY_KIND_FUNCTION, String(""), False)
    _expect(scalar_first, String("n"), VERIFY_EXPECT_SHAPE, no_values, 0.0, String(""), -1, none)
    scalar_first.tamper_answer = True
    require(_wrong(scalar_first, scalars, fields).find("has rank 0, its case states 1") >= 0,
            "the answer tamper did not move a rank-0 shape's rank")


def test_answer_per_call() raises:
    # a multi-call lane's entries tagged by call (VerifyLane.expect_calls): each call is judged on its own entries only
    # (another call's entry, here a wrong one, is skipped), and its values and extents are still stepped over
    var vec: List[Float32] = [1.0, 2.0, 3.0]
    var fields = List[ResultArray]()
    fields.append(_f32_field(String("y"), vec))
    var scalars = List[ResultArray]()
    var no_values = List[Float64]()
    var three: List[Int] = [3]
    var four: List[Int] = [4]
    var lane = VerifyLane(String("e.calls"), VERIFY_KIND_ESTIMATOR, String(""), False)
    _expect(lane, String("y"), VERIFY_EXPECT_SHAPE, no_values, 0.0, String(""), -1, four)  # call 0's: not this call
    _expect(lane, String("y"), VERIFY_EXPECT_SHAPE, no_values, 0.0, String(""), -1, three)  # call 1's
    lane.expect_calls = [0, 1]
    require(_answer_check_ok(lane, scalars, fields, 1), "call 1's entry was refused on call 1's outputs")
    require(not _answer_check_ok(lane, scalars, fields, 0), "call 0's wrong entry passed on call 0's outputs")
    require(_answer_check_ok(lane, scalars, fields, -1), "a call with no entry was judged against another's")


def _answer_check_ok(lane: VerifyLane, scalars: List[ResultArray], fields: List[ResultArray], call: Int) -> Bool:
    try:
        _answer_check(lane, scalars, fields, call)
    except:
        return False
    return True


def test_show_paths_record() raises:
    # lane fault-arms (2026-12-09; property rows 37, 39, 40): a recorded run's evidence document keeps each lane's
    # activity record in its cell ("activity", the record's text as given), and a lane whose run kept none has no such
    # field (a plain run's document is unchanged). Stated by rule: the text read back is the text put in. Arm
    # core/sabotage/fa_evidence_activity_key.patch (the record written under another key) fails it.
    var r = VerifyRun()
    r.lanes = List[Int](length=2, fill=0)
    var kept = VerifyOutcome(VERIFY_OUTCOME_MATCHED, String("aa"), String("aa"), String(""))
    kept.activity = String('{"launches": 3, "uploads": 1}')
    r.outcomes.append(kept^)
    r.outcomes.append(VerifyOutcome(VERIFY_OUTCOME_MATCHED, String("aa"), String("aa"), String("")))
    var doc = JsonDoc()
    var text = evidence_document(r)
    var root = json_parse(doc, _text_list(text))
    var cells = json_member(doc, root, String("cells"))
    require(json_count(doc, cells) == 2, "the document holds " + String(json_count(doc, cells)) + " cells, not 2")
    var first = json_string(doc, json_member(doc, json_item(doc, cells, 0), String("activity")))
    require(first == String('{"launches": 3, "uploads": 1}'), "the first cell's record reads '" + first + "'")
    require(json_member(doc, json_item(doc, cells, 1), String("activity")) < 0,
            "a lane with no record got an activity field")


# ---- lane w872: the word a tampered test moves (core/verify_probe.mojo). Each operation below is stated here by its rule
comptime _OP_CLIP = 0  # scaled to [-1, 1] by its own least and greatest value, then clipped (MinMaxScaler(clip=True))
comptime _OP_FLOOR = 1
comptime _OP_SIGN = 2  # the sign of x - 3
comptime _OP_ARGMAX = 3
comptime _OP_ARGMIN = 4
comptime _OP_MAX = 5
comptime _OP_MIN = 6
comptime _OP_SECOND = 7  # the second least value (a selection)
comptime _OPS = 8


def _op_input(which: Int) -> List[Float32]:
    """The input of operation `which`: the shared fixture's column for the clip, else four values whose first word is
    not the one the operation answers with."""
    if which == _OP_CLIP:
        var column: List[Float32] = [-0.25, 0.0, 0.25, 9.75, 10.0, 10.25]
        return column^
    if which == _OP_MIN:
        var x: List[Float32] = [2.0, 5.5, 1.25, 3.25]
        return x^
    var x: List[Float32] = [1.25, 5.5, 3.25, 2.0]
    return x^


def _op_answer(which: Int, x: List[Float32]) -> List[Float32]:
    """Operation `which` of `x`, in float32."""
    var lo = 0
    var hi = 0
    for i in range(len(x)):
        if x[i] < x[lo]:
            lo = i
        if x[i] > x[hi]:
            hi = i
    var answer = List[Float32]()
    if which == _OP_CLIP:
        var scale = Float32(2.0) / (x[hi] - x[lo])
        var offset = Float32(-1.0) - x[lo] * scale
        for i in range(len(x)):
            var scaled = x[i] * scale
            answer.append(min(max(scaled + offset, Float32(-1.0)), Float32(1.0)))
    elif which == _OP_FLOOR:
        for i in range(len(x)):
            answer.append(Float32(Int(x[i])))  # (every value is positive)
    elif which == _OP_SIGN:
        for i in range(len(x)):
            answer.append(Float32(1.0 if x[i] > Float32(3.0) else -1.0))
    elif which == _OP_ARGMAX:
        answer.append(Float32(hi))
    elif which == _OP_ARGMIN:
        answer.append(Float32(lo))
    elif which == _OP_MAX:
        answer.append(x[hi])
    elif which == _OP_MIN:
        answer.append(x[lo])
    else:
        var second = hi
        for i in range(len(x)):
            if i != lo and x[i] < x[second]:
                second = i
        answer.append(x[second])
    return answer^


def _same_values(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def test_tamper_reaches_the_answer() raises:
    # lane w872 (round r41: identity.minmax-scaler-clip read MATCHED under its tamper). For an operation that saturates,
    # rounds, takes a sign or selects: THE OLD CHOICE (the first word moved by one unit in its last place) leaves the
    # answer as it was, and one of the later choices on the same array moves it. By hand for the clip: -0.25 one unit
    # lower is the new least value, scaled to -1 as the old one was, and 10.25 + 0.25 rounds to the same 10.5; the word
    # inside the range, 0, goes to 10.25 * 513 / 1024 = 5.13, scaled to 0.03 where 0 gave -20 / 21. Arm
    # core/sabotage/w872_tamper_first_word_only.patch (no later choice) fails it.
    for which in range(_OPS):  # small-loop(the operations)
        var x = _op_input(which)
        var untouched = _op_answer(which, x)
        var old = x.copy()
        _bump_f32(old, 1)
        require(not _same_values(old, x), "choice 0 moved no word")
        require(_same_values(_op_answer(which, old), untouched),
                "operation " + String(which) + " sees the first word's one unit: it does not show the defect")
        var seen = False
        for choice in range(1, min(VERIFY_PROBE_RULES, VERIFY_PROBE_LAST) + 1):  # small-loop(the first array's choices)
            var moved = x.copy()
            _bump_f32(moved, 1 + VERIFY_PROBE_STEP * choice)
            for i in range(len(moved)):
                require(moved[i] >= _op_answer(_OP_MIN, x)[0] and moved[i] <= _op_answer(_OP_MAX, x)[0],
                        "choice " + String(choice) + " left the input's own range")
            seen = seen or not _same_values(_op_answer(which, moved), untouched)
        require(seen, "no choice of word moves the answer of operation " + String(which))


def test_tamper_keeps_codes_valid() raises:
    # lane w872: whole numbers (class codes, a mask, token ids) stay whole numbers of the range they came from, in every
    # width, and each rule moves at least one of them; an array of one value only is stepped by 1. The rule-1 answer of
    # the codes 0, 2, 5, 5 is by hand: 2 is the first word inside, 5 is the farther end, 2 + 3 * 513 / 1024 = 3.5, so 3
    var codes: List[Float64] = [0.0, 2.0, 5.0, 5.0]
    for rule in range(1, VERIFY_PROBE_RULES + 1):  # small-loop(the rules)
        var moved = codes.copy()
        probe_moved(moved, rule, 1, True)
        var changed = 0
        for i in range(4):
            require(moved[i] >= 0.0 and moved[i] <= 5.0 and moved[i] == Float64(Int(moved[i])),
                    "rule " + String(rule) + " made " + String(moved[i]) + " of a code")
            changed += Int(moved[i] != codes[i])
        require(changed > 0, "rule " + String(rule) + " moved no code")
        if rule == 1:
            require(moved[1] == 3.0 and changed == 1, "rule 1 made " + String(moved[1]) + " of the code 2, not 3")
        var one: List[Float64] = [7.0, 7.0, 7.0]
        probe_moved(one, rule, 1, True)
        require(one[0] == 8.0 or one[2] == 8.0, "rule " + String(rule) + " moved nothing of an array of one value")
    # a signed 32-bit array through the bytes the verify moves: -3, 1, 4 (rule 1: 1 is 4 from -3 and 3 from 4, so it goes
    # to -3's side: 1 - 4 * 513 / 1024 = -1.004, floor -2)
    var bytes: List[UInt8] = [0xFD, 0xFF, 0xFF, 0xFF, 1, 0, 0, 0, 4, 0, 0, 0]
    _bump_bytes(bytes, 4, 1 + VERIFY_PROBE_STEP, MEMBER_I32)
    var want: List[UInt8] = [0xFD, 0xFF, 0xFF, 0xFF, 0xFE, 0xFF, 0xFF, 0xFF, 4, 0, 0, 0]
    for i in range(12):
        require(bytes[i] == want[i], "byte " + String(i) + " of the moved int32 array is " + String(bytes[i]))
    # a text keeps its kind: a letter another letter, a digit another digit, whatever the units
    for units in range(1, 256):  # small-loop(the bumps a challenge can set)
        var c = probe_letter(ord("a"), units - 1)
        var d = probe_letter(ord("9"), units - 1)
        require(c > ord("a") and c <= ord("z") and d >= ord("0") and d < ord("9"),
                "units " + String(units) + " made " + String(c) + " of 'a' and " + String(d) + " of '9'")


def _one_word_fields(word: Int) -> List[ResultArray]:
    """A RESULT of one int32 answer `word` (0 .. 255), named "answer"."""
    var data: List[UInt8] = [UInt8(word), UInt8(0), UInt8(0), UInt8(0)]
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("answer"), MEMBER_I32, 1, 1, 0, data^))
    return fields^


def test_where_it_ran_is_not_hashed() raises:
    """Lane w936's finding, fixed by lane w933 (round r47): the where-it-ran word (core/result_array.mojo
    RESULT_RAN_ON_CPU), which only a GPU library writes, is no part of a RESULT's digest: the same answer with and
    without it gives one digest, and another answer gives another. An equality, no recorded digest."""
    var plain = _one_word_fields(7)
    var marked = _one_word_fields(7)
    result_ran_on_cpu(marked, String("x"))
    var other = _one_word_fields(8)
    require(len(marked) == 2, "the where-it-ran word is one more field: " + String(len(marked)))
    var a = result_digest_hex(String("f"), plain)
    var b = result_digest_hex(String("f"), marked)
    var c = result_digest_hex(String("f"), other)
    require(a == b, "the where-it-ran word moved the digest: " + a + " and " + b)
    require(a != c, "another answer gave the same digest: " + a)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
