# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of the product gaps lane gaps-core closed (2026-12-09, plan section 6b; the parity-tests audit's
readers found each against the deleted package at e8b04101e1^):

  - a refusal carries its exception class word: the deleted doors raised every unclassed core text as ValueError
    (bindings/py_error_raise.mojo `native_error_raise`'s fallthrough); the GBDT validator, the shared empty-input and
    weight refusals, the Discriminant counts and the JL bound now begin "ValueError: ";
  - the old importers.UnsupportedModel's `.source` is a field of the refusal (core/refusal_fields.mojo): the import's
    problems refusal ends with "@source: <path>", and the message before it is the old words unchanged;
  - CausalLM.load reads numeric_profile before the checkpoint path: an unregistered name is refused in `_canonical`'s
    words whatever the path.

Light: each test is a few direct calls of the core functions (no fixture, no model, no device); nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.refusal_fields import refusal_field, refusal_message, refusal_field_value, refusal_notices
from core.refusal_result import refusal_result_fields
from core.result_array import RESULT_NOTICES, RESULT_NOTICE_CATEGORIES
from core.admitted_f32_plan import admitted_empty_refuse, admitted_weight_shape
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT
from autograd.import_lower import OnnxImport, IMPORT_PROBLEMS
from autograd.import_refusal import import_refusal
from gbdt.gbdt_schema import _constraint_scalar
from x_prep.classify_xprep_admit import discriminant_admit_counts, XPREP_DA_LDA
from x_decomp.fn_entry import DECOMP_FN_JL_POSITIVE, DECOMP_FN_JL_EPSILON
from transformer.causal_member import LmCausalSlot, _load_profile_admit


def _raised(text: String, words: String) raises:
    require(text == words, "refusal words: got '" + text + "', expected '" + words + "'")


def test_refusal_field_round_trip() raises:
    var text = String("UnsupportedModel: 2 nodes of m.onnx cannot be imported:\n  a (Foo): no rule\n  b (Bar): no rule")
    var full = text + refusal_field("source", "/data/m.onnx")
    require(refusal_message(full) == text, "the message before the field lines is the refusal unchanged")
    require(refusal_field_value(full, "source") == "/data/m.onnx", "the source field reads back")
    require(refusal_field_value(full, "other") == "", "an absent field reads as empty")
    require(refusal_message(text) == text, "a refusal without fields is its own message")
    var odd = refusal_field("source", "a\nb")
    require(odd == "\n@source: a b", "a newline in a value is written as a space: '" + odd + "'")


def test_a_refused_functions_warnings_come_back_exact() raises:
    """core/refusal_fields.mojo `refusal_notices` through core/refusal_result.mojo: two warnings, one with a newline, a
    backslash and an "@" at a line's start, are the refusal RESULT's notices, and in neither its message nor its text."""
    var said: List[String] = [String("a\n@b: \\n c"), String("plain")]
    var kinds: List[Int] = [2, 14]
    var text = String("ValueError: no")
    var full = text + refusal_field("source", "f") + refusal_notices(said, kinds)
    require(refusal_notices(List[String](), List[Int]()) == "", "no warning, no line")
    var fields = refusal_result_fields(full)
    var seen = 0
    for i in range(len(fields)):  # small-loop(the refusal's fields)
        if fields[i].name == RESULT_NOTICES:
            var bytes = List[UInt8]()  # (each text NUL-ended, back to back)
            for s in range(len(said)):  # small-loop(two texts)
                var words = said[s].as_bytes()
                for b in range(len(words)):  # small-loop(one text's bytes)
                    bytes.append(words[b])
                bytes.append(UInt8(0))
            require(fields[i].rows == 2 and len(fields[i].data) == len(bytes), "two warnings of "
                    + String(len(bytes)) + " bytes, got " + String(len(fields[i].data)))
            for b in range(len(bytes)):  # small-loop(their bytes)
                require(fields[i].data[b] == bytes[b], "byte " + String(b) + " of the warnings")
            seen += 1
        elif fields[i].name == RESULT_NOTICE_CATEGORIES:
            require(fields[i].data[0] == UInt8(2) and fields[i].data[8] == UInt8(14), "their categories")
            seen += 1
        elif fields[i].name == "message" or fields[i].name == "text":
            var told = String(StringSlice(unsafe_from_utf8=Span(fields[i].data)))
            require(told.find("@notice") < 0, "no warning line in " + fields[i].name + ": " + told)
            seen += 1
    require(seen == 4, "the notices, their categories, the message and the text: " + String(seen))


def test_import_problems_refusal_carries_its_source() raises:
    var r = OnnxImport()
    r.status = IMPORT_PROBLEMS
    var text = String("")
    try:
        import_refusal(r, String("/models/net.onnx"))
    except e:
        text = String(e)
    # (no problem records: every one names an operation vacuously, so the noun is "nodes")
    require(text.startswith("UnsupportedModel: 0 nodes of net.onnx cannot be imported:"), "import refusal words: " + text)
    require(refusal_field_value(text, "source") == "/models/net.onnx", "UnsupportedModel.source: " + text)
    _raised(refusal_message(text), String("UnsupportedModel: 0 nodes of net.onnx cannot be imported:"))


def test_shared_admission_refusals_are_value_errors() raises:
    var text = String("")
    try:
        admitted_empty_refuse(String("X"), String("(0, 3)"), False)
    except e:
        text = String(e)
    _raised(text, String("ValueError: mojolearn: X is empty, shape (0, 3): Found array with 0 sample(s) (shape=(0, 3))"
                         + " while a minimum of 1 is required."))
    text = String("")
    try:
        _ = admitted_weight_shape(2, 4, 4)
    except e:
        text = String(e)
    _raised(text, String("ValueError: Sample weights must be 1D array or scalar"))
    text = String("")
    try:
        _ = admitted_weight_shape(1, 3, 4)
    except e:
        text = String(e)
    _raised(text, String("ValueError: sample_weight.shape == (3,), expected (4,)!"))
    text = String("")
    try:
        discriminant_admit_counts(XPREP_DA_LDA, 2, 1)
    except e:
        text = String(e)
    _raised(text, String("ValueError: mojolearn: LinearDiscriminantAnalysis needs at least two classes and more"
                         + " samples than classes"))
    require(String(DECOMP_FN_JL_POSITIVE).startswith("ValueError: "), "the JL n_samples refusal is a ValueError")
    require(String(DECOMP_FN_JL_EPSILON).startswith("ValueError: "), "the JL eps refusal is a ValueError")


def test_gbdt_refusal_is_a_value_error() raises:
    var text = String("")
    try:
        _ = _constraint_scalar(SchemaValue(SCHEMA_VALUE_FLOAT, -1.0, String("")), String("reg_alpha"))
    except e:
        text = String(e)
    require(text.startswith("ValueError: mojolearn: reg_alpha must be a finite nonnegative number or None, got "),
            "GBDT refusal words: " + text)


def test_causal_lm_load_reads_the_profile_first() raises:
    var slot = LmCausalSlot()
    slot.pending_profile_given = True
    slot.pending_mask = -1
    slot.pending_profile = String("nonsense_v9")
    var text = String("")
    try:
        _load_profile_admit(slot)
    except e:
        text = String(e)
    require(text.startswith("ValueError: mojolearn: numeric_profile='nonsense_v9' is not a registered numeric profile"),
            "an unregistered profile is refused before the path: " + text)
    var named = LmCausalSlot()
    named.pending_profile_given = True
    named.pending_mask = -1
    named.pending_profile = String(" fp32_v1 ")
    _load_profile_admit(named)
    require(named.pending_profile == "fp32_v1", "a registered name is kept stripped: '" + named.pending_profile + "'")
    var absent = LmCausalSlot()
    _load_profile_admit(absent)  # None: nothing read, the path is next
    require(not absent.pending_profile_given, "None stays None")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
