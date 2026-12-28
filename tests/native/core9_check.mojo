# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE C ERROR SURFACE AND THE TEXT LABELS' MARKERS, LINKED (lane core9, 2026-12-09; linked by lane w11-checks-capi,
2026-12-12: was src/checks/native_tests/core9_check.mojo, which imported capi/capi_error.mojo and the core's
member_labels.mojo in place; nothing outside src/capi may import capi, and these behaviours are the C library's public
surface, so they are asked of the BUILT library here, as every language meets them):

  THE CLASS WORD OF A REFUSAL (capi/capi_error.mojo `capi_error_classed`, every refusal's way into the last-error slot
  that mojolearn_core_last_error reads): a text that starts with a class word and ": " is kept as it is (TypeError,
  ValueError, NotFittedError: never a second class in front); a text naming no class gets "ValueError: " in front
  (the core's CatBoost-form "Error: useless catFeature found ...", which carries "Error:" as part of the message). Was
  also final_core_check.mojo's capi half of "the last-error slot" (`capi_error_set` classes before it stores; its
  fail-proof edit "store without classing in capi_error_set" now fails `test_default_class_added` here).
  A MISSING TEXT LABEL (MOJOLEARN_TEXT_NA, the one byte 0xFF as a label) is refused in np.unique's words at the fit;
  labels without it encode as before (classes_ in sorted order). A NON-STR VALUE among them (MOJOLEARN_TEXT_MIXED: 0xFE,
  its type name, NUL) is refused naming that type; text labels holding no str are refused naming the types seen.

The pure string cases of `capi_error_classed`, among them the texts no core refusal produces ("CausalLM: ..." as a bare
text, an empty text, "ValueError:no space"), are the C layer's own check src/capi/tests/capi_error_check.mojo (lane
w13-ci, 2026-12-12): asked of the function there, where capi may be imported; here the same rule is read through real
refusals (`test_default_class_added`, `test_class_word_kept`).

Cost: a few fits of 3 to 12 rows. Serial (one Mojo API call at a time per process).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.member import Member
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F32, MEMBER_CLASSES_GIVEN, CAPI_DTYPE_TEXT, CAPI_TEXT_NA
from native.parity_b_common import Kw, pb_new, pb_new_refusal, pb_free, pb_fit, pb_call_refusal

#: the core's words (core/member_labels.mojo MEMBER_LABELS_TEXT_NA_TEXT, _MIXED_HEAD, _MIXED_TAIL), as Python's
#: np.unique / sorted say them
comptime _NA_TEXT = "TypeError: '<' not supported between instances of 'NoneType' and 'str'"
comptime _MIXED_HEAD = "TypeError: '<' not supported between instances of '"
comptime _MIXED_TAIL = "' and 'str'"
#: MOJOLEARN_TEXT_MIXED (capi/mojolearn_core.h): a non-str value's mark byte
comptime _TEXT_MIXED = 254


def test_class_word_kept() raises:
    var unknown = Kw()
    unknown.put_int(String("no_such_parameter"), 1)
    var said = pb_new_refusal(String("Ridge"), unknown)
    require(said.startswith("TypeError: "), "an unknown keyword is refused as a TypeError, got: " + said)
    require(said.find("ValueError") < 0, "a TypeError text is kept (no second class in front): " + said)
    var bad = Kw()
    bad.put_text(String("loss_function"), String("nope"))
    var said_loss = pb_new_refusal(String("GradientBoosting"), bad)
    require(said_loss.startswith("ValueError: mojolearn: loss_function must be one of"),
            "a ValueError text is kept as it is, got: " + said_loss)
    var h = pb_new(String("Ridge"), Kw())
    try:
        var x: List[Float32] = [1.0, 2.0]
        var not_fitted = pb_call_refusal(h, String("predict"), x, 1, 2)
        require(not_fitted.startswith("NotFittedError: "), "NotFittedError is a class word, got: " + not_fitted)
    finally:
        pb_free(h)


def test_default_class_added() raises:
    # the core raises "Error: useless catFeature found (feature 0 has one category)" (gbdt/train.mojo, CatBoost's
    # CB_ENSURE words: "Error:" is part of the message, no exception class); the C layer puts "ValueError: " in front
    var kw = Kw()
    var cats: List[Float64] = [0.0]
    kw.put_numbers(String("cat_features"), cats^)
    kw.put_int(String("n_estimators"), 2)
    var h = pb_new(String("GradientBoosting"), kw)
    var said = String("")
    try:
        var x = List[Float32](length=24, fill=Float32(0.0))  # 12 x 2: column 0 one category, column 1 0 .. 11
        var y = List[Float32](length=12, fill=Float32(0.0))
        for i in range(12):  # small-loop(12 rows)
            x[i * 2 + 1] = Float32(i)
            y[i] = Float32(i % 3)
        try:
            pb_fit(h, x, 12, 2, y)
        except error:
            said = String(error)
    finally:
        pb_free(h)
    require(said.startswith("ValueError: Error: useless catFeature found"),
            "a text naming no class gets 'ValueError: ' in front, got: " + said)


def _packed(labels: List[String]) -> List[UInt8]:
    var out = List[UInt8]()
    for i in range(len(labels)):  # small-loop(a few labels)
        var b = labels[i].as_bytes()
        for k in range(len(b)):  # small-loop(one label's bytes)
            out.append(b[k])
        out.append(UInt8(0))
    return out^


def _mixed(mut packed: List[UInt8], type_name: String):
    """One non-str value as the C header packs it (MOJOLEARN_TEXT_MIXED): 0xFE, its type name's bytes, NUL."""
    packed.append(UInt8(_TEXT_MIXED))
    var name = type_name.as_bytes()
    for k in range(len(name)):  # small-loop(a type name's bytes)
        packed.append(name[k])
    packed.append(UInt8(0))


def _fit_text(packed: List[UInt8], n: Int) raises -> Member:
    """LogisticRegression fitted on `n` packed TEXT labels (MOJOLEARN_DTYPE_TEXT, handed as given: the core encodes
    them, refusing a marker byte in its words); X is n x 1 of 0 .. n - 1."""
    var x = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # small-loop(a few rows)
        x[i] = Float32(i)
    var m = Member(String("LogisticRegression"), List[String](), List[SchemaValue]())
    # the plain NUL-ended buffer (capi/mojolearn_core.h: TEXT without the described byte count), which is the only form
    # that carries a marker byte; `text_matrix` takes the adapter's own PackedTexts
    m.fit(MemberMatrix(Int(x.unsafe_ptr()), n, 1, MEMBER_F32),
          MemberMatrix(Int(packed.unsafe_ptr()), n, 1, CAPI_DTYPE_TEXT), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    _ = len(x)
    _ = len(packed)
    return m^


def _refusal_of(packed: List[UInt8], n: Int) -> String:
    try:
        var m = _fit_text(packed, n)
        _ = m.family()
    except error:
        return String(error)
    return String("")


def test_text_labels_encode() raises:
    var labels: List[String] = ["b", "a", "b"]
    var m = _fit_text(_packed(labels), 3)
    var classes = m.attribute_texts(String("classes_"))
    require(len(classes) == 2 and classes[0] == "a" and classes[1] == "b", "two classes, a < b")


def test_text_label_missing_refused() raises:
    var packed = _packed(["a"])
    packed.append(UInt8(CAPI_TEXT_NA))
    packed.append(UInt8(0))
    var said = _refusal_of(packed, 2)
    require(said == _NA_TEXT, "a missing label refused in np.unique's words, got: " + said)


def test_text_label_mixed_refused() raises:
    # core-owed-b: a non-str value among text labels: 0xFE, its type name, NUL; refused naming that type, before any
    # missing label after it; with no name, the generic words
    var packed = _packed(["a"])
    _mixed(packed, String("int"))
    packed.append(UInt8(CAPI_TEXT_NA))
    packed.append(UInt8(0))
    var said = _refusal_of(packed, 3)
    require(said == _MIXED_HEAD + "int" + _MIXED_TAIL, "a non-str label refused naming its type, got: " + said)
    var bare = _packed(["a"])
    bare.append(UInt8(_TEXT_MIXED))
    bare.append(UInt8(0))
    var said_bare = _refusal_of(bare, 2)
    require(said_bare.startswith("TypeError: text labels hold a value that is not a str"),
            "a non-str label with no type name refused in the generic words, got: " + said_bare)


def test_text_labels_no_str_refused() raises:
    # core-owed-d / -e: text labels holding NO str are refused naming the distinct types seen, in first-seen order,
    # never 'str'
    var packed = List[UInt8]()
    _mixed(packed, String("int"))
    _mixed(packed, String("float"))
    _mixed(packed, String("int"))
    var said = _refusal_of(packed, 3)
    require(said == "TypeError: text labels hold no str: every value is 'int', 'float' (labels are all str, or all "
            + "numbers given as a numeric array)", "labels with no str refused naming the types seen, got: " + said)
    require(said.find("'str'") < 0, "no 'str' named when no label is a str, got: " + said)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
