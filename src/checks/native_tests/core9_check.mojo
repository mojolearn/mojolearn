# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CORE9 NATIVE CHECK (lane core9, 2026-12-09):

  THE DEFAULT EXCEPTION CLASS (capi/capi_error.mojo `capi_error_classed`): a refusal text that starts with a class word
  and ": " is recorded as it is; any other ("CausalLM: ...", CatBoost's "Error: ...", a bare text) gets "ValueError: "
  in front; an empty text stays empty.
  A MISSING TEXT LABEL (core/member_labels.mojo MEMBER_LABELS_TEXT_NA, capi MOJOLEARN_TEXT_NA): the one byte 0xFF as a
  label is refused in np.unique's words at the encode; labels without it encode as before. A NON-STR VALUE among them
  (MEMBER_LABELS_TEXT_MIXED, capi MOJOLEARN_TEXT_MIXED: 0xFE, its type name, NUL) is refused naming that type.

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from capi.capi_error import capi_error_classed, capi_class_word
from core.member_abi import MemberMatrix
from core.member_labels import (member_labels_encode_text, MEMBER_LABELS_TEXT, MEMBER_LABELS_TEXT_NA,
                                MEMBER_LABELS_TEXT_NA_TEXT, MEMBER_LABELS_TEXT_MIXED, MEMBER_LABELS_TEXT_MIXED_HEAD,
                                MEMBER_LABELS_TEXT_MIXED_TAIL)


def test_class_word_kept() raises:
    require(capi_error_classed(String("TypeError: x must be an int")) == "TypeError: x must be an int",
            "a TypeError text is kept")
    require(capi_error_classed(String("NotFittedError: fit first")) == "NotFittedError: fit first",
            "NotFittedError is a class word")
    require(capi_error_classed(String("UnsupportedModel: a.onnx")) == "UnsupportedModel: a.onnx",
            "UnsupportedModel is a class word")
    require(capi_class_word(String("KeyError: 'a'")) == "KeyError", "the word read")


def test_default_class_added() raises:
    require(capi_error_classed(String("C must be positive, got 0.0")) == "ValueError: C must be positive, got 0.0",
            "a bare text defaults to ValueError")
    require(capi_error_classed(String("CausalLM: state arithmetic profile differs"))
            == "ValueError: CausalLM: state arithmetic profile differs", "a class name that is no exception")
    require(capi_error_classed(String("Error: useless catFeature found"))
            == "ValueError: Error: useless catFeature found", "CatBoost's Error: is part of the message")
    require(capi_error_classed(String("ValueError:no space")) == "ValueError: ValueError:no space",
            "a word without ': ' is no class word")
    require(capi_error_classed(String("")) == "", "an empty text stays empty")


def _packed(labels: List[String]) -> List[UInt8]:
    var out = List[UInt8]()
    for i in range(len(labels)):  # small-loop(a few labels)
        var b = labels[i].as_bytes()
        for k in range(len(b)):  # small-loop(one label's bytes)
            out.append(b[k])
        out.append(UInt8(0))
    return out^


def test_text_labels_encode() raises:
    var labels: List[String] = ["b", "a", "b"]
    var packed = _packed(labels)
    var codes = List[Int32]()
    var made = member_labels_encode_text(MemberMatrix(Int(packed.unsafe_ptr()), 3, 1, MEMBER_LABELS_TEXT), "Check",
                                         codes)
    _ = len(packed)
    require(made.count() == 2 and codes[0] == 1 and codes[1] == 0 and codes[2] == 1, "two classes, a < b")


def test_text_label_missing_refused() raises:
    var packed = _packed(["a"])
    packed.append(UInt8(MEMBER_LABELS_TEXT_NA))
    packed.append(UInt8(0))
    var codes = List[Int32]()
    var said = String("")
    try:
        _ = member_labels_encode_text(MemberMatrix(Int(packed.unsafe_ptr()), 2, 1, MEMBER_LABELS_TEXT), "Check", codes)
    except error:
        said = String(error)
    _ = len(packed)
    require(said == MEMBER_LABELS_TEXT_NA_TEXT, "a missing label refused in np.unique's words, got: " + said)


def _refusal_of(packed: List[UInt8], n: Int) -> String:
    var codes = List[Int32]()
    try:
        _ = member_labels_encode_text(MemberMatrix(Int(packed.unsafe_ptr()), n, 1, MEMBER_LABELS_TEXT), "Check", codes)
    except error:
        return String(error)
    return String("")


def _mixed(mut packed: List[UInt8], type_name: String):
    """One non-str value as the C header packs it (MOJOLEARN_TEXT_MIXED): 0xFE, its type name's bytes, NUL."""
    packed.append(UInt8(MEMBER_LABELS_TEXT_MIXED))
    var name = type_name.as_bytes()
    for k in range(len(name)):  # small-loop(a type name's bytes)
        packed.append(name[k])
    packed.append(UInt8(0))


def test_text_label_mixed_refused() raises:
    # core-owed-b: a non-str value among text labels (MEMBER_LABELS_TEXT_MIXED, capi MOJOLEARN_TEXT_MIXED): 0xFE, its
    # type name, NUL; refused naming that type, before any missing label after it; with no name, the generic words
    var packed = _packed(["a"])
    _mixed(packed, String("int"))
    packed.append(UInt8(MEMBER_LABELS_TEXT_NA))
    packed.append(UInt8(0))
    var said = _refusal_of(packed, 3)
    _ = len(packed)
    require(said == MEMBER_LABELS_TEXT_MIXED_HEAD + "int" + MEMBER_LABELS_TEXT_MIXED_TAIL,
            "a non-str label refused naming its type, got: " + said)
    var bare = _packed(["a"])
    bare.append(UInt8(MEMBER_LABELS_TEXT_MIXED))
    bare.append(UInt8(0))
    var said_bare = _refusal_of(bare, 2)
    _ = len(bare)
    require(said_bare.startswith("TypeError: text labels hold a value that is not a str"),
            "a non-str label with no type name refused in the generic words, got: " + said_bare)


def test_text_labels_no_str_refused() raises:
    # core-owed-d / -e: text labels holding NO str (an object array of numbers sent as text values) are refused naming
    # the distinct types seen, in first-seen order, never 'str' (was "'int' and 'str'")
    var packed = List[UInt8]()
    _mixed(packed, String("int"))
    _mixed(packed, String("float"))
    _mixed(packed, String("int"))
    var said = _refusal_of(packed, 3)
    _ = len(packed)
    require(said == "TypeError: text labels hold no str: every value is 'int', 'float' (labels are all str, or all "
            + "numbers given as a numeric array)", "labels with no str refused naming the types seen, got: " + said)
    require(said.find("'str'") < 0, "no 'str' named when no label is a str, got: " + said)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
