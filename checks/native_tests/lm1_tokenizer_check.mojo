# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The LM_TOKENIZER family's own core work (lane LM1, pass 3, 2026-12-07), against values that follow from the rule it
reproduces:

  * tokenizer/tokenizer_text.mojo `utf8_decode_into`: CPython's UTF-8 decoder (Objects/stringlib/codecs.h): b"\\xff" is an
    invalid start byte, b"\\xe4\\xb8" a truncated three-byte sequence (one maximal subpart, "unexpected end of data"),
    b"\\xe4A" an invalid continuation (the subpart is the lead byte alone); replace writes one U+FFFD (EF BF BD) per
    subpart, ignore nothing, backslashreplace \\xNN per byte; strict raises CPython's UnicodeDecodeError words;
  * core/py_str_repr.mojo `py_str_repr` (lane lm1b: the core's one helper): Python's repr of a str (the quote choice,
    \\n escaped, DEL and the non-printable U+00A0 / U+200B / U+2028 escaped, é and U+1F600 kept, a stray byte as its
    surrogateescape code point);
  * `bpe_identity_json`: the identity record's keys and numbers (n_ranks 262 -> n_vocab 263, endoftext_id 262);
  * tokenizer/tokenizer_member.mojo `tok_step_base`: int(step * batch * length) (step 3, batch 2, length 5 -> 30);
  * `tok_expected_vocabulary`: a checkpoint state's nested data_schedule is read first, a record without a vocabulary
    identity answers -1 (bindings/lm_corpus_public_native_door.mojo `_expected_vocabulary` :493-523).

The fault arms tokenizer/sabotage/lm1_*.patch each change one step these tests read (tools/identity_lanes/
native_faults.checks). Host code only: no device, no file.
"""
from std.testing import TestSuite, assert_equal, assert_true
from core.native_json_value import JsonDoc, json_member, json_parse, json_string
from tokenizer.tokenizer_text import (
    UTF8_STRICT, UTF8_REPLACE, UTF8_IGNORE, UTF8_BACKSLASHREPLACE, bpe_identity_json, utf8_decode_into,
)
from core.py_str_repr import py_str_repr
from tokenizer.tokenizer_member import tok_step_base, tok_expected_vocabulary


def _decode(raw: List[UInt8], policy: Int) raises -> List[UInt8]:
    var out = List[UInt8]()
    utf8_decode_into(Int(raw.unsafe_ptr()), len(raw), policy, out)
    _ = len(raw)
    return out^


def _text(raw: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(raw)))


def _bytes(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):
        out.append(view[i])
    return out^


def test_utf8_replace() raises:
    var raw: List[UInt8] = [97, 98, 255, 99]
    var got = _decode(raw, UTF8_REPLACE)
    var want: List[UInt8] = [97, 98, 0xEF, 0xBF, 0xBD, 99]
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(Int(got[i]), Int(want[i]))
    # an invalid continuation: the lead byte alone is the subpart, 'A' decodes after it
    var cont: List[UInt8] = [0xE4, 65]
    var got2 = _decode(cont, UTF8_REPLACE)
    var want2: List[UInt8] = [0xEF, 0xBF, 0xBD, 65]
    assert_equal(len(got2), len(want2))
    for i in range(len(want2)):
        assert_equal(Int(got2[i]), Int(want2[i]))
    # a truncated sequence at the end is ONE subpart: one U+FFFD
    var cut: List[UInt8] = [0xE4, 0xB8]
    assert_equal(len(_decode(cut, UTF8_REPLACE)), 3)


def test_utf8_ignore_and_backslashreplace() raises:
    var raw: List[UInt8] = [97, 255, 98]
    assert_equal(_text(_decode(raw, UTF8_IGNORE)), "ab")
    assert_equal(_text(_decode(raw, UTF8_BACKSLASHREPLACE)), "a\\xffb")
    # valid UTF-8 (U+00E9, U+4E2D) is copied as it is under every policy
    var valid = _bytes("é中")
    assert_equal(_text(_decode(valid, UTF8_STRICT)), "é中")


def test_utf8_strict_words() raises:
    var raw: List[UInt8] = [97, 98, 255]
    var said = String("")
    try:
        _ = _decode(raw, UTF8_STRICT)
    except error:
        said = String(error)
    assert_equal(said, "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 2: invalid start byte")
    var cut: List[UInt8] = [0xE4, 0xB8]
    said = String("")
    try:
        _ = _decode(cut, UTF8_STRICT)
    except error:
        said = String(error)
    assert_equal(said, "UnicodeDecodeError: 'utf-8' codec can't decode bytes in position 0-1: unexpected end of data")


def test_repr_and_identity() raises:
    assert_equal(py_str_repr("a'b"), "\"a'b\"")
    assert_equal(py_str_repr("x\ny"), "'x\\ny'")
    # lane lm1b: the complete rule (core/py_str_repr.mojo): CPython's repr('\x7f\xa0\xe9\u200b\u2028\U0001f600')
    # is '\x7f\xa0é\u200b\u2028😀' (U+00A0 is Zs, U+200B Cf, U+2028 Zl: not printable; é and U+1F600 are)
    var e_acute: List[UInt8] = [0xC3, 0xA9]
    var grin: List[UInt8] = [0xF0, 0x9F, 0x98, 0x80]
    var given: List[UInt8] = [0x7F, 0xC2, 0xA0, 0xC3, 0xA9, 0xE2, 0x80, 0x8B, 0xE2, 0x80, 0xA8, 0xF0, 0x9F, 0x98, 0x80]
    assert_equal(py_str_repr(_text(given)),
                 "'\\x7f\\xa0" + _text(e_acute) + "\\u200b\\u2028" + _text(grin) + "'")
    # a byte that starts no UTF-8 sequence: its surrogateescape code point
    var stray: List[UInt8] = [0x61, 0xFF]
    assert_equal(py_str_repr(_text(stray)), "'a\\udcff'")
    assert_equal(py_str_repr("a\\b\"c"), "'a\\\\b\"c'")
    assert_equal(py_str_repr("'\""), "'\\'\"'")
    var record = _text(bpe_identity_json("00", 262))
    assert_true(record.find("\"n_vocab\": 263") >= 0)
    assert_true(record.find("\"endoftext_id\": 262") >= 0)
    assert_true(record.find("\"schema\": \"mojolearn.bpe-vocabulary.v1\"") >= 0)


def test_step_base() raises:
    assert_equal(tok_step_base(3, 2, 5), 30)
    assert_equal(tok_step_base(0, 2, 5), 0)


def test_expected_vocabulary() raises:
    var doc = JsonDoc()
    var root = json_parse(doc, _bytes("{\"vocabulary\": {\"sha256\": \"outer\"}, \"data_schedule\": {\"vocabulary\": "
        + "{\"sha256\": \"inner\", \"n_vocab\": 263}}}"))
    var node = tok_expected_vocabulary(doc, root)
    assert_true(node >= 0)
    var none = JsonDoc()
    var empty = json_parse(none, _bytes("{}"))
    assert_equal(tok_expected_vocabulary(none, empty), -1)
    # the nested record is the one read: its n_vocab is there, the outer one has none
    assert_equal(json_string(doc, json_member(doc, node, "sha256")), "inner")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
