# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NFC in the core (lane lm3b, 2026-12-07): tokenizer/impl/unicode_nfc.mojo, the normalization models.Tokenizer applies
for a tokenizer.json with an NFC normalizer, over the tables tools/tokenizer/gen_unicode_nfc.py generates from the
pinned unicodedata. Every expectation is the Unicode Standard's (UAX #15 and the Unicode Character Database), never
this code's output:

  0  'e' U+0301                    -> U+00E9 (C3 A9)              a mark composes with its starter
  1  U+00E9                        -> U+00E9                      already composed
  2  U+1100 U+1161 / + U+11A8      -> U+AC00 (EA B0 80) / U+AC01  Hangul L+V and LV+T (algorithmic)
  3  'a' U+0302 U+0323             -> U+1EAD (E1 BA AD)           canonical ordering (220 before 230) then composition
  4  U+212B ANGSTROM SIGN          -> U+00C5 (C3 85)              a singleton decomposition never recomposes to itself
  5  U+0958 DEVANAGARI QA          -> U+0915 U+093C               a composition exclusion stays decomposed
  6  "hello"                       ASCII: the caller keeps its bytes (nfc_is_ascii)
  7  'a' U+0301 U+0301             -> U+00E1 U+0301 (C3 A1 CC 81) the second mark is blocked by the first (same class)
  8  U+11935 U+11930               -> unchanged; NFD of U+11938 -> unchanged   the forms stop at Unicode 9.0, the
                                                                  reference library's tables (13.0 added the pair)
  9  'a' U+1DF6 U+0301             -> unchanged                   U+1DF6 (class 232 since 10.0) is a starter at 9.0

The tables are parsed once per case (each case independent); the cases run across the host cores.
"""
from std.collections.string import chr
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from tokenizer.encoding import string_bytes
from tokenizer.impl.unicode_nfc import nfc_tables, nfc_normalize, nfc_is_ascii, normalize_form

comptime NFC_CASES = 10


def _hex(b: List[UInt8]) -> String:
    var digits = String("0123456789ABCDEF").as_bytes()
    var shown = String()
    for i in range(len(b)):  # small-loop(the bytes of one short text)
        if i > 0:
            shown += " "
        shown += chr(Int(digits[Int(b[i]) >> 4])) + chr(Int(digits[Int(b[i]) & 15]))
    return shown^


def _expect(given: List[UInt8], want: List[UInt8], label: String) raises:
    var t = nfc_tables()
    var got = nfc_normalize(t, Span(given))
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(the bytes of one short text)
            same = same and got[i] == want[i]
    require(same, label + ": NFC gave " + _hex(got) + ", want " + _hex(want))


def run_case(index: Int) raises:
    var label = "unicode_nfc case " + String(index)
    if index == 0:
        var given: List[UInt8] = [0x65, 0xCC, 0x81]
        var want: List[UInt8] = [0xC3, 0xA9]
        _expect(given, want, label)
    elif index == 1:
        var given: List[UInt8] = [0xC3, 0xA9]
        var want: List[UInt8] = [0xC3, 0xA9]
        _expect(given, want, label)
    elif index == 2:
        var lv: List[UInt8] = [0xE1, 0x84, 0x80, 0xE1, 0x85, 0xA1]
        var want_lv: List[UInt8] = [0xEA, 0xB0, 0x80]
        _expect(lv, want_lv, label + " (L+V)")
        var lvt: List[UInt8] = [0xE1, 0x84, 0x80, 0xE1, 0x85, 0xA1, 0xE1, 0x86, 0xA8]
        var want_lvt: List[UInt8] = [0xEA, 0xB0, 0x81]
        _expect(lvt, want_lvt, label + " (LV+T)")
    elif index == 3:
        var given: List[UInt8] = [0x61, 0xCC, 0x82, 0xCC, 0xA3]
        var want: List[UInt8] = [0xE1, 0xBA, 0xAD]
        _expect(given, want, label)
    elif index == 4:
        var given: List[UInt8] = [0xE2, 0x84, 0xAB]
        var want: List[UInt8] = [0xC3, 0x85]
        _expect(given, want, label)
    elif index == 5:
        var given: List[UInt8] = [0xE0, 0xA5, 0x98]
        var want: List[UInt8] = [0xE0, 0xA4, 0x95, 0xE0, 0xA4, 0xBC]
        _expect(given, want, label)
    elif index == 6:
        var given = string_bytes(String("hello"))
        require(nfc_is_ascii(Span(given)), label + ": an ASCII text is not seen as ASCII")
        var accented: List[UInt8] = [0x65, 0xCC, 0x81]
        require(not nfc_is_ascii(Span(accented)), label + ": a non-ASCII text is seen as ASCII")
    elif index == 7:
        var given: List[UInt8] = [0x61, 0xCC, 0x81, 0xCC, 0x81]
        var want: List[UInt8] = [0xC3, 0xA1, 0xCC, 0x81]
        _expect(given, want, label)
    elif index == 8:
        # U+11935 U+11930: Unicode 13.0 made them compose to U+11938; the reference's tables are 9.0 and keep both
        var given: List[UInt8] = [0xF0, 0x91, 0xA4, 0xB5, 0xF0, 0x91, 0xA4, 0xB0]
        _expect(given, given.copy(), label + " (no composition after 9.0)")
        # U+11938 has no decomposition there either (NFD keeps it)
        var t = nfc_tables()
        var one: List[UInt8] = [0xF0, 0x91, 0xA4, 0xB8]
        var nfd = normalize_form[False, False](t, Span(one))
        var same = len(nfd) == len(one)
        for i in range(len(one)):  # small-loop(four bytes)
            same = same and i < len(nfd) and nfd[i] == one[i]
        require(same, label + ": NFD of U+11938 gave " + _hex(nfd) + ", want F0 91 A4 B8")
    else:
        # 'a' U+1DF6 U+0301: U+1DF6 has class 232 since Unicode 10.0; to the 9.0 tables it is a starter, so U+0301
        # stays after it and nothing composes (16.0 would give U+00E1 U+1DF6)
        var given: List[UInt8] = [0x61, 0xE1, 0xB7, 0xB6, 0xCC, 0x81]
        _expect(given, given.copy(), label + " (class 0 after 9.0)")


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_unicode_nfc() raises:
    check_cases("unicode_nfc", NFC_CASES, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
