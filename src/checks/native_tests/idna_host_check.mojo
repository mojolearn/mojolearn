# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IDNA HOST NATIVE CHECK (lane caps-behind-c, 2026-12-10): core/native_idna_impl.mojo `idna_encode_host`, a host
name's IDNA 2003 ASCII form behind the C interface (the deleted door's `idna_encode`). Expected values are the
published IDNA 2003 / RFC 3492 examples and CPython's `str.encode('idna')` answers for them:

  ascii        an ASCII host comes back as given (no case folding of ASCII labels); "" stays ""
  punycode     "bücher.example" -> "xn--bcher-kva.example"; "münchen" -> "xn--mnchen-3ya"
  nameprep     "BÜCHER" folds to "xn--bcher-kva"; fullwidth "ＢＵＣＨＥＲ" maps (NFKC) to ASCII "bucher"
  separators   U+3002 separates labels; a trailing dot is kept
  japanese     "例え.テスト" -> "xn--r8jz45g.xn--zckzah"
  refusals     an empty label, a private-use code point (prohibited), Hebrew beside Latin (bidirectional rule)

Needs core/idna_tables_generated.mojo (tools/ops/gen_idna_tables.py). No device, no fit. Independent units.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.native_idna_impl import idna_encode_host


def _refused(host: String, words: String) -> Bool:
    try:
        _ = idna_encode_host(host)
    except e:
        return String(e).find(words) >= 0
    return False


def test_ascii_hosts_are_as_given() raises:
    require(idna_encode_host("Example.COM") == "Example.COM", "an ASCII host keeps its case")
    require(idna_encode_host("127.0.0.1") == "127.0.0.1", "an IP literal is as given")
    require(idna_encode_host("") == "", "the empty host is any address")


def test_punycode_labels() raises:
    require(idna_encode_host("bücher.example") == "xn--bcher-kva.example", "bücher.example")
    require(idna_encode_host("münchen") == "xn--mnchen-3ya", "münchen")


def test_nameprep_maps() raises:
    require(idna_encode_host("BÜCHER") == "xn--bcher-kva", "B.2 folds the case before Punycode")
    require(idna_encode_host("ＢＵＣＨＥＲ") == "bucher", "fullwidth letters map by NFKC to ASCII")


def test_separators_and_trailing_dot() raises:
    require(idna_encode_host("bücher。example.") == "xn--bcher-kva.example.", "U+3002 separates; the dot stays")


def test_japanese_labels() raises:
    require(idna_encode_host("例え.テスト") == "xn--r8jz45g.xn--zckzah", "the IDNA example.test in Japanese")


def test_refusals() raises:
    require(_refused("a..b", "label is empty or too long"), "an empty label is refused")
    require(_refused("a" + chr(0xE000) + "b", "prohibited hostname code point"), "a private-use code point")
    require(_refused("a" + chr(0x05D0), "bidirectional hostname requirement failed"), "Hebrew beside Latin")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
