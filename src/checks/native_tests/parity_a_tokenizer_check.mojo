# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The model Tokenizer's checkpoint fingerprint names the Unicode data the core executes (audit parity-tests E,
chunk 7).

Ported from the old package's bindings/mojolearn/tests/test_tokenizer_fingerprint.py (last at e8b04101e1^), which
asserted with hashlib that `vocab_fingerprint` is the SHA-256 of the identity stream (each rank `<len>:` + its bytes)
followed by the five settings words, each a line: the pattern, the normalizer, the Unicode version, bos, eos. The old
package let the host's `unicodedata` version enter the normalizer word; the core's tables are pinned
(tokenizer/impl/unicode_class.mojo UNICODE_VERSION_PINNED, 16.0.0), so the host no longer takes part and the
normalizer's version is the pinned one. The stream is built here, independently of the core's
(transformer/hf_tokenizer_core.mojo `hf_tok_fingerprint`); the digest of both is core/sha256.mojo's:

    unit 0  256 one-byte tokens, no merges, pattern 'gpt2', no normalizer: the fingerprint is the SHA-256 of the
            stream + "gpt2\\nNone\\n16.0.0\\n()\\n()\\n"; "hello" encodes and decodes back to "hello"
    unit 1  the same with normalizer 'NFC': + "gpt2\\nNFC\\n16.0.0/normalizer:16.0.0\\n()\\n()\\n", and it differs from
            unit 0's fingerprint

PARALLEL PLAN: the two units are independent (each builds its own tokenizer), run across the host cores with
`check_cases`. Host column only (the encode / decode route of the device column is the core verify's).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.sha256 import sha256_hex
from tokenizer.encoding import string_bytes
from transformer.hf_tokenizer_core import (
    HfTokSettings, hf_tok_from_tokens, hf_tok_fingerprint, hf_tok_encode, hf_tok_decode, hf_tok_release,
)

comptime PARITY_TOKENIZER_UNITS = 2


def _append_text(mut dst: List[UInt8], text: String):
    var b = string_bytes(text)
    for i in range(len(b)):  # small-loop(a settings word's bytes)
        dst.append(b[i])


def _byte_tokens() -> Tuple[List[UInt8], List[Int]]:
    var arena = List[UInt8](capacity=256)
    var lengths = List[Int](capacity=256)
    for i in range(256):  # small-loop(the 256 one-byte tokens)
        arena.append(UInt8(i))
        lengths.append(1)
    return (arena^, lengths^)


def _expected(normalizer_word: String, version: String) -> String:
    """SHA-256 of `1:<byte>` for each of the 256 ranks, then the five settings lines."""
    var stream = List[UInt8](capacity=4 * 256 + 64)
    for i in range(256):  # small-loop(ranks)
        _append_text(stream, "1:")
        stream.append(UInt8(i))
    _append_text(stream, "gpt2\n" + normalizer_word + "\n" + version + "\n()\n()\n")
    return sha256_hex(stream)


def _fingerprint(nfc: Bool) raises -> String:
    var tokens = _byte_tokens()
    var s = HfTokSettings()
    s.pattern = String("gpt2")
    if nfc:
        s.normalizer = String("NFC")
    var t = hf_tok_from_tokens(tokens[0], tokens[1], List[List[UInt8]](), List[List[UInt8]](), s)
    var fp = hf_tok_fingerprint(t)
    if not nfc:
        var ids = hf_tok_encode(t, string_bytes(String("hello")), True, False, False)
        var back = hf_tok_decode(t, ids, String("strict"))
        var want = string_bytes(String("hello"))
        require(len(back) == len(want), "decode(encode('hello')) length " + String(len(back)))
        for i in range(len(want)):  # small-loop(five bytes)
            require(back[i] == want[i], "decode(encode('hello')) byte " + String(i))
    hf_tok_release(t)
    return fp^


def _unit(unit: Int) raises:
    if unit == 0:
        var got = _fingerprint(False)
        var want = _expected(String("None"), String("16.0.0"))
        require(got == want, "fingerprint without normalization: " + got + " vs " + want)
    else:
        var got = _fingerprint(True)
        var want = _expected(String("NFC"), String("16.0.0/normalizer:16.0.0"))
        require(got == want, "fingerprint with NFC: " + got + " vs " + want)
        require(got != _expected(String("None"), String("16.0.0")), "the normalizer enters the fingerprint")


def test_parity_tokenizer_fingerprint() raises:
    check_cases("parity tokenizer fingerprint", PARITY_TOKENIZER_UNITS, _unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
