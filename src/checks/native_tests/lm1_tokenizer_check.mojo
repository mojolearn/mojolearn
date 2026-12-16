# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    identity answers -1 (bindings/lm_corpus_public_native_door.mojo `_expected_vocabulary` :493-523);
  * lane lm1b, the BYTES constructions: `tok_tokenizer_from_words` (BpeTokenizer.from_token_bytes: "the" -> [256, 101]
    over the 256 single bytes, 'th', 'he'), `tok_trained_from_words` (TrainedBpeVocabulary(tokens, merges, stats):
    merges and stats kept as given), transformer/hf_tokenizer_core.mojo `hf_tok_merge_pairs` (models.Tokenizer's
    flattened merge pairs).

The fault arms tokenizer/sabotage/lm1_*.patch each change one step these tests read (tools/identity_lanes/
native_faults.checks). Host code only: no device, no file.
"""
from std.testing import TestSuite, assert_equal, assert_true
from core.native_json_value import JsonDoc, json_member, json_parse, json_string
from tokenizer.tokenizer_text import (
    UTF8_STRICT, UTF8_REPLACE, UTF8_IGNORE, UTF8_BACKSLASHREPLACE, bpe_identity_json, utf8_decode_into,
)
from core.py_str_repr import py_str_repr
from tokenizer.tokenizer_member import (
    tok_step_base, tok_expected_vocabulary, tok_tokenizer_from_words, tok_trained_from_words, tok_member_pending,
    tok_member_slot, tok_member_drop, TokSlotPtr,
)
from std.memory import unsafe_memcpy
from core.cluster_member_words import member_words_byte_slots
from tokenizer.impl.tokenizer_host_shell_impl import BpeHandle, bpe_encode_into
from transformer.hf_tokenizer_core import hf_tok_merge_pairs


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


# ---- lane lm1b: the token-bytes constructions (the BYTES value), their NEW words as the hooks pack them


def _light_tokens(mut arena: List[UInt8], mut lengths: List[Int]):
    """The light vocabulary: the 256 single bytes at their own ranks, then 256 'th' and 257 'he'."""
    for b in range(256):
        arena.append(UInt8(b))
        lengths.append(1)
    var extra: List[UInt8] = [0x74, 0x68, 0x68, 0x65]
    for i in range(4):
        arena.append(extra[i])
    lengths.append(2)
    lengths.append(2)


def _append_bytes(mut words: List[Float64], bytes: List[UInt8]):
    var start = len(words)
    words.resize(start + member_words_byte_slots(len(bytes)), 0.0)
    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start),
                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())),
                  count=len(bytes))
    _ = len(bytes)


def test_token_bytes_tokenizer() raises:
    """BpeTokenizer.from_token_bytes from its NEW words (tokenizer/tokenizer_bytes_schema.mojo's layout: kind 0, form
    1, the count, the byte count, the lengths, the bytes eight a word): "the" is t h e -> 'th' (rank 256) first ->
    [256, 101]. Fault arm tokenizer/sabotage/lm1b_token_lengths.patch reads the lengths backwards (the table then
    lacks single bytes and is refused)."""
    var arena = List[UInt8]()
    var lengths = List[Int]()
    _light_tokens(arena, lengths)
    var words: List[Float64] = [0.0, 1.0, Float64(len(lengths)), Float64(len(arena))]
    for k in range(len(lengths)):
        words.append(Float64(lengths[k]))
    _append_bytes(words, arena)
    var handle = tok_member_pending(tok_tokenizer_from_words(Int(words.unsafe_ptr()), len(words)))
    _ = len(words)
    try:
        var slot = TokSlotPtr(unsafe_from_address=tok_member_slot(handle))
        assert_equal(slot[].n_ranks, 258)
        var text = _bytes("the")
        var ids = List[Int32](length=8, fill=Int32(0))
        var bpe = MutPointer[BpeHandle, MutUntrackedOrigin](unsafe_from_address=slot[].bpe)
        var n = bpe_encode_into(bpe[], Int(text.unsafe_ptr()), len(text), Int(ids.unsafe_ptr()), 8, False)
        _ = len(text)
        assert_equal(n, 2)
        assert_equal(Int(ids[0]), 256)
        assert_equal(Int(ids[1]), 101)
    finally:
        tok_member_drop(handle)


def test_trained_by_name() raises:
    """TrainedBpeVocabulary(tokens, merges, stats) from its NEW words (kind 2: n, the byte count, m, the stats' byte
    count; the lengths, the bytes, m x (left, right, new), the stats' JSON): the merges and the stats kept as given.
    Fault arm tokenizer/sabotage/lm1b_trained_merge_left.patch reads each merge's left id from its right word."""
    var arena = List[UInt8]()
    var lengths = List[Int]()
    _light_tokens(arena, lengths)
    var stats = _bytes("{\"n_ties_broken\": 3, \"tie_break\": \"given\"}")
    var words: List[Float64] = [2.0, Float64(len(lengths)), Float64(len(arena)), 2.0, Float64(len(stats))]
    for k in range(len(lengths)):
        words.append(Float64(lengths[k]))
    _append_bytes(words, arena)
    var merges: List[Float64] = [116.0, 104.0, 256.0, 104.0, 101.0, 257.0]
    for k in range(6):
        words.append(merges[k])
    _append_bytes(words, stats)
    var slot = tok_trained_from_words(Int(words.unsafe_ptr()), len(words))
    _ = len(words)
    assert_equal(slot.trained.n_tokens(), 258)
    assert_equal(slot.trained.merge_left[0], 116)
    assert_equal(slot.trained.merge_right[0], 104)
    assert_equal(slot.trained.merge_left[1], 104)
    assert_equal(Int(slot.merge_new[1]), 257)
    assert_true(slot.stats_given)
    assert_equal(_text(slot.stats), "{\"n_ties_broken\": 3, \"tie_break\": \"given\"}")


def test_vocab_merge_pairs() raises:
    """models.Tokenizer's merge list across the C ABI (transformer/hf_tokenizer_core.mojo `hf_tok_merge_pairs`): the
    flattened pairs split left, right in order; an odd count refused in the door's words. Fault arm
    transformer/sabotage/lm1b_vocab_merge_pairs.patch swaps the two sides."""
    var items: List[String] = ["t", "h", "h", "e"]
    var sizes: List[Int64] = [1, 1, 1, 1]
    var lefts = List[List[UInt8]]()
    var rights = List[List[UInt8]]()
    hf_tok_merge_pairs(items, sizes, lefts, rights)
    assert_equal(len(lefts), 2)
    assert_equal(Int(lefts[0][0]), 0x74)
    assert_equal(Int(rights[0][0]), 0x68)
    assert_equal(Int(lefts[1][0]), 0x68)
    assert_equal(Int(rights[1][0]), 0x65)
    var odd: List[String] = ["t", "h", "e"]
    var odd_sizes: List[Int64] = [1, 1, 1]
    var said = String("")
    try:
        hf_tok_merge_pairs(odd, odd_sizes, lefts, rights)
    except error:
        said = String(error)
    assert_equal(said, "ValueError: tokenizer every merge must be a pair of bytes")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
