# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""A TEXT HOLDING NUL, NO IDS, AN EMPTY SPELLING: the Tokenizer at the core's boundary, through the C functions (the
Mojo adapter's one packer, mojo_api/capi_pack.mojo, as every language reaches them).

A text value ends at its NUL in the C form, so a text holding one travels as a TREE of TEXT leaves that carry their
byte lengths (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): one text as a TREE of one leaf, a list of texts as a
TREE list of leaves. Hugging Face's library encodes such a text (a byte token for byte-level BPE), so the core does too.

THE FILE (written by the check, `lm_write_tokenizer_json`): byte-level BPE, the 256 bytes at id = byte (GPT-2's
spellings; byte 0 is spelled U+0100 and is id 0), 'he' 256 (merge 'h e'), and the EMPTY spelling "" at 257, as
Whisper's vocabulary holds one at 50256; no normalizer, the pre_tokenizer ByteLevel with add_prefix_space false and the
GPT-2 pattern, the ByteLevel decoder, no post_processor. The ids, worked by hand from that rule: the pattern cuts NUL
(no space, letter or number) into a piece of its own, so

    NUL 'he'        -> pieces NUL | he          -> 0, 256
    'he' NUL 'he'   -> he | NUL | he            -> 256, 0, 256
    'he' NUL        -> he | NUL                 -> 256, 0
    'he'            -> he                       -> 256

  test_encode_nul               encode of a NUL at the start, the middle and the end gives the ids above; encode_bytes
                                of the same bytes (the array form, which never was cut) gives the same ids. PLANTED
                                FAULT: the text cut at its NUL (the old silent cut: 'he') encodes to 256 alone, which
                                the check tells from 256, 0, 256.
  test_encode_batch_nul         encode_batch of the four texts (three holding NUL and one without) gives every text's
                                ids back to back (0 256 256 0 256 256 0 256) and counts 2 3 2 1, equal to the four
                                single calls; the Mojo API's typed Tokenizer.encode_batch(texts) (its texts a
                                List[String], a text holding NUL sent as a TREE leaf) gives the same.
  test_decode_empty_and_hole    the file loads (its "" entry is a hole: no text gives it, it decodes to nothing);
                                decode of 97 257 98 is 'ab' and of 257 alone ''; decode of 256 0 256 is 'he' NUL 'he'
                                and of 256 0 is 'he' NUL: the text the core answers (ONE rank-0 TEXT value, its bytes
                                and one ending NUL) read whole, a NUL in the middle and at the end kept (a read that
                                stops at the first NUL gives 'he' and fails here), and decode_bytes gives the same
                                bytes; decode of NO ids is the empty text, given as an empty int64
                                array and as an empty float64 one (Python's [] is float64: an empty array of a dtype
                                the argument does not take is an empty array of one it takes); decode_bytes of an empty
                                float64 array is no bytes.
  test_decode_batch_empty       decode_batch of [[256], [], [97, 0, 98]] gives 'he', '' and 'a' NUL 'b': data
                                68 65 61 00 62 (hex), lengths 2 0 3.

PARALLEL PLAN: four tests, each its own scratch directory and tokenizer; serial by nature (a Mojo API call is one call
at a time per process: mojo_api/functions.mojo "THREADS"), and each a few small calls. CPU column.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, pb_new, pb_free, ResultArray
from native.parity_c_common import Block, field_at, kw_text, ints1, call0
from native.parity_c_common2 import (
    scratch_dir, drop_dir, lm_write_tokenizer_json, method_call, i64_bytes, same_bytes, utf8_bytes, RESULT_DTYPE_TEXT,
)
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.member import TreeValue, named_text
from mojo_api.estimators_generated import Tokenizer
from mojo_api.capi_extern import MEMBER_I64, MEMBER_I32, MEMBER_F64, MEMBER_U8

comptime _PRE = "{\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": true}"


def _tokenizer(directory: String) raises -> Int:
    """The file of the module note, loaded on the CPU."""
    lm_write_tokenizer_json(directory, String("[\"h e\"]"), String(", \"he\": 256, \"\": 257"), String("[]"),
                            String("null"), String(_PRE), String("null"))
    var kw = kw_text("path", directory)
    kw.put_text("device", "cpu")
    return pb_new(String("Tokenizer.from_pretrained"), kw)


def _field(fields: List[ResultArray], name: String) raises -> ResultArray:
    var at = field_at(fields, name)
    require(at >= 0, "the call answered no " + name)
    return fields[at].copy()


def _ints(r: ResultArray) raises -> List[Int]:
    """An integer field's values (int64 or int32 words, little-endian)."""
    var width = 8 if r.dtype == MEMBER_I64 else (4 if r.dtype == MEMBER_I32 else 0)
    require(width > 0, r.name + " is not an integer field (dtype " + String(r.dtype) + ")")
    var n = len(r.data) // width
    var values = List[Int](capacity=n)
    for i in range(n):  # small-loop(a few ids)
        var v = 0
        for b in range(width):  # small-loop(one word's bytes)
            v |= Int(r.data[width * i + b]) << (8 * b)
        if width == 4 and v >= (1 << 31):
            v -= 1 << 32
        values.append(v)
    return values^


def _equal(got: List[Int], want: List[Int]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(want)):  # small-loop(a few ids)
        if got[i] != want[i]:
            return False
    return True


def _shown(values: List[Int]) -> String:
    var s = String("")
    for i in range(len(values)):  # small-loop(a few ids)
        s += (" " if i > 0 else "") + String(values[i])
    return s


def _require_ids(got: List[Int], want: List[Int], what: String) raises:
    require(_equal(got, want), what + ": ids " + _shown(got) + ", worked by hand " + _shown(want))


def _texts() -> List[String]:
    """NUL at the start, in the middle, at the end, and a text without one."""
    var nul = chr(0)
    var texts: List[String] = [nul + "he", String("he") + nul + "he", String("he") + nul, String("he")]
    return texts^


def _wants() -> List[List[Int]]:
    var a: List[Int] = [0, 256]
    var b: List[Int] = [256, 0, 256]
    var c: List[Int] = [256, 0]
    var d: List[Int] = [256]
    var wants: List[List[Int]] = [a^, b^, c^, d^]
    return wants^


def _encode(tok: Int, text: String) raises -> List[Int]:
    var kw = kw_text("text", text)
    kw.put_bool("add_special_tokens", False)
    return _ints(_field(call0(tok, String("encode"), kw), String("ids")))


def _with_array(tok: Int, method: String, raw: List[UInt8], dtype: Int, n: Int, field: String) raises -> List[UInt8]:
    """`method` given its one array (`n` elements of `dtype`, `raw` their bytes); field `field`'s bytes. An empty
    answer may come as no field: no bytes. A TEXT answer (decode's text: ONE rank-0 value, its bytes and the NUL that
    ends it) is its bytes less that one NUL, every NUL inside kept: the reading rule of every adapter (a read that
    stops at the first NUL cuts the text, which the NUL cases below catch)."""
    var block = Block()
    block.raw(raw, dtype, ints1(n))
    var fields = method_call(tok, method, MemberMatrix(), MemberMatrix(), Kw(), block, False)
    block.keep()
    var at = field_at(fields, field)
    if at < 0:
        return List[UInt8]()
    var answer = fields[at].data.copy()
    if fields[at].dtype == RESULT_DTYPE_TEXT:
        require(fields[at].rank == 0, field + " is a TEXT answer of rank " + String(fields[at].rank) + ", not one text")
        require(len(answer) > 0 and answer[len(answer) - 1] == 0, field + ": a TEXT answer that does not end with its NUL")
        _ = answer.pop()
    return answer^


def test_encode_nul() raises:
    var directory = scratch_dir(String("tok-nul-encode"))
    try:
        var tok = _tokenizer(directory)
        try:
            var texts = _texts()
            var wants = _wants()
            for k in range(len(texts)):  # small-loop(the four texts)
                _require_ids(_encode(tok, texts[k]), wants[k], "encode of text " + String(k))
                # the same bytes as the `data` array (encode_bytes: bytes are never cut at a NUL)
                var raw = utf8_bytes(texts[k])
                var ids = _with_array(tok, String("encode_bytes"), raw, MEMBER_U8, len(raw), String("ids"))
                var r = ResultArray(String("ids"), MEMBER_I64, 1, len(ids) // 8, 0, ids^)
                _require_ids(_ints(r), wants[k], "encode_bytes of text " + String(k))
            # PLANTED FAULT: the middle text cut at its NUL ('he', what a NUL-ended text gave) is told apart
            var cut = _encode(tok, String("he"))
            require(not _equal(cut, wants[1]), "the text cut at its NUL encodes as the whole text: the check is blind")
        finally:
            pb_free(tok)
    finally:
        drop_dir(directory)


def test_encode_batch_nul() raises:
    var directory = scratch_dir(String("tok-nul-batch"))
    try:
        var tok = _tokenizer(directory)
        try:
            var texts = _texts()
            var wants = _wants()
            var kw = Kw()
            kw.put_texts("texts", texts)
            kw.put_bool("add_special_tokens", False)
            var fields = call0(tok, String("encode_batch"), kw)
            var flat: List[Int] = [0, 256, 256, 0, 256, 256, 0, 256]
            var counts: List[Int] = [2, 3, 2, 1]
            _require_ids(_ints(_field(fields, String("ids"))), flat, "encode_batch's ids")
            _require_ids(_ints(_field(fields, String("counts"))), counts, "encode_batch's counts")
            # the batch equals the single calls, text for text
            var singles = List[Int]()
            for k in range(len(texts)):  # small-loop(the four texts)
                var one = _encode(tok, texts[k])
                require(len(one) == counts[k], "encode of text " + String(k) + " gives another count than the batch")
                for i in range(len(one)):  # small-loop(a few ids)
                    singles.append(one[i])
            _require_ids(singles, flat, "the single calls, back to back")
            _ = len(wants)
            # the same batch through the Mojo API's typed method: `texts` its first argument, a List[String] (it had
            # no `texts` before the schema stated a list's items: encode_batch could not be called from Mojo)
            var keys: List[String] = [String("path"), String("device")]
            var values: List[SchemaValue] = [named_text(directory), named_text(String("cpu"))]
            var typed = Tokenizer.from_pretrained(keys^, values^)
            var answer = typed.encode_batch(texts, add_special_tokens=Optional[Bool](False))
            _require_ids(answer.ints(String("ids")), flat, "the typed encode_batch's ids")
            _require_ids(answer.ints(String("counts")), counts, "the typed encode_batch's counts")
        finally:
            pb_free(tok)
    finally:
        drop_dir(directory)


def test_decode_empty_and_hole() raises:
    var directory = scratch_dir(String("tok-nul-decode"))
    try:
        var tok = _tokenizer(directory)  # (loads: the "" entry is a hole, not a refusal)
        try:
            var hole: List[Int] = [97, 257, 98]
            var got = _with_array(tok, String("decode"), i64_bytes(hole), MEMBER_I64, 3, String("text"))
            var ab: List[UInt8] = [97, 98]
            require(same_bytes(got, ab), "decode of 97 257 98 is not 'ab' (the empty spelling renders nothing)")
            var alone: List[Int] = [257]
            var none = _with_array(tok, String("decode"), i64_bytes(alone), MEMBER_I64, 1, String("text"))
            require(len(none) == 0, "decode of 257 alone is not the empty text")
            var with_nul: List[Int] = [256, 0, 256]
            var back = _with_array(tok, String("decode"), i64_bytes(with_nul), MEMBER_I64, 3, String("text"))
            var want_back: List[UInt8] = [104, 101, 0, 104, 101]
            require(same_bytes(back, want_back), "decode of 256 0 256 is not 'he' NUL 'he' (a NUL in the middle)")
            var at_end: List[Int] = [256, 0]
            var back_end = _with_array(tok, String("decode"), i64_bytes(at_end), MEMBER_I64, 2, String("text"))
            var want_end: List[UInt8] = [104, 101, 0]
            require(same_bytes(back_end, want_end), "decode of 256 0 is not 'he' NUL (a NUL at the end)")
            # decode_bytes of the same ids: the bytes alike (no TEXT reading in between)
            var raw_mid = _with_array(tok, String("decode_bytes"), i64_bytes(with_nul), MEMBER_I64, 3, String("data"))
            require(same_bytes(raw_mid, want_back), "decode_bytes of 256 0 256 is not 'he' NUL 'he'")
            # no ids: an empty int64 array, and an empty float64 one (8 bytes held so the array is given, not absent)
            var empty_i64 = _with_array(tok, String("decode"), i64_bytes(List[Int]()), MEMBER_I64, 0, String("text"))
            require(len(empty_i64) == 0, "decode of no ids (int64) is not the empty text")
            var f64_none = List[UInt8](length=8, fill=UInt8(0))
            var empty_f64 = _with_array(tok, String("decode"), f64_none, MEMBER_F64, 0, String("text"))
            require(len(empty_f64) == 0, "decode of no ids (an empty float64 array) is not the empty text")
            var bytes_f64 = _with_array(tok, String("decode_bytes"), f64_none, MEMBER_F64, 0, String("data"))
            require(len(bytes_f64) == 0, "decode_bytes of an empty float64 array is not empty")
        finally:
            pb_free(tok)
    finally:
        drop_dir(directory)


def test_decode_batch_empty() raises:
    var directory = scratch_dir(String("tok-nul-dbatch"))
    try:
        var tok = _tokenizer(directory)
        try:
            # [[256], [], [97, 0, 98]] as Python sends a list of lists of ints: a TREE list of lists of INT leaves
            var t = TreeValue()
            t.list(3)
            t.list(1)
            t.integer(256)
            t.list(0)
            t.list(3)
            t.integer(97)
            t.integer(0)
            t.integer(98)
            var kw = Kw()
            kw.put_value("batch", t.value())
            var fields = call0(tok, String("decode_batch"), kw)
            var want: List[UInt8] = [104, 101, 97, 0, 98]
            require(same_bytes(_field(fields, String("data")).data, want),
                    "decode_batch's data is not 'he' + '' + 'a' NUL 'b'")
            var lengths: List[Int] = [2, 0, 3]
            _require_ids(_ints(_field(fields, String("lengths"))), lengths, "decode_batch's lengths")
        finally:
            pb_free(tok)
    finally:
        drop_dir(directory)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
