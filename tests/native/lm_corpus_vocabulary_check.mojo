# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""lm_corpus.require_vocabulary AND lm_corpus.tokenizer_for CALLED BY THEIR PUBLIC NAMES (2026-12-16), through
mojolearn_function_call (mojo_api/functions.mojo `function_call`), with answers that succeed. Before, they had refusal
cases only (capi/tests/function_conformance_lm1.json) and one verify test each over a byte tokenizer.

The vocabulary is trained here: BpeVocabularyTrainer(vocab_size=260).train(["abab abab", "ab"]) gives a
TrainedBpeVocabulary; its tokenizer() is a BpeTokenizer whose `identity` (schema, sha256 of the canonical rank text,
n_ranks, n_vocab, endoftext_id) is the record every model below names, as a checkpoint names it ({"vocabulary": ...},
or nested in {"data_schedule": {...}}). A second vocabulary is the 256 single bytes: BpeTokenizer.from_token_bytes, and
the same table written by hand as GPT-2's pair (encoder.json: each byte spelled by GPT-2's bytes_to_unicode as a
\\uXXXX escape, at the id of its byte, <|endoftext|> at 256; vocab.bpe: the version line and no merges).

  require_vocabulary(model, tokenizer): the tokenizer's own handle when the record names its identity (top level and
    nested); refused naming "vocabulary mismatch" for the other vocabulary's record, and when the nested data_schedule
    names another vocabulary than the top level (the nested one is read first); refused "carries no vocabulary
    identity" for a record without one
  tokenizer_for(model, vocabulary) for each form of vocabulary: a TrainedBpeVocabulary (a NEW tokenizer, identity
    the record's), a BpeTokenizer (the same handle), a rank file written by write_ranks (NEW, the same identity), the
    (encoder.json, vocab.bpe) pair (NEW, the byte tokenizer's identity: the pair is the same table); the pair against
    the trained record is refused "vocabulary mismatch"; a rank file that does not exist is refused

Not here: `model` given as a byte-LM trainer STATE (its stored data_schedule carries no vocabulary: the refusal is the
one above); it needs a trained byte LM (tests/native/release_byte_lm.mojo makes one at the release tier).
Light: a 260-id vocabulary, 256-entry files in a scratch directory the check removes; serial calls (one call at a time
per process).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, pb_new, pb_free
from native.parity_c_common import Block, put_handle, kw_int, kw_text
from native.parity_c_common2 import (
    method_call, state_of, view_of, utf8_bytes, i64_bytes, attr_text, bytes_value, byte_tokens,
)
from native.parity_a_files import scratch_dir, drop_dir, write_text
from native.parity_a_public import has
from mojo_api.values import MemberMatrix
from mojo_api.capi_extern import MEMBER_U8, MEMBER_I64
from mojo_api.functions import function_id, function_call, FunctionArray


def _train() raises -> Int:
    """The TrainedBpeVocabulary of BpeVocabularyTrainer(vocab_size=260).train(["abab abab", "ab"])."""
    var trainer = pb_new(String("BpeVocabularyTrainer"), kw_int("vocab_size", 260))
    try:
        var docs: List[String] = ["abab abab", "ab"]
        var data = List[UInt8]()
        var lengths = List[Int]()
        for k in range(2):  # small-loop(2 documents)
            var b = utf8_bytes(docs[k])
            for j in range(len(b)):  # small-loop(a document's bytes)
                data.append(b[j])
            lengths.append(len(b))
        var yb = i64_bytes(lengths)
        var block = Block()
        var made = method_call(trainer, String("train"), view_of(data, MEMBER_U8, 1, len(data)),
                               view_of(yb, MEMBER_I64, 2, 1), Kw(), block, True)
        _ = len(data)
        _ = len(yb)
        return state_of(made)
    finally:
        pb_free(trainer)


def _tokenizer_of(trained: Int) raises -> Int:
    """TrainedBpeVocabulary.tokenizer(): a NEW BpeTokenizer."""
    var block = Block()
    return state_of(method_call(trained, String("tokenizer"), MemberMatrix(), MemberMatrix(), Kw(), block, True))


def _byte_tokenizer() raises -> Int:
    var kw = Kw()
    kw.keys.append("tokens")
    kw.values.append(bytes_value(byte_tokens()))
    return pb_new(String("BpeTokenizer.from_token_bytes"), kw)


def _hex4(v: Int) -> String:
    var digits = String("0123456789abcdef")
    var out = String("")
    for shift in range(3, -1, -1):  # small-loop(four hex digits)
        var n = (v >> (4 * shift)) & 15
        out += String(digits[byte=n:n + 1])
    return out^


def _encoder_json() -> String:
    """GPT-2's encoder.json of the 256 single bytes: byte b spelled as bytes_to_unicode spells it (b itself for
    '!'..'~', 0xA1..0xAC and 0xAE..0xFF, else 256 + its rank among the others), at id b; <|endoftext|> at 256."""
    var text = String("{")
    var n = 0
    for b in range(256):  # small-loop(256 bytes)
        var printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255)
        var cp = b
        if not printable:
            cp = 256 + n
            n += 1
        text += String('"\\u') + _hex4(cp) + '": ' + String(b) + ", "
    text += String('"<|endoftext|>": 256}')
    return text^


def _call(path: String, kw: Kw) raises -> Int:
    """The function's tokenizer output: a state handle (the given one, or a NEW one the check frees)."""
    var no_arrays = List[FunctionArray]()  # (function_call borrows its arrays `mut`: a named list)
    var out = function_call(function_id(path), kw.keys, kw.values, List[String](), no_arrays)
    return out.handle(String("tokenizer"))


def _refusal(path: String, kw: Kw) -> String:
    try:
        var h = _call(path, kw)
        pb_free(h)
    except error:
        return String(error)
    return String("")


def _require_kw(model: String, tokenizer: Int) -> Kw:
    var kw = kw_text("model", model)
    put_handle(kw, String("tokenizer"), tokenizer)
    return kw^


def _for_kw(model: String) -> Kw:
    return kw_text("model", model)


def test_require_vocabulary_and_tokenizer_for() raises:
    var d = scratch_dir(String("lm-corpus-vocab"))
    var trained = 0
    var tok = 0
    var bytes_tok = 0
    try:
        trained = _train()
        tok = _tokenizer_of(trained)
        bytes_tok = _byte_tokenizer()
        var id_t = attr_text(tok, String("identity"))
        var id_b = attr_text(bytes_tok, String("identity"))
        require(has(id_t, '"sha256"') and id_t != id_b, "the two vocabularies' identities: " + id_t + " | " + id_b)
        var model_t = String('{"vocabulary": ') + id_t + "}"
        var model_b = String('{"vocabulary": ') + id_b + "}"
        var nested_t = String('{"data_schedule": {"vocabulary": ') + id_t + "}}"
        # require_vocabulary: the caller's own handle, top level and nested
        require(_call(String("lm_corpus.require_vocabulary"), _require_kw(model_t, tok)) == tok,
                "require_vocabulary did not answer the tokenizer it was given")
        require(_call(String("lm_corpus.require_vocabulary"), _require_kw(nested_t, tok)) == tok,
                "require_vocabulary of a nested data_schedule record did not answer the tokenizer")
        require(has(_refusal(String("lm_corpus.require_vocabulary"), _require_kw(model_b, tok)), "vocabulary mismatch"),
                "the byte vocabulary's record was accepted for the trained tokenizer")
        var both = String('{"data_schedule": {"vocabulary": ') + id_b + '}, "vocabulary": ' + id_t + "}"
        require(has(_refusal(String("lm_corpus.require_vocabulary"), _require_kw(both, tok)), "vocabulary mismatch"),
                "the nested data_schedule was not read before the top level")
        require(has(_refusal(String("lm_corpus.require_vocabulary"), _require_kw(String('{"note": 1}'), tok)),
                    "carries no vocabulary identity"), "a record without a vocabulary was accepted")
        # tokenizer_for: a TrainedBpeVocabulary gives a NEW tokenizer of the record's identity
        var kt = _for_kw(model_t)
        put_handle(kt, String("vocabulary"), trained)
        var made = _call(String("lm_corpus.tokenizer_for"), kt)
        require(made != trained and made != tok, "tokenizer_for(TrainedBpeVocabulary) made no new tokenizer")
        var id_made = attr_text(made, String("identity"))
        pb_free(made)
        require(id_made == id_t, "tokenizer_for(TrainedBpeVocabulary)'s identity is not the record's")
        # a BpeTokenizer: the same handle
        var kk = _for_kw(model_t)
        put_handle(kk, String("vocabulary"), tok)
        require(_call(String("lm_corpus.tokenizer_for"), kk) == tok, "tokenizer_for(BpeTokenizer) is not the same one")
        # a rank file
        var ranks = d + "/ranks.tiktoken"
        var block = Block()
        _ = method_call(trained, String("write_ranks"), MemberMatrix(), MemberMatrix(), kw_text("path", ranks), block,
                        False)
        var kr = _for_kw(model_t)
        kr.put_text("vocabulary", ranks)
        var from_file = _call(String("lm_corpus.tokenizer_for"), kr)
        var id_file = attr_text(from_file, String("identity"))
        pb_free(from_file)
        require(id_file == id_t, "tokenizer_for(rank file)'s identity is not the record's")
        # GPT-2's pair: the byte table
        var enc = d + "/encoder.json"
        var bpe = d + "/vocab.bpe"
        write_text(enc, _encoder_json())
        write_text(bpe, String("#version: 0.2\n"))
        var pair: List[String] = [enc, bpe]
        var kp = _for_kw(model_b)
        kp.put_texts("vocabulary", pair)
        var from_pair = _call(String("lm_corpus.tokenizer_for"), kp)
        var id_pair = attr_text(from_pair, String("identity"))
        pb_free(from_pair)
        require(id_pair == id_b, "tokenizer_for((encoder.json, vocab.bpe))'s identity is not the byte table's: " + id_pair)
        var kq = _for_kw(model_t)
        kq.put_texts("vocabulary", pair)
        require(has(_refusal(String("lm_corpus.tokenizer_for"), kq), "vocabulary mismatch"),
                "the byte pair was accepted for the trained record")
        var kn = _for_kw(model_t)
        kn.put_text("vocabulary", d + "/absent.tiktoken")
        require(_refusal(String("lm_corpus.tokenizer_for"), kn).byte_length() > 0, "a missing rank file was accepted")
    finally:
        if bytes_tok != 0:
            pb_free(bytes_tok)
        if tok != 0:
            pb_free(tok)
        if trained != 0:
            pb_free(trained)
        drop_dir(d)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
