# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A tokenizer pipeline's device form (tokenizer/wordpiece_route.mojo, tokenizer/gpu/wordpiece_gpu.mojo) against
the same pipeline on the host's cores (tokenizer/pipeline.mojo `pipeline_encode`, `pipeline_decode`), id for id and
byte for byte, on a GPU column.

The files: a BERT form (BertNormalizer, BertPreTokenizer, WordPiece with ## and an [UNK], the WordPiece decoder with
clean-up, [CLS] / [SEP] added tokens not normalized); the Punctuation step alone in each of its five behaviors with no
decoder (the spellings joined); Sequence[WhitespaceSplit, Punctuation Contiguous, Whitespace] (a composition no
published file uses) with a two-character limit, an empty prefix and the WordPiece decoder without clean-up; and a
vocabulary without its unk token, refused by both. The texts: words, runs of punctuation, CJK, accents, white space of
every kind, Join_Control between letters, an added token at the start, the end and inside a word, a word over the
limit, the empty text, and, through encode_bytes, bytes that start no character. Decode: the ids each text gave plus
an id with no spelling (skipped) and, alone, a negative id (refused by both in the same words).
"""
from std.collections.string import chr
from std.testing import TestSuite, assert_equal, assert_true

from core.native_json_value import JsonDoc, json_parse
from tokenizer.encoding import string_bytes
from tokenizer.pipeline import pipeline_encode, pipeline_decode
from tokenizer.wordpiece_route import wordpiece_route_encode, wordpiece_route_decode, wordpiece_route_decodes
from transformer.hf_tokenizer_core import HfTokenizer, hf_tok_pipeline_from_json, hf_tok_release


def _vocab() -> String:
    return (
        String("{\"[UNK]\":0,\"[CLS]\":1,\"[SEP]\":2,\"un\":3,\"##aff\":4,\"##able\":5,\"a\":6,\"##b\":7,\",\":8,")
        + "\"!\":9,\".\":10,\"..\":11,\"hello\":12,\"##s\":13,\"x\":14,\"##x\":15,\"\\u4e2d\":16,\"e\":17,\"##e\":18,"
        + "\"'\":19,\"t\":20,\"don\":21,\"##'\":22,\"b\":23,\"ab\":24}"
    )


def _file(normalizer: String, pre: String, decoder: String, model_extra: String, vocab: String) -> String:
    return (
        String("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[")
        + "{\"id\":1,\"content\":\"[CLS]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
        + "\"normalized\":false,\"special\":true},"
        + "{\"id\":2,\"content\":\"[SEP]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,"
        + "\"normalized\":false,\"special\":true}],"
        + "\"normalizer\":" + normalizer + ",\"pre_tokenizer\":" + pre + ",\"post_processor\":null,\"decoder\":" + decoder
        + ",\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\"," + model_extra + ",\"vocab\":" + vocab + "}}"
    )


def _load(text: String) raises -> HfTokenizer:
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(text))
    var t = hf_tok_pipeline_from_json(doc, root, String("wordpiece-gpu-identity"))
    if not t.pipe:
        raise Error("the file does not run on the pipeline")
    assert_true(t.pipe_gpu != 0, "the file has its device form on a GPU column")
    return t^


def _texts() -> List[List[UInt8]]:
    var han = chr(0x4E2D)
    var texts: List[String] = [
        String("unaffable, ab!  hello..s x"),
        String("[CLS]unaffable[SEP] a[SEP]b [CLS]"),
        "H" + chr(0xE9) + "llo\tW" + chr(0xD6) + "RLD\x00" + chr(0x200B) + han + "!..!.,'t don't",
        "xxxxxxxxxxxxxxxx ab" + chr(0x3000) + "ab" + chr(0xA0) + "ab" + chr(0x2003) + "ab\nab",
        "e" + chr(0x301) + " " + chr(0xE9) + " " + han + han + " a" + chr(0x200D) + "b a" + chr(0x200C) + "b",
        String("a..b a. .b ..a b.. a , b"),
        String("   "),
        String(""),
    ]
    var found = List[List[UInt8]]()
    for i in range(len(texts)):
        found.append(string_bytes(texts[i]))
    return found^


def _same_ids(host: List[Int], dev: List[Int], what: String) raises:
    assert_equal(len(dev), len(host), "id count, " + what)
    for i in range(len(host)):
        assert_equal(dev[i], host[i], "id " + String(i) + ", " + what)


def _same_bytes(host: List[UInt8], dev: List[UInt8], what: String) raises:
    assert_equal(len(dev), len(host), "decoded bytes, " + what)
    for i in range(len(host)):
        assert_equal(Int(dev[i]), Int(host[i]), "decoded byte " + String(i) + ", " + what)


def _check_file(text: String, label: String) raises:
    var t = _load(text)
    ref p = t.pipe.value()
    var texts = _texts()
    var bad: List[UInt8] = [0x61, 0xFF, 0x20, 0x80, 0x80, 0x62, 0x2E, 0xC3, 0x20, 0xE4, 0xB8, 0x2C]
    texts.append(bad^)
    for k in range(len(texts)):
        var is_text = k + 1 < len(texts)  # the last one through encode_bytes
        var what = label + ", text " + String(k)
        var host = pipeline_encode(p, texts[k], is_text, True)
        var dev = wordpiece_route_encode(t.pipe_gpu, p, texts[k], is_text, True)
        _same_ids(host, dev, what)
        if wordpiece_route_decodes(t.pipe_gpu):
            var ids = host.copy()
            ids.append(9999)  # no spelling: skipped by both
            _same_bytes(pipeline_decode(p, ids), wordpiece_route_decode(t.pipe_gpu, ids), what)
    if wordpiece_route_decodes(t.pipe_gpu):
        var negative: List[Int] = [3, 4, -7, 5]
        var host_said = String()
        var dev_said = String()
        try:
            _ = pipeline_decode(p, negative)
        except e:
            host_said = String(e)
        try:
            _ = wordpiece_route_decode(t.pipe_gpu, negative)
        except e:
            dev_said = String(e)
        assert_true(host_said.byte_length() > 0, "the host refuses a negative id, " + label)
        assert_equal(dev_said, host_said, "the device refuses a negative id in the host's words, " + label)
    hf_tok_release(t)


def test_bert_form_matches_the_host() raises:
    var file = _file(
        String("{\"type\":\"BertNormalizer\",\"clean_text\":true,\"handle_chinese_chars\":true,\"strip_accents\":null,")
        + "\"lowercase\":true}",
        String("{\"type\":\"BertPreTokenizer\"}"), String("{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true}"),
        String("\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100"), _vocab(),
    )
    _check_file(file, "BERT form")


def test_every_punctuation_behavior_matches_the_host() raises:
    var behaviors: List[String] = ["Removed", "Isolated", "MergedWithPrevious", "MergedWithNext", "Contiguous"]
    for b in range(len(behaviors)):
        var file = _file(String("null"), "{\"type\":\"Punctuation\",\"behavior\":\"" + behaviors[b] + "\"}",
                         String("null"), String("\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100"),
                         _vocab())
        _check_file(file, "Punctuation " + behaviors[b])


def test_a_composition_matches_the_host() raises:
    var file = _file(
        String("null"),
        String("{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"WhitespaceSplit\"},")
        + "{\"type\":\"Punctuation\",\"behavior\":\"Contiguous\"},{\"type\":\"Whitespace\"}]}",
        String("{\"type\":\"WordPiece\",\"prefix\":\"\",\"cleanup\":false}"),
        String("\"continuing_subword_prefix\":\"\",\"max_input_chars_per_word\":2"), _vocab(),
    )
    _check_file(file, "Sequence[WhitespaceSplit, Punctuation Contiguous, Whitespace]")


def test_a_missing_unk_token_is_refused_by_both() raises:
    var vocab = _vocab().replace("\"[UNK]\":0,", "\"zz\":0,")
    var t = _load(_file(String("null"), String("{\"type\":\"WhitespaceSplit\"}"), String("null"),
                        String("\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100"), vocab))
    ref p = t.pipe.value()
    var text = string_bytes(String("un qq"))
    var host_said = String()
    var dev_said = String()
    try:
        _ = pipeline_encode(p, text, True, True)
    except e:
        host_said = String(e)
    try:
        _ = wordpiece_route_encode(t.pipe_gpu, p, text, True, True)
    except e:
        dev_said = String(e)
    assert_true(host_said.byte_length() > 0, "the host refuses a piece that needs the absent unk token")
    assert_equal(dev_said, host_said, "the device refuses it in the host's words")
    hf_tok_release(t)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
