# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A tokenizer.json's `normalizer`, `pre_tokenizer`, `decoder` and `model`
objects read into the pipeline's steps (tokenizer/step_types.mojo). A
`Sequence`, at any depth, is its steps in order. An option the file leaves
out takes the format's default; a kind or an option value the format does not
have is refused by its name. Read once per load.

"""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
    json_count, json_item, json_member, json_number_int,
)
from tokenizer.impl.regex import regex_compile
from tokenizer.impl.unicode_steps import StepTables
from tokenizer.metaspace import metaspace_from_json
from tokenizer.nmt_accents import strip_accents_marks
from tokenizer.precompiled import precompiled_from_json
from tokenizer.step_types import *
from tokenizer.token_model import (
    SpellingTable, TokenModel, MODEL_BPE, MODEL_WORDPIECE, MODEL_UNIGRAM, MODEL_WORDLEVEL, UNK_NONE, UNK_ABSENT,
)
from tokenizer.bpe_model import bpe_model
from tokenizer.unigram import unigram_from_json
from tokenizer.text_normalize import bert_normalizer_from_json
from tokenizer.split_pretokenize import class_split_from_json
from tokenizer.wordpiece import wordpiece_model
from tokenizer.wordpiece_decoder import wordpiece_decoder_from_json


comptime BYTE_LEVEL_PATTERN = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
"""What a ByteLevel step with use_regex cuts at."""


def step_member(doc: JsonDoc, node: Int, key: String) -> Int:
    """The member's node; -1 when absent or null, or `node` is no object."""
    if node < 0 or doc.kind[node] != JSON_OBJECT:
        return -1
    var v = json_member(doc, node, key)
    if v >= 0 and doc.kind[v] == JSON_NULL:
        return -1
    return v


def step_flag(doc: JsonDoc, node: Int, key: String, default: Bool) raises -> Bool:
    var v = step_member(doc, node, key)
    if v < 0:
        return default
    if doc.kind[v] != JSON_TRUE and doc.kind[v] != JSON_FALSE:
        raise Error("tokenizer: " + step_name(doc, node) + " " + key + " is not a boolean")
    return doc.kind[v] == JSON_TRUE


def step_int(doc: JsonDoc, node: Int, key: String, default: Int) raises -> Int:
    var v = step_member(doc, node, key)
    if v < 0:
        return default
    if doc.kind[v] != JSON_NUMBER:
        raise Error("tokenizer: " + step_name(doc, node) + " " + key + " is not a number")
    return json_number_int(doc, v)


def step_text(doc: JsonDoc, node: Int, key: String, default: String) raises -> List[UInt8]:
    """The string member's UTF-8 bytes."""
    var v = step_member(doc, node, key)
    if v >= 0 and doc.kind[v] != JSON_STRING:
        raise Error("tokenizer: " + step_name(doc, node) + " " + key + " is not a string")
    if v < 0:
        return List[UInt8](default.as_bytes())
    return List[UInt8](doc.text[v].as_bytes())


def step_name(doc: JsonDoc, node: Int) -> String:
    """The step's `type`, "null" when it has none."""
    var t = step_member(doc, node, String("type"))
    if t < 0 or doc.kind[t] != JSON_STRING:
        return String("null")
    return doc.text[t].copy()


def step_behavior(doc: JsonDoc, node: Int, default: String) raises -> Int:
    """A split's `behavior` (SPLIT_*)."""
    var v = step_member(doc, node, String("behavior"))
    var name = default.copy()
    if v >= 0:
        name = doc.text[v].copy()
    if name == "Removed":
        return SPLIT_REMOVED
    if name == "Isolated":
        return SPLIT_ISOLATED
    if name == "MergedWithPrevious":
        return SPLIT_MERGED_WITH_PREVIOUS
    if name == "MergedWithNext":
        return SPLIT_MERGED_WITH_NEXT
    if name == "Contiguous":
        return SPLIT_CONTIGUOUS
    raise Error("tokenizer: " + step_name(doc, node) + " behavior " + name + " is not one of the format's")


def _step_pattern(doc: JsonDoc, node: Int, mut tables: StepTables, mut step: TextStep) raises:
    """A `pattern`: {"String": text} or {"Regex": expression}."""
    var p = step_member(doc, node, String("pattern"))
    var plain = step_member(doc, p, String("String"))
    var regex = step_member(doc, p, String("Regex"))
    if plain >= 0 and doc.kind[plain] == JSON_STRING:
        step.text = List[UInt8](doc.text[plain].as_bytes())
        if len(step.text) == 0:
            step.regex = regex_compile(String(""), tables)  # it matches nothing, everywhere
        return
    if regex < 0 or doc.kind[regex] != JSON_STRING:
        raise Error("tokenizer: " + step_name(doc, node) + " pattern is neither a String nor a Regex")
    step.regex = regex_compile(doc.text[regex], tables)


def _sequence(doc: JsonDoc, node: Int, key: String) raises -> Int:
    var steps = step_member(doc, node, key)
    if steps < 0 or doc.kind[steps] != JSON_ARRAY:
        raise Error("tokenizer: Sequence has no list of " + key)
    return steps


def normalizer_from_json(doc: JsonDoc, node: Int, mut tables: StepTables, mut steps: List[TextStep]) raises:
    """The normalizer object's steps appended to `steps`; null adds none."""
    if node < 0 or doc.kind[node] == JSON_NULL:
        return
    var kind = step_name(doc, node)
    if kind == "Sequence":
        var items = _sequence(doc, node, String("normalizers"))
        for i in range(json_count(doc, items)):  # small-loop(the file's steps)
            normalizer_from_json(doc, json_item(doc, items, i), tables, steps)
        return
    if kind == "NFC" or kind == "NFD" or kind == "NFKC" or kind == "NFKD":
        var code = NORM_NFC if kind == "NFC" else NORM_NFD if kind == "NFD" else NORM_NFKC if kind == "NFKC" else NORM_NFKD
        tables.need_forms()
        if code == NORM_NFKC or code == NORM_NFKD:
            tables.need_characters()
        steps.append(TextStep(code))
    elif kind == "Lowercase":
        tables.need_characters()
        steps.append(TextStep(NORM_LOWERCASE))
    elif kind == "Strip":
        var step = TextStep(NORM_STRIP)
        step.flag_a = step_flag(doc, node, String("strip_left"), True)
        step.flag_b = step_flag(doc, node, String("strip_right"), True)
        steps.append(step^)
    elif kind == "Prepend":
        var step = TextStep(NORM_PREPEND)
        step.content = step_text(doc, node, String("prepend"), String(""))
        steps.append(step^)
    elif kind == "Replace":
        var step = TextStep(NORM_REPLACE)
        _step_pattern(doc, node, tables, step)
        step.content = step_text(doc, node, String("content"), String(""))
        steps.append(step^)
    elif kind == "ByteLevel":
        steps.append(TextStep(NORM_BYTE_LEVEL))
    elif kind == "BertNormalizer":
        steps.append(bert_normalizer_from_json(doc, node, tables))
    elif kind == "StripAccents":
        var step = TextStep(NORM_STRIP_ACCENTS)
        step.marks = strip_accents_marks()
        steps.append(step^)
    elif kind == "Nmt":
        steps.append(TextStep(NORM_NMT))
    elif kind == "Precompiled":
        var step = TextStep(NORM_PRECOMPILED)
        step.precompiled = precompiled_from_json(doc, node)
        steps.append(step^)
    else:
        raise Error("tokenizer: normalizer " + kind + " is not a step of the format")


def pre_from_json(doc: JsonDoc, node: Int, mut tables: StepTables, mut steps: List[TextStep]) raises:
    """The pre_tokenizer object's steps appended to `steps`; null adds none."""
    if node < 0 or doc.kind[node] == JSON_NULL:
        return
    var kind = step_name(doc, node)
    if kind == "Sequence":
        var items = _sequence(doc, node, String("pretokenizers"))
        for i in range(json_count(doc, items)):  # small-loop(the file's steps)
            pre_from_json(doc, json_item(doc, items, i), tables, steps)
        return
    if kind == "ByteLevel":
        var step = TextStep(PRE_BYTE_LEVEL)
        step.flag_a = step_flag(doc, node, String("add_prefix_space"), False)
        step.flag_b = step_flag(doc, node, String("use_regex"), True)
        if step.flag_b:
            step.regex = regex_compile(String(BYTE_LEVEL_PATTERN), tables)
        steps.append(step^)
    elif kind == "Split":
        var step = TextStep(PRE_SPLIT)
        _step_pattern(doc, node, tables, step)
        step.behavior = step_behavior(doc, node, String("Isolated"))
        step.flag_a = step_flag(doc, node, String("invert"), False)
        steps.append(step^)
    elif kind == "Digits":
        tables.need_characters()
        var step = TextStep(PRE_DIGITS)
        step.flag_a = step_flag(doc, node, String("individual_digits"), False)
        steps.append(step^)
    elif kind == "CharDelimiterSplit":
        var step = TextStep(PRE_DELIMITER)
        step.text = step_text(doc, node, String("delimiter"), String(""))
        if len(step.text) == 0:
            raise Error("tokenizer: CharDelimiterSplit has no delimiter")
        steps.append(step^)
    elif kind == "Metaspace":
        var step = TextStep(PRE_METASPACE)
        step.metaspace = metaspace_from_json(doc, node)
        steps.append(step^)
    elif kind == "UnicodeScripts":
        steps.append(TextStep(PRE_SCRIPTS))  # the library's own script table (tokenizer/pre_steps.mojo)
    elif kind == "FixedLength":
        var step = TextStep(PRE_FIXED_LENGTH)
        step.number = step_int(doc, node, String("length"), 5)
        if step.number < 1:
            raise Error("tokenizer: FixedLength length must be at least 1")
        steps.append(step^)
    elif kind == "BertPreTokenizer":
        steps.append(class_split_from_json(doc, node, PRE_BERT, tables))
    elif kind == "Whitespace":
        steps.append(class_split_from_json(doc, node, PRE_WHITESPACE, tables))
    elif kind == "WhitespaceSplit":
        steps.append(class_split_from_json(doc, node, PRE_WHITESPACE_SPLIT, tables))
    elif kind == "Punctuation":
        steps.append(class_split_from_json(doc, node, PRE_PUNCTUATION, tables))
    else:
        raise Error("tokenizer: pre_tokenizer " + kind + " is not a step of the format")


def decoder_from_json(doc: JsonDoc, node: Int, mut tables: StepTables, mut steps: List[TextStep]) raises:
    """The decoder object's steps appended to `steps`; null adds none."""
    if node < 0 or doc.kind[node] == JSON_NULL:
        return
    var kind = step_name(doc, node)
    if kind == "Sequence":
        var items = _sequence(doc, node, String("decoders"))
        for i in range(json_count(doc, items)):  # small-loop(the file's steps)
            decoder_from_json(doc, json_item(doc, items, i), tables, steps)
        return
    if kind == "ByteLevel":
        steps.append(TextStep(DEC_BYTE_LEVEL))
    elif kind == "Replace":
        var step = TextStep(DEC_REPLACE)
        _step_pattern(doc, node, tables, step)
        step.content = step_text(doc, node, String("content"), String(""))
        steps.append(step^)
    elif kind == "ByteFallback":
        steps.append(TextStep(DEC_BYTE_FALLBACK))
    elif kind == "Fuse":
        steps.append(TextStep(DEC_FUSE))
    elif kind == "Strip":
        var step = TextStep(DEC_STRIP)
        step.text = step_text(doc, node, String("content"), String(" "))
        step.number = step_int(doc, node, String("start"), 0)
        step.number_b = step_int(doc, node, String("stop"), 0)
        steps.append(step^)
    elif kind == "Metaspace":
        var step = TextStep(DEC_METASPACE)
        step.metaspace = metaspace_from_json(doc, node)
        steps.append(step^)
    elif kind == "BPEDecoder":
        var step = TextStep(DEC_BPE)
        step.text = step_text(doc, node, String("suffix"), String("</w>"))
        steps.append(step^)
    elif kind == "CTC":
        var step = TextStep(DEC_CTC)
        step.text = step_text(doc, node, String("pad_token"), String("<pad>"))
        step.content = step_text(doc, node, String("word_delimiter_token"), String("|"))
        step.flag_a = step_flag(doc, node, String("cleanup"), True)
        steps.append(step^)
    elif kind == "WordPiece":
        steps.append(wordpiece_decoder_from_json(doc, node))
    else:
        raise Error("tokenizer: decoder " + kind + " is not a step of the format")


def model_kind(doc: JsonDoc, model: Int) raises -> Int:
    """MODEL_* from `model.type`; a file without it is read by its fields, as
    Hugging Face reads it: a merges list is BPE's, a vocabulary list is
    Unigram's, max_input_chars_per_word is WordPiece's, and what is left is
    WordLevel's."""
    var t = step_member(doc, model, String("type"))
    if t >= 0:
        var name = step_name(doc, model)
        if name == "BPE":
            return MODEL_BPE
        if name == "WordPiece":
            return MODEL_WORDPIECE
        if name == "Unigram":
            return MODEL_UNIGRAM
        if name == "WordLevel":
            return MODEL_WORDLEVEL
        raise Error("tokenizer: model.type " + name + " is not a model of the format")
    var vocab = step_member(doc, model, String("vocab"))
    if vocab < 0:
        raise Error("tokenizer: model has neither a type nor a vocab")
    if doc.kind[vocab] == JSON_ARRAY:
        return MODEL_UNIGRAM
    if step_member(doc, model, String("merges")) >= 0:
        return MODEL_BPE
    if (step_member(doc, model, String("max_input_chars_per_word")) >= 0
            and step_member(doc, model, String("continuing_subword_prefix")) >= 0
            and step_member(doc, model, String("unk_token")) >= 0):
        return MODEL_WORDPIECE  # the untagged order BPE, WordPiece, WordLevel, Unigram (models/mod.rs:100-133)
    return MODEL_WORDLEVEL


def model_vocab(doc: JsonDoc, model: Int, mut m: TokenModel) raises:
    """`{spelling: id}` into `m.vocab`; a spelling given twice keeps its last
    id."""
    var vocab = step_member(doc, model, String("vocab"))
    if vocab < 0 or doc.kind[vocab] != JSON_OBJECT:
        raise Error("tokenizer: model.vocab is not an object")
    var n = json_count(doc, vocab)
    m.vocab = SpellingTable(n)
    for k in range(n):  # driver-loop: over vocabulary entries (the model definition, read once)
        ref key = doc.names[vocab][k]
        var value = json_item(doc, vocab, k)
        if doc.kind[value] != JSON_NUMBER:
            raise Error("tokenizer: model.vocab entry " + String(k) + " has no integer id")
        var id = json_number_int(doc, value)
        if id < 0:
            raise Error("tokenizer: model.vocab entry " + String(k) + " has a negative id")
        m.vocab.add(key.as_bytes(), id)


def model_unk(doc: JsonDoc, model: Int, mut m: TokenModel) raises:
    """`unk_token` (a spelling) into `m.unk_id`."""
    var node = step_member(doc, model, String("unk_token"))
    if node < 0:
        m.unk_id = UNK_NONE
        return
    var id = m.vocab.find(doc.text[node].as_bytes())
    m.unk_id = id if id >= 0 else UNK_ABSENT


def model_from_json(doc: JsonDoc, model: Int) raises -> TokenModel:
    """The model object."""
    var m = TokenModel(model_kind(doc, model))
    if m.kind == MODEL_BPE:
        model_vocab(doc, model, m)
        model_unk(doc, model, m)
        bpe_model(doc, model, m)
    elif m.kind == MODEL_WORDLEVEL:
        if step_member(doc, model, String("unk_token")) < 0:
            # models/wordlevel/serialization.rs: unk_token is a required string ("missing field `unk_token`")
            raise Error("tokenizer: model WordLevel has no unk_token (the format requires it)")
        model_vocab(doc, model, m)
        model_unk(doc, model, m)
    elif m.kind == MODEL_WORDPIECE:
        model_vocab(doc, model, m)
        model_unk(doc, model, m)
        wordpiece_model(doc, model, m)
    else:
        _unigram_model(doc, model, m)
    return m^


def _unigram_model(doc: JsonDoc, model: Int, mut m: TokenModel) raises:
    """The Unigram model: its spellings into `m.vocab` (an id is a position of
    the file's list), its scores and trie into `m.unigram`."""
    var arena = List[UInt8]()
    var offset = List[Int]()
    var unigram = unigram_from_json(doc, model, arena, offset)
    var n = len(offset) - 1
    m.vocab = SpellingTable(n)
    for k in range(n):  # driver-loop: over vocabulary entries (the model definition, read once)
        m.vocab.add(Span(arena)[offset[k] : offset[k + 1]], k)
    m.unk_id = unigram.unk_id if unigram.unk_id >= 0 else UNK_NONE
    m.fuse_unk = True
    m.byte_fallback = unigram.byte_fallback
    m.unigram = unigram^
