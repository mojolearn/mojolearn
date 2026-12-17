# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The WordPiece model, the BertNormalizer, the character-class pre-tokenizers, the WordPiece decoder and the
post-processor with type ids, each against values worked out by hand from Hugging Face tokenizers 0.22.2's rules
(the module docstrings of tokenizer/wordpiece.mojo, text_normalize.mojo, split_pretokenize.mojo,
wordpiece_decoder.mojo, post_process.mojo say the rules). Whole files against the library's own answers are the
pipeline's fixture check and the release check of tests/custom_models/hf_tokenizers.json.

    unit 0  the model over a hand vocabulary {"[UNK]": 0, "un": 1, "##aff": 2, "##able": 3, "a": 4, "##a": 5,
            "aff": 6, "##ab": 7, "é": 8, "##é": 9}: "unaffable" -> 1 2 3 (the prefix spells every match after the
            first); "affab" -> 6 7; "xyz" -> 0 (nothing matches at the start); "unx" -> 0 (a later start fails: the
            whole piece is unk, the matches before dropped); "aéé" -> 4 9 9; "" -> nothing; with max_chars 4,
            "unaffable" -> 0; and on every piece the capped walk equals the format's loop
    unit 1  the model without "[UNK]" in the vocabulary: "xyz" is refused, "un" is served (1)
    unit 2  BertNormalizer: defaults (clean_text, CJK, strip null -> lowercase, lowercase) over
            "H\\u00e9llo\\tW\\u00d6RLD\\u0000\\u200b\\u4e2d!" -> "hello world \\u4e2d !"... worked: H->h, e-acute -> e (NFD,
            acute dropped), \\t -> space, O-umlaut -> o, U+0000 and U+200B (Cf) dropped, U+4E2D spaced; then
            "\\u0130" (I with dot) -> "i" (NFD I + U+0307, the mark dropped, lowercase); "\\u1e9e" (capital sharp s)
            -> "\\u00df"; strip_accents false keeps "\\u00e9"; and the ASCII body equals the general body on ASCII
            texts with controls and capitals under all sixteen option sets
    unit 3  pre-tokenizers: BertPreTokenizer "Hello, world!  a.b" -> Hello , world ! a . b; Whitespace
            "Hey there!! x_1 \\u00e9t\\u00e9" -> Hey there !! x_1 \\u00e9t\\u00e9; WhitespaceSplit "a  b\\tc" -> a b c;
            Punctuation over "a..b" in the five behaviors: Removed a b, Isolated a . . b, MergedWithPrevious a. . b,
            MergedWithNext a . .b, Contiguous a .. b
    unit 4  the WordPiece decoder over hello ##world , don ' t .: cleanup -> "helloworld, don ' t."; no cleanup ->
            "helloworld , don ' t ."; an empty prefix -> "hello##world,don't." without cleanup (no token gets a
            space: every token starts with the empty prefix)
    unit 5  post-processor: the template [CLS]:0 $A:0 [SEP]:0 / pair + $B:1 [SEP]:1 over a = 5 6, b = 7:
            101 5 6 102 (types 0 0 0 0), the pair 101 5 6 102 7 102 (0 0 0 0 1 1), without special tokens 5 6;
            Sequence[template [CLS] $A / $A $B:1, the same]: 901 5 with types 0 1 (the second template meets two
            sequences and takes its pair template); BertProcessing pair: 1 5 6 2 7 2 (0 0 0 0 1 1); RobertaProcessing
            pair: 1 5 6 2 2 7 2 (all 0), without special tokens 5 6 7 (all 0); BertProcessing pair without special
            tokens keeps the types 0 0 1; a file with truncation max_length 2 and padding to a multiple of 8 encodes
            1 2 3 4 with the template as 101 1 2 3 4 102 (neither is read)

PARALLEL PLAN: the six units are independent (each builds its own tables), run across the host cores with
`check_cases`.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from tokenizer.encoding import string_bytes
from tokenizer.impl.unicode_steps import StepTables
from tokenizer.post_process import (
    PostProcessor, PostStep, POST_TEMPLATE, POST_BERT, POST_ROBERTA, ITEM_A, ITEM_B, ITEM_SPECIAL, post_encode,
    post_processor_from_json,
)
from tokenizer.split_pretokenize import (
    bert_pre_tokenize, whitespace_pre, whitespace_split_pre, punctuation_pre, class_split_from_json,
)
from tokenizer.step_types import (
    TextStep, Pieces, TokenTexts, NORM_BERT, PRE_BERT, PRE_WHITESPACE, PRE_WHITESPACE_SPLIT, PRE_PUNCTUATION,
    DEC_WORDPIECE, SPLIT_REMOVED, SPLIT_ISOLATED, SPLIT_MERGED_WITH_PREVIOUS, SPLIT_MERGED_WITH_NEXT, SPLIT_CONTIGUOUS,
)
from tokenizer.text_normalize import bert_normalize, bert_normalize_general, bert_ascii, STRIP_ACCENTS_FOLLOW
from tokenizer.token_model import TokenModel, SpellingTable, MODEL_WORDPIECE, UNK_ABSENT
from tokenizer.wordpiece import wordpiece_append, wordpiece_append_format
from tokenizer.wordpiece_decoder import wordpiece_decode
from core.native_json_value import JsonDoc, json_add_object, json_add_int, json_add_string, json_put

comptime WORDPIECE_UNITS = 6


def _ids_text(ids: List[Int]) -> String:
    var s = String("[")
    for i in range(len(ids)):  # small-loop(a few ids)
        if i > 0:
            s += " "
        s += String(ids[i])
    return s + "]"


def _same(got: List[Int], want: List[Int], what: String) raises:
    var ok = len(got) == len(want)
    if ok:
        for i in range(len(got)):  # small-loop(a few ids)
            if got[i] != want[i]:
                ok = False
    require(ok, what + ": " + _ids_text(got) + ", expected " + _ids_text(want))


def _text_of(data: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(data)))


def _model(with_unk: Bool) -> TokenModel:
    var names: List[String] = [
        String("[UNK]"), String("un"), String("##aff"), String("##able"), String("a"), String("##a"),
        String("aff"), String("##ab"), String("é"), String("##é"),
    ]
    var m = TokenModel(MODEL_WORDPIECE)
    m.vocab = SpellingTable(len(names))
    for k in range(len(names)):  # small-loop(the hand vocabulary)
        if k == 0 and not with_unk:
            continue
        m.vocab.add(names[k].as_bytes(), k)
    m.unk_id = 0 if with_unk else UNK_ABSENT
    m.prefix = [35, 35]
    m.max_chars = 100
    return m^


def _wp(m: TokenModel, text: String) raises -> List[Int]:
    var ids = List[Int]()
    var b = string_bytes(text)
    wordpiece_append(m, Span(b), ids)
    var ref_ids = List[Int]()
    wordpiece_append_format(m, Span(b), ref_ids)
    _same(ids, ref_ids, "capped walk against the format's loop on '" + text + "'")
    return ids^


def _unit_model() raises:
    var m = _model(True)
    _same(_wp(m, "unaffable"), [1, 2, 3], "unaffable")
    _same(_wp(m, "affab"), [6, 7], "affab")
    _same(_wp(m, "xyz"), [0], "xyz")
    _same(_wp(m, "unx"), [0], "unx")
    _same(_wp(m, "aéé"), [4, 9, 9], "a e-acute e-acute")
    _same(_wp(m, ""), List[Int](), "the empty piece")
    m.max_chars = 4
    _same(_wp(m, "unaffable"), [0], "unaffable over max_chars 4")
    _same(_wp(m, "unaf"), [0], "unaf (4 characters, no match for f)")


def _unit_no_unk() raises:
    var m = _model(False)
    _same(_wp(m, "un"), [1], "un without an unk token")
    var refused = False
    try:
        _ = _wp(m, "xyz")
    except:
        refused = True
    require(refused, "a piece that needs the absent unk token is refused")


def _bert_step(clean: Bool, chinese: Bool, strip: Int, lower: Bool) -> TextStep:
    var s = TextStep(NORM_BERT)
    s.flag_a = clean
    s.flag_b = chinese
    s.number = strip
    s.flag_c = lower
    return s^


def _norm(step: TextStep, tables: StepTables, text: String) raises -> String:
    var dst = List[UInt8]()
    bert_normalize(step, tables, string_bytes(text), dst)
    return _text_of(dst)


def _unit_normalizer() raises:
    var tables = StepTables()
    tables.need_characters()
    tables.need_forms()
    var d = _bert_step(True, True, STRIP_ACCENTS_FOLLOW, True)
    var got = _norm(d, tables, "Héllo\tWÖRLD\x00​中!")
    require(got == "hello world 中 !", "BertNormalizer defaults: '" + got + "'")
    got = _norm(d, tables, "İ")
    require(got == "i", "I with dot above: '" + got + "'")
    got = _norm(d, tables, "ẞ")
    require(got == "ß", "capital sharp s: '" + got + "'")
    var keep = _bert_step(True, True, 0, True)
    got = _norm(keep, tables, "É")
    require(got == "é", "strip_accents false keeps the accent: '" + got + "'")
    var texts: List[String] = [String("Hello\tWORLD\r\n\x01\x7f!"), String("  A b\x0bC\x0c"), String("")]
    for t in range(len(texts)):  # small-loop(three ASCII texts)
        for o in range(16):  # small-loop(the sixteen option sets)
            var s = _bert_step((o & 1) != 0, (o & 2) != 0, STRIP_ACCENTS_FOLLOW if (o & 4) != 0 else 1, (o & 8) != 0)
            var fast = List[UInt8]()
            var slow = List[UInt8]()
            var b = string_bytes(texts[t])
            bert_ascii(s, Span(b), fast)
            bert_normalize_general(s, tables, Span(b), slow)
            require(_text_of(fast) == _text_of(slow),
                    "ASCII body against the general body, text " + String(t) + " options " + String(o))


def _pieces(p: Pieces) -> List[String]:
    var found = List[String]()
    for k in range(p.count()):  # small-loop(a few pieces)
        found.append(String(StringSlice(unsafe_from_utf8=Span(p.text)[p.starts[k] : p.end(k)])))
    return found^


def _same_pieces(got: List[String], want: List[String], what: String) raises:
    var ok = len(got) == len(want)
    var shown = String()
    for i in range(len(got)):  # small-loop(a few pieces)
        shown += "|" + got[i]
        if ok and got[i] != want[i]:
            ok = False
    require(ok, what + ": " + shown)


def _pre(step: TextStep, tables: StepTables, text: String) raises -> List[String]:
    var dst = Pieces()
    var b = string_bytes(text)
    # (the lead: the text's first byte, as a piece at the original's start; these steps only cut)
    if step.kind == PRE_BERT:
        bert_pre_tokenize(step, tables, Span(b), 1, dst)
    elif step.kind == PRE_WHITESPACE:
        whitespace_pre(step, tables, Span(b), 1, dst)
    elif step.kind == PRE_WHITESPACE_SPLIT:
        whitespace_split_pre(step, tables, Span(b), 1, dst)
    else:
        punctuation_pre(step, tables, Span(b), 1, dst)
    return _pieces(dst)


def _unit_pre() raises:
    var tables = StepTables()
    var doc = JsonDoc()
    var node = json_add_object(doc)
    var bert = class_split_from_json(doc, node, PRE_BERT, tables)
    var ws = class_split_from_json(doc, node, PRE_WHITESPACE, tables)
    var wss = class_split_from_json(doc, node, PRE_WHITESPACE_SPLIT, tables)
    _same_pieces(_pre(bert, tables, "Hello, world!  a.b"),
                 [String("Hello"), String(","), String("world"), String("!"), String("a"), String("."), String("b")],
                 "BertPreTokenizer")
    _same_pieces(_pre(ws, tables, "Hey there!! x_1 été"),
                 [String("Hey"), String("there"), String("!!"), String("x_1"), String("été")], "Whitespace")
    _same_pieces(_pre(wss, tables, "a  b\tc"), [String("a"), String("b"), String("c")], "WhitespaceSplit")
    var behaviors: List[Int] = [SPLIT_REMOVED, SPLIT_ISOLATED, SPLIT_MERGED_WITH_PREVIOUS, SPLIT_MERGED_WITH_NEXT,
                                SPLIT_CONTIGUOUS]
    var want: List[List[String]] = [
        [String("a"), String("b")],
        [String("a"), String("."), String("."), String("b")],
        [String("a."), String("."), String("b")],
        [String("a"), String("."), String(".b")],
        [String("a"), String(".."), String("b")],
    ]
    for k in range(len(behaviors)):  # small-loop(the five behaviors)
        var p = class_split_from_json(doc, node, PRE_PUNCTUATION, tables)
        p.behavior = behaviors[k]
        _same_pieces(_pre(p, tables, "a..b"), want[k], "Punctuation behavior " + String(behaviors[k]))


def _decode(prefix: String, cleanup: Bool) raises -> String:
    var step = TextStep(DEC_WORDPIECE)
    step.text = string_bytes(prefix)
    step.flag_a = cleanup
    var tokens = TokenTexts()
    var words: List[String] = [String("hello"), String("##world"), String(","), String("don"), String("'"),
                               String("t"), String(".")]
    for k in range(len(words)):  # small-loop(seven tokens)
        tokens.add(words[k].as_bytes())
    var dst = TokenTexts()
    wordpiece_decode(step, tokens, dst)
    return _text_of(dst.text)


def _unit_decoder() raises:
    var got = _decode("##", True)
    require(got == "helloworld, don ' t.", "WordPiece decoder with cleanup: '" + got + "'")
    got = _decode("##", False)
    require(got == "helloworld , don ' t .", "WordPiece decoder without cleanup: '" + got + "'")
    got = _decode("", False)
    require(got == "hello##world,don't.", "WordPiece decoder with an empty prefix: '" + got + "'")


def _template(cls: Int, sep: Int) -> PostStep:
    """[CLS]:0 $A:0 [SEP]:0 / [CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1."""
    var s = PostStep(POST_TEMPLATE)
    s.special_ids.append([cls])
    s.special_ids.append([sep])
    s.single_kind = [ITEM_SPECIAL, ITEM_A, ITEM_SPECIAL]
    s.single_type = [0, 0, 0]
    s.single_special = [0, -1, 1]
    s.pair_kind = [ITEM_SPECIAL, ITEM_A, ITEM_SPECIAL, ITEM_B, ITEM_SPECIAL]
    s.pair_type = [0, 0, 0, 1, 1]
    s.pair_special = [0, -1, 1, -1, 1]
    return s^


def _unit_post() raises:
    var pp = PostProcessor()
    pp.steps.append(_template(101, 102))
    var e = post_encode(pp, [5, 6], List[Int](), False, True)
    _same(e.ids, [101, 5, 6, 102], "template single")
    _same(e.type_ids, [0, 0, 0, 0], "template single types")
    e = post_encode(pp, [5, 6], [7], True, True)
    _same(e.ids, [101, 5, 6, 102, 7, 102], "template pair")
    _same(e.type_ids, [0, 0, 0, 0, 1, 1], "template pair types")
    e = post_encode(pp, [5, 6], List[Int](), False, False)
    _same(e.ids, [5, 6], "template without special tokens")
    # Sequence of two templates: [CLS] $A / $A $B:1
    var two = PostStep(POST_TEMPLATE)
    two.special_ids.append([901])
    two.single_kind = [ITEM_SPECIAL, ITEM_A]
    two.single_type = [0, 0]
    two.single_special = [0, -1]
    two.pair_kind = [ITEM_A, ITEM_B]
    two.pair_type = [0, 1]
    two.pair_special = [-1, -1]
    var seq = PostProcessor()
    seq.steps.append(two.copy())
    seq.steps.append(two^)
    e = post_encode(seq, [5], List[Int](), False, True)
    _same(e.ids, [901, 5], "Sequence of two templates")
    _same(e.type_ids, [0, 1], "Sequence of two templates: types")
    var bert = PostProcessor()
    var bs = PostStep(POST_BERT)
    bs.cls_id = 1
    bs.sep_id = 2
    bert.steps.append(bs^)
    e = post_encode(bert, [5, 6], [7], True, True)
    _same(e.ids, [1, 5, 6, 2, 7, 2], "BertProcessing pair")
    _same(e.type_ids, [0, 0, 0, 0, 1, 1], "BertProcessing pair types")
    var rob = PostProcessor()
    var rs = PostStep(POST_ROBERTA)
    rs.cls_id = 1
    rs.sep_id = 2
    rob.steps.append(rs^)
    e = post_encode(rob, [5, 6], [7], True, True)
    _same(e.ids, [1, 5, 6, 2, 2, 7, 2], "RobertaProcessing pair")
    _same(e.type_ids, [0, 0, 0, 0, 0, 0, 0], "RobertaProcessing pair types")
    # RobertaProcessing without special tokens: every type id 0, the pair's second sequence too (roberta.rs:82-88)
    e = post_encode(rob, [5, 6], [7], True, False)
    _same(e.ids, [5, 6, 7], "RobertaProcessing pair without special tokens")
    _same(e.type_ids, [0, 0, 0], "RobertaProcessing pair without special tokens: types")
    # BertProcessing without special tokens keeps the type ids encode gave (bert.rs:56-58)
    e = post_encode(bert, [5, 6], [7], True, False)
    _same(e.type_ids, [0, 0, 1], "BertProcessing pair without special tokens: types")
    # a file's truncation and padding are not read: a long text keeps every id
    var doc = JsonDoc()
    var root = json_add_object(doc)
    var cut = json_add_object(doc)
    json_put(doc, cut, String("max_length"), json_add_int(doc, 2))
    json_put(doc, root, String("truncation"), cut)
    var pad = json_add_object(doc)
    json_put(doc, pad, String("strategy"), json_add_string(doc, String("BatchLongest")))
    json_put(doc, pad, String("pad_to_multiple_of"), json_add_int(doc, 8))
    json_put(doc, root, String("padding"), pad)
    var loaded = post_processor_from_json(doc, root)
    loaded.steps.append(_template(101, 102))
    e = post_encode(loaded, [1, 2, 3, 4], List[Int](), False, True)
    _same(e.ids, [101, 1, 2, 3, 4, 102], "a file's truncation and padding are not applied")


def _unit(unit: Int) raises:
    if unit == 0:
        _unit_model()
    elif unit == 1:
        _unit_no_unk()
    elif unit == 2:
        _unit_normalizer()
    elif unit == 3:
        _unit_pre()
    elif unit == 4:
        _unit_decoder()
    else:
        _unit_post()


def test_wordpiece_steps() raises:
    check_cases("wordpiece steps", WORDPIECE_UNITS, _unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
