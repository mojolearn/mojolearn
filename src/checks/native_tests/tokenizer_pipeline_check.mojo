# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The tokenizer pipeline (tokenizer/pipeline.mojo) against Hugging Face's own answers, its regular expressions and
its merge loop against values worked by hand, and the byte-level tables against the pipeline.

`test_composed_files` walks every composed tokenizer.json of fixtures/tokenizer_steps/ (one or more per step kind and
option of the format, small files no model ships) with the answers of tokenizers 0.22.2 in expected.json beside them
("steps" -> name -> [{"text", "ids", "decoded", "ids_special", "type_ids", "decoded_skip"}]). For every text:
encode without special tokens gives `ids`, decode of them `decoded`; encode with special tokens gives `ids_special`,
the post-processor `type_ids`, and decoding those without the special tokens `decoded_skip`. A step the expected file
names and the directory lacks fails.

`test_pipeline_units`:
    unit 0  matches of patterns, by hand from Oniguruma's rules, as "start-end" lists (the table in `_unit_regex`):
            order of alternatives, lazy, possessive, {n}? and {n,m}+ as that syntax reads them, lookahead, negative
            lookahead, lookbehind, case folding with long foldings, classes with ranges, negation, && and [:name:],
            anchors, empty matches, nested empty loops
    unit 1  time: patterns that take exponential or quadratic time when branches are tried again, over 200,000
            characters; they return (a check that never ends is its failure)
    unit 2  constructs that are refused, each naming itself
    unit 3  two spellings of one pattern compile to one program; two patterns do not
    unit 4  the byte-level tables and the pipeline over the same files: four pre-tokenizers (the byte-level cut, two
            Split patterns, Digits before the cut), NFC and none, with added tokens, unk and dropped bytes: the same
            ids, the same decoded text; the first runs on the tables, the second on the pipeline
    unit 5  added tokens: ids count on from the vocabulary's entries whatever the file writes, also onto a token's
            own id in one with holes (the library's rule); a token not normalized is found before the normalizer, so
            the mark after it does not compose; single_word passes over "xab"; a file whose raw and normalized
            tokens can overlap runs on the pipeline; without allow_special a special token is passed over whole
    unit 6  compositions no published file uses: FixedLength after a Replace, CharDelimiterSplit before ByteLevel,
            ByteLevel as normalizer with a decoder Sequence, by hand
    unit 7  the merge loop: random symbol strings give what scanning for the lowest merge position gives, and one
            piece of 200,000 characters ends
    unit 8  every answer the reference library gave to a Split(Regex) probe (\\w without U+200C / U+200D but with the
            Latin-1 table's superscripts, \\d, \\s, \\p{L} at Unicode 16.0, [[:punct:]], case folding with long
            foldings, \\b, \\h, \\R, line anchors, \\p{P}, \\p{Alphabetic}), and Oniguruma's [\\w], [[:punct:]]
            against \\p{Punct}, \\G and \\X worked from its source
    unit 9  encode_batch / decode_batch against one call per item (tables and pipeline, every flag), an empty batch,
            a refusal naming the sequence's index
    unit 10 Metaspace prepend_scheme "first" after normalizers that insert, replace or remove at the start, worked by
            hand from the reference's span rules (tokenizer/normalizer.rs `prepend`, `replace`, `lrstrip`, and the
            transform cursor of NFC / NFD over unicode-normalization-alignments' changes): the pieces

PARALLEL PLAN: the composed files are independent, one case each; the nine units too; both across the host cores with
`check_cases`.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import (
    check_cases, check_cases_serial, CPU_COLUMN_BUILD, require, fixture_path, read_fixture_bytes,
)
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_OBJECT, JSON_STRING, json_count, json_item, json_member, json_number_int, json_parse,
)
from tokenizer.bpe_model import BpeScratch, bpe_merges, bpe_model_append, merge_of
from tokenizer.encoding import string_bytes
from tokenizer.impl.byte_unicode import spell_bytes
from tokenizer.impl.regex import RegexScratch, regex_compile, regex_find_all
from tokenizer.impl.unicode_steps import StepTables
from tokenizer.pipeline import pipeline_decode, pipeline_pieces
from tokenizer.post_process import post_encode
from tokenizer.token_model import TokenModel, SpellingTable, MODEL_BPE
from transformer.hf_tokenizer_core import (
    HfTokenizer, hf_tok_decode, hf_tok_encode, hf_tok_from_json, hf_tok_pipeline_from_json, hf_tok_release,
    hf_tok_encode_batch, hf_tok_decode_batch,
)

comptime PIPELINE_UNITS = 11
comptime STEP_FAMILY = "tokenizer_steps"


def _ids_text(ids: List[Int]) -> String:
    var s = String("[")
    for i in range(min(len(ids), 40)):  # small-loop(the first ids of one case)
        s += String(ids[i]) + " "
    return s + ("..]" if len(ids) > 40 else "]")


def _equal(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a case's ids)
        if a[i] != b[i]:
            return False
    return True


def _text_of(data: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(data)))


def _ints(doc: JsonDoc, node: Int, key: String) raises -> List[Int]:
    var v = json_member(doc, node, key)
    require(v >= 0 and doc.kind[v] == JSON_ARRAY, "a case has no " + key)
    var made = List[Int](capacity=json_count(doc, v))
    for i in range(json_count(doc, v)):  # small-loop(a case's ids)
        made.append(json_number_int(doc, json_item(doc, v, i)))
    return made^


def _string(doc: JsonDoc, node: Int, key: String) raises -> String:
    var v = json_member(doc, node, key)
    require(v >= 0 and doc.kind[v] == JSON_STRING, "a case has no " + key)
    return doc.text[v].copy()


# ---------------------------------------------------------------- the composed files


def _check_composed(name: String, doc: JsonDoc, cases: Int) raises:
    var path = fixture_path(String(STEP_FAMILY), name + ".json")
    var file = JsonDoc()
    var root = json_parse(file, read_fixture_bytes(path))
    var none = JsonDoc()
    var t = hf_tok_from_json(file, root, path, none, -1, String())
    var wrong = String("")
    var count = 0
    for c in range(json_count(doc, cases)):  # small-loop(one file's texts, about fifty)
        var entry = json_item(doc, cases, c)
        var text = string_bytes(_string(doc, entry, String("text")))
        var want = _ints(doc, entry, String("ids"))
        var ids = hf_tok_encode(t, text, True, False, True)
        var said = String("")
        if not _equal(ids, want):
            said = "ids " + _ids_text(ids) + ", expected " + _ids_text(want)
        elif _text_of(hf_tok_decode(t, want, String("replace"))) != _string(doc, entry, String("decoded")):
            said = String("decode: ") + _text_of(hf_tok_decode(t, want, String("replace")))
        else:
            var special = _ints(doc, entry, String("ids_special"))
            var got = hf_tok_encode(t, text, True, True, True)
            var types = post_encode(t.post, ids^, List[Int](), False, True).type_ids.copy()
            if not _equal(got, special):
                said = "ids with special tokens " + _ids_text(got) + ", expected " + _ids_text(special)
            elif not _equal(types, _ints(doc, entry, String("type_ids"))):
                said = "type ids " + _ids_text(types)
            elif t.pipe and _text_of(pipeline_decode(t.pipe.value(), special, True)) != _string(
                doc, entry, String("decoded_skip")
            ):
                said = "decode without special tokens: " + _text_of(pipeline_decode(t.pipe.value(), special, True))
        if said.byte_length() > 0:
            count += 1
            if count <= 3:
                wrong += "\n    text " + String(c) + ": " + said
    hf_tok_release(t)
    require(count == 0, name + ": " + String(count) + " texts differ from the library's answers" + wrong)


def test_composed_files() raises:
    var doc = JsonDoc()
    var root = json_parse(doc, read_fixture_bytes(fixture_path(String(STEP_FAMILY), String("expected.json"))))
    var steps = json_member(doc, root, "steps")
    require(steps >= 0 and doc.kind[steps] == JSON_OBJECT and json_count(doc, steps) > 0, "expected.json has no steps")
    var doc_at = UnsafePointer(to=doc)

    def _one(k: Int) raises {imm doc_at, imm steps}:
        _check_composed(doc_at[].names[steps][k], doc_at[], json_item(doc_at[], steps, k))

    comptime if CPU_COLUMN_BUILD:
        check_cases("composed tokenizer files", json_count(doc, steps), _one)
    else:
        # one device context, no public call around these: one case after another (core/device_work_lock.mojo)
        check_cases_serial("composed tokenizer files", json_count(doc, steps), _one)


# ---------------------------------------------------------------- regular expressions


def _matches(pattern: String, text: String) raises -> String:
    """Every match as `start-end`, space separated."""
    var tables = StepTables()
    var r = regex_compile(pattern, tables)
    var w = RegexScratch()
    var found = List[Int]()
    regex_find_all(r, text.as_bytes(), w, found)
    var s = String("")
    for k in range(0, len(found), 2):  # small-loop(one case's matches)
        if k > 0:
            s += " "
        s += String(found[k]) + "-" + String(found[k + 1])
    return s^


def _unit_regex() raises:
    # pattern, text, matches (byte offsets)
    var table: List[String] = [
        "ab|abc", "abc", "0-2",                        # the first alternative, not the longest
        "a+?b|\\s{2,4}?", "aab     ", "0-3 3-5 5-7",   # lazy: a+? grows to the b; {2,4}? stops at two
        "a++b", "aab", "0-3",
        "a++ab", "aaab", "",                           # possessive: nothing given back
        "a*+a", "aaa", "",
        "(?>a|ab)c", "abc", "",                        # atomic: ab is never tried
        "a{2}?", "aaaaa", "0-2 2-4 5-5",              # {n}? is (a{2})?: empty at 4, right after a match: passed over
        "a{1,2}+", "aaaaa", "0-5",                     # {n,m}+ repeats the group
        "a{,2}", "aaab", "0-2 2-3 4-4",                # at 3 the empty match follows a match at once: passed over
        "x{2,1", "x{2,1", "0-5",                       # no interval: the characters
        "\\s+(?!\\S)|\\s", "a   b", "1-3 3-4",
        "\\w+(?=\\s)", "ab cd", "0-2",
        "(?<=a)b", "ab bb", "1-2",
        "(?<!a)b", "ab bb", "3-4 4-5",
        "(?<=ab|c)d", "abd cd bd", "2-3 5-6",
        "(?i:'s|ss)", "'S ß ſs", "0-2 3-5 6-9",        # sharp s folds to ss, long s to s
        "(?i)k", String(chr(0x212A)), "0-3",         # the Kelvin sign
        "a(?i)b|c", "aB C aC", "0-2 5-7",              # the option holds for the rest of the group: a(?i:b|c)
        "[a-c&&[^b]]+", "abcca", "0-1 2-5",
        "[^\\x00-\\x7F]+", "aé日b", "1-6",
        "[[:digit:]_-]+", "a1-_2", "1-5",
        "[]a]+", "a]b", "0-2",
        "[\\w-]+", "a-b c", "0-3 4-5",
        "\\p{Lu}\\p{^Lu}", "aBcD", "1-3",
        "\\P{L}+", "ab12c", "2-4",
        "\\p{Han}+|\\p{Hiragana}", "日本の", "0-6 6-9",
        "\\h+", "xAf9g", "1-4",                        # hex digits
        "^a|b$", "a\na b\nb", "0-1 2-3 4-5 6-7",       # line edges
        "\\Aa|b\\z", "a\na\nb", "0-1 4-5",
        "\\bab\\b", "ab abc ab", "0-2 7-9",
        "\\B.", "abc", "1-2 2-3",
        "\\R", "a\r\nb\n", "1-3 4-5",
        ".", "a\nb", "0-1 2-3",
        "(?m:.)", "a\nb", "0-1 1-2 2-3",
        "(?x: a b # c\n)", "ab", "0-2",
        "(a*)*b", "aab", "0-3",
        "(a|b*)*c", "abac", "0-4",
        "(?:a?)+?b", "aab", "0-3",
        "", "ab", "0-0 1-1 2-2",
        "b*", "ab", "0-0 1-2",                         # the empty match at 2 follows a match at once
        "(?:(?:x)y|xz)", "xz", "0-2",
        "\\x{65E5}|\\u672C|\\x61", "日本a", "0-3 3-6 6-7",
    ]
    var wrong = String("")
    for k in range(0, len(table), 3):  # small-loop(the hand table)
        var got = _matches(table[k], table[k + 1])
        if got != table[k + 2]:
            wrong += "\n    " + table[k] + " over " + table[k + 1] + ": " + got + ", expected " + table[k + 2]
    require(wrong.byte_length() == 0, "regular expressions:" + wrong)


def _text(cps: List[Int]) -> String:
    var s = String("")
    for k in range(len(cps)):  # small-loop(one piece's characters)
        s += chr(cps[k])
    return s^


def _pieces(pattern: String, text: String) raises -> String:
    """The text cut at the pattern's matches, each match and each stretch between them one piece (a Split with
    behavior Isolated), the pieces joined by U+0001."""
    var tables = StepTables()
    var r = regex_compile(pattern, tables)
    var w = RegexScratch()
    var found = List[Int]()
    var b = text.as_bytes()
    regex_find_all(r, b, w, found)
    var cuts = List[Int]()
    var at = 0
    for k in range(0, len(found), 2):  # small-loop(one case's matches)
        if found[k] != at:
            cuts.append(found[k])
        if found[k + 1] != found[k]:
            cuts.append(found[k + 1])
        at = found[k + 1]
    var s = String("")
    var last = 0
    for k in range(len(cuts)):  # small-loop(one case's pieces)
        if cuts[k] > last and cuts[k] < len(b):
            s += String(StringSlice(unsafe_from_utf8=b[last : cuts[k]])) + chr(1)
            last = cuts[k]
    s += String(StringSlice(unsafe_from_utf8=b[last : len(b)]))
    return s^


def _add(mut cases: List[String], mut wants: List[List[List[Int]]], pattern: String, pieces: List[List[Int]]):
    cases.append(pattern)
    wants.append(pieces.copy())


def _unit_library() raises:
    """Every line of the reference library's own answers (tokenizers 0.22.2, `Split(Regex(p), "isolated")`, the
    file probe2-out.txt beside the composed files' answers), and the Oniguruma rules this engine states for `\\w` in
    and out of a class, `[[:punct:]]` against `\\p{Punct}`, `\\G` and `\\X`, worked from its source."""
    var cases = List[String]()
    var wants = List[List[List[Int]]]()
    var zwj = 0x200D
    var zwnj = 0x200C
    _add(cases, wants, "\\w+", [[0x63], [zwj], [0x64], [32], [0x65], [zwnj], [0x66]])
    _add(cases, wants, "\\w+",
         [[0x61, 0x301, 0x62], [32], [0x5F, 0x78], [32], [0x39, 0xB2], [32], [0x2167], [32], [0x24D0]])
    _add(cases, wants, "\\d+", [[0x31, 0x663], [0xB2, 32, 0x2167]])
    _add(cases, wants, "\\s+", [[0x61], [0x85], [0x62], [0xA0], [0x63, 0x200B, 0x64], [0x2028], [0x65, 0x1C, 0x66],
                                [0x0B], [0x67, 0x180E, 0x68]])
    _add(cases, wants, "\\p{L}+", [[0x1E8D0], [0x78], [32, 0x11938], [0x79], [32], [0x1C89, 0x7A]])
    _add(cases, wants, "[[:punct:]]+",
         [[0x61], [0x24, 0x2B, 0x3C, 0x3D, 0x3E, 0x5E, 0x60, 0x7C, 0x7E, 0x21, 0x5F], [0x62]])
    _add(cases, wants, "(?i)ss|ſ|k", [[0xDF], [32], [0x53, 0x53], [32], [0x212A], [32], [0x4B], [32], [0x17F]])
    _add(cases, wants, "\\b.", [[0x61], [0x62], [32], [0x63], [zwj], [0x64]])
    _add(cases, wants, "\\h+", [[0x30, 0x66, 0x46], [0x67, 0x47]])
    _add(cases, wants, "\\R", [[0x61], [13, 10], [0x62], [10], [0x63], [0x2028], [0x64]])
    _add(cases, wants, "(?i:'s)", [[0x69, 0x74], [0x27, 0x53], [32, 0x2019, 0x73], [0x27, 0x17F]])
    _add(cases, wants, "^.", [[0x61], [10], [0x62]])
    _add(cases, wants, ".$", [[0x61], [10], [0x62], [10]])
    _add(cases, wants, ".", [[0x61], [10], [0x62]])
    _add(cases, wants, "\\p{P}+", [[0x61, 0x24], [0x2D, 0x5F], [0x62]])
    _add(cases, wants, "\\p{Alphabetic}+", [[0x61, 0x2167, 0x24D0, 0x345, 0x62]])
    # by Oniguruma's source: [\w] is CR_Word, without the Latin-1 table's ² (so "9²" is cut); [[:punct:]] holds
    # every symbol (€ U+20AC is Sc), \p{Punct} none; \G only where the search began (after "ab" and after "ab"
    # again, then not at "x"); \X: a letter and its marks, a CRLF, an emoji with its modifier, and the two
    # consonants Oniguruma keeps apart (no GB9c: U+0915 U+094D U+0937 is two clusters there)
    _add(cases, wants, "[\\w]+", [[0x39], [0xB2, 32], [0x61]])
    _add(cases, wants, "[[:punct:]]+", [[0x61], [0x20AC, 0x2B], [0x62]])
    _add(cases, wants, "\\p{Punct}+", [[0x61, 0x20AC], [0x2C], [0x62]])
    _add(cases, wants, "\\Gab", [[0x61, 0x62], [0x61, 0x62], [0x78, 0x61, 0x62]])
    _add(cases, wants, "\\X", [[0x65, 0x301, 0x302], [13, 10], [0x1F44D, 0x1F3FD], [0x915, 0x94D], [0x937]])
    var wrong = String("")
    for k in range(len(cases)):  # small-loop(the answers)
        var text = String("")
        var want = String("")
        for p in range(len(wants[k])):  # small-loop(one case's pieces)
            text += _text(wants[k][p])
            if p > 0:
                want += chr(1)
            want += _text(wants[k][p])
        var got = _pieces(cases[k], text)
        if got != want:
            wrong += "\n    case " + String(k) + " (" + cases[k] + "): the pieces differ"
    require(wrong.byte_length() == 0, "the library's answers and Oniguruma's rules:" + wrong)


def _unit_time() raises:
    var n = 200000
    var run = String("a") * n
    require(_matches(String("(a*)*b"), run) == "", "(a*)*b over a run of a")
    require(_matches(String("(a|aa)+$"), run) == "0-" + String(n), "(a|aa)+$ over a run of a")
    require(_matches(String("a*+b"), run) == "", "a*+b over a run of a")
    require(_matches(String("(?=a*b)a"), run) == "", "(?=a*b)a over a run of a")
    require(_matches(String("(?=a*c)a|z"), run + "c").byte_length() > n, "(?=a*c)a over a run of a and a c")
    require(_matches(String("(?:a?){30}a{30}b"), run) == "", "(?:a?){30}a{30}b over a run of a")


def _unit_refused() raises:
    var table: List[String] = [
        "(a)\\1", "\\1", "\\Ka", "\\K", "(?~ab)", "absent", "(?(1)a|b)", "conditional", "(?<=a+)b", "lookbehind",
        "(?s:.)", "option (?s)", "(?<=\\Ga)b", "\\G inside", "\\p{InBasicLatin}", "InBasicLatin", "\\xE9", "raw byte",
        "(a", "group", "a)", ")", "[a", "class", "+a", "quantifier", "a{300}{300}{300}", "expand",
    ]
    for k in range(0, len(table), 2):  # small-loop(the refused constructs)
        var said = String("")
        try:
            _ = _matches(table[k], String("a"))
        except error:
            said = String(error)
        require(said.find(table[k + 1]) >= 0, table[k] + " is not refused by its construct: " + said)


def _unit_same() raises:
    var tables = StepTables()
    var a = regex_compile(String("(?:ab)|[c-e]\\p{N}+"), tables)
    var b = regex_compile(String("ab|[edc]\\p{Number}+"), tables)
    var c = regex_compile(String("ab|[c-e]\\p{N}*"), tables)
    require(a.same_program(b), "two spellings of one pattern")
    require(not a.same_program(c), "two patterns")


# ---------------------------------------------------------------- whole files


def _byte_vocab(extra: String, without: Int = -1) raises -> String:
    """The 256 bytes at id = byte in the byte alphabet (one may be left out), then `extra`."""
    var s = String("{")
    var one: List[UInt8] = [0]
    for b in range(256):  # small-loop(the 256 bytes)
        if b == without:
            continue
        one[0] = UInt8(b)
        var spelled = spell_bytes(one, 0, 1)
        if s.byte_length() > 1:
            s += ","
        s += "\"" + ("\\" if spelled == "\"" or spelled == "\\" else "") + spelled + "\":" + String(b)
    return s + extra + "}"


def _file(normalizer: String, pre: String, decoder: String, added: String, model: String) -> String:
    return ("{\"normalizer\":" + normalizer + ",\"pre_tokenizer\":" + pre + ",\"decoder\":" + decoder
            + ",\"post_processor\":null,\"added_tokens\":[" + added + "],\"model\":" + model + "}")


def _load(text: String, pipeline: Bool) raises -> HfTokenizer:
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(text))
    if pipeline:
        return hf_tok_pipeline_from_json(doc, root, String("check"))
    var none = JsonDoc()
    return hf_tok_from_json(doc, root, String("check"), none, -1, String())


def _token(id: Int, content: String, special: Bool, normalized: Bool, options: String = "") -> String:
    return ("{\"id\":" + String(id) + ",\"content\":\"" + content + "\",\"special\":" + ("true" if special else "false")
            + ",\"normalized\":" + ("true" if normalized else "false") + options + "}")


comptime _BYTES = "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}"
comptime _BYTES_CUT = "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}"
comptime _BYTES_DECODER = "{\"type\":\"ByteLevel\"}"


def _split(pattern: String) -> String:
    return ("{\"type\":\"Split\",\"pattern\":{\"Regex\":\"" + pattern
            + "\"},\"behavior\":\"Isolated\",\"invert\":false}")


def _sequence(a: String, b: String) -> String:
    return "{\"type\":\"Sequence\",\"pretokenizers\":[" + a + "," + b + "]}"


def _unit_tables() raises:
    var folded = String("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}")
    var rest = String("| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+")
    var cuts: List[String] = [
        String(_BYTES_CUT),
        _sequence(_split(folded + "{1,3}" + rest), String(_BYTES)),
        _sequence(_split(folded + rest), String(_BYTES)),
        _sequence(String("{\"type\":\"Digits\",\"individual_digits\":true}"), String(_BYTES_CUT)),
    ]
    var sp = chr(0x120)
    var extra = (",\"he\":256,\"th\":257,\"the\":258,\"" + sp + "t\":259,\"" + sp + "the\":260,\"12\":261,\"ll\":262,\""
                 + sp + sp + "\":263,\"<unk>\":264")
    var merges = ("[[\"h\",\"e\"],[\"t\",\"h\"],[\"t\",\"he\"],[\"" + sp + "\",\"t\"],[\"" + sp
                  + "t\",\"he\"],[\"1\",\"2\"],[\"l\",\"l\"],[\"" + sp + "\",\"" + sp + "\"]]")
    var texts: List[String] = [
        String(""), String("the the  then 12123 12'LL"), String("  lead \r\n\n x\t y "),
        String("café e") + chr(0x301) + " 日本 ½ ٣٤ 🙂🙂", String("<s>the</s> <s>"),
        String("a<s>") + chr(0x338) + "b e" + chr(0x301) + "<s>", String(chr(1)) + chr(0x7F) + "  ...!?  ",
        String("the") * 40, String(" ") * 70 + "x",
    ]
    for c in range(len(cuts)):  # small-loop(four cuts)
        # (the byte left out gives its id to "hh", which no merge makes: the ids stay dense, as the tables need)
        for form in range(4):  # small-loop(NFC or none, every byte or one left out)
            var model = ("{\"type\":\"BPE\",\"vocab\":" + _byte_vocab(extra + (",\"hh\":120" if form >= 2 else ""), ord("x") if form >= 2 else -1)
                         + ",\"merges\":" + merges + (",\"unk_token\":\"<unk>\",\"fuse_unk\":true}" if form == 3 else "}"))
            var json = _file(String("{\"type\":\"NFC\"}") if form % 2 == 1 else String("null"), cuts[c],
                             String(_BYTES_DECODER), _token(265, String("<s>"), True, False) + ","
                             + _token(266, String("</s>"), False, False, String(",\"lstrip\":true,\"rstrip\":true")), model)
            var fast = _load(json, False)
            var general = _load(json, True)
            require(not fast.pipe, "cut " + String(c) + " does not run on the byte-level tables")
            require(Bool(general.pipe), "the pipeline form has no pipeline")
            for k in range(len(texts)):  # small-loop(the texts)
                for allow in range(2):  # small-loop(allow_special)
                    var where = "cut " + String(c) + ", form " + String(form) + ", text " + String(k)
                    var data = string_bytes(texts[k])
                    var a = hf_tok_encode(fast, data, True, False, allow == 1)
                    var b = hf_tok_encode(general, data, True, False, allow == 1)
                    require(_equal(a, b), where + ": the tables " + _ids_text(a) + ", the pipeline " + _ids_text(b))
                    require(_text_of(hf_tok_decode(fast, a, String("replace")))
                            == _text_of(hf_tok_decode(general, a, String("replace"))), where + ": decode differs")
            hf_tok_release(fast)
            hf_tok_release(general)


def _expect(t: HfTokenizer, text: String, want: List[Int], what: String) raises:
    var got = hf_tok_encode(t, string_bytes(text), True, False, True)
    require(_equal(got, want), what + ": " + _ids_text(got) + ", expected " + _ids_text(want))


def _unit_added() raises:
    var bytes_model = "{\"type\":\"BPE\",\"vocab\":" + _byte_vocab(String("")) + ",\"merges\":[]}"
    # dense vocabulary of 256: the ids follow it, 256 and 257, not the file's 900 and 901; "a" keeps its own
    var added = (_token(900, String("<s>"), True, False) + "," + _token(901, String("a"), False, False) + ","
                 + _token(902, String("<t>"), True, False))
    var t = _load(_file(String("null"), String(_BYTES_CUT), String(_BYTES_DECODER), added, bytes_model), False)
    _expect(t, String("<s>a<t>b"), [256, 97, 257, 98], String("ids after a dense vocabulary"))
    # one id missing (120): 255 entries, so the count starts at 255, the id of the byte FF's token, which "<s>"
    # shares as the library has it (added_vocabulary.rs add_tokens: next_id = get_vocab_size()); "<t>" takes 256.
    # A token and an added content on one id cannot be the tables: the file runs on the pipeline
    var holes = "{\"type\":\"BPE\",\"vocab\":" + _byte_vocab(String(""), 120) + ",\"merges\":[]}"
    t = _load(_file(String("null"), String(_BYTES_CUT), String(_BYTES_DECODER), added, holes), False)
    require(Bool(t.pipe), "an added id on a vocabulary token's id runs on the pipeline")
    _expect(t, String("<s><t>"), [255, 256], String("ids beside a vocabulary with holes"))
    # U+0338 after "<s>": it would compose with ">" (U+226F); the token is found first, the mark is CC B8
    t = _load(_file(String("{\"type\":\"NFC\"}"), String(_BYTES_CUT), String(_BYTES_DECODER),
                    _token(256, String("<s>"), True, False), bytes_model), False)
    require(not t.pipe, "NFC with a raw token does not run on the tables")
    _expect(t, String("<s≯"), [256, 0xCC, 0xB8], String("a mark after an added token"))
    # single_word: "ab" stands alone in " ab " and in "(ab)", not in "xab" or "ab1"
    var words = _token(256, String("ab"), False, False, String(",\"single_word\":true"))
    t = _load(_file(String("null"), String(_BYTES_CUT), String(_BYTES_DECODER), words, bytes_model), False)
    require(Bool(t.pipe), "single_word runs on the tables (it must run on the pipeline)")
    _expect(t, String("ab (ab) xab ab1"), [256, 32, 40, 256, 41, 32, 120, 97, 98, 32, 97, 98, 49], String("single_word"))
    # "ab" in the raw text comes before "xa" in the normalized one, although "xa" starts first
    var both = _token(256, String("ab"), False, False) + "," + _token(257, String("xa"), False, True)
    t = _load(_file(String("null"), String(_BYTES_CUT), String(_BYTES_DECODER), both, bytes_model), False)
    require(Bool(t.pipe), "tokens that can overlap run on the tables (they must run on the pipeline)")
    _expect(t, String("xab xa"), [120, 256, 32, 257], String("raw tokens first"))
    # without allow_special the library's automaton still finds the special "<e>" (the longest token at 0) and passes
    # over it whole, so the ordinary "e" inside it is not looked for; after it, "e" is found (added_vocabulary.rs
    # find_matches with encode_special_tokens): the pipeline, since the tables would find the "e" inside
    var hidden = _token(256, String("<e>"), True, False) + "," + _token(257, String("e"), False, False)
    t = _load(_file(String("null"), String(_BYTES_CUT), String(_BYTES_DECODER), hidden, bytes_model), False)
    require(Bool(t.pipe), "a token inside a special one runs on the pipeline")
    # encode_bytes runs the normalization forms over the well-formed stretches: "e" + U+0301 composes to é as encode
    # gives it; a byte FF between them is a character of its own, and the mark after it stays (both bodies)
    for body in range(2):  # small-loop(the tables, then the pipeline)
        var nfc = _load(_file(String("{\"type\":\"NFC\"}"), String(_BYTES_CUT), String(_BYTES_DECODER), String(""),
                              bytes_model), body == 1)
        var joined: List[UInt8] = [0x65, 0xCC, 0x81]
        var composed = hf_tok_encode(nfc, joined, False, False, True)
        var want_composed: List[Int] = [0xC3, 0xA9]
        require(_equal(composed, want_composed), "encode_bytes of e + U+0301: " + _ids_text(composed))
        var broken: List[UInt8] = [0x65, 0xFF, 0xCC, 0x81]
        var kept = hf_tok_encode(nfc, broken, False, False, True)
        var want_kept: List[Int] = [0x65, 0xFF, 0xCC, 0x81]
        require(_equal(kept, want_kept), "encode_bytes of e FF U+0301: " + _ids_text(kept))
    var plain = hf_tok_encode(t, string_bytes(String("<e>e")), True, False, False)
    # the ordinary "e" is a vocabulary entry, so its id is that entry's (101), not the next free one (tokenizers 0.22.2)
    var want: List[Int] = [60, 101, 62, 101]
    require(_equal(plain, want), "a special token passed over whole: " + _ids_text(plain))


def _unit_composed() raises:
    # vocabulary: a 0, b 1, _ 2, ab 3, a_ 4, _b 5, <unk> 6
    var vocab = String("{\"a\":0,\"b\":1,\"_\":2,\"ab\":3,\"a_\":4,\"_b\":5,\"<unk>\":6}")
    var level = "{\"type\":\"WordLevel\",\"vocab\":" + vocab + ",\"unk_token\":\"<unk>\"}"
    # "ab a b": every space "_" -> "ab_a_b" -> pieces of two: ab _a _b
    var replace = String("{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"_\"}")
    var t = _load(_file(replace, String("{\"type\":\"FixedLength\",\"length\":2}"), String("null"), String(""), level),
                  False)
    _expect(t, String("ab a b"), [3, 6, 5], String("FixedLength after Replace"))
    # "abxa" cut at x (dropped), then the byte alphabet: ab, a; "é" is C3 A9, two characters of the alphabet: unk
    var pre = _sequence(String("{\"type\":\"CharDelimiterSplit\",\"delimiter\":\"x\"}"), String(_BYTES))
    t = _load(_file(String("null"), pre, String("null"), String(""), level), False)
    _expect(t, String("abxaxé"), [3, 0, 6], String("CharDelimiterSplit, then ByteLevel"))
    require(_text_of(hf_tok_decode(t, [3, 0, 6], String("replace"))) == "ab a <unk>", "a null decoder joins with spaces")
    # ByteLevel as the normalizer, no pre-tokenizer, BPE over the alphabet's characters; the decoder reads the bytes
    # back (one text "é e"), then replaces e by E and strips one é from the start
    var model = "{\"type\":\"BPE\",\"vocab\":" + _byte_vocab(String("")) + ",\"merges\":[]}"
    var decoder = String("{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"ByteLevel\"},{\"type\":\"Replace\",\"pattern\":")
    decoder += "{\"Regex\":\"[e]\"},\"content\":\"E\"},{\"type\":\"Strip\",\"content\":\"é\",\"start\":2,\"stop\":0}]}"
    t = _load(_file(String("{\"type\":\"ByteLevel\"}"), String("null"), decoder, String(""), model), False)
    _expect(t, String("é e"), [0xC3, 0xA9, 32, 101], String("ByteLevel as normalizer"))
    var back = _text_of(hf_tok_decode(t, [0xC3, 0xA9, 32, 101], String("replace")))
    require(back == " E", "the decoder Sequence gave " + back)


# ---------------------------------------------------------------- the merge loop


def _merge_model() raises -> TokenModel:
    """Symbols a b c (0 1 2); merges in order: bc 3, ab 4, aa 5, abc 6 (ab c), aaa 7 (aa a), aab 8 (a ab), abab 9."""
    var m = TokenModel(MODEL_BPE)
    m.vocab = SpellingTable(10)
    var names: List[String] = ["a", "b", "c", "bc", "ab", "aa", "abc", "aaa", "aab", "abab"]
    for k in range(len(names)):  # small-loop(ten tokens)
        m.vocab.add(names[k].as_bytes(), k)
    var json = String("{\"merges\":[\"b c\",\"a b\",\"a a\",\"ab c\",\"aa a\",\"a ab\",\"ab ab\"]}")
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(json))
    bpe_merges(doc, root, m)
    return m^


def _scan(m: TokenModel, start: List[Int]) -> List[Int]:
    """The rule itself: the lowest merge position, the leftmost of equals, until no pair is listed."""
    var ids = start.copy()
    while True:  # small-loop(one word's merges)
        var best = -1
        var at = -1
        for k in range(len(ids) - 1):  # small-loop(one word's pairs)
            var pair = merge_of(m, ids[k], ids[k + 1])
            if pair >= 0 and (at < 0 or pair >> 31 < best):
                best = pair >> 31
                at = k
        if at < 0:
            return ids^
        ids[at] = merge_of(m, ids[at], ids[at + 1]) & 0x7FFFFFFF
        _ = ids.pop(at + 1)


def _unit_merges() raises:
    var m = _merge_model()
    var w = BpeScratch()
    var seed = UInt64(12345)
    for case_at in range(400):  # small-loop(random words)
        var n = 1 + case_at % 40
        var text = List[UInt8](capacity=n)
        var start = List[Int](capacity=n)
        for _ in range(n):  # small-loop(one word)
            seed = seed * 6364136223846793005 + 1442695040888963407
            var c = Int(seed >> 33) % 3
            text.append(UInt8(97 + c))
            start.append(c)
        var got = List[Int]()
        bpe_model_append(m, Span(text), w, got)
        var want = _scan(m, start)
        require(_equal(got, want), _text_of(text) + ": " + _ids_text(got) + ", the scan " + _ids_text(want))
    var long = List[UInt8](length=200000, fill=UInt8(97))
    var ids = List[Int]()
    bpe_model_append(m, Span(long), w, ids)
    # a a merges left to right into aa; then no listed pair but the odd one out: 100,000 times aa
    require(len(ids) == 100000 and ids[0] == 5 and ids[99999] == 5, "200,000 a: " + String(len(ids)) + " ids")


def _unit_batch() raises:
    """encode_batch / decode_batch against one call per item, on the byte-level tables and on the pipeline: the same
    ids and texts in the items' order (texts on both sides of the pipeline's long-text split, an empty one, an added
    token), an empty batch, and a refusal naming the item's index."""
    var model = ("{\"type\":\"BPE\",\"vocab\":" + _byte_vocab(String(",\"he\":256,\"th\":257,\"the\":258"))
                 + ",\"merges\":[[\"h\",\"e\"],[\"t\",\"h\"],[\"t\",\"he\"]]}")
    var json = _file(String("{\"type\":\"NFC\"}"), String(_BYTES_CUT), String(_BYTES_DECODER),
                     _token(259, String("<s>"), True, False), model)
    var words: List[String] = [
        String("the then"), String(""), String("<s>the</s>"), String("e") + chr(0x301) + " caf" + chr(0xE9),
        String("the ") * 6000, String(" 日本 🙂 ½"), String("x"), String("he he he"),
    ]
    var texts = List[List[UInt8]]()
    for k in range(len(words)):  # small-loop(the texts)
        texts.append(string_bytes(words[k]))
    for form in range(2):  # small-loop(the tables, the pipeline)
        var t = _load(json, form == 1)
        for flags in range(4):  # small-loop(add_special_tokens x allow_special)
            var add = flags % 2 == 1
            var allow = flags >= 2
            var counts = List[Int]()
            var ids = hf_tok_encode_batch(t, texts, True, add, allow, counts)
            require(len(counts) == len(texts), "form " + String(form) + ": " + String(len(counts)) + " counts")
            var at = 0
            var flat = List[Int]()
            for k in range(len(texts)):  # small-loop(the texts)
                var one = hf_tok_encode(t, texts[k], True, add, allow)
                require(counts[k] == len(one), "form " + String(form) + ", text " + String(k) + ": count "
                        + String(counts[k]) + ", one call " + String(len(one)))
                for i in range(len(one)):  # small-loop(one text's ids)
                    require(at + i < len(ids) and ids[at + i] == one[i], "form " + String(form) + ", text "
                            + String(k) + ": the batch's ids differ from one call's")
                    flat.append(one[i])
                at += len(one)
            require(at == len(ids), "form " + String(form) + ": the batch has " + String(len(ids)) + " ids")
            var sizes = List[Int]()
            var joined = hf_tok_decode_batch(t, flat, counts, String("replace"), sizes)
            var start = 0
            var place = 0
            for k in range(len(texts)):  # small-loop(the sequences)
                var piece = List[Int]()
                for i in range(counts[k]):  # small-loop(one sequence's ids)
                    piece.append(flat[place + i])
                place += counts[k]
                var want = hf_tok_decode(t, piece, String("replace"))
                require(sizes[k] == len(want), "form " + String(form) + ", sequence " + String(k) + ": size")
                for i in range(len(want)):  # small-loop(one text's bytes)
                    require(joined[start + i] == want[i], "form " + String(form) + ", sequence " + String(k)
                            + ": the batch's text differs from one call's")
                start += len(want)
            require(start == len(joined), "form " + String(form) + ": the decoded batch's size")
        var none = List[List[UInt8]]()
        var counts = List[Int]()
        require(len(hf_tok_encode_batch(t, none, True, True, True, counts)) == 0 and len(counts) == 0,
                "an empty batch gives no ids")
        if form == 0:
            var bad: List[Int] = [104, 101, 104, -3]
            var lengths: List[Int] = [1, 1, 2]
            var sizes = List[Int]()
            var said = String()
            try:
                _ = hf_tok_decode_batch(t, bad, lengths, String("replace"), sizes)
            except error:
                said = String(error)
            require(said.find("sequence 2 of the batch") >= 0 and said.find("negative") >= 0,
                    "the refusal names the sequence: " + said)
        hf_tok_release(t)


comptime _FIRST = "{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"prepend_scheme\":\"first\",\"split\":true}"
comptime _UNK_MODEL = "{\"type\":\"WordLevel\",\"vocab\":{\"[UNK]\":0},\"unk_token\":\"[UNK]\"}"


def _first_pieces(normalizer: String, pre: String, text: String, want: List[String], what: String) raises:
    """The pieces the pre-tokenizer leaves for the model (the file's pipeline, `pipeline_pieces`) against `want`."""
    var t = _load(_file(normalizer, pre, String("null"), String(""), String(_UNK_MODEL)), True)
    var pieces = pipeline_pieces(t.pipe.value(), string_bytes(text), True, True)
    var shown = String()
    var same = pieces.count() == len(want)
    for k in range(pieces.count()):  # small-loop(a few pieces)
        var piece = String(StringSlice(unsafe_from_utf8=Span(pieces.text)[pieces.starts[k] : pieces.end(k)]))
        shown += "|" + piece
        if k < len(want) and piece != want[k]:
            same = False
    hf_tok_release(t)
    require(same, what + ": got " + shown)


def _unit_first() raises:
    """Worked by hand from tokenizers 0.22.2 (normalizer.rs): a piece gets the replacement in front under "first"
    when the original span of its first byte starts at 0 (`offsets_original().0`, a slice's `original_shift`)."""
    var m = chr(0x2581)
    # Prepend "x": "x" takes the span of the first character (0, 1), and so does that character (inserted after it):
    # the Split cuts "x" | "ab cd", and BOTH start at original offset 0, so both are first
    var split_x = "{\"type\":\"Split\",\"pattern\":{\"String\":\"x\"},\"behavior\":\"Isolated\",\"invert\":false}"
    _first_pieces(String("{\"type\":\"Prepend\",\"prepend\":\"x\"}"), _sequence(split_x, String(_FIRST)),
                  String("ab cd"), [m + "x", m + "ab", m + "cd"], "Prepend then a cut inside the first character's span")
    # Replace "ab" -> "z": the content takes the span of the match's LAST character, "b" (1, 2): not first
    _first_pieces(String("{\"type\":\"Replace\",\"pattern\":{\"String\":\"ab\"},\"content\":\"z\"}"), String(_FIRST),
                  String("abc d"), [String("zc"), m + "d"], "Replace over the first two characters")
    # Replace "a" -> "z": the content takes "a"'s span (0, 1): first
    _first_pieces(String("{\"type\":\"Replace\",\"pattern\":{\"String\":\"a\"},\"content\":\"z\"}"), String(_FIRST),
                  String("abc d"), [m + "zbc", m + "d"], "Replace of the first character")
    # Replace "a" -> "": "b" keeps its span (1, 2): not first
    _first_pieces(String("{\"type\":\"Replace\",\"pattern\":{\"String\":\"a\"},\"content\":\"\"}"), String(_FIRST),
                  String("abc"), [String("bc")], "Replace removing the first character")
    # Strip left: "a" keeps its span (2, 3): not first
    _first_pieces(String("{\"type\":\"Strip\",\"strip_left\":true,\"strip_right\":false}"), String(_FIRST),
                  String("  ab"), [String("ab")], "Strip removing the white space before the first character")
    # Lowercase: one character in, one out: first
    _first_pieces(String("{\"type\":\"Lowercase\"}"), String(_FIRST), String("AB c"), [m + "ab", m + "c"],
                  "Lowercase keeps the start")
    # no normalizer, a Split before: only the piece at offset 0 is first
    _first_pieces(String("null"), _sequence(split_x, String(_FIRST)), String("axb"), [m + "a", String("x"), String("b")],
                  "a cut with nothing inserted")
    # NFC is POSITIONAL (normalizer.rs `transform_range` over unicode-normalization-alignments' (char, change)
    # stream): a mark the form leaves after the composed first character takes the span of the INPUT character at
    # the cursor, not the first character's. A Split on \p{M} cuts it off: it is not first.
    var split_m = "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{M}\"},\"behavior\":\"Isolated\",\"invert\":false}"
    var nfc = String("{\"type\":\"NFC\"}")
    var dot = chr(0x1EB9)  # e with dot below
    var acute = chr(0x0301)
    var after_dot: List[String] = [m + dot, acute, String("x")]
    #   U+1EB9 U+0301 x: decomposed e (0), U+0323 (+1), U+0301 (0); composed U+1EB9 (0 + 1 - 1 = 0) stands on U+1EB9
    #   (0, 3); U+0301 (0) stands on the input U+0301 (3, 5)
    _first_pieces(nfc, _sequence(split_m, String(_FIRST)), dot + acute + "x", after_dot,
                  "NFC: the acute after a composed first character")
    #   e U+0323 U+0301 x: U+1EB9 (0 + 0 - 1 = -1) stands on e (0, 1) and takes U+0323 with it; U+0301 stands on
    #   the input U+0301 (3, 5)
    _first_pieces(nfc, _sequence(split_m, String(_FIRST)), "e" + chr(0x0323) + acute + "x", after_dot,
                  "NFC: e, dot below, acute")
    #   e U+0301 U+0323 x (marks out of order): reordered to e U+0323 U+0301; U+1EB9 (-1) stands on e and takes the
    #   input U+0301; the output U+0301 stands on the input U+0323 (3, 5): still not first
    _first_pieces(nfc, _sequence(split_m, String(_FIRST)), "e" + acute + chr(0x0323) + "x", after_dot,
                  "NFC: e, acute, dot below (reordered)")
    #   NFD of U+1EB9 x: e (0) stands on U+1EB9 (0, 3); U+0323 (+1) is inserted after it and takes the span of the
    #   byte before the cursor, U+1EB9's: first too
    _first_pieces(String("{\"type\":\"NFD\"}"), _sequence(split_m, String(_FIRST)), dot + "x",
                  [m + "e", m + chr(0x0323), String("x")], "NFD: a mark inserted inside the first character's span")


def _unit(unit: Int) raises:
    if unit == 0:
        _unit_regex()
    elif unit == 1:
        _unit_time()
    elif unit == 2:
        _unit_refused()
    elif unit == 3:
        _unit_same()
    elif unit == 4:
        _unit_tables()
    elif unit == 5:
        _unit_added()
    elif unit == 6:
        _unit_composed()
    elif unit == 7:
        _unit_merges()
    elif unit == 9:
        _unit_batch()
    elif unit == 10:
        _unit_first()
    else:
        _unit_library()


def test_pipeline_units() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("tokenizer pipeline units", PIPELINE_UNITS, _unit)
    else:
        # one device context, no public call around these: one case after another (core/device_work_lock.mojo)
        check_cases_serial("tokenizer pipeline units", PIPELINE_UNITS, _unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
