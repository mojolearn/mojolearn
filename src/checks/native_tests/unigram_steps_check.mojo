# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Unigram model and the steps beside it, each against values worked out by hand from the rules their modules state
(the composed files under "steps" of the pinned Hugging Face answers are walked by the pipeline's own check):

  0   Metaspace as pre-tokenizer: the three prepend schemes, split on and off, a run of spaces, a replacement of
      another width
  1   Metaspace as decoder: the first token's replacements dropped, kept as spaces with "never"
  2   Metaspace's options: defaults, the older files' add_prefix_space, the refusals
  3   Nmt: dropped, turned into spaces, kept; the dropped first character reported
  4   StripAccents: nonspacing, spacing and enclosing marks, a letter beside them
  5   extended grapheme clusters: one text per break rule of UAX #29 (GB3 .. GB13), and the tables' Unicode version
  6   Precompiled over a trie this check writes: the shortest key answers for the whole short cluster, a cluster of six
      bytes or more character by character, an empty replacement, CR LF, the two forms of a child offset
  7   Precompiled's base64 and header: a map without keys changes nothing; the refusals
  8   a score's decimal text
  9   the Unigram search: equal sums keep the earliest start, unknown runs, a token listed twice, no unk_id
  10  an unknown run: the whole run's own id, its bytes' ids, the unknown token when one byte has none
  11  a JSON object of many members: a repeated name keeps its place and takes the last value; the unique reader
      refuses it

The cases are independent and run across the host cores. Host column only: these steps run on the host in every library.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.native_json_value import JsonDoc, json_count, json_item, json_number_int, json_parse, json_parse_unique
from tokenizer.encoding import string_bytes
from tokenizer.impl.grapheme import GraphemeTables, grapheme_end
from tokenizer.impl.unicode_class import UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_ranges import UNICODE_RANGES_VERSION
from tokenizer.metaspace import (
    Metaspace, METASPACE_ALWAYS, METASPACE_FIRST, METASPACE_NEVER, metaspace_apply, metaspace_decode, metaspace_from_json,
)
from tokenizer.nmt_accents import nmt_apply, strip_accents_apply, strip_accents_marks
from tokenizer.precompiled import Precompiled, precompiled_apply, precompiled_from_json, precompiled_lead
from tokenizer.unigram import Unigram, UnigramScratch, unigram_encode_piece, unigram_from_json, unigram_score

comptime UNIGRAM_STEPS_CASES = 12


def _text(bytes: List[UInt8]) -> String:
    var view = Span(bytes)
    var shown = String()
    for i in range(len(view)):  # small-loop(the bytes of one short text)
        shown += String(Int(view[i])) + " "
    return shown^


def _same(got: List[UInt8], want: String, label: String) raises:
    var w = string_bytes(want)
    var equal = len(got) == len(w)
    if equal:
        for i in range(len(w)):  # small-loop(the bytes of one short text)
            equal = equal and got[i] == w[i]
    require(equal, label + ": got bytes " + _text(got) + ", want " + _text(w))


def _ints(got: List[Int], want: List[Int], label: String) raises:
    var equal = len(got) == len(want)
    if equal:
        for i in range(len(want)):  # small-loop(a few values)
            equal = equal and got[i] == want[i]
    var shown = String()
    for i in range(len(got)):  # small-loop(a few values)
        shown += String(got[i]) + " "
    require(equal, label + ": got " + shown)


def _refused(json: String, which: Int, words: String, label: String) raises:
    """Reading `json` as a Metaspace (0), Precompiled (1) or Unigram (2) is refused with `words` in the text."""
    var said = String()
    try:
        var doc = JsonDoc()
        var root = json_parse(doc, string_bytes(json))
        if which == 0:
            _ = metaspace_from_json(doc, root)
        elif which == 1:
            _ = precompiled_from_json(doc, root)
        else:
            var arena = List[UInt8]()
            var offset = List[Int]()
            _ = unigram_from_json(doc, root, arena, offset)
    except error:
        said = String(error)
    require(said.find(words) >= 0, label + ": " + json + " answered '" + said + "', want a refusal with " + words)


# ---------------------------------------------------------------- Metaspace


def _cut(step: Metaspace, text: String, at_start: Bool, want: String, starts: List[Int], label: String) raises:
    var given = string_bytes(text)
    var rewritten = List[UInt8]()
    var got = List[Int]()
    metaspace_apply(step, Span(given), at_start, rewritten, got)
    _same(rewritten, want, label + " text")
    _ints(got, starts, label + " starts")


def _metaspace_cases(label: String) raises:
    var mark = string_bytes(String("▁"))  # three bytes
    var always = Metaspace(mark.copy(), METASPACE_ALWAYS, True)
    _cut(always, String("a  b"), False, String("▁a▁▁b"), [0, 4, 7], label + " always")
    _cut(always, String(" a"), False, String("▁a"), [0], label + " always, a leading space")
    _cut(always, String("▁a"), False, String("▁a"), [0], label + " always, a leading mark")
    _cut(always, String(""), True, String(""), List[Int](), label + " empty")
    _cut(always, String("a "), True, String("▁a▁"), [0, 4], label + " a trailing space")
    var first = Metaspace(mark.copy(), METASPACE_FIRST, True)
    _cut(first, String("a b"), True, String("▁a▁b"), [0, 4], label + " first, at the start")
    _cut(first, String("a b"), False, String("a▁b"), [0, 1], label + " first, elsewhere")
    var never = Metaspace(mark.copy(), METASPACE_NEVER, True)
    _cut(never, String("a b"), True, String("a▁b"), [0, 1], label + " never")
    var whole = Metaspace(mark^, METASPACE_ALWAYS, False)
    _cut(whole, String("a b"), True, String("▁a▁b"), [0], label + " split false")
    var one = Metaspace(string_bytes(String("_")), METASPACE_ALWAYS, True)
    _cut(one, String("a b"), True, String("_a_b"), [0, 2], label + " a one-byte replacement")


def _decode_cases(label: String) raises:
    var tokens = string_bytes(String("▁▁a▁▁b"))  # tokens "▁▁a", "▁", "▁b"
    var bounds: List[Int] = [0, 7, 10, 14]
    var text = List[UInt8]()
    var ends = List[Int]()
    metaspace_decode(
        Metaspace(string_bytes(String("▁")), METASPACE_ALWAYS, True), Span(tokens), bounds, text, ends
    )
    _same(text, String("a  b"), label + " always")
    _ints(ends, [0, 1, 2, 4], label + " always, bounds")
    var kept = List[UInt8]()
    var kept_ends = List[Int]()
    metaspace_decode(
        Metaspace(string_bytes(String("▁")), METASPACE_NEVER, True), Span(tokens), bounds, kept, kept_ends
    )
    _same(kept, String("  a  b"), label + " never")


def _option(json: String, scheme: Int, split: Bool, label: String) raises:
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(json))
    var step = metaspace_from_json(doc, root)
    require(step.prepend_scheme == scheme and step.split == split, label + ": " + json + " gave scheme "
            + String(step.prepend_scheme))


def _option_cases(label: String) raises:
    _option(String('{"replacement":"_"}'), METASPACE_ALWAYS, True, label)
    _option(String('{"replacement":"_","str_rep":"_","add_prefix_space":true}'), METASPACE_ALWAYS, True, label)
    # the library's answers (tokenizers 0.22.2, ~/mojolearn-evidence/tokenizer-hf2-20261216/probe-out.txt):
    # add_prefix_space false is read only beside "never"; true beside "never" is "never"
    _option(String('{"replacement":"_","add_prefix_space":false,"prepend_scheme":"never"}'), METASPACE_NEVER, True,
            label)
    _option(String('{"replacement":"_","add_prefix_space":true,"prepend_scheme":"never"}'), METASPACE_NEVER, True,
            label)
    _option(String('{"replacement":"_","prepend_scheme":"first","split":false}'), METASPACE_FIRST, False, label)
    _option(String('{"replacement":"_","prepend_scheme":"never","split":null}'), METASPACE_NEVER, True, label)
    _refused(String('{"replacement":"ab"}'), 0, String("replacement"), label)
    _refused(String('{"replacement":"_","prepend_scheme":"last"}'), 0, String("prepend_scheme"), label)
    _refused(String('{"replacement":"_","prepend_scheme":null}'), 0, String("prepend_scheme"), label)
    _refused(String('{"replacement":"_","str_rep":1}'), 0, String("str_rep"), label)
    _refused(String('{"replacement":"_","add_prefix_space":false}'), 0, String("does not match"), label)
    _refused(
        String('{"replacement":"_","prepend_scheme":"first","add_prefix_space":false}'), 0,
        String("does not match"), label
    )
    _refused(
        String('{"replacement":"_","prepend_scheme":"always","add_prefix_space":false}'), 0,
        String("does not match"), label
    )


# ---------------------------------------------------------------- Nmt, StripAccents


def _nmt_cases(label: String) raises:
    # U+0000 a U+0001 TAB U+000B CR LF b U+200B U+007F c U+FEFF U+00A0: NUL and U+00A0 stay
    var given: List[UInt8] = [
        0, 97, 1, 9, 11, 13, 10, 98, 0xE2, 0x80, 0x8B, 0x7F, 99, 0xEF, 0xBB, 0xBF, 0xC2, 0xA0
    ]
    var got = List[UInt8]()
    nmt_apply(Span(given), got)
    var want: List[UInt8] = [0, 97, 32, 32, 32, 98, 32, 99, 32, 0xC2, 0xA0]
    require(_text(got) == _text(want), label + ": got " + _text(got))
    var lead: List[UInt8] = [1, 97]
    var rest = List[UInt8]()
    nmt_apply(Span(lead), rest)
    _same(rest, String("a"), label + " after the first")


def _accent_cases(label: String) raises:
    var marks = strip_accents_marks()
    # e U+0301 (Mn), U+0915 U+093E (Mc), U+20DD (Me), U+00E9 (a letter: stays)
    var given: List[UInt8] = [
        0x65, 0xCC, 0x81, 0xE0, 0xA4, 0x95, 0xE0, 0xA4, 0xBE, 0xE2, 0x83, 0x9D, 0xC3, 0xA9
    ]
    var got = List[UInt8]()
    strip_accents_apply(marks, Span(given), got)
    var want: List[UInt8] = [0x65, 0xE0, 0xA4, 0x95, 0xC3, 0xA9]
    require(_text(got) == _text(want), label + ": got " + _text(got))
    var lead: List[UInt8] = [0xCC, 0x81, 0x65]
    var rest = List[UInt8]()
    strip_accents_apply(marks, Span(lead), rest)
    _same(rest, String("e"), label + " after the first")
    # marks encoded after Unicode 9.0.0 stay, as in the library: U+0898 (14.0), U+1ABF (13.0), U+07FD (11.0);
    # U+08D4 (9.0) goes
    var late: List[UInt8] = [0x61, 0xE0, 0xA2, 0x98, 0xE1, 0xAA, 0xBF, 0xDF, 0xBD, 0xE0, 0xA3, 0x94]
    var kept = List[UInt8]()
    strip_accents_apply(marks, Span(late), kept)
    var kept_want: List[UInt8] = [0x61, 0xE0, 0xA2, 0x98, 0xE1, 0xAA, 0xBF, 0xDF, 0xBD]
    require(_text(kept) == _text(kept_want), label + ": marks after Unicode 9.0.0: got " + _text(kept))


# ---------------------------------------------------------------- grapheme clusters


def _clusters(t: GraphemeTables, text: List[UInt8], ends: List[Int], label: String) raises:
    var got = List[Int]()
    var p = 0
    while p < len(text):  # small-loop(the clusters of one short text)
        p = grapheme_end(t, Span(text), p)
        got.append(p)
    _ints(got, ends, label)


def _grapheme_cases(label: String) raises:
    require(String(UNICODE_RANGES_VERSION) == String(UNICODE_VERSION_PINNED), label + ": the tables' Unicode version")
    var t = GraphemeTables()
    _clusters(t, [97, 13, 10, 10, 13, 97], [1, 3, 4, 5, 6], label + " GB3, GB4, GB5")
    # U+1100 U+1161 U+11A8, U+AC00 U+11A8, U+AC01 U+1161
    _clusters(t, [
        0xE1, 0x84, 0x80, 0xE1, 0x85, 0xA1, 0xE1, 0x86, 0xA8, 0xEA, 0xB0, 0x80, 0xE1, 0x86, 0xA8, 0xEA, 0xB0, 0x81, 0xE1,
        0x85, 0xA1
    ], [9, 15, 18, 21], label + " GB6, GB7, GB8")
    # a U+0301 b; U+0915 U+093E c; U+0600 d
    _clusters(t, [97, 0xCC, 0x81, 98, 0xE0, 0xA4, 0x95, 0xE0, 0xA4, 0xBE, 99, 0xD8, 0x80, 100], [3, 4, 10, 11, 14],
              label + " GB9, GB9a, GB9b")
    # U+0915 U+094D U+0924 joined; U+0915 U+0924 not; U+0915 U+094D U+200C U+0924 not (U+200C is no conjunct extender)
    _clusters(t, [0xE0, 0xA4, 0x95, 0xE0, 0xA5, 0x8D, 0xE0, 0xA4, 0xA4, 0xE0, 0xA4, 0x95], [9, 12], label + " GB9c")
    _clusters(t, [0xE0, 0xA4, 0x95, 0xE0, 0xA5, 0x8D, 0xE2, 0x80, 0x8C, 0xE0, 0xA4, 0xA4], [9, 12],
              label + " GB9c, a non-joiner")
    # U+00A9 U+200D U+00A9 joined; a U+200D U+00A9 not
    _clusters(t, [0xC2, 0xA9, 0xE2, 0x80, 0x8D, 0xC2, 0xA9, 97, 0xE2, 0x80, 0x8D, 0xC2, 0xA9], [7, 11, 13],
              label + " GB11")
    # three regional indicators: a pair, then one
    _clusters(t, [0xF0, 0x9F, 0x87, 0xAB, 0xF0, 0x9F, 0x87, 0xB7, 0xF0, 0x9F, 0x87, 0xAB], [8, 12], label + " GB12")


# ---------------------------------------------------------------- Precompiled


def _put32(mut data: List[UInt8], at: Int, value: Int):
    for k in range(4):  # small-loop(four bytes)
        data[at + k] = UInt8((value >> (8 * k)) & 255)


def _charsmap(keys: List[List[UInt8]], values: List[String]) -> List[UInt8]:
    """The bytes of a map with these keys: every node's children get a block of 256 units of their own."""
    var blocks = 2
    for k in range(len(keys)):  # small-loop(a few keys)
        blocks += len(keys[k])
    var units = List[Int](length=256 * blocks, fill=0)
    var base_of = List[Int](length=256 * blocks, fill=0)
    var made = 256
    units[0] = (1 << 10) | 0x200  # offset 256, in the form shifted by 8
    var texts = List[UInt8]()
    for k in range(len(keys)):  # small-loop(a few keys)
        var base = 256
        var last = 0
        for i in range(len(keys[k])):  # small-loop(the bytes of one key)
            last = base ^ Int(keys[k][i])
            if base_of[last] == 0:
                made += 256
                base_of[last] = made
                units[last] = ((last ^ made) << 10) | Int(keys[k][i])
            base = base_of[last]
        units[last] |= 0x100
        units[base] = len(texts) | 0x80000000
        var value = string_bytes(values[k])
        for i in range(len(value)):  # small-loop(the bytes of one value)
            texts.append(value[i])
        texts.append(0)
    var data = List[UInt8](length=4 + 4 * len(units), fill=UInt8(0))
    _put32(data, 0, 4 * len(units))
    for i in range(len(units)):  # small-loop(the units of one small map)
        _put32(data, 4 + 4 * i, units[i])
    for i in range(len(texts)):  # small-loop(the texts of one small map)
        data.append(texts[i])
    return data^


def _mapped(step: Precompiled, text: List[UInt8], want: String, label: String) raises:
    var got = List[UInt8]()
    precompiled_apply(step, Span(text), got)
    _same(got, want, label)


def _precompiled_cases(label: String) raises:
    # a -> x; a U+0301 -> y (never reached: a is shorter); U+FB01 -> fi; CR -> a space; U+00AD -> nothing
    var one: List[UInt8] = [97]
    var two: List[UInt8] = [97, 0xCC, 0x81]
    var three: List[UInt8] = [0xEF, 0xAC, 0x81]
    var four: List[UInt8] = [13]
    var five: List[UInt8] = [0xC2, 0xAD]
    var keys = List[List[UInt8]]()
    keys.append(one^)
    keys.append(two^)
    keys.append(three^)
    keys.append(four^)
    keys.append(five^)
    var values: List[String] = [String("x"), String("y"), String("fi"), String(" "), String("")]
    var step = Precompiled(_charsmap(keys, values))
    _mapped(step, [97, 98, 97], String("xbx"), label + " ASCII")
    _mapped(step, [0xEF, 0xAC, 0x81, 98], String("fib"), label + " a three-byte key")
    _mapped(step, [97, 0xCC, 0x81, 98], String("xb"), label + " a short cluster is replaced whole")
    var seven: List[UInt8] = [97, 0xCC, 0x81, 0xCC, 0x81, 0xCC, 0x81]
    var by_characters = List[UInt8]()
    precompiled_apply(step, Span(seven), by_characters)
    seven[0] = 120
    require(_text(by_characters) == _text(seven), label + " a cluster of seven bytes goes by characters: got "
            + _text(by_characters))
    _mapped(step, [13, 10, 10, 13], String(" \n "), label + " CR LF is one cluster")
    _mapped(step, [0xC2, 0xAD, 97], String("x"), label + " an empty replacement")
    var zero: List[UInt8] = [0, 98]
    var same = List[UInt8]()
    precompiled_apply(step, Span(zero), same)
    require(_text(same) == _text(zero), label + " a zero byte begins no key: got " + _text(same))


def _precompiled_lead_cases(label: String) raises:
    """THE LEAD through the step (`precompiled_lead`), by hand from tokenizers 0.22.2 precompiled.rs `replace` and
    normalizer.rs `transform_range`: an output character with change <= 0 stands on the input character at the cursor;
    the lead (k = 1: the text's first character) is the output prefix standing on it or inserted at cursor <= 1."""
    # U+200B -> nothing, U+FB01 -> fi, U+00AD -> nothing
    var zwsp: List[UInt8] = [0xE2, 0x80, 0x8B]
    var lig: List[UInt8] = [0xEF, 0xAC, 0x81]
    var shy: List[UInt8] = [0xC2, 0xAD]
    var keys = List[List[UInt8]]()
    keys.append(zwsp^)
    keys.append(lig^)
    keys.append(shy^)
    var values: List[String] = [String(""), String("fi"), String("")]
    var step = Precompiled(_charsmap(keys, values))
    # U+200B "ab cd": the removal at the very start is lost (no entry before it), so "a" (0) stands on U+200B: 1
    var a: List[UInt8] = [0xE2, 0x80, 0x8B, 97, 98, 32, 99, 100]
    require(precompiled_lead(step, Span(a), 3) == 1, label + " a first character mapped to nothing")
    # U+FB01 "xy": f (0) stands on U+FB01, i (+1) is inserted at cursor 1 <= 1: "fi", 2
    var b: List[UInt8] = [0xEF, 0xAC, 0x81, 120, 121]
    require(precompiled_lead(step, Span(b), 3) == 2, label + " a first character mapped to two")
    # "a" U+00AD "b": the removal adds -1 to "a"'s change; "a" stands on "a": 1
    var c: List[UInt8] = [97, 0xC2, 0xAD, 98]
    require(precompiled_lead(step, Span(c), 1) == 1, label + " a removal after the first character")
    # U+00AD "ab" (two bytes first): lost at the start; "a" stands on U+00AD: 1
    var d: List[UInt8] = [0xC2, 0xAD, 97, 98]
    require(precompiled_lead(step, Span(d), 2) == 1, label + " a two-byte first character mapped to nothing")
    # nothing mapped: the first character, 1
    var e: List[UInt8] = [120, 121]
    require(precompiled_lead(step, Span(e), 1) == 1, label + " nothing mapped")


def _header_cases(label: String) raises:
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(String('{"precompiled_charsmap":"BAAAAAAAAAA="}')))
    var step = precompiled_from_json(doc, root)  # size 4, one unit 0: no keys
    _mapped(step, [97, 0xC3, 0xA9], String("aé"), label + " a map without keys")
    var bare = JsonDoc()  # the padding left out: the same map
    var bare_root = json_parse(bare, string_bytes(String('{"precompiled_charsmap":"BAAAAAAAAAA"}')))
    _mapped(precompiled_from_json(bare, bare_root), [97], String("a"), label + " base64 without its padding")
    _refused(String('{"precompiled_charsmap":"BAAAAAAAA"}'), 1, String("base64"), label)
    # size 6 is read as one unit (6 // 4), the texts start after it; texts that are no UTF-8 (0xFF) are refused
    _refused(String('{"precompiled_charsmap":"BgAAAAAAAAD/"}'), 1, String("UTF-8"), label)
    _refused(String('{"precompiled_charsmap":"AAAAAA=="}'), 1, String("no trie"), label)
    _refused(String('{"precompiled_charsmap":"BAAA*AAAAAA="}'), 1, String("base64"), label)
    _refused(String('{"precompiled_charsmap":"CAAAAAAAAAA="}'), 1, String("does not fit"), label)
    _refused(String('{"precompiled_charsmap":null}'), 1, String("not a string"), label)


# ---------------------------------------------------------------- Unigram


def _score_cases(label: String) raises:
    require(unigram_score(String("0")) == 0.0, label + " 0")
    require(unigram_score(String("-1.5")) == -1.5, label + " -1.5")
    require(unigram_score(String("-12.250")) == -12.25, label + " -12.250")
    require(unigram_score(String("25e-2")) == 0.25, label + " 25e-2")
    require(unigram_score(String("1.5E+3")) == 1500.0, label + " 1.5E+3")
    # twenty digits fit the integer, the two after them only scale it
    var large = Float64(UInt64(12345678901234567890)) * 100.0
    require(unigram_score(String("1234567890123456789012")) == large, label + " past the integer's range")
    # 17 digits: the integer is rounded first, then divided once
    var twice = -(Float64(UInt64(20122928619384766)) / 1e16)
    require(unigram_score(String("-2.0122928619384766")) == twice, label + " 17 digits")
    _refused(String('{"vocab":[["a",NaN]]}'), 2, String("not a score"), label)
    _refused(String('{"vocab":[["a",1e999]]}'), 2, String("out of range"), label)
    _refused(String('{"vocab":[["a",-1]],"unk_id":1}'), 2, String("unk_id 1"), label)
    _refused(String('{"vocab":[],"unk_id":0}'), 2, String("empty"), label)
    _refused(String('{"vocab":{"a":1}}'), 2, String("not a list"), label)


def _model(json: String) raises -> Unigram:
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(json))
    var arena = List[UInt8]()
    var offset = List[Int]()
    return unigram_from_json(doc, root, arena, offset)


def _ids(m: Unigram, mut w: UnigramScratch, text: String, want: List[Int], label: String) raises:
    var given = string_bytes(text)
    var got = List[Int]()
    unigram_encode_piece(m, Span(given), w, got)
    _ints(got, want, label + " '" + text + "'")


def _search_cases(label: String) raises:
    var w = UnigramScratch()  # one scratch over pieces of every length, as a worker keeps it
    var m = _model(String(
        '{"unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0],["b",-1.0],["ab",-2.0],["ba",-2.0],["aba",-3.0]]}'
    ))
    _ids(m, w, String("aba"), [5], label)
    _ids(m, w, String("ab"), [3], label)
    _ids(m, w, String("bab"), [2, 3], label)  # b + ab and ba + b are both -3
    _ids(m, w, String("x ab"), [0, 3], label)
    _ids(m, w, String("a日本b"), [1, 0, 2], label)
    _ids(m, w, String(""), List[Int](), label)
    var twice = _model(String('{"unk_id":0,"vocab":[["<unk>",0],["a",-5],["a",-1],["aa",-3]]}'))
    _ids(twice, w, String("aa"), [2, 2], label + " a token listed twice")  # -2 by the last score, against -3
    var bare = _model(String('{"unk_id":null,"vocab":[["a",-1]]}'))
    _ids(bare, w, String("aa"), [0, 0], label + " no unk_id")
    var said = String()
    try:
        _ids(bare, w, String("ab"), List[Int](), label)
    except error:
        said = String(error)
    require(said.find("unk_id is missing") >= 0, label + ": an unknown character without unk_id answered '" + said + "'")


def _unknown_cases(label: String) raises:
    var w = UnigramScratch()
    # the lowest score is 30, so an unknown character gives 20: x + y unknown (40) is above the token xy (30), and the
    # run's own text is then that token
    var high = _model(String('{"unk_id":0,"vocab":[["<unk>",30],["xy",30]]}'))
    _ids(high, w, String("xy"), [1], label + " the run's own id")
    _ids(high, w, String("xyxy"), [0], label + " a run with no id")
    var json = String('{"unk_id":0,"vocab":[["<unk>",0],["a",-1],["<0x78>",-4],["<0xC3>",-4],["<0xA9>",-4]]')
    var bytes = _model(json + ',"byte_fallback":true}')
    _ids(bytes, w, String("axéa"), [1, 2, 3, 4, 1], label + " bytes")
    _ids(bytes, w, String("axya"), [1, 0, 1], label + " a byte without a token")
    var plain = _model(json + "}")
    _ids(plain, w, String("axéa"), [1, 0, 1], label + " byte_fallback absent")
    # the unknown token's own text matched in the text joins the run beside it (model.rs encode_optimized: the
    # backtrack joins every node whose id is unk_id): "<unk>" (0) then x unknown (-14) is one run, one id
    _ids(plain, w, String("a<unk>xa"), [1, 0, 1], label + " the unknown token's text joins a run")


# ---------------------------------------------------------------- JSON


def _json_cases(label: String) raises:
    var json = String("{")
    for k in range(100):  # small-loop(the members of one object)
        json += '"k' + String(k) + '":' + String(k) + ","
    json += '"k3":1003,"k60":1060}'
    var doc = JsonDoc()
    var root = json_parse(doc, string_bytes(json))
    require(json_count(doc, root) == 100, label + ": " + String(json_count(doc, root)) + " members, want 100")
    for k in range(100):  # small-loop(the members of one object)
        var want = k + 1000 if k == 3 or k == 60 else k
        require(doc.names[root][k] == "k" + String(k) and json_number_int(doc, json_item(doc, root, k)) == want,
                label + ": member " + String(k))
    var said = String()
    try:
        var other = JsonDoc()
        _ = json_parse_unique(other, string_bytes(json))
    except error:
        said = String(error)
    require(said.find("duplicate object key") >= 0, label + ": the unique reader answered '" + said + "'")


def run_case(index: Int) raises:
    var label = "unigram_steps case " + String(index)
    if index == 0:
        _metaspace_cases(label)
    elif index == 1:
        _decode_cases(label)
    elif index == 2:
        _option_cases(label)
    elif index == 3:
        _nmt_cases(label)
    elif index == 4:
        _accent_cases(label)
    elif index == 5:
        _grapheme_cases(label)
    elif index == 6:
        _precompiled_cases(label)
        _precompiled_lead_cases(label)
    elif index == 7:
        _header_cases(label)
    elif index == 8:
        _score_cases(label)
    elif index == 9:
        _search_cases(label)
    elif index == 10:
        _unknown_cases(label)
    else:
        _json_cases(label)


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_unigram_steps() raises:
    check_cases("unigram_steps", UNIGRAM_STEPS_CASES, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
