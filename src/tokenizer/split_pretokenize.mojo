# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The character-class pre-tokenizer steps of a tokenizer.json and the split rule they share (Hugging Face tokenizers
0.22.2, src/pre_tokenizers/{bert,whitespace,punctuation}.rs and src/tokenizer/normalizer.rs `split`).

THE STEPS (`split_step_from_json`):

  WhitespaceSplit    split on every white-space character (White_Space), the character removed
  Punctuation        split on every punctuation character (ASCII punctuation or general category P*), with the
                     step's `behavior` (default Isolated)
  BertPreTokenizer   WhitespaceSplit, then Punctuation Isolated on each piece
  Whitespace         the pieces of the regex `\\w+|[^\\w\\s]+`: maximal runs of word characters and maximal runs of
                     characters that are neither word nor white space; white space removed

THE SPLIT RULE (`split_by_behavior`), general in every behavior the format names: a segment is cut into alternating
spans, each MATCHED character a span of its own and the characters between matches one span; the behavior then
decides the pieces:

  Removed             the matched spans are dropped
  Isolated            every span is a piece
  MergedWithPrevious  a matched span joins the piece before it (the first, with none before, stands alone)
  MergedWithNext      a matched span joins the piece after it (scanning from the end, symmetrically)
  Contiguous          consecutive spans with the same matched flag join
  invert              swaps the matched flag before the behavior

and an empty piece is never kept. Any other split (a regex, a string) gives its spans to the same rule.

OUTPUT (the form every pre-tokenizer step of the tokenizer shares, as tokenizer/metaspace.mojo's): the kept bytes are
appended to `text` and the offset in `text` where each piece starts to `starts` (a piece ends where the next starts,
the last at `len(text)`); a segment with no piece appends nothing.

Cost (AGENTS.md "Care"): one pass over the segment's code points (a binary search per code point off ASCII) and one
over its spans; the bytes are copied once. Serial by nature within one segment; the callers run whole documents on
separate cores.
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_STRING, json_member
from tokenizer.impl.unicode_props import UnicodeProps, is_ascii_punctuation, utf8_at, utf8_width

comptime SPLIT_REMOVED = 0
comptime SPLIT_ISOLATED = 1
comptime SPLIT_MERGED_WITH_PREVIOUS = 2
comptime SPLIT_MERGED_WITH_NEXT = 3
comptime SPLIT_CONTIGUOUS = 4

comptime CLASS_WHITE_SPACE = 0
comptime CLASS_PUNCTUATION = 1

comptime PRE_WHITESPACE_SPLIT = 0
comptime PRE_PUNCTUATION = 1
comptime PRE_BERT = 2
comptime PRE_WHITESPACE = 3


struct SplitStep(Copyable, Movable):
    """One character-class pre-tokenizer step: PRE_* and, for Punctuation, its SPLIT_* behavior."""

    var kind: Int
    var behavior: Int

    def __init__(out self, kind: Int, behavior: Int):
        self.kind = kind
        self.behavior = behavior


def split_step_kind(name: String) -> Int:
    """The PRE_* of a pre-tokenizer type this module executes, or -1."""
    if name == "WhitespaceSplit":
        return PRE_WHITESPACE_SPLIT
    if name == "Punctuation":
        return PRE_PUNCTUATION
    if name == "BertPreTokenizer":
        return PRE_BERT
    if name == "Whitespace":
        return PRE_WHITESPACE
    return -1


def split_behavior_code(name: String) raises -> Int:
    """The format's SplitDelimiterBehavior names."""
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
    raise Error("ValueError: tokenizer: split behavior " + name + " is not one of Removed, Isolated, "
                + "MergedWithPrevious, MergedWithNext, Contiguous")


def split_step_from_json(doc: JsonDoc, step: Int) raises -> SplitStep:
    var t = json_member(doc, step, "type")
    var name = doc.text[t].copy() if t >= 0 and doc.kind[t] == JSON_STRING else String("None")
    var kind = split_step_kind(name)
    if kind < 0:
        raise Error("tokenizer: pre_tokenizer step " + name + " is not a character-class split")
    var behavior = SPLIT_REMOVED
    if kind == PRE_PUNCTUATION:
        behavior = SPLIT_ISOLATED
        var b = json_member(doc, step, "behavior")
        if b >= 0 and doc.kind[b] != JSON_NULL:
            if doc.kind[b] != JSON_STRING:
                raise Error("TypeError: tokenizer: pre_tokenizer Punctuation behavior must be a string")
            behavior = split_behavior_code(doc.text[b])
    return SplitStep(kind, behavior)


@always_inline
def is_bert_punctuation(props: UnicodeProps, cp: Int) -> Bool:
    """punctuation.rs `is_punc` and bert.rs `is_bert_punc`: ASCII punctuation or general category P*."""
    if cp < 0x80:
        return is_ascii_punctuation(cp)
    return props.is_punctuation(cp)


@always_inline
def _in_class(props: UnicodeProps, cls: Int, cp: Int) -> Bool:
    if cls == CLASS_WHITE_SPACE:
        return props.is_white_space(cp)
    return is_bert_punctuation(props, cp)


def class_spans(props: UnicodeProps, cls: Int, seg: Span[UInt8, _], mut begin: List[Int], mut end: List[Int],
                mut matched: List[Bool]):
    """The spans of a character-predicate split (normalizer.rs `Pattern for Fn(char) -> bool`): every character of
    the class a matched span of its own, the characters between two of them one unmatched span. An empty segment is
    one empty unmatched span."""
    var n = len(seg)
    if n == 0:
        begin.append(0)
        end.append(0)
        matched.append(False)
        return
    var last = 0
    var p = 0
    while p < n:  # small-loop(the bytes of one segment: one pass)
        var w = utf8_width(seg[p])
        if _in_class(props, cls, utf8_at(seg, p)):
            if last < p:
                begin.append(last)
                end.append(p)
                matched.append(False)
            begin.append(p)
            end.append(p + w)
            matched.append(True)
            last = p + w
        p += w
    if n > last:
        begin.append(last)
        end.append(n)
        matched.append(False)


def split_by_behavior(begin: List[Int], end: List[Int], matched: List[Bool], behavior: Int, invert: Bool,
                      mut piece_begin: List[Int], mut piece_end: List[Int]):
    """The pieces the behavior keeps from the spans (normalizer.rs `split`), empty pieces left out."""
    var m = len(begin)
    var pb = List[Int](capacity=m)
    var pe = List[Int](capacity=m)
    if behavior == SPLIT_MERGED_WITH_NEXT:
        # from the end: a matched span joins the piece after it
        var rb = List[Int](capacity=m)
        var re = List[Int](capacity=m)
        var previous = False
        var k = m - 1
        while k >= 0:  # small-loop(the spans of one segment, backwards)
            var hit = matched[k] != invert
            if hit and not previous and len(rb) > 0:
                rb[len(rb) - 1] = begin[k]
            else:
                rb.append(begin[k])
                re.append(end[k])
            previous = hit
            k -= 1
        var j = len(rb) - 1
        while j >= 0:  # small-loop(the pieces, back in order)
            pb.append(rb[j])
            pe.append(re[j])
            j -= 1
    else:
        var previous = False
        for k in range(m):  # small-loop(the spans of one segment)
            var hit = matched[k] != invert
            if behavior == SPLIT_REMOVED:
                if not hit:
                    pb.append(begin[k])
                    pe.append(end[k])
            elif behavior == SPLIT_ISOLATED:
                pb.append(begin[k])
                pe.append(end[k])
            elif behavior == SPLIT_MERGED_WITH_PREVIOUS:
                if hit and not previous and len(pb) > 0:
                    pe[len(pe) - 1] = end[k]
                else:
                    pb.append(begin[k])
                    pe.append(end[k])
            else:  # SPLIT_CONTIGUOUS
                if hit == previous and len(pb) > 0:
                    pe[len(pe) - 1] = end[k]
                else:
                    pb.append(begin[k])
                    pe.append(end[k])
            previous = hit
    for k in range(len(pb)):  # small-loop(the pieces of one segment)
        if pe[k] > pb[k]:
            piece_begin.append(pb[k])
            piece_end.append(pe[k])


def _emit(seg: Span[UInt8, _], pb: List[Int], pe: List[Int], mut text: List[UInt8], mut starts: List[Int]):
    for k in range(len(pb)):  # small-loop(the pieces of one segment)
        starts.append(len(text))
        for i in range(pb[k], pe[k]):  # small-loop(the bytes of one piece)
            text.append(seg[i])


def class_split(props: UnicodeProps, cls: Int, behavior: Int, seg: Span[UInt8, _], mut piece_begin: List[Int],
                mut piece_end: List[Int]):
    """One character-class split of a segment: its pieces as byte ranges of `seg`."""
    var b = List[Int]()
    var e = List[Int]()
    var f = List[Bool]()
    class_spans(props, cls, seg, b, e, f)
    split_by_behavior(b, e, f, behavior, False, piece_begin, piece_end)


def _word_runs(props: UnicodeProps, seg: Span[UInt8, _], mut pb: List[Int], mut pe: List[Int]):
    """The matches of `\\w+|[^\\w\\s]+` (leftmost, greedy): maximal runs of one class, word (1) or neither word nor
    white space (2); white space (0) belongs to no match."""
    var n = len(seg)
    var p = 0
    var run_class = 0
    var run_start = 0
    while p < n:  # small-loop(the bytes of one segment: one pass)
        var cp = utf8_at(seg, p)
        var c = 1 if props.is_word(cp) else (0 if props.is_white_space(cp) else 2)
        if c != run_class:
            if run_class != 0:
                pb.append(run_start)
                pe.append(p)
            run_class = c
            run_start = p
        p += utf8_width(seg[p])
    if run_class != 0 and n > run_start:
        pb.append(run_start)
        pe.append(n)


def split_step_apply(step: SplitStep, props: UnicodeProps, seg: Span[UInt8, _], mut text: List[UInt8],
                     mut starts: List[Int]):
    """The step over one segment: its pieces' bytes appended to `text`, each piece's start to `starts`."""
    var pb = List[Int]()
    var pe = List[Int]()
    if step.kind == PRE_WHITESPACE_SPLIT:
        class_split(props, CLASS_WHITE_SPACE, SPLIT_REMOVED, seg, pb, pe)
    elif step.kind == PRE_PUNCTUATION:
        class_split(props, CLASS_PUNCTUATION, step.behavior, seg, pb, pe)
    elif step.kind == PRE_WHITESPACE:
        _word_runs(props, seg, pb, pe)
    else:  # PRE_BERT: the white-space split, then each piece split on punctuation, isolated
        var wb = List[Int]()
        var we = List[Int]()
        class_split(props, CLASS_WHITE_SPACE, SPLIT_REMOVED, seg, wb, we)
        for k in range(len(wb)):  # small-loop(the white-space pieces of one segment)
            var qb = List[Int]()
            var qe = List[Int]()
            class_split(props, CLASS_PUNCTUATION, SPLIT_ISOLATED, seg[wb[k] : we[k]], qb, qe)
            for j in range(len(qb)):  # small-loop(the punctuation pieces of one piece)
                pb.append(wb[k] + qb[j])
                pe.append(wb[k] + qe[j])
    _emit(seg, pb, pe, text, starts)
