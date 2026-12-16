# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The character-class pre-tokenizer steps of a tokenizer.json and the split rule they share (Hugging Face tokenizers
0.22.2, src/pre_tokenizers/{bert,whitespace,punctuation}.rs and src/tokenizer/normalizer.rs `split`).

THE STEPS (`class_split_from_json` fills the TextStep; the bodies have the pipeline's pre-tokenizer form):

  WhitespaceSplit    `whitespace_split_pre`: split on every white-space character (White_Space), removed
  Punctuation        `punctuation_pre`: split on every punctuation character (ASCII punctuation, or the P* lists of
                     the Rust crate the format calls, unicode_categories 0.1.1: tokenizer/impl/bert_classes_table.mojo)
                     with the step's behavior (default Isolated)
  BertPreTokenizer   `bert_pre_tokenize`: WhitespaceSplit, then Punctuation Isolated on each piece
  Whitespace         `whitespace_pre`: the matches of the regex `\\w+|[^\\w\\s]+` (maximal runs of word characters,
                     maximal runs of characters that are neither word nor white space), the rest removed; `\\w` is
                     Alphabetic, every mark, Nd, Pc and Join_Control (the property index of Alphabetic is kept in
                     the step's `number`)

THE SPLIT RULE (`split_by_behavior`), general in every behavior of the format: a piece is cut into alternating spans,
each MATCHED character a span of its own and the characters between two matches one span; then

  Removed             the matched spans are dropped
  Isolated            every span is a piece
  MergedWithPrevious  a matched span joins the piece before it (with none before, it stands alone)
  MergedWithNext      a matched span joins the piece after it (scanning from the end, symmetrically)
  Contiguous          consecutive spans with the same matched flag join
  invert              swaps the matched flag before the behavior

and an empty piece is never kept (Pieces.add drops it). Any other split that has its spans can use the same rule.

Cost (AGENTS.md "Care"): one pass over the piece's characters (a binary search over the category runs per character
off ASCII) and one over its spans. Serial by nature within one piece; the pipeline runs documents and pieces on every
core (tokenizer/pipeline.mojo).
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_STRING, json_member
from tokenizer.impl.bert_classes_table import BERT_PUNCTUATION_RANGES
from tokenizer.impl.unicode_steps import StepTables, char_at, UC_MARK, UC_ND, UC_PC
from tokenizer.text_normalize import bert_class_has
from tokenizer.step_types import (
    TextStep, Pieces, PRE_BERT, PRE_WHITESPACE, PRE_WHITESPACE_SPLIT, PRE_PUNCTUATION, SPLIT_REMOVED, SPLIT_ISOLATED,
    SPLIT_MERGED_WITH_PREVIOUS, SPLIT_MERGED_WITH_NEXT, SPLIT_CONTIGUOUS,
)
from tokenizer.vocab import added_white_space

comptime CLASS_WHITE_SPACE = 0
comptime CLASS_PUNCTUATION = 1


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
    raise Error("tokenizer: split behavior " + name + " is not one of Removed, Isolated, MergedWithPrevious, "
                + "MergedWithNext, Contiguous")


def class_split_from_json(doc: JsonDoc, node: Int, kind: Int, mut tables: StepTables) raises -> TextStep:
    """The step of kind PRE_BERT, PRE_WHITESPACE, PRE_WHITESPACE_SPLIT or PRE_PUNCTUATION; the tables it reads loaded
    once."""
    var step = TextStep(kind)
    if kind == PRE_PUNCTUATION:
        step.behavior = SPLIT_ISOLATED
        var b = json_member(doc, node, "behavior")
        if b >= 0 and doc.kind[b] != JSON_NULL:
            if doc.kind[b] != JSON_STRING:
                raise Error("TypeError: tokenizer: pre_tokenizer Punctuation behavior must be a string")
            step.behavior = split_behavior_code(doc.text[b])
    else:
        step.behavior = SPLIT_REMOVED
    if kind == PRE_WHITESPACE:
        tables.need_characters()  # \w: marks, Nd, Pc
        tables.need_properties()  # \w: Alphabetic
        step.number = -1
        for k in range(len(tables.property_names)):  # small-loop(the binary properties' names, once per load)
            if tables.property_names[k] == "Alphabetic":
                step.number = k
        if step.number < 0:
            raise Error("RuntimeError: tokenizer: the property table has no Alphabetic ranges")
    return step^


@always_inline
def is_bert_punctuation(tables: StepTables, cp: Int) -> Bool:
    """punctuation.rs `is_punc` / bert.rs `is_bert_punc`: ASCII punctuation (Rust's `is_ascii_punctuation`) or
    the crate's punctuation lists."""
    if cp < 0:
        return False
    if cp < 0x80:
        return (cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)
    return bert_class_has(BERT_PUNCTUATION_RANGES, cp)


def _in_pairs(pairs: List[Int], cp: Int) -> Bool:
    """Binary search over [first, last] pairs, ascending."""
    var lo = 0
    var hi = len(pairs) // 2 - 1
    while lo <= hi:  # small-loop(one binary search)
        var mid = (lo + hi) // 2
        if cp < pairs[2 * mid]:
            hi = mid - 1
        elif cp > pairs[2 * mid + 1]:
            lo = mid + 1
        else:
            return True
    return False


def is_word_char(step: TextStep, tables: StepTables, cp: Int) -> Bool:
    """The regex class `\\w` (Unicode): Alphabetic, marks, Nd, Pc, Join_Control."""
    if cp < 0:
        return False
    if cp < 0x80:
        return (cp >= 48 and cp <= 57) or (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122) or cp == 95
    if cp == 0x200C or cp == 0x200D:
        return True
    if tables.is_in(cp, UC_MARK | (1 << UC_ND) | (1 << UC_PC)):
        return True
    return _in_pairs(tables.property_ranges[step.number], cp)


def class_spans(tables: StepTables, cls: Int, piece: Span[UInt8, _], mut begin: List[Int], mut end: List[Int],
                mut matched: List[Bool]):
    """The spans of a character-predicate split (normalizer.rs, `Pattern for Fn(char) -> bool`): every character of
    the class a matched span of its own, the characters between two of them one unmatched span."""
    var n = len(piece)
    if n == 0:
        begin.append(0)
        end.append(0)
        matched.append(False)
        return
    var last = 0
    var p = 0
    while p < n:  # small-loop(the bytes of one piece: one pass)
        var c = char_at(piece, p)
        var hit = added_white_space(c[0]) if cls == CLASS_WHITE_SPACE else is_bert_punctuation(tables, c[0])
        if hit:
            if last < p:
                begin.append(last)
                end.append(p)
                matched.append(False)
            begin.append(p)
            end.append(p + c[1])
            matched.append(True)
            last = p + c[1]
        p += c[1]
    if n > last:
        begin.append(last)
        end.append(n)
        matched.append(False)


def split_by_behavior(begin: List[Int], end: List[Int], matched: List[Bool], behavior: Int, invert: Bool,
                      mut piece_begin: List[Int], mut piece_end: List[Int]):
    """The pieces the behavior keeps from the spans (normalizer.rs `split`), empty ones left out."""
    var m = len(begin)
    var pb = List[Int](capacity=m)
    var pe = List[Int](capacity=m)
    if behavior == SPLIT_MERGED_WITH_NEXT:
        var rb = List[Int](capacity=m)
        var re = List[Int](capacity=m)
        var previous = False
        var k = m - 1
        while k >= 0:  # small-loop(the spans of one piece, backwards)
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
        for k in range(m):  # small-loop(the spans of one piece)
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
    for k in range(len(pb)):  # small-loop(the pieces of one piece)
        if pe[k] > pb[k]:
            piece_begin.append(pb[k])
            piece_end.append(pe[k])


def class_split(tables: StepTables, cls: Int, behavior: Int, piece: Span[UInt8, _], mut piece_begin: List[Int],
                mut piece_end: List[Int]):
    """One character-class split of a piece: its pieces as byte ranges of `piece`."""
    var b = List[Int]()
    var e = List[Int]()
    var f = List[Bool]()
    class_spans(tables, cls, piece, b, e, f)
    split_by_behavior(b, e, f, behavior, False, piece_begin, piece_end)


def _add_all(piece: Span[UInt8, _], at_start: Bool, pb: List[Int], pe: List[Int], mut dst: Pieces):
    for k in range(len(pb)):  # small-loop(the pieces of one piece)
        dst.add(piece[pb[k] : pe[k]], at_start and pb[k] == 0)


def whitespace_split_pre(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool,
                         mut dst: Pieces) raises:
    var pb = List[Int]()
    var pe = List[Int]()
    class_split(tables, CLASS_WHITE_SPACE, SPLIT_REMOVED, piece, pb, pe)
    _add_all(piece, at_start, pb, pe, dst)


def punctuation_pre(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool,
                    mut dst: Pieces) raises:
    var pb = List[Int]()
    var pe = List[Int]()
    class_split(tables, CLASS_PUNCTUATION, step.behavior, piece, pb, pe)
    _add_all(piece, at_start, pb, pe, dst)


def bert_pre_tokenize(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool,
                      mut dst: Pieces) raises:
    """The white-space split (removed), then each piece split on punctuation (isolated)."""
    var wb = List[Int]()
    var we = List[Int]()
    class_split(tables, CLASS_WHITE_SPACE, SPLIT_REMOVED, piece, wb, we)
    for k in range(len(wb)):  # small-loop(the white-space pieces of one piece)
        var qb = List[Int]()
        var qe = List[Int]()
        class_split(tables, CLASS_PUNCTUATION, SPLIT_ISOLATED, piece[wb[k] : we[k]], qb, qe)
        for j in range(len(qb)):  # small-loop(the punctuation pieces of one piece)
            var b = wb[k] + qb[j]
            dst.add(piece[b : wb[k] + qe[j]], at_start and b == 0)


def whitespace_pre(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool,
                   mut dst: Pieces) raises:
    """The matches of `\\w+|[^\\w\\s]+` (leftmost, greedy): maximal runs of word characters (class 1) or of characters
    neither word nor white space (class 2); white space (class 0) belongs to no match."""
    var n = len(piece)
    var p = 0
    var run_class = 0
    var run_start = 0
    while p < n:  # small-loop(the bytes of one piece: one pass)
        var c = char_at(piece, p)
        var cls = 1 if is_word_char(step, tables, c[0]) else (0 if added_white_space(c[0]) else 2)
        if cls != run_class:
            if run_class != 0:
                dst.add(piece[run_start:p], at_start and run_start == 0)
            run_class = cls
            run_start = p
        p += c[1]
    if run_class != 0 and n > run_start:
        dst.add(piece[run_start:n], at_start and run_start == 0)
