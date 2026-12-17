# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pre-tokenizer steps Split, ByteLevel, Digits, CharDelimiterSplit,
Metaspace, UnicodeScripts and FixedLength (tokenizer/step_types.mojo, the
pre-tokenizer form), and `split_at_matches`, which every step that cuts at
matches uses. One linear pass each
over one piece; serial by nature."""
from tokenizer.impl.scripts_table import (
    LIBRARY_SCRIPTS, LIBRARY_SCRIPT_ANY, LIBRARY_SCRIPT_HAN, LIBRARY_SCRIPT_HIRAGANA, LIBRARY_SCRIPT_KATAKANA,
)
from tokenizer.impl.unicode_steps import StepTables, char_at, UC_NUMBER
from tokenizer.metaspace import metaspace_apply, metaspace_lead
from tokenizer.normalize_steps import byte_level_text, step_matches
from tokenizer.split_pretokenize import split_by_behavior
from tokenizer.step_types import TextStep, Pieces, SPLIT_REMOVED, SPLIT_ISOLATED, SPLIT_CONTIGUOUS


def split_at_matches(
    piece: Span[UInt8, _], found: List[Int], behavior: Int, invert: Bool, lead: Int, mut dst: Pieces
):
    """The piece cut at its matches (`found`, [start, end] pairs, ascending),
    each match and each stretch between two of them one span, under the rule
    of tokenizer/split_pretokenize.mojo `split_by_behavior`."""
    var begin = List[Int]()
    var end = List[Int]()
    var is_match = List[Bool]()
    var at = 0
    for k in range(0, len(found), 2):  # small-loop(one piece's matches)
        if found[k] != at:
            begin.append(at)
            end.append(found[k])
            is_match.append(False)
        begin.append(found[k])
        end.append(found[k + 1])
        is_match.append(True)
        at = found[k + 1]
    if at != len(piece):
        begin.append(at)
        end.append(len(piece))
        is_match.append(False)
    var piece_begin = List[Int]()
    var piece_end = List[Int]()
    split_by_behavior(begin, end, is_match, behavior, invert, piece_begin, piece_end)
    for k in range(len(piece_begin)):  # small-loop(one piece's pieces)
        dst.add(piece[piece_begin[k] : piece_end[k]], lead - piece_begin[k])


def pre_split(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    var found = List[Int]()
    step_matches(step, piece, found)
    split_at_matches(piece, found, step.behavior, step.flag_a, lead, dst)


def pre_digits(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    """Cut at the numbers (Rust's `char::is_numeric`: Nd, Nl, No): each its
    own piece, or each run of them."""
    var found = List[Int]()
    var i = 0
    while i < len(piece):  # small-loop(one piece's characters)
        var s = char_at(piece, i)
        var number = (s[0] >= 48 and s[0] <= 57) if s[0] < 128 else tables.is_in(s[0], UC_NUMBER)
        if number:
            found.append(i)
            found.append(i + s[1])
        i += s[1]
    split_at_matches(piece, found, SPLIT_ISOLATED if step.flag_a else SPLIT_CONTIGUOUS, False, lead, dst)


def pre_delimiter(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    var found = List[Int]()
    step_matches(step, piece, found)
    split_at_matches(piece, found, SPLIT_REMOVED, False, lead, dst)


def pre_byte_level(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    """A space put before a piece that does not start with one
    (add_prefix_space), the byte-level cut (use_regex), then every byte as its
    character."""
    var text = List[UInt8](capacity=len(piece) + 1)
    var lead_text = lead
    if step.flag_a and (len(piece) == 0 or piece[0] != 32):
        text.append(32)
        # `prepend`: the space takes the first character's span, so it is in the lead when that character is
        lead_text = lead + 1 if lead > 0 else 0
    text.extend(piece)
    var mapped = List[UInt8](capacity=2 * len(text))
    if not step.flag_b:
        byte_level_text(Span(text), mapped)
        dst.add(Span(mapped), _mapped_lead(Span(text), lead_text))
        return
    var found = List[Int]()
    step_matches(step, Span(text), found)
    var cut = Pieces()
    split_at_matches(Span(text), found, SPLIT_ISOLATED, False, lead_text, cut)
    for k in range(cut.count()):  # small-loop(one piece's pieces)
        mapped.clear()
        var part = Span(cut.text)[cut.starts[k] : cut.end(k)]
        byte_level_text(part, mapped)
        dst.add(Span(mapped), _mapped_lead(part, cut.lead[k]))


def _mapped_lead(text: Span[UInt8, _], lead: Int) -> Int:
    """The lead of `text` after every byte became its byte-level character: the reference's transform gives a
    byte's character the span of the byte's character (the first byte replaces, the others are inserted after it),
    so the lead is the mapped length of the lead's bytes. 0 costs nothing."""
    if lead <= 0:
        return 0
    var prefix = List[UInt8](capacity=2 * lead)
    byte_level_text(text[0 : min(lead, len(text))], prefix)
    return len(prefix)


def pre_metaspace(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    var text = List[UInt8](capacity=2 * len(piece) + 4)
    var starts = List[Int]()
    metaspace_apply(step.metaspace.value(), piece, lead > 0, text, starts)
    var lead_text = metaspace_lead(step.metaspace.value(), piece, lead, len(text))
    for k in range(len(starts)):  # small-loop(one piece's pieces)
        var stop = starts[k + 1] if k + 1 < len(starts) else len(text)
        dst.add(Span(text)[starts[k] : stop], lead_text - starts[k])


def library_script(cp: Int) -> Int:
    """The script the reference library's own table gives `cp` (impl/scripts_table.mojo, generated from its
    scripts.rs `get_script`), LIBRARY_SCRIPT_ANY for a code point it does not list: one binary search over the
    fixed-width records, no parse and no allocation."""
    if cp < 0:
        return LIBRARY_SCRIPT_ANY
    var records = StaticString(LIBRARY_SCRIPTS).as_bytes()
    var lo = 0
    var hi = len(records) // 15 - 1
    while lo <= hi:  # small-loop(one binary search)
        var mid = (lo + hi) // 2
        var first = _hex_at(records, 15 * mid, 6)
        if cp < first:
            hi = mid - 1
        elif cp > _hex_at(records, 15 * mid + 6, 6):
            lo = mid + 1
        else:
            return _hex_at(records, 15 * mid + 12, 3)
    return LIBRARY_SCRIPT_ANY


@always_inline
def _hex_at(b: Span[UInt8, _], at: Int, digits: Int) -> Int:
    var v = 0
    for k in range(digits):  # small-loop(a few hex digits)
        var c = Int(b[at + k])
        v = 16 * v + (c - 48 if c <= 57 else c - 55)
    return v


def pre_scripts(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    """Cut where the script changes, by the reference library's own script table (pre_tokenizers/unicode_scripts:
    `fixed_script`, its `pre_tokenize`). Hiragana, Katakana and U+30FC count as Han; a space and a character the
    table does not list (Any) take the script around them. What stands before the first character with a script is
    dropped, as the library's step drops it."""
    var last = -1
    var start = -1
    var i = 0
    while i < len(piece):  # small-loop(one piece's characters)
        var s = char_at(piece, i)
        var script = library_script(s[0])
        if s[0] == 32 or script == LIBRARY_SCRIPT_ANY:
            script = -1
        elif s[0] == 0x30FC or script == LIBRARY_SCRIPT_HIRAGANA or script == LIBRARY_SCRIPT_KATAKANA:
            script = LIBRARY_SCRIPT_HAN
        if script >= 0 and script != last:
            if start >= 0:
                dst.add(piece[start:i], lead - start)
            start = i
            last = script
        i += s[1]
    if start >= 0:
        dst.add(piece[start : len(piece)], lead - start)


def pre_fixed_length(step: TextStep, tables: StepTables, piece: Span[UInt8, _], lead: Int, mut dst: Pieces) raises:
    """Pieces of `number` characters, the last one shorter."""
    var start = 0
    var held = 0
    var i = 0
    while i < len(piece):  # small-loop(one piece's characters)
        i += char_at(piece, i)[1]
        held += 1
        if held == step.number:
            dst.add(piece[start:i], lead - start)
            start = i
            held = 0
    dst.add(piece[start : len(piece)], lead - start)
