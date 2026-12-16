# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pre-tokenizer steps Split, ByteLevel, Digits, CharDelimiterSplit,
Metaspace, UnicodeScripts and FixedLength (tokenizer/step_types.mojo, the
pre-tokenizer form), and `split_at_matches`, the one body every step that
cuts at matches uses, with the format's five behaviors. One linear pass each
over one piece; serial by nature."""
from tokenizer.impl.unicode_steps import StepTables, char_at, UC_NUMBER
from tokenizer.metaspace import metaspace_apply
from tokenizer.normalize_steps import byte_level_text, step_matches
from tokenizer.step_types import (
    TextStep, Pieces, SPLIT_REMOVED, SPLIT_ISOLATED, SPLIT_MERGED_WITH_PREVIOUS, SPLIT_MERGED_WITH_NEXT,
    SPLIT_CONTIGUOUS,
)


def split_at_matches(
    piece: Span[UInt8, _], found: List[Int], behavior: Int, invert: Bool, at_start: Bool, mut dst: Pieces
):
    """The piece cut at its matches (`found`, [start, end] pairs, ascending):
    with `invert` the text between the matches takes the matches' part.

      Removed             the matches are left out
      Isolated            every match and every stretch between is a piece
      MergedWithPrevious  a match joins the stretch before it, unless that is
                          itself a match
      MergedWithNext      the same toward the stretch after it
      Contiguous          neighbours of one sort are one piece
    """
    # the stretches: their ends, and whether each is a match
    var ends = List[Int]()
    var is_match = List[Bool]()
    var at = 0
    for k in range(0, len(found), 2):  # small-loop(one piece's matches)
        if found[k] != at:
            ends.append(found[k])
            is_match.append(invert)
        ends.append(found[k + 1])
        is_match.append(not invert)
        at = found[k + 1]
    if at != len(piece):
        ends.append(len(piece))
        is_match.append(invert)
    var n = len(ends)
    # the stretch k joins the one before it
    var joins = List[Bool](length=n, fill=False)
    if behavior == SPLIT_CONTIGUOUS:
        for k in range(1, n):  # small-loop(one piece's stretches)
            joins[k] = is_match[k] == is_match[k - 1]
    elif behavior == SPLIT_MERGED_WITH_PREVIOUS:
        for k in range(1, n):  # small-loop(one piece's stretches)
            joins[k] = is_match[k] and not is_match[k - 1]
    elif behavior == SPLIT_MERGED_WITH_NEXT:
        for k in range(1, n):  # small-loop(one piece's stretches)
            joins[k] = is_match[k - 1] and not is_match[k]
    var start = 0
    for k in range(n):  # small-loop(one piece's stretches)
        if k + 1 < n and joins[k + 1]:
            continue
        if not (behavior == SPLIT_REMOVED and is_match[k]):
            dst.add(piece[start : ends[k]], at_start and start == 0)
        start = ends[k]


def pre_split(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
    var found = List[Int]()
    step_matches(step, piece, found)
    split_at_matches(piece, found, step.behavior, step.flag_a, at_start, dst)


def pre_digits(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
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
    split_at_matches(piece, found, SPLIT_ISOLATED if step.flag_a else SPLIT_CONTIGUOUS, False, at_start, dst)


def pre_delimiter(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
    var found = List[Int]()
    step_matches(step, piece, found)
    split_at_matches(piece, found, SPLIT_REMOVED, False, at_start, dst)


def pre_byte_level(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
    """A space put before a piece that does not start with one
    (add_prefix_space), the byte-level cut (use_regex), then every byte as its
    character."""
    var text = List[UInt8](capacity=len(piece) + 1)
    if step.flag_a and (len(piece) == 0 or piece[0] != 32):
        text.append(32)
    text.extend(piece)
    var mapped = List[UInt8](capacity=2 * len(text))
    if not step.flag_b:
        byte_level_text(Span(text), mapped)
        dst.add(Span(mapped), at_start)
        return
    var found = List[Int]()
    step_matches(step, Span(text), found)
    var cut = Pieces()
    split_at_matches(Span(text), found, SPLIT_ISOLATED, False, at_start, cut)
    for k in range(cut.count()):  # small-loop(one piece's pieces)
        mapped.clear()
        byte_level_text(Span(cut.text)[cut.starts[k] : cut.end(k)], mapped)
        dst.add(Span(mapped), cut.at_start[k])


def pre_metaspace(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
    var text = List[UInt8](capacity=2 * len(piece) + 4)
    var starts = List[Int]()
    metaspace_apply(step.metaspace.value(), piece, at_start, text, starts)
    for k in range(len(starts)):  # small-loop(one piece's pieces)
        var stop = starts[k + 1] if k + 1 < len(starts) else len(text)
        dst.add(Span(text)[starts[k] : stop], at_start and k == 0)


def pre_scripts(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
    """Cut where the script changes. Hiragana, Katakana and U+30FC count as
    Han; a space and a character of no script take the script around them.
    What stands before the first character with a script is dropped, as the
    library's step drops it."""
    var han = -1
    var hiragana = -1
    var katakana = -1
    for k in range(len(tables.script_names)):  # small-loop(the scripts)
        if tables.script_names[k] == "Han":
            han = k
        elif tables.script_names[k] == "Hiragana":
            hiragana = k
        elif tables.script_names[k] == "Katakana":
            katakana = k
    var last = -1
    var start = -1
    var i = 0
    while i < len(piece):  # small-loop(one piece's characters)
        var s = char_at(piece, i)
        var script = tables.script(s[0])
        if s[0] == 32:
            script = -1
        elif s[0] == 0x30FC or script == hiragana or script == katakana:
            script = han
        if script >= 0 and script != last:
            if start >= 0:
                dst.add(piece[start:i], at_start and start == 0)
            start = i
            last = script
        i += s[1]
    if start >= 0:
        dst.add(piece[start : len(piece)], at_start and start == 0)


def pre_fixed_length(step: TextStep, tables: StepTables, piece: Span[UInt8, _], at_start: Bool, mut dst: Pieces) raises:
    """Pieces of `number` characters, the last one shorter."""
    var start = 0
    var held = 0
    var i = 0
    while i < len(piece):  # small-loop(one piece's characters)
        i += char_at(piece, i)[1]
        held += 1
        if held == step.number:
            dst.add(piece[start:i], at_start and start == 0)
            start = i
            held = 0
    dst.add(piece[start : len(piece)], at_start and start == 0)
