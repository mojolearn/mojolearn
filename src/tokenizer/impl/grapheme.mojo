# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Extended grapheme clusters (UAX #29, Unicode 16.0.0), the unit the
`Precompiled` normalizer step looks up (tokenizer/precompiled.mojo): what
Rust's `graphemes(true)` yields.

`grapheme_end(tables, src, p)` is the end of the cluster that starts at `p`.
It is one forward walk: the break rules GB3 .. GB13 read the character before
the gap, the one after it and three small states carried from the cluster's
start (an Extended_Pictographic followed by extenders, then a joiner: GB11;
an Indic consonant with a linker after it: GB9c; the parity of the regional
indicators: GB12 / GB13). Each character's class is a few binary searches.

A byte that starts no whole character is a cluster of its own (a Rust string
cannot hold one). Serial by nature: where a cluster starts depends on the one
before it. The callers run whole documents on separate cores.
"""
from tokenizer.impl.unicode_ranges import (
    GCB_EXTEND_RANGES, GCB_SPACING_MARK_RANGES, GCB_CONTROL_RANGES, GCB_PREPEND_RANGES, EXT_PICT_RANGES,
    INCB_CONSONANT_RANGES, INCB_LINKER_RANGES, unicode_ranges, in_unicode_ranges, utf8_char_at,
)

comptime _OTHER = 0
comptime _CR = 1
comptime _LF = 2
comptime _CONTROL = 3
comptime _EXTEND = 4
comptime _ZWJ = 5
comptime _REGIONAL = 6
comptime _PREPEND = 7
comptime _SPACING = 8
comptime _L = 9
comptime _V = 10
comptime _T = 11
comptime _LV = 12
comptime _LVT = 13
comptime _PICT = 14       # Grapheme_Cluster_Break Other with Extended_Pictographic
comptime _CONSONANT = 15  # Grapheme_Cluster_Break Other with Indic_Conjunct_Break Consonant


struct GraphemeTables(Copyable, Movable):
    """The parsed property tables (once per load)."""

    var extend: List[Int]
    var spacing: List[Int]
    var control: List[Int]
    var prepend: List[Int]
    var pict: List[Int]
    var consonant: List[Int]
    var linker: List[Int]

    def __init__(out self) raises:
        self.extend = unicode_ranges(String(GCB_EXTEND_RANGES))
        self.spacing = unicode_ranges(String(GCB_SPACING_MARK_RANGES))
        self.control = unicode_ranges(String(GCB_CONTROL_RANGES))
        self.prepend = unicode_ranges(String(GCB_PREPEND_RANGES))
        self.pict = unicode_ranges(String(EXT_PICT_RANGES))
        self.consonant = unicode_ranges(String(INCB_CONSONANT_RANGES))
        self.linker = unicode_ranges(String(INCB_LINKER_RANGES))


def _class_of(t: GraphemeTables, cp: Int) -> Int:
    if cp < 0:
        return _CONTROL  # a malformed byte: alone
    if cp < 0x7F:
        if cp >= 32:
            return _OTHER
        return _CR if cp == 13 else (_LF if cp == 10 else _CONTROL)
    if cp == 0x200D:
        return _ZWJ
    if cp >= 0x1F1E6 and cp <= 0x1F1FF:
        return _REGIONAL
    # Hangul: Hangul_Syllable_Type, and the vowel signs U+16D63, U+16D67..16D6A that class V also holds
    if cp >= 0xAC00 and cp <= 0xD7A3:
        return _LV if (cp - 0xAC00) % 28 == 0 else _LVT
    if (cp >= 0x1100 and cp <= 0x115F) or (cp >= 0xA960 and cp <= 0xA97C):
        return _L
    if (cp >= 0x1160 and cp <= 0x11A7) or (cp >= 0xD7B0 and cp <= 0xD7C6) or cp == 0x16D63 or (
        cp >= 0x16D67 and cp <= 0x16D6A
    ):
        return _V
    if (cp >= 0x11A8 and cp <= 0x11FF) or (cp >= 0xD7CB and cp <= 0xD7FB):
        return _T
    if in_unicode_ranges(t.extend, cp):
        return _EXTEND
    if in_unicode_ranges(t.spacing, cp):
        return _SPACING
    if in_unicode_ranges(t.control, cp):
        return _CONTROL
    if in_unicode_ranges(t.prepend, cp):
        return _PREPEND
    if in_unicode_ranges(t.pict, cp):
        return _PICT
    if in_unicode_ranges(t.consonant, cp):
        return _CONSONANT
    return _OTHER


def _joined(before: Int, after: Int, pict_zwj: Bool, linked: Bool, odd_regional: Bool) -> Bool:
    """Whether there is NO break between the classes `before` and `after`."""
    if before == _CR and after == _LF:  # GB3
        return True
    if before == _CR or before == _LF or before == _CONTROL:  # GB4
        return False
    if after == _CR or after == _LF or after == _CONTROL:  # GB5
        return False
    if before == _L and (after == _L or after == _V or after == _LV or after == _LVT):  # GB6
        return True
    if (before == _LV or before == _V) and (after == _V or after == _T):  # GB7
        return True
    if (before == _LVT or before == _T) and after == _T:  # GB8
        return True
    if after == _EXTEND or after == _ZWJ or after == _SPACING or before == _PREPEND:  # GB9, GB9a, GB9b
        return True
    if linked and after == _CONSONANT:  # GB9c
        return True
    if pict_zwj and after == _PICT:  # GB11
        return True
    return before == _REGIONAL and after == _REGIONAL and odd_regional  # GB12, GB13


def grapheme_end(t: GraphemeTables, src: Span[UInt8, _], p: Int, conjuncts: Bool = True) -> Int:
    """The end (byte offset) of the extended grapheme cluster starting at
    `p` (`p < len(src)`). `conjuncts` False: without GB9c, as Oniguruma's
    `\\X` breaks them (its unicode.c has GB3 .. GB13 but not GB9c)."""
    var width = 1
    var before = _class_of(t, utf8_char_at(src, p, width))
    var at = p + width
    var pict = 1 if before == _PICT else 0  # 1: a pictograph and its extenders; 2: and then a joiner
    var conjunct = 1 if before == _CONSONANT else 0  # 1: a consonant and its extenders; 2: a linker among them
    var regionals = 1 if before == _REGIONAL else 0
    while at < len(src):  # small-loop(the characters of one cluster)
        var cp = utf8_char_at(src, at, width)
        var after = _class_of(t, cp)
        if not _joined(before, after, pict == 2, conjuncts and conjunct == 2, regionals % 2 == 1):
            break
        if after == _PICT:
            pict = 1
        elif after == _ZWJ and pict == 1:
            pict = 2
        elif after != _EXTEND or pict == 2:
            pict = 0
        if after == _CONSONANT:
            conjunct = 1
        elif conjunct > 0:
            if after == _EXTEND and in_unicode_ranges(t.linker, cp):
                conjunct = 2
            elif (after != _EXTEND and after != _ZWJ) or cp == 0x200C:
                conjunct = 0  # Indic_Conjunct_Break Extend: every extender and the joiner but U+200C
        regionals = regionals + 1 if after == _REGIONAL else 0
        before = after
        at += width
    return at
