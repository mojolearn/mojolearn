# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `Nmt` and `StripAccents` normalizer steps of a tokenizer.json (Hugging
Face tokenizers 0.22.2's rules; neither has options).

  Nmt           drops U+0001..0008, U+000B, U+000E..001F, U+007F, U+008F and
                U+009F, and writes a space for U+0009, U+000A, U+000C,
                U+000D, U+1680, U+200B..200F, U+2028, U+2029, U+2581, U+FEFF
                and U+FFFD.
  StripAccents  drops every character of General_Category Mark (Mn, Mc, Me).
                It decomposes nothing: an NFD or NFKD step before it does.

Both append to the caller's list and answer whether the text's FIRST character
was dropped: a Metaspace step with prepend_scheme "first" then sees a text
that no longer starts at offset 0 of the original (tokenizer/metaspace.mojo
`at_start`), as in Hugging Face's library, whose offsets say so.

One pass each; ASCII costs one compare per byte. Serial by nature: one text
per call; the callers run whole documents on separate cores.
"""
from tokenizer.impl.unicode_props import MARK_RANGES, unicode_ranges, in_unicode_ranges, utf8_char_at


@always_inline
def _nmt_dropped(cp: Int) -> Bool:
    return (
        (cp >= 0x01 and cp <= 0x08) or cp == 0x0B or (cp >= 0x0E and cp <= 0x1F) or cp == 0x7F or cp == 0x8F
        or cp == 0x9F
    )


@always_inline
def _nmt_space(cp: Int) -> Bool:
    return (
        cp == 0x09 or cp == 0x0A or cp == 0x0C or cp == 0x0D or cp == 0x1680 or (cp >= 0x200B and cp <= 0x200F)
        or cp == 0x2028 or cp == 0x2029 or cp == 0x2581 or cp == 0xFEFF or cp == 0xFFFD
    )


def nmt_apply(src: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """The Nmt step over `src`, appended to `dst`; True when the first
    character was dropped."""
    var lead = False
    var p = 0
    while p < len(src):  # small-loop(the characters of one text: one pass)
        var width = 1
        var cp = utf8_char_at(src, p, width)
        if _nmt_dropped(cp):
            lead = lead or p == 0
        elif _nmt_space(cp):
            dst.append(32)
        else:
            for k in range(width):  # small-loop(the bytes of one character)
                dst.append(src[p + k])
        p += width
    return lead


def strip_accents_marks() raises -> List[Int]:
    """The table `strip_accents_apply` reads, parsed once per load."""
    return unicode_ranges(String(MARK_RANGES))


def strip_accents_apply(marks: List[Int], src: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """The StripAccents step over `src`, appended to `dst`; True when the
    first character was dropped."""
    var lead = False
    var p = 0
    while p < len(src):  # small-loop(the characters of one text: one pass)
        var width = 1
        var cp = utf8_char_at(src, p, width)
        if cp >= 0x300 and in_unicode_ranges(marks, cp):  # U+0300 is the first mark
            lead = lead or p == 0
        else:
            for k in range(width):  # small-loop(the bytes of one character)
                dst.append(src[p + k])
        p += width
    return lead
