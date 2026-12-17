# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `Nmt` and `StripAccents` normalizer steps of a tokenizer.json (Hugging
Face tokenizers 0.22.2's rules; neither has options).

  Nmt           drops U+0001..0008, U+000B, U+000E..001F, U+007F, U+008F and
                U+009F, and writes a space for U+0009, U+000A, U+000C,
                U+000D, U+1680, U+200B..200F, U+2028, U+2029, U+2581, U+FEFF
                and U+FFFD.
  StripAccents  drops every character of General_Category Mark (Mn, Mc, Me)
                AS OF UNICODE 9.0.0: the library asks
                unicode-normalization-alignments 0.1.12 `is_combining_mark`
                (strip.rs:4 and :53), whose tables are Unicode 9.0.0
                (its tables.rs:18), so a mark encoded later stays.
                It decomposes nothing: an NFD or NFKD step before it does.

Both append to the caller's list and answer False when the text's FIRST
character was dropped (tokenizer/step_types.mojo, the normalizer form).

One pass each; ASCII costs a few compares per byte. Serial by nature: one
text per call.
"""
from tokenizer.impl.unicode_ranges import MARK_RANGES_UNICODE_9, unicode_ranges, in_unicode_ranges, utf8_char_at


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


def nmt_apply(text: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """The Nmt step over `text`, appended to `dst`; False when the first
    character was dropped."""
    var kept_first = True
    var p = 0
    while p < len(text):  # small-loop(the characters of one text: one pass)
        var width = 1
        var cp = utf8_char_at(text, p, width)
        if _nmt_dropped(cp):
            if p == 0:
                kept_first = False
        elif _nmt_space(cp):
            dst.append(32)
        else:
            for k in range(width):  # small-loop(the bytes of one character)
                dst.append(text[p + k])
        p += width
    return kept_first


def strip_accents_marks() raises -> List[Int]:
    """The table `strip_accents_apply` reads, parsed once per load."""
    return unicode_ranges(String(MARK_RANGES_UNICODE_9))


def strip_accents_apply(marks: List[Int], text: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """The StripAccents step over `text`, appended to `dst`; False when the
    first character was dropped."""
    var kept_first = True
    var p = 0
    while p < len(text):  # small-loop(the characters of one text: one pass)
        var width = 1
        var cp = utf8_char_at(text, p, width)
        if cp >= 0x300 and in_unicode_ranges(marks, cp):  # U+0300 is the first mark
            if p == 0:
                kept_first = False
        else:
            for k in range(width):  # small-loop(the bytes of one character)
                dst.append(text[p + k])
        p += width
    return kept_first
