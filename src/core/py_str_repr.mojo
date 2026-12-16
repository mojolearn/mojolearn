# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PYTHON'S repr OF A str, THE ONE HELPER OF THE CORE (lane lm1b, 2026-12-07).

Every refusal and repr text the core writes quotes a text as the old package's words did, which is Python's
`repr(str)` (Objects/unicodeobject.c `unicode_repr`):

  - the quote: a single quote, unless the text holds a single quote and no double quote (then a double quote);
  - a backslash and the chosen quote are escaped with a backslash; tab, newline and carriage return as \\t \\n \\r;
  - any other code point below U+0020, and U+007F, as \\xHH;
  - any other ASCII character as it is;
  - a non-ASCII code point as it is when Python's `Py_UNICODE_ISPRINTABLE` holds for it, else as \\xHH (up to U+00FF),
    \\uHHHH (up to U+FFFF) or \\UHHHHHHHH; hex digits lower case.

The printable test reads the non-printable ranges tools/tokenizer/gen_unicode_printable.py writes from Python's own
`str.isprintable()` at the pinned Unicode version (core/unicode_printable_generated.mojo, written by
tools/tokenizer/gen_unicode_table.sh at every build, not tracked; fixed-width hex
records searched in place). A byte that starts no UTF-8 sequence (a C text may hold any bytes; Python's str never
does) is shown as the code point Python's surrogateescape gives it, U+DC80 .. U+DCFF, as \\udcHH. An encoded surrogate
(ED A0..BF xx, what surrogatepass writes) is its code point, which is not printable.

Before this file the core had six partial copies (lane lm1b's sweep: tokenizer/tokenizer_text.mojo `py_str_repr`,
core/member_schema_text.mojo `schema_repr_text`, transformer/hf_config_plan.mojo `hf_str_repr`,
autograd/import_reader.mojo `py_repr`, core/meta_admit_select.mojo `_repr_text`, gemm/linalg_fn_entry.mojo
`_repr_text`), each escaping a different subset; all of them call this one now.

Cost: once per refusal or repr text, never inside a data loop. An ASCII text pays one pass over its bytes and no
lookup; the table is searched (log2 of about seven hundred records) only for a non-ASCII code point. Serial by nature
(one text, in order).
"""
from core.unicode_printable_generated import UNICODE_NONPRINT_RANGES  # generated into core/ at build time (gitignored)

comptime _HEX = "0123456789abcdef"


def _hex6(table: String, at: Int) -> Int:
    """The six uppercase hex digits of the table from byte `at`."""
    var view = table.as_bytes()
    var value = 0
    for k in range(6):  # small-loop(the six digits of one code point)
        var c = Int(view[at + k])
        value = value * 16 + (c - 48 if c <= 57 else c - 55)
    return value


def py_nonprintable(table: String, cp: Int) -> Bool:
    """`cp` (>= U+0080) is in one of the non-printable ranges of `table` (UNICODE_NONPRINT_RANGES: records of twelve
    hex digits, first then last, ascending). Binary search; no allocation."""
    var lo = 0
    var hi = table.byte_length() // 12 - 1
    while lo <= hi:  # small-loop(binary search over the ranges: about ten steps)
        var mid = (lo + hi) // 2
        var first = _hex6(table, 12 * mid)
        if cp < first:
            hi = mid - 1
            continue
        if cp > _hex6(table, 12 * mid + 6):
            lo = mid + 1
            continue
        return True
    return False


def _escape(mut out: List[UInt8], letter: Int, value: Int, digits: Int):
    """A backslash, `letter` (x, u or U) and `digits` lower-case hex digits of `value`."""
    var d = String(_HEX).as_bytes()
    out.append(UInt8(92))
    out.append(UInt8(letter))
    var shift = 4 * (digits - 1)
    while shift >= 0:  # small-loop(two to eight digits)
        out.append(d[(value >> shift) & 15])
        shift -= 4


def _decoded(text: String, i: Int, mut size: Int) -> Int:
    """The code point of the UTF-8 sequence at byte `i` (of `size` bytes), -1 when no sequence starts there (encoded
    surrogates are accepted: module note)."""
    var view = text.as_bytes()
    var n = len(view)
    var b = Int(view[i])
    var need = 0
    var lo = 0x80
    var hi = 0xBF
    var cp = 0
    if b >= 0xC2 and b <= 0xDF:
        need = 1
        cp = b & 0x1F
    elif b >= 0xE0 and b <= 0xEF:
        need = 2
        cp = b & 0x0F
        if b == 0xE0:
            lo = 0xA0
    elif b >= 0xF0 and b <= 0xF4:
        need = 3
        cp = b & 0x07
        if b == 0xF0:
            lo = 0x90
        elif b == 0xF4:
            hi = 0x8F
    else:
        return -1
    if i + need >= n:
        return -1  # the text ends inside the sequence
    for j in range(1, need + 1):  # small-loop(the continuation bytes of one sequence: at most three)
        var c = Int(view[i + j])
        var low = lo if j == 1 else 0x80
        var high = hi if j == 1 else 0xBF
        if c < low or c > high:
            return -1
        cp = (cp << 6) | (c & 0x3F)
    size = need + 1
    return cp


def py_str_repr(text: String) -> String:
    """Python's `repr` of the str `text` (module note)."""
    var view = text.as_bytes()
    var n = len(view)
    var has_single = False
    var has_double = False
    for i in range(n):  # small-loop(the bytes of one str, once per refusal or repr)
        var b = Int(view[i])
        if b == 39:
            has_single = True
        elif b == 34:
            has_double = True
    var quote = 34 if has_single and not has_double else 39
    var out = List[UInt8](capacity=n + 2)
    out.append(UInt8(quote))
    var table = String("")
    var loaded = False
    var i = 0
    while i < n:  # small-loop(the code points of one str)
        var b = Int(view[i])
        if b < 0x80:
            if b == quote or b == 92:
                out.append(UInt8(92))
                out.append(UInt8(b))
            elif b == 9:
                out.append(UInt8(92))
                out.append(UInt8(116))
            elif b == 10:
                out.append(UInt8(92))
                out.append(UInt8(110))
            elif b == 13:
                out.append(UInt8(92))
                out.append(UInt8(114))
            elif b < 32 or b == 127:
                _escape(out, 120, b, 2)
            else:
                out.append(UInt8(b))
            i += 1
            continue
        var size = 1
        var cp = _decoded(text, i, size)
        if cp < 0:
            # a byte that starts no UTF-8 sequence: its surrogateescape code point (module note)
            _escape(out, 117, 0xDC00 + b, 4)
            i += 1
            continue
        if not loaded:
            table = String(UNICODE_NONPRINT_RANGES)  # once per repr that holds a non-ASCII code point
            loaded = True
        if py_nonprintable(table, cp):
            if cp <= 0xFF:
                _escape(out, 120, cp, 2)
            elif cp <= 0xFFFF:
                _escape(out, 117, cp, 4)
            else:
                _escape(out, 85, cp, 8)
        else:
            for k in range(size):  # small-loop(the bytes of one printable code point)
                out.append(view[i + k])
        i += size
    out.append(UInt8(quote))
    var result = String(StringSlice(unsafe_from_utf8=Span(out)))
    _ = len(out)
    return result^
