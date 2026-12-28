# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KEY SEGMENTS A CALLER'S KEY IS WRITTEN AS (core/result_store.mojo THE KEY SEGMENTS). Moved here unchanged from
core/answer_fields.mojo (lane core-asks, item 3, 2026-12-11) so a container attribute keyed by label VALUES
(core/member_container_result.mojo, LogisticRegressionCV.scores_) writes its keys with the same four words as
get_params and mojolearn_estimator_present: answer_fields imports core/member_param_tree, which imports
core/member_host_door, which imports core/member_container_result, so that module cannot import answer_fields.
answer_fields imports these names from here. Once per key; nothing per row.

THE ONE DECODER of the same grammar (`result_key_kind`, `result_key_text`; capi/mojolearn_core.h mojolearn_result_key):
every adapter decodes a segment by that C function, never by a copy of the grammar of its own. It reads the caller's
bytes in place and writes the caller's buffer: no allocation.
"""
from core.float_text import schema_float_repr  # (the leaf member_schema_text re-exports it from; the same function)
from core.member_schema_types import (
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)


def _all_digits(text: String) -> Bool:
    """`text` is one or more decimal digits (a segment the readers take as an integer key)."""
    var src = text.as_bytes()
    if len(src) == 0:
        return False
    for b in range(len(src)):  # small-loop(one key's bytes)
        if src[b] < UInt8(48) or src[b] > UInt8(57):
            return False
    return True


def answer_text_key(text: String) -> String:
    """A TEXT key as a path segment (core/result_store.mojo THE KEY SEGMENTS; audit core-forms: a "." in a key split the
    path): "%" written "%25", "." written "%2E", and "%s" before it when the text is empty or all digits (a text, never
    read as an integer key). Once per key."""
    var escaped = text.replace("%", "%25").replace(".", "%2E")
    if (text.byte_length() == 0 or _all_digits(text) or text.startswith("@") or text == "notices"
            or text == "notice_categories"):
        return String("%s") + escaped
    return escaped^


def answer_int_key(v: Int64) -> String:
    """An INT key as a path segment: its digits when 0 or more, else "%i" and its digits (a "-" is no digit: the readers
    would take "-1" as a text). Once per key."""
    if v >= 0:
        return String(v)
    return String("%i") + String(v)


def answer_float_key(x: Float64) -> String:
    """A FLOAT key as a path segment: "%r" and Python's repr with "." written "%2E" (audit core-forms: the repr's "."
    split the path). Once per key."""
    return String("%r") + schema_float_repr(x).replace(".", "%2E")


# ---- THE ONE DECODER (the four writers above, read back). A segment the core wrote, decoded in the grammar's order
# (core/result_array.mojo THE KEY SEGMENTS): a whole-segment mark "%T" True, "%F" False, "%N" None; then "%r" a
# float key (Python's repr), "%i" a negative int key, "%s" a text key, the mark dropped; then "%2E" -> "." and
# "%25" -> "%"; a segment of decimal digits alone is an int key; any other segment is a text key as written (every
# name the core writes itself). The kinds are the value kinds (MOJOLEARN_VALUE_*), so no adapter needs a word of its
# own for them.

comptime _PERCENT = UInt8(37)


def _key_byte(segment: Int, k: Int) -> UInt8:
    return MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=segment)[unsafe_offset=k]


def result_key_kind(segment: Int, length: Int) -> Int:
    """The value kind of the key the `length` bytes at `segment` encode: SCHEMA_VALUE_BOOL ("%T", "%F"), _NONE
    ("%N"), _FLOAT ("%r..."), _INT ("%i..." or decimal digits alone), else _TEXT. Once per key, its bytes read once."""
    if length >= 2 and _key_byte(segment, 0) == _PERCENT:
        var mark = _key_byte(segment, 1)
        if length == 2 and (mark == UInt8(84) or mark == UInt8(70)):  # "%T" / "%F"
            return SCHEMA_VALUE_BOOL
        if length == 2 and mark == UInt8(78):  # "%N"
            return SCHEMA_VALUE_NONE
        if mark == UInt8(114):  # "%r"
            return SCHEMA_VALUE_FLOAT
        if mark == UInt8(105):  # "%i"
            return SCHEMA_VALUE_INT
        return SCHEMA_VALUE_TEXT
    if length == 0:
        return SCHEMA_VALUE_TEXT
    for k in range(length):  # small-loop(one key's bytes)
        var b = _key_byte(segment, k)
        if b < UInt8(48) or b > UInt8(57):
            return SCHEMA_VALUE_TEXT
    return SCHEMA_VALUE_INT


def result_key_integer(segment: Int, length: Int, kind: Int) -> Int:
    """The integer of a key of kind `kind` (result_key_kind): an INT key's value (its digits after "%i", with their
    sign), a BOOL key's 1 ("%T") or 0 ("%F"); 0 for any other kind. Once per key."""
    if kind == SCHEMA_VALUE_BOOL:
        return 1 if _key_byte(segment, 1) == UInt8(84) else 0
    if kind != SCHEMA_VALUE_INT:
        return 0
    var k = 2 if _key_byte(segment, 0) == _PERCENT else 0
    var negative = k < length and _key_byte(segment, k) == UInt8(45)  # "-"
    if negative:
        k += 1
    var value = 0
    while k < length:  # small-loop(one key's digits)
        value = value * 10 + Int(_key_byte(segment, k) - UInt8(48))
        k += 1
    return -value if negative else value


def _key_word(word: StaticString, dst: Int) -> Int:
    var bytes = word.as_bytes()
    if dst != 0:
        var out = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst)
        for k in range(len(bytes)):  # small-loop(one word: at most five bytes)
            out[unsafe_offset=k] = bytes[k]
    return len(bytes)


def result_key_text(segment: Int, length: Int, kind: Int, dst: Int) -> Int:
    """The text of the key the `length` bytes at `segment` encode (`kind` its result_key_kind), written to `dst` (0:
    nothing written), answering its byte count (no NUL): a BOOL "True" / "False", NONE "None"; otherwise the segment
    with its "%r" / "%i" / "%s" mark dropped and each "%2E" read ".", each "%25" read "%" (a TEXT key's text, an INT
    key's digits, a FLOAT key's repr). Never more than `length` + 3 bytes. Once per key, its bytes read once."""
    if kind == SCHEMA_VALUE_BOOL and _key_byte(segment, 1) == UInt8(84):
        return _key_word(StaticString("True"), dst)
    if kind == SCHEMA_VALUE_BOOL:
        return _key_word(StaticString("False"), dst)
    if kind == SCHEMA_VALUE_NONE:
        return _key_word(StaticString("None"), dst)
    var k = 0
    if length >= 2 and _key_byte(segment, 0) == _PERCENT:
        var mark = _key_byte(segment, 1)
        if mark == UInt8(114) or mark == UInt8(105) or mark == UInt8(115):  # "%r" / "%i" / "%s"
            k = 2
    var n = 0
    while k < length:  # small-loop(one key's bytes)
        var b = _key_byte(segment, k)
        if (b == _PERCENT and k + 2 < length and _key_byte(segment, k + 1) == UInt8(50)
                and (_key_byte(segment, k + 2) == UInt8(69) or _key_byte(segment, k + 2) == UInt8(53))):
            b = UInt8(46) if _key_byte(segment, k + 2) == UInt8(69) else _PERCENT  # "%2E" "." / "%25" "%"
            k += 3
        else:
            k += 1
        if dst != 0:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=n] = b
        n += 1
    return n
