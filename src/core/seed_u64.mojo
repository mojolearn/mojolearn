# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE C FORM OF A SEED IN [2**63, 2**64) (leftovers 2026-12-07; FOLLOWUPS nn1 / nn1b / nn2b2): a C INT is an
int64, so an unsigned 64-bit seed of 2**63 or more travels as its DECIMAL TEXT (the form lane nn2b2 wrote for
residual_dropout: Python's int() of the text, an optional '+' and surrounding blanks). Every reader of an unsigned seed
takes an INT in [0, 2**63) or this text: residual_dropout / its backward (training/fn_entry_nn2b.mojo), the session's
seeded ops, load_control and BatchSource (autograd/session_op_admit.mojo `seed_words` / `seed64`). An adapter sends
an int of 2**63 or more as its decimal text (WIRING: the template's value encoder). Once per call: at most 20 digits."""

from std.memory import bitcast

comptime SEED_TEXT_OK = 0
comptime SEED_TEXT_NOT_A_NUMBER = 1
comptime SEED_TEXT_OUT_OF_RANGE = 2


def seed_u64_parse(text: String, mut code: Int) -> UInt64:
    """The unsigned 64-bit value of decimal `text`; `code` SEED_TEXT_OK, or SEED_TEXT_NOT_A_NUMBER (a character that
    is no digit), or SEED_TEXT_OUT_OF_RANGE (empty, or 2**64 or more). The caller refuses in its own words."""
    var s = text.strip()
    var bytes = s.as_bytes()
    var start = 1 if len(bytes) > 0 and bytes[0] == 43 else 0
    code = SEED_TEXT_OK
    if len(bytes) <= start:
        code = SEED_TEXT_OUT_OF_RANGE
        return UInt64(0)
    var value = UInt64(0)
    for i in range(start, len(bytes)):  # small-loop(the seed's digits: at most 20)
        var d = Int(bytes[i]) - 48
        if d < 0 or d > 9:
            code = SEED_TEXT_NOT_A_NUMBER
            return UInt64(0)
        if value > (UInt64(18446744073709551615) - UInt64(d)) // UInt64(10):
            code = SEED_TEXT_OUT_OF_RANGE
            return UInt64(0)
        value = value * UInt64(10) + UInt64(d)
    return value


def seed_word_of(seed: Int) -> Float64:
    """An int64 seed carried EXACTLY in one Float64 word: its 64 bits (bitcast), never its value (lane seeds round 2:
    `Float64(seed)` rounded every seed above 2^53, so two seeds drew one stream). Read back with `seed_of_word` only;
    the word is a bit pattern, never arithmetic."""
    return bitcast[DType.float64](Int64(seed))


def seed_of_word(word: Float64) -> Int:
    """The int64 seed `seed_word_of` stored."""
    return Int(bitcast[DType.int64](word))
