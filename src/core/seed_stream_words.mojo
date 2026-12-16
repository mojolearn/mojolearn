# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A SEED DRAWN FROM A RandomStream, a leaf: what core/seed_stream.mojo (the one caller) asks of the stream's
member and what randstreams/stream_member.mojo (the one body) answers.

THE DRAW. One seed is the value the stream's next call `integers(0, 2**31)` returns: integer draw 0 of the stream id
(stream << 32) | counter, i.e. block 0 of that id, its first 64-bit word pair by multiply-shift (a range that is a power
of two never rejects, so exactly two 32-bit words are read). The counter then goes up by ONE, as any call of the stream
advances it. Integer arithmetic only, on the host: the same seed on every device and in every language."""

#: a seed is in [0, 2**31): every seed parameter of the library takes it
comptime SEED_STREAM_SPAN: UInt64 = 2147483648

#: the member queries (op TRANSFORM with MEMBER_FAMILY_QUERY), after the twelve public methods' 0 .. 11; they have no
#: schema method, so no language reaches them by name.
#: TAKE: `call.value` the seed, `call.classes` the call index it used
comptime SEED_STREAM_TAKE = 12
#: BACK (`call.classes` the call index a refused call took): the counter returns to it when no other draw followed
comptime SEED_STREAM_BACK = 13
