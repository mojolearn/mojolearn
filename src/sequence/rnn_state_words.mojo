# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECURRENT ESTIMATORS' KEPT OPTIMIZER STATE, its words after the three buffers (lane w1159): the one statement of
the layout the fit loops (sequence/rnn_fit.mojo) and the member that keeps, saves and loads it
(sequence/sequence_member.mojo) share. A leaf: it imports nothing.

    [0, 3 P)                  the optimizer's three buffers of P parameters
    [3 P] [3 P + 1] [3 P + 2] beta1^t, beta2^t, NAdam's mu product
    [3 P + 3 .. 3 P + 5]      the optimizer steps taken: bits 0 .. 23, 24 .. 47 and 48 .. 62, a float32 integer each

The steps number the dropout masks (autograd/rules_recurrent.mojo `rnn_forward_options`: step L + l) and the epochs' row
orders. They were ONE float32 word, which stops counting at 2**24: every later partial_fit then drew the same masks. 24
bits are exact in a float32, so a state below 2**24 steps holds the word it held, and an older state (3 P + 4 words) is
this one without its two high words (`rnn_state_widened`)."""

#: the words after the three buffers
comptime RNN_STATE_TAIL = 6


@always_inline
def rnn_state_steps(low: Float32, middle: Float32, high: Float32) -> Int:
    """The steps taken, from their three words."""
    return Int(low) + (Int(middle) << 24) + (Int(high) << 48)


@always_inline
def rnn_state_steps_word(steps: Int, which: Int) -> Float32:
    """Word `which` (0, 1, 2: low first) of the steps taken (0 or more)."""
    return Float32((steps >> (24 * which)) & 0xFFFFFF)


def rnn_state_widened(mut words: List[Float32]):
    """An older state's 3 P + 4 words made the 3 P + 6 of today, its count the low word; any other length is left as it
    is. Once per loaded state."""
    if len(words) % 3 == 1:
        words.append(0.0)
        words.append(0.0)
