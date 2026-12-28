# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PLAN WORDS OF THE DOUBLE-SINGLE TABLES' ELEMENTWISE CALLS (out of core/special_tails_eval.mojo unchanged, lane w962,
2026-12-27; imported from here alone): where a call's count, axes, dtypes and strides stand, and how element i of an operand is read
and written. core/special_elem_eval.mojo (the special functions of one value) reads its operands by these words and evaluates no
law; while they stood in the laws' table, every edit of a law rebuilt what compiles that file. A leaf: no law, no state."""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, dcanon
from core.words_up import TailsP

comptime TAILS_OPERANDS = 7
comptime TAILS_RANK_MAX = 8
comptime TP_N = 0
comptime TP_RANK = 1
comptime TP_EXT = 2
comptime TP_OUT_F32 = 10
comptime TP_OPS = 11
comptime TP_OP_WORDS = 12
comptime TP_MODE = 0
comptime TP_DTYPE = 1
comptime TP_DEFAULT = 2
comptime TP_COUNT = 3
comptime TP_STRIDES = 4
comptime TP_C0 = TP_OPS + TAILS_OPERANDS * TP_OP_WORDS
comptime TP_C1 = TP_C0 + 1
comptime TP_FLAG = TP_C0 + 2
comptime TP_SEED = TP_C0 + 3
#: (lane w808) the plan words of a fourth shape parameter, and how many words stand after the plan: that parameter's elements,
#: widened to float64 words by the entry, or poisson_binom's probabilities, list after list (the first words then those of the
#: batch of lists: core/special_tails_eval.mojo `plan_list`). They travel in the plan's own array, so no kernel and no
#: other distribution's call has one more argument.
comptime TP_FOURTH = TP_C0 + 4
comptime TP_BEYOND = TP_FOURTH + TP_OP_WORDS
comptime TAILS_PLAN_WORDS = TP_BEYOND + 1
comptime TM_ABSENT = 0
comptime TM_ONE = 1
comptime TM_SAME = 2
comptime TM_BROADCAST = 3
comptime TD_F64 = 1
comptime TD_F32 = 2


@always_inline
def _operand(plan: TailsP, k: Int, i: Int, src: TailsP) -> D64:
    """Operand k's word for element i (the plan's mode, dtype and strides)."""
    return _operand_at(plan, TP_OPS + k * TP_OP_WORDS, i, src)


@always_inline
def _operand_at(plan: TailsP, base: Int, i: Int, src: TailsP) -> D64:
    """The word for element i of the operand whose plan words start at `base`."""
    var mode = Int(plan[unsafe_offset=base + TP_MODE])
    if mode == TM_ABSENT:
        return plan[unsafe_offset=base + TP_DEFAULT]
    var off = _operand_offset(plan, base, mode, i)
    if Int(plan[unsafe_offset=base + TP_DTYPE]) == TD_F32:
        return f32_to_f64_bits(UInt64(src.unsafe_bitcast[UInt32]()[unsafe_offset=off]))
    return src[unsafe_offset=off]


@always_inline
def _operand_offset(plan: TailsP, base: Int, mode: Int, i: Int) -> Int:
    """The place in its own array of element i of the operand whose plan words start at `base` (its mode not TM_ABSENT)."""
    var off = 0
    if mode == TM_SAME:
        off = i
    elif mode == TM_BROADCAST:
        var rem = i
        var rank = Int(plan[unsafe_offset=TP_RANK])
        for back in range(rank):  # small-loop(the result's axes, at most eight, last first)
            var d = rank - 1 - back
            var e = Int(plan[unsafe_offset=TP_EXT + d])
            off += (rem % e) * Int(plan[unsafe_offset=base + TP_STRIDES + d])
            rem = rem // e
    return off


@always_inline
def put_word(plan: TailsP, i: Int, value: D64, dst: TailsP):
    """Element i's canonical word (or its float32 rounding)."""
    var r = dcanon(value)
    if Int(plan[unsafe_offset=TP_OUT_F32]) != 0:
        dst.unsafe_bitcast[UInt32]()[unsafe_offset=i] = f64_to_f32_bits(r)
    else:
        dst[unsafe_offset=i] = r
