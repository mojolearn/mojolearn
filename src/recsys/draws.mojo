# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EVERY DRAW OF mojolearn.recsys: Philox4x32-10 (core/philox4x32.mojo). The key is the seed's two halves, the second one with the purpose
DRAW_* in it; the counter is (the draw's number, two words; the line it is for; the pass). So a draw is a function of the seed and of what
it is for, the same on every run, host and device, whatever thread makes it.

A whole number below n is the high half of (32 random bits) n. A leaf; no state."""
from core.philox4x32 import philox4x32_10
from pkpd.bodies import IPtr
from recsys.words import RI_SEED

comptime DRAW_NEGATIVE_OF_USER = 1   # the item a user's stored entry is set against
comptime DRAW_NEGATIVE_OF_ITEM = 2   # the same, in the items' step
comptime DRAW_LIKED = 3              # the stored entry an item is set against as the one not liked
comptime DRAW_UNSEEN = 4             # a logistic row's items not seen
comptime DRAW_SPLIT = 5              # a stored entry's number in a split
comptime DRAW_USER = 6               # a user's number in a split
comptime DRAW_UNSEEN_AGAIN = 7       # the tries after a logistic row's draw that the row has

#: the tries of a drawn item that the user must not have: two blocks of four numbers. After them the next item in order that the user does
#: not have is taken, so that a draw fails only where there is none
comptime DRAW_TRIES = 8


@always_inline
def rs_block(p: IPtr, purpose: Int, number: Int, line: Int, turn: Int) -> SIMD[DType.uint32, 4]:
    """Four random words; the seed from the matrix' ints."""
    var low = UInt32(Int(p[unsafe_offset=RI_SEED])) | (UInt32(Int(p[unsafe_offset=RI_SEED + 1])) << 16)
    var high = UInt32(Int(p[unsafe_offset=RI_SEED + 2])) | (UInt32(Int(p[unsafe_offset=RI_SEED + 3])) << 16)
    return philox4x32_10(
        SIMD[DType.uint32, 4](UInt32(number & 0xFFFFFFFF), UInt32(number >> 32), UInt32(line), UInt32(turn)),
        SIMD[DType.uint32, 2](low, high ^ (UInt32(purpose) << 24)))


@always_inline
def rs_below(word: UInt32, n: Int) -> Int:
    """A whole number 0 .. n - 1."""
    return Int((word.cast[DType.uint64]() * UInt64(n)) >> 32)


@always_inline
def rs_share(word: UInt32) -> Float32:
    """A number in [0, 1), a multiple of 2^-24."""
    return Float32(Int(word >> 8)) * Float32(5.9604644775390625e-08)


def rs_seed_parts(seed: UInt64) -> List[Int]:
    """The seed as the four numbers RI_SEED .. hold."""
    var parts = List[Int](capacity=4)
    for k in range(4):  # small-loop(a seed's parts)
        parts.append(Int((seed >> UInt64(16 * k)) & UInt64(0xFFFF)))
    return parts^


def rs_seed_word(seed: UInt64) -> UInt32:
    """The seed of x_decomp/cells.mojo `rand_cell`'s streams."""
    return UInt32((seed ^ (seed >> 32)) & UInt64(0xFFFFFFFF))
