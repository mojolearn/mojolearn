# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RULE OF BYTE-PAIR TRAINING, WRITTEN ONCE: which pair wins, where a pair merges, when training stops and where a
document may be cut. The host trainer (tokenizer/train/bpe_train.mojo) and the GPU trainer
(tokenizer/gpu/bpe_train_gpu.mojo) both call these functions; neither holds a rule of its own. Integers only, no
launch, no allocation, no import, so each body inlines into a host loop and into a kernel alike.

THE ORDER IS TOTAL. The winner is the pair of the highest count; a tie goes to the smallest (left_id, right_id). A pair
is the one integer `left << 32 | right` (ids are below 2^31), so comparing keys IS comparing (left_id, right_id), and
two different pairs never compare equal. A count is a sum of integers, so it does not depend on the order it was added
in; the winner is the one maximum of a total order, so it does not depend on the order pairs are compared in. That is
why every worker count, every split of the corpus and every device gives the same merges.

COUNT OVERLAPPING, MERGE NON-OVERLAPPING. When a pair's two sides are equal (`aa` inside `aaa`) counting sees two
occurrences and rewriting, left to right, merges one. It is what the established trainers do."""

#: The key of "no pair": after every real key, so it loses every comparison at count 0.
comptime PAIR_NONE = Int64(9223372036854775807)
#: The vocabulary starts as the 256 single bytes (id = byte value).
comptime BYTE_TOKENS = 256


@always_inline
def pair_key(left: Int32, right: Int32) -> Int64:
    """The pair as one integer whose order is the order of (left, right)."""
    return (Int64(left) << 32) | Int64(right)


@always_inline
def pair_left(key: Int64) -> Int32:
    return Int32(key >> 32)


@always_inline
def pair_right(key: Int64) -> Int32:
    return Int32(key & Int64(0xFFFFFFFF))


@always_inline
def pair_before(count_a: Int64, key_a: Int64, count_b: Int64, key_b: Int64) -> Bool:
    """THE SELECTION ORDER: pair a is chosen before pair b (higher count, then smaller key)."""
    return count_a > count_b or (count_a == count_b and key_a < key_b)


@always_inline
def training_stops(best_count: Int64, min_frequency: Int64) -> Bool:
    """No pair is left, or the best one is rarer than `min_frequency`."""
    return best_count <= Int64(0) or best_count < min_frequency


@always_inline
def merges_here(x: Int32, y: Int32, left: Int32, right: Int32) -> Bool:
    """The adjacent ids (x, y) are the pair being merged. A left-to-right scan that steps over both ids after a merge
    is the non-overlapping rewrite."""
    return x == left and y == right


@always_inline
def most_merges(vocab_size: Int, symbols: Int, groups: Int) -> Int:
    """An upper bound on the merges of a training over `groups` distinct pre-tokens of `symbols` bytes in all: every
    merge removes at least one symbol and a pre-token keeps at least one."""
    return max(min(vocab_size - BYTE_TOKENS, symbols - groups), 0)


def part_cut(text: MutPointer[UInt8, MutUntrackedOrigin], at: Int, lo: Int, hi: Int) -> Int:
    """The first offset at or after `at` where the document `[lo, hi)` may be cut into two that are pre-tokenized alone
    with the same pre-tokens as the whole; `hi` when there is none.

    The cut falls between an ASCII byte that is no whitespace and a space or a newline. No alternative of the GPT-2
    pattern takes whitespace after something else, so a pre-token ends there; every lookahead that decided an earlier
    cut (the contraction, the end of a whitespace run, the bytes of a UTF-8 sequence) is settled before an ASCII byte
    that is no whitespace; and the pattern never looks back. One very long word holds no such place and stays whole."""
    if at <= lo:
        return lo
    for p in range(at, hi):
        var here = text[p]
        if here == UInt8(0x20) or here == UInt8(0x0A):
            var before = text[p - 1]
            if before > UInt8(0x20) and before < UInt8(0x7F):
                return p
    return hi
