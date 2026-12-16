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
def first_merge[so: MutOrigin, //](seq: MutPointer[Int32, so], n: Int, left: Int32, right: Int32) -> Int:
    """Where the rewrite of the `n` ids at `seq` merges first, `n` when it merges nothing."""
    var r = 0
    while r + 1 < n:
        if merges_here(seq[r], seq[r + 1], left, right):
            return r
        r += 1
    return n


#: What one step of the rewrite does at its read index (`merge_step`), as bits.
comptime STEP_MERGES = 1  # the ids at r and r + 1 become the new id; else the id at r is kept
comptime STEP_BEFORE = 2  # the pair with the id before r changes: (old before, left) goes, (new before, new) comes
comptime STEP_AFTER = 4  # the pair with the id at r + 2 changes: (right, it) goes, (new, it) comes


@always_inline
def merge_step[so: MutOrigin, //](seq: MutPointer[Int32, so], r: Int, n: Int, left: Int32, right: Int32) -> Int:
    """One step of the left-to-right rewrite of the `n` ids at `seq`, standing at `r`: the STEP_ bits. Every old pair a
    merge breaks is named by exactly one step, and so is every new one: the pair between two merges that touch is the
    later one's STEP_BEFORE. It reads only ids at or after `r`, so the rewrite may write in place behind it."""
    if r + 1 >= n or not merges_here(seq[r], seq[r + 1], left, right):
        return 0
    var step = STEP_MERGES
    if r > 0:
        step |= STEP_BEFORE
    if r + 2 < n and not (r + 3 < n and merges_here(seq[r + 2], seq[r + 3], left, right)):
        step |= STEP_AFTER
    return step


@always_inline
def most_merges(vocab_size: Int, symbols: Int, groups: Int) -> Int:
    """An upper bound on the merges of a training over `groups` distinct pre-tokens of `symbols` bytes in all: every
    merge removes at least one symbol and a pre-token keeps at least one."""
    return max(min(vocab_size - BYTE_TOKENS, symbols - groups), 0)


@always_inline
def _may_end_whitespace(text: MutPointer[UInt8, MutUntrackedOrigin], lo: Int, p: Int) -> Bool:
    """The bytes of the document (it starts at `lo`) just before `p` may be a whitespace character: an ASCII byte up to
    the space, or the last bytes of a White_Space character's UTF-8 form (U+0085, U+00A0, U+1680, U+2000 to U+200A,
    U+2028, U+2029, U+202F, U+205F, U+3000: every one above ASCII). True for a few that are none costs one place to cut."""
    var b0 = text[p - 1]
    if b0 < UInt8(0x80):
        return b0 <= UInt8(0x20)
    var b1 = text[p - 2] if p - 2 >= lo else UInt8(0)
    if b1 == UInt8(0xC2):
        return b0 == UInt8(0x85) or b0 == UInt8(0xA0)
    var b2 = text[p - 3] if p - 3 >= lo else UInt8(0)
    if b2 == UInt8(0xE1):
        return b1 == UInt8(0x9A) and b0 == UInt8(0x80)
    if b2 == UInt8(0xE2):
        if b1 == UInt8(0x80):
            return b0 <= UInt8(0x8A) or b0 == UInt8(0xA8) or b0 == UInt8(0xA9) or b0 == UInt8(0xAF)
        return b1 == UInt8(0x81) and b0 == UInt8(0x9F)
    return b2 == UInt8(0xE3) and b1 == UInt8(0x80) and b0 == UInt8(0x80)


def part_cut(text: MutPointer[UInt8, MutUntrackedOrigin], at: Int, lo: Int, hi: Int) -> Int:
    """The first offset at or after `at` where the document `[lo, hi)` may be cut into two that are pre-tokenized alone
    with the same pre-tokens as the whole; `hi` when there is none.

    The cut falls before a space or a newline whose left neighbour is no whitespace character (a character of any
    script, or a byte that is not UTF-8). No alternative of the GPT-2 pattern takes whitespace after something else, so a
    pre-token ends there. What decided the earlier cuts reads the same on both sides of it: a contraction holds no
    whitespace; a whitespace run before the cut ends before it; a UTF-8 sequence cannot go on into an ASCII byte, so one
    cut short is invalid with the rest of the document behind it or without. The pattern never looks back. One very long
    word holds no such place and stays whole."""
    if at <= lo:
        return lo
    for p in range(at, hi):
        var here = text[p]
        if here == UInt8(0x20) or here == UInt8(0x0A):
            if not _may_end_whitespace(text, lo, p):
                return p
    return hi
