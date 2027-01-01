# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A WEIGHTED AND A STRATIFIED DRAW OF ROWS, ONE POSITION AT A TIME (scikit-learn's sklearn.utils.resample with
`sample_weight` and with `stratify`): the bodies both columns run, the host's cores (resample/host/drawn_rows_host.mojo) and
the device's threads (resample/drawn_rows.mojo). Integers only, so the rows drawn are the same on every machine.

THE WEIGHTED DRAW. NumPy's `choice(n, p=weights / sum)` looks a uniform number up in the running float64 sums of p. Here each
binary64 weight becomes a whole number of `places` bits, on the scale of the largest one, so a sum of them is exact in any
order: a tree of sums, DRAW_TREE children a node. Position i takes a 64-bit word u of its own (core/resample_index_map.mojo
`draw_permutation_key`), the whole number floor(u total / 2^64), and walks down the tree to the row whose stretch of the
running sums holds it. A weight below 2^-31 of the largest, or a smaller part yet for fewer rows, may count as 0.

THE STRATIFIED DRAW. scikit-learn's: n_samples shared over the classes in proportion to their rows (`_approximate_mode`: the
floors of the shares, then one more to the largest remainders; equal remainders go to the lower class here, at random there),
each class's share drawn from its own rows, and the drawn rows put in a random order. The rows are sorted by (class, random
word) without replacement, by (class, row) with it; class c's run starts at STARTS[c]."""
from core.resample_index_map import draw_permutation_key, draw_row_index
from model_selection.holdout_split import holdout_class_counts

comptime U64P = MutPointer[UInt64, MutAnyOrigin]
comptime I32P = MutPointer[Int32, MutAnyOrigin]
comptime I64P = MutPointer[Int64, MutAnyOrigin]

comptime DRAW_TREE = 64

#: `weight_code`'s words above every exponent: a weight that is not finite, a negative one
comptime WEIGHT_NOT_FINITE = UInt64(4096)
comptime WEIGHT_NEGATIVE = UInt64(8192)

#: how the rows are drawn: the table operation's third int
comptime DRAWN_WEIGHTED = 2
comptime DRAWN_STRATIFIED = 4
#: beside DRAWN_WEIGHTED, of a GPU column alone: the weights lie on the device (lane w1402)
comptime DRAWN_LENT = 8

comptime _SIGN = UInt64(0x8000000000000000)
comptime _INF = UInt64(0x7FF0000000000000)
comptime _FRACTION = UInt64(0x000FFFFFFFFFFFFF)
comptime _HIDDEN = UInt64(0x0010000000000000)
comptime _LOW = UInt64(0xFFFFFFFF)


@always_inline
def weight_code(w: UInt64) -> UInt64:
    """0 for a weight of 0, else its exponent field (1 for a subnormal), or a refused weight's word: the largest over the rows
    is the scale, or says what is wrong."""
    var size = w & ~_SIGN
    if size == UInt64(0):
        return UInt64(0)
    if size >= _INF:
        return WEIGHT_NOT_FINITE
    if size != w:
        return WEIGHT_NEGATIVE
    return max(size >> UInt64(52), UInt64(1))


@always_inline
def weight_fixed(w: UInt64, top: Int, places: Int) -> UInt64:
    """The weight as a whole number below 2^places on the scale of exponent field `top`, the largest one's: its 53 bits moved,
    what falls below 1 dropped."""
    var size = w & ~_SIGN
    var e = Int(size >> UInt64(52))
    var m = size & _FRACTION
    if e == 0:
        e = 1
    else:
        m |= _HIDDEN
    var down = top - e + 53 - places
    if down >= 64:
        return UInt64(0)
    if down >= 0:
        return m >> UInt64(down)
    return m << UInt64(-down)


def weight_places(n: Int) -> Int:
    """The bits of a weight, so that n of them add up below 2^63."""
    var bits = 0
    while (1 << bits) < n:  # small-loop(at most 31 doublings)
        bits += 1
    return 63 - bits


def tree_counts(n: Int) -> List[Int]:
    """The nodes of each level of the tree over n weights: n itself, then each level's parents, the last one node."""
    var counts: List[Int] = [n]
    while True:  # driver-loop: over the levels (at most six)
        counts.append((counts[len(counts) - 1] + DRAW_TREE - 1) // DRAW_TREE)
        if counts[len(counts) - 1] == 1:
            return counts^


def tree_plan(counts: List[Int]) -> List[Int64]:
    """The walk's plan: the levels, then each level's nodes and where it starts in the tree's words (the weights' level has no
    words of its own: 0)."""
    var plan: List[Int64] = [Int64(len(counts))]
    var at = 0
    for k in range(len(counts)):  # small-loop(the levels)
        plan.append(Int64(counts[k]))
        plan.append(Int64(at))
        if k > 0:
            at += counts[k]
    return plan^


def tree_words(counts: List[Int]) -> Int:
    """The words of every level above the weights."""
    var total = 0
    for k in range(1, len(counts)):  # small-loop(the levels)
        total += counts[k]
    return total


@always_inline
def tree_node[FIXED: Bool, LEAF: Bool](node: Int, tree: U64P, weights: U64P, src: Int, dst: Int, children: Int, top: Int,
                                       places: Int):
    """Node `node` of the level whose words start at `dst`: the sum (FIXED) of its children, or the largest `weight_code`. The
    children are the weights (LEAF) or the words at `src`."""
    var acc = UInt64(0)
    for i in range(node * DRAW_TREE, min((node + 1) * DRAW_TREE, children)):  # one node's children
        comptime if FIXED:
            comptime if LEAF:
                acc += weight_fixed(weights.unsafe_load(i), top, places)
            else:
                acc += tree.unsafe_load(src + i)
        else:
            comptime if LEAF:
                acc = max(acc, weight_code(weights.unsafe_load(i)))
            else:
                acc = max(acc, tree.unsafe_load(src + i))
    tree.unsafe_store(dst + node, acc)


@always_inline
def _high(a: UInt64, b: UInt64) -> UInt64:
    """The upper 64 bits of a * b."""
    var a0 = a & _LOW
    var a1 = a >> UInt64(32)
    var b0 = b & _LOW
    var b1 = b >> UInt64(32)
    var low = a0 * b1
    var also = a1 * b0
    var mid = ((a0 * b0) >> UInt64(32)) + (low & _LOW) + (also & _LOW)
    return a1 * b1 + (low >> UInt64(32)) + (also >> UInt64(32)) + (mid >> UInt64(32))


@always_inline
def weighted_row(key: UInt64, i: Int, tree: U64P, weights: U64P, plan: I64P, top: Int, places: Int) -> Int32:
    """The row position i takes (module note)."""
    var last = Int(plan.unsafe_load(0)) - 1
    var x = _high(draw_permutation_key(key, 0, i), tree.unsafe_load(Int(plan.unsafe_load(2 + 2 * last))))
    var node = 0
    for up in range(last):  # small-loop(the levels below the root)
        var level = last - 1 - up
        var count = Int(plan.unsafe_load(1 + 2 * level))
        var at = Int(plan.unsafe_load(2 + 2 * level))
        var first = node * DRAW_TREE
        node = first
        for c in range(first, min(first + DRAW_TREE, count)):  # one node's children
            var s = weight_fixed(weights.unsafe_load(c), top, places) if level == 0 else tree.unsafe_load(at + c)
            if x < s:
                node = c
                break
            x -= s
    return Int32(node)


@always_inline
def class_key(code: Int32, second: Int) -> UInt64:
    """The order of the rows by class, then by `second`."""
    return (UInt64(Int(code)) << UInt64(32)) | UInt64(second)


@always_inline
def class_start(i: Int, order: I32P, codes: I32P, starts: I32P):
    """Place i of the rows sorted by class: where a class begins, its start."""
    var c = codes.unsafe_load(Int(order.unsafe_load(i)))
    if i == 0 or codes.unsafe_load(Int(order.unsafe_load(i - 1))) != c:
        starts.unsafe_store(Int(c), Int32(i))


@always_inline
def stratified_row(key: UInt64, o: Int, order: I32P, starts: I32P, firsts: I32P, classes: Int, replace: Bool) -> Int32:
    """The row of slot o before the last shuffle. FIRSTS[c]: the slots of the classes before c, STARTS[c] the rows (both with
    the total behind the last class)."""
    var lo = 0
    var hi = classes
    while hi - lo > 1:  # small-loop(a binary search: the last class whose slots begin at or before o)
        var mid = (lo + hi) // 2
        if Int(firsts.unsafe_load(mid)) <= o:
            lo = mid
        else:
            hi = mid
    var start = Int(starts.unsafe_load(lo))
    var t = o - Int(firsts.unsafe_load(lo))
    if replace:
        t = Int(draw_row_index(key, 0, o, starts.unsafe_load(lo + 1) - starts.unsafe_load(lo)))
    return order.unsafe_load(start + t)


def stratified_firsts(starts: List[Int32], n: Int, count: Int) -> List[Int32]:
    """The slots before each class, and the total: the classes' shares of `count` (model_selection/holdout_split.mojo, scikit-learn's
    `_approximate_mode`) from where their rows start. Once per call, over the classes."""
    var classes = len(starts) - 1
    var rows = List[Int](capacity=classes)
    for c in range(classes):  # small-loop(the classes)
        rows.append(Int(starts[c + 1]) - Int(starts[c]))
    var rest = holdout_class_counts(rows, n, n - count)
    var firsts = List[Int32](length=1, fill=Int32(0))
    for c in range(classes):  # small-loop(the classes)
        firsts.append(firsts[c] + Int32(rows[c] - rest[c]))
    return firsts^


def weights_refused(code: UInt64) raises:
    """The refusals of `sample_weight`, from the largest `weight_code`."""
    if code >= WEIGHT_NEGATIVE:
        raise Error("ValueError: mojolearn resample: sample_weight holds a negative weight")
    if code >= WEIGHT_NOT_FINITE:
        raise Error("ValueError: mojolearn resample: sample_weight holds NaN or infinity")
    if code == UInt64(0):
        raise Error("ValueError: mojolearn resample: sample_weight adds up to 0; at least one weight must be positive")
