# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LOG-SUM-EXP, SOFTMAX AND LOG-SOFTMAX OF A LINE OF BINARY64 WORDS (lane w871, 2026-12-25): the bodies of
core/lse_line.mojo over core/d64_words.mojo's float64 words, for `special.logsumexp`, `special.softmax` and
`special.log_softmax` called with float64 (or integer) arrays (core/lse_fn_run.mojo's wide stages).

WHY A SECOND WIDTH (AGENTS.md "One body per operation": written beside both). SciPy computes these three in the
input's floating dtype and every other function of `special` here answers a float64 call in float64; these three
answered it in float32 (box round r41: logsumexp([1000, 1000, -1000]) was 1000.6931762695312 for
1000.6931471805599). The float32 bodies of core/lse_line.mojo are the Session's, the mixtures' and the classifiers'
(float32 kernels, flushed words, `identical_exp`); a float64 line cannot call them and they are not edited here. This
file is their statements with the word widened and nothing else changed: the same maximum (the serial `>` scan from
element 0: the first maximum wins, a NaN at element 0 sticks), the same 32 slots and tree of every sum, the same
rules for weights, for an infinite maximum and for SciPy's plain-sum fallback, so the two widths differ only in the
rounding of each operation. A change of a rule there is made here too (and the other way): the conformance cases of
src/capi/tests/function_conformance_special_lse.json run both widths on the same lines.

THE WORDS. A line's element k is the word at base + k * stride. Arithmetic is `dadd` / `dsub` / `dmul` / `ddiv`
(IEEE binary64, each product pinned), the exponential and logarithm `dexp` / `dlog`: one word on the host and on
every GPU vendor (the Apple GPU by integer arithmetic). Nothing is flushed: binary64 subnormals are kept on every
column. Comparisons are `dgt` / `deq` (false for a NaN operand, +0 equal to -0), as float32's `>` and `==`. A word
that is published (a softmax or log-softmax element here; the log-sum-exp and its sign in the run) is `dcanon`'s: a
NaN is the one canonical word on every column.

`@always_inline` bodies only: no launch, no allocation, no state. A second binary that compiles this file holds nothing.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dneg, deq, dgt, dlt,
    disnan, dcanon,
)
from core.fold32 import FOLD_L

#: The slots of every sum and of the parallel maximum (core/lse_line.mojo's LSE_SLOTS, the fold32 slots).
comptime LSE64_SLOTS = FOLD_L


@always_inline
def lse64_is_infinite(m: D64) -> Bool:
    return deq(m, D64_INF) or deq(m, D64_NEG_INF)


@always_inline
def lse64_exp(x: D64, m: D64) -> D64:
    """exp(x - m): the term of every sum of this module."""
    return dexp(dsub(x, m))


@always_inline
def lse64_finish(m: D64, total: D64) -> D64:
    """m + log(total): the log-sum-exp of a line from its shift and its shifted sum."""
    return dadd(m, dlog(total))


@always_inline
def lse64_load[o: MutOrigin, //](x: MutPointer[UInt64, o], base: Int, stride: Int, k: Int) -> D64:
    """Element k of the line."""
    return x.unsafe_load(base + k * stride)


@always_inline
def lse64_value[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, k: Int,
) -> D64:
    """Element k as the maximum sees it: -inf where its weight is 0 (WEIGHTED; b is read at the same position)."""
    comptime if WEIGHTED:
        if deq(b.unsafe_load(base + k * stride), D64_ZERO):
            return D64_NEG_INF
    return lse64_load(x, base, stride, k)


@always_inline
def lse64_lane_takes(m: D64, i: Int, v: D64, c: Int) -> Bool:
    """A slot's scan step (core/lse_line.mojo `lse_lane_takes`): element 0 is always taken, another element starts a
    candidate only when it is not NaN, then replaces by `>`."""
    if i < 0:
        return c == 0 or not disnan(v)
    return dgt(v, m)


@always_inline
def lse64_best_takes(ma: D64, ia: Int32, mb: D64, ib: Int32) -> Bool:
    """Does partial (mb, ib) win over (ma, ia)? (core/lse_line.mojo `lse_best_takes`: element 0 when it is NaN, else the
    lowest element holding the largest non-NaN value; a total order on distinct elements.)"""
    if ib < 0:
        return False
    if ia < 0:
        return True
    if ia == 0 and disnan(ma):
        return False
    if ib == 0 and disnan(mb):
        return True
    if dgt(mb, ma):
        return True
    return deq(mb, ma) and ib < ia


@always_inline
def lse64_line_argmax[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int,
) -> Int:
    """The position of the line's first maximum (the serial `>` scan from element 0); n >= 1."""
    var best = 0
    var m = lse64_value[WEIGHTED](x, b, base, stride, 0)
    for k in range(1, n):
        var v = lse64_value[WEIGHTED](x, b, base, stride, k)
        if dgt(v, m):
            m = v
            best = k
    return best


@always_inline
def lse64_line_max[o: MutOrigin, //](x: MutPointer[UInt64, o], base: Int, stride: Int, n: Int) -> D64:
    """The line's maximum as the serial scan takes it (the word of its first maximum); n >= 1."""
    # (unweighted: `b` is never read; a second view of x under another origin, since one mutable pointer may not
    # be passed as two arguments)
    return lse64_load(x, base, stride,
                      lse64_line_argmax[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, stride, n))


@always_inline
def lse64_slot_max[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int, slot: Int,
) -> Tuple[UInt64, Int32]:
    """Slot `slot`'s candidate (value, position) over elements slot, slot + 32, ...; position -1: none."""
    var m = D64_ZERO
    var i = -1
    var k = slot
    while k < n:
        var v = lse64_value[WEIGHTED](x, b, base, stride, k)
        if lse64_lane_takes(m, i, v, k):
            m = v
            i = k
        k += LSE64_SLOTS
    return (m, Int32(i))


@always_inline
def lse64_term[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, k: Int, m: D64,
) -> D64:
    """Element k's term of the shifted sum: exp(x_k - m), times b_k (WEIGHTED; a weight of 0 is no term: the caller
    skips it, `lse64_has_term`)."""
    var e = lse64_exp(lse64_load(x, base, stride, k), m)
    comptime if WEIGHTED:
        e = dmul(b.unsafe_load(base + k * stride), e)
    return e


@always_inline
def lse64_has_term[bo: MutOrigin, //, WEIGHTED: Bool](
    b: MutPointer[UInt64, bo], base: Int, stride: Int, k: Int,
) -> Bool:
    comptime if WEIGHTED:
        return not deq(b.unsafe_load(base + k * stride), D64_ZERO)
    return True


@always_inline
def lse64_slot_sum[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int, m: D64, slot: Int,
) -> D64:
    """Slot `slot` of the shifted sum: the terms of elements slot, slot + 32, ... ascending from +0.0."""
    var acc = D64_ZERO
    var k = slot
    while k < n:
        if lse64_has_term[WEIGHTED](b, base, stride, k):
            acc = dadd(acc, lse64_term[WEIGHTED](x, b, base, stride, k, m))
        k += LSE64_SLOTS
    return acc


@always_inline
def lse64_slot_park_sum[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[UInt64, xo], y: MutPointer[UInt64, yo], base: Int, stride: Int, n: Int, m: D64, slot: Int,
) -> D64:
    """`lse64_slot_sum` (no weights) that also parks each exponential in y at the element's position (softmax: each
    exponential once). y may be x (element k is read before it is written)."""
    var acc = D64_ZERO
    var k = slot
    while k < n:
        var e = lse64_exp(lse64_load(x, base, stride, k), m)
        acc = dadd(acc, e)
        y.unsafe_store(base + k * stride, e)
        k += LSE64_SLOTS
    return acc


@always_inline
def lse64_tree(mut s: Array[UInt64, LSE64_SLOTS], live: Int) -> D64:
    """The fold32 tree of slots of which the first `live` hold sums and the others would hold +0.0, without adding
    those +0.0 operands (core/lse_line.mojo `lse_tree`, whose note holds word for word: adding +0.0 returns the other
    operand for every word but -0.0, and a total of -0.0 or +0.0 gives the same result). live <= 0 is +0.0."""
    if live <= 0:
        return D64_ZERO
    var have = min(live, LSE64_SLOTS)
    comptime for e in range(5):
        comptime off = LSE64_SLOTS >> (e + 1)
        if have > off:
            for l in range(have - off):  # small-loop(the live pairs of one tree level: at most 16)
                s[l] = dadd(s[l], s[l + off])
            have = off
    return s[0]


@always_inline
def lse64_line_sum[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int, m: D64,
) -> D64:
    """sum_k (b_k) exp(x_k - m) over the line, in the fold32 order (core/lse_line.mojo `lse_line_sum`: the line is read in
    element order, 32 at a time, each element into its slot; a slot's first term is stored as it is)."""
    var s = Array[UInt64, LSE64_SLOTS](uninitialized=True)
    var live = min(LSE64_SLOTS, n)
    for j in range(live):  # small-loop(the line's first 32 elements: each slot's first term)
        if lse64_has_term[WEIGHTED](b, base, stride, j):
            s[j] = lse64_term[WEIGHTED](x, b, base, stride, j, m)
        else:
            s[j] = D64_ZERO
    var k0 = LSE64_SLOTS
    while k0 < n:
        for j in range(min(LSE64_SLOTS, n - k0)):
            var k = k0 + j
            if lse64_has_term[WEIGHTED](b, base, stride, k):
                s[j] = dadd(s[j], lse64_term[WEIGHTED](x, b, base, stride, k, m))
        k0 += LSE64_SLOTS
    return lse64_tree(s, live)


@always_inline
def lse64_line_park_sum[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[UInt64, xo], y: MutPointer[UInt64, yo], base: Int, stride: Int, n: Int, m: D64,
) -> D64:
    """`lse64_line_sum` (no weights) that also parks each exponential in y at its element's position. y may be x (element
    k is read before it is written); otherwise the lines must not overlap."""
    var s = Array[UInt64, LSE64_SLOTS](uninitialized=True)
    var live = min(LSE64_SLOTS, n)
    for j in range(live):  # small-loop(the line's first 32 elements: each slot's first term)
        var e = lse64_exp(lse64_load(x, base, stride, j), m)
        s[j] = e
        y.unsafe_store(base + j * stride, e)
    var k0 = LSE64_SLOTS
    while k0 < n:
        for j in range(min(LSE64_SLOTS, n - k0)):
            var k = k0 + j
            var e = lse64_exp(lse64_load(x, base, stride, k), m)
            s[j] = dadd(s[j], e)
            y.unsafe_store(base + k * stride, e)
        k0 += LSE64_SLOTS
    return lse64_tree(s, live)


@always_inline
def lse64_line_expsum[o: MutOrigin, //](x: MutPointer[UInt64, o], base: Int, stride: Int, n: Int, m: D64) -> D64:
    """sum_k exp(x_k - m), no weights."""
    return lse64_line_sum[False](x, x.unsafe_origin_cast[MutAnyOrigin](), base, stride, n, m)  # (b is never read)


@always_inline
def lse64_settle_nan[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int,
) -> Int:
    """The position of the line's first NaN among the elements that count (weight not 0), -1 when none."""
    for k in range(n):
        if lse64_has_term[WEIGHTED](b, base, stride, k):
            if disnan(lse64_load(x, base, stride, k)):
                return k
    return -1


@always_inline
def lse64_slot_settle[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int, slot: Int,
) -> Tuple[Int32, Int32]:
    """Slot `slot`'s part of the settle of an infinite maximum: (its first NaN's position or -1, the signs of the
    weights at its +inf elements: bit 0 a positive weight, bit 1 a negative one; without weights bit 0 for any +inf)."""
    var first = -1
    var signs = 0
    var k = slot
    while k < n:
        if lse64_has_term[WEIGHTED](b, base, stride, k):
            var v = lse64_load(x, base, stride, k)
            if disnan(v):
                if first < 0:
                    first = k
            elif deq(v, D64_INF):
                comptime if WEIGHTED:
                    var w = b.unsafe_load(base + k * stride)
                    if dgt(w, D64_ZERO):
                        signs |= 1
                    elif dlt(w, D64_ZERO):
                        signs |= 2
                    else:
                        signs |= 3  # a NaN weight: +inf times NaN
                else:
                    signs |= 1
        k += LSE64_SLOTS
    return (Int32(first), Int32(signs))


@always_inline
def lse64_settle_value(m: D64, nan_word: D64, has_nan: Bool, signs: Int) -> Tuple[UInt64, UInt64]:
    """(result, sign) of a line whose maximum m is infinite, from its first NaN (has_nan, its word) and the signs of
    the weights at its +inf elements (core/lse_line.mojo's module note)."""
    if has_nan:
        return (nan_word, nan_word)
    if deq(m, D64_NEG_INF):
        return (m, D64_ZERO)
    if signs == 1:
        return (m, D64_ONE)
    if signs == 2:
        return (m, dneg(D64_ONE))
    return (D64_NAN, D64_NAN)


@always_inline
def lse64_signed(m: D64, total: D64) -> Tuple[UInt64, UInt64]:
    """(result, sign) of a line with a finite maximum m and its weighted shifted sum: m + log(|total|) with the sign of
    total; a zero total is -inf with sign 0; a NaN total is NaN, sign NaN."""
    if dgt(total, D64_ZERO):
        return (lse64_finish(m, total), D64_ONE)
    if dlt(total, D64_ZERO):
        return (lse64_finish(m, dneg(total)), dneg(D64_ONE))
    if deq(total, D64_ZERO):
        return (D64_NEG_INF, D64_ZERO)
    return (total, total)


@always_inline
def lse64_nan_products[xo: MutOrigin, bo: MutOrigin, //](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int,
) -> Bool:
    """Does the plain weighted sum sum_k b_k exp(x_k) hold a NaN product: a NaN weight, a weight of 0 at +inf or NaN
    (0 * inf), or an infinite weight at -inf (inf * 0)? Serial over the line; read only for a line whose result is
    infinite (`lse64_settle_products`), never on a line with a finite result."""
    for k in range(n):
        var w = b.unsafe_load(base + k * stride)
        var v = lse64_load(x, base, stride, k)
        if disnan(w):
            return True
        if deq(w, D64_ZERO) and (disnan(v) or deq(v, D64_INF)):
            return True
        if lse64_is_infinite(w) and deq(v, D64_NEG_INF):
            return True
    return False


@always_inline
def lse64_settle_products[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    value: D64, sign: D64, x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int,
) -> Tuple[UInt64, UInt64]:
    """SciPy's rule where a weighted line's result is not finite (core/lse_line.mojo `lse_settle_products`): a NaN
    product of the plain sum makes the result NaN, sign NaN. A finite result, or a NaN one, is returned as it is; without
    weights there is no such product."""
    comptime if WEIGHTED:
        if not disnan(value) and lse64_is_infinite(value) and lse64_nan_products(x, b, base, stride, n):
            return (D64_NAN, D64_NAN)
    return (value, sign)


@always_inline
def lse64_line_from_max[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int, m: D64,
) -> Tuple[UInt64, UInt64]:
    """`lse64_line` after its maximum; n >= 1."""
    var r: Tuple[UInt64, UInt64]
    if lse64_is_infinite(m):
        var first = lse64_settle_nan[WEIGHTED](x, b, base, stride, n)
        var signs = 0
        for j in range(min(LSE64_SLOTS, n)):
            signs |= Int(lse64_slot_settle[WEIGHTED](x, b, base, stride, n, j)[1])
        var word = lse64_load(x, base, stride, first) if first >= 0 else D64_ZERO
        r = lse64_settle_value(m, word, first >= 0, signs)
    else:
        r = lse64_signed(m, lse64_line_sum[WEIGHTED](x, b, base, stride, n, m))
    comptime if WEIGHTED:
        return lse64_settle_products[WEIGHTED](r[0], r[1], x, b, base, stride, n)
    return r


@always_inline
def lse64_line[xo: MutOrigin, bo: MutOrigin, //, WEIGHTED: Bool](
    x: MutPointer[UInt64, xo], b: MutPointer[UInt64, bo], base: Int, stride: Int, n: Int,
) -> Tuple[UInt64, UInt64]:
    """(log-sum-exp, sign) of the line, serially (the one-thread form; the slot stages give the same words). An empty
    line is (-inf, 0), as SciPy's."""
    if n <= 0:
        return (D64_NEG_INF, D64_ZERO)
    var m = lse64_value[WEIGHTED](x, b, base, stride, lse64_line_argmax[WEIGHTED](x, b, base, stride, n))
    return lse64_line_from_max[WEIGHTED](x, b, base, stride, n, m)


@always_inline
def lse64_softmax_from_max[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[UInt64, xo], y: MutPointer[UInt64, yo], base: Int, stride: Int, n: Int, m: D64,
):
    """y_k = exp(x_k - m) / sum_k exp(x_k - m) along the line, m the line's maximum: each exponential once, parked in y
    and read back for the division; the sum in the fold32 order. y may be x; otherwise the lines must not overlap."""
    var total = lse64_line_park_sum(x, y, base, stride, n, m)
    for k in range(n):
        # (a published word: a NaN is the one canonical word on every column, core/d64_words.mojo's rule)
        y.unsafe_store(base + k * stride, dcanon(ddiv(lse64_load(y, base, stride, k), total)))


@always_inline
def lse64_log_softmax_from_max[xo: MutOrigin, yo: MutOrigin, //](
    x: MutPointer[UInt64, xo], y: MutPointer[UInt64, yo], base: Int, stride: Int, n: Int, m: D64,
):
    """y_k = (x_k - m) - log(sum_k exp(x_k - m)) along the line, m the caller's shift. y may be x (every element is
    read for the sum before any is written)."""
    var log_total = dlog(lse64_line_expsum(x, base, stride, n, m))
    for k in range(n):
        y.unsafe_store(base + k * stride, dcanon(dsub(dsub(lse64_load(x, base, stride, k), m), log_total)))


@always_inline
def lse64_scipy_log_softmax_shift(m: D64) -> D64:
    """SciPy's `log_softmax` shift: the line's maximum, or 0 where it is not finite."""
    if not disnan(m) and not lse64_is_infinite(m):
        return m
    return D64_ZERO
