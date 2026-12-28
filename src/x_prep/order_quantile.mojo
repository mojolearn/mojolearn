# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PLAIN-ARRAY QUANTILE FAMILY'S UNITS (lane w530-t20, 2026-12-22): numpy's `quantile`, `percentile`, `median`,
`nanquantile`, `nanpercentile` and `nanmedian` over the lines of an array, as two units of the prep lane's program
model (x_prep/common.mojo: one function per work item, run by the host over its cores and by one device thread per
item, so the host column and every GPU vendor compute the same words by construction). The program around them is
x_prep/order_stats_entry.mojo's; the sort is THE RANK of x_prep/sc_prep.mojo (sorted chunks, a rank per value, the
values scattered to their ranks: an exact order, the same on every column and every chunk count).

  SP_ORDER_GATHER    element t of the planned array (the kept axes, then the reduced axes, C order) read from the
                     caller's array at the offset of its coordinates (only when the reduced axes are not the trailing
                     ones already; a raw copy, NaN payloads and signed zeros kept).
  SP_ORDER_QUANTILE  item t = j * B + b: quantile j (or the median) of line b's sorted non-NaN run.

THE ONE PINNED FORMULA (AGENTS.md "One body per operation"; numpy 2.5 numpy/lib/_function_base_impl.py `_quantile`,
`_QuantileMethods`, `_get_indexes`, `_get_gamma`, `_lerp`): the virtual index of quantile q among n sorted values is
numpy's float64 expression for the method, in numpy's operation order, evaluated in IEEE binary64 over integer words
(core/soft_f64.mojo: correctly rounded add, sub, mul and floor, so the host, NVIDIA, AMD and Apple, which has no
hardware float64, give the same word); numpy's index clamping (an index at or past n - 1 takes the last value twice,
one below 0 the first twice) and its gamma (the virtual index minus the clamped previous index, then the method's
gamma rule) follow; the two values are interpolated by x_prep/prims.mojo `quantile_lerp`, the one body every quantile
of the prep lane calls, with t = gamma rounded once to float32 and 1 - t formed in float64 and rounded once, the
upper form taken where the float64 gamma is >= 0.5. That is numpy's own arithmetic for a float32 array and a scalar q
(numpy then promotes a Python float q weakly: the products are float32 products of the float32 differences and the
rounded t); the discrete methods take one order statistic exactly. The median is x_prep/prims.mojo `order_median`
(numpy's median: the middle value, or the float32 mean of the two middle values).

THE NaN RULE (numpy's): `quantile` / `percentile` / `median` answer NaN for a line holding a NaN (its sorted run is
shorter than the line); the nan* forms take the line's non-NaN values and answer NaN for a line with none.

Every operand is flushed (`ld`), every product rounded (`mul`), no fused multiply-add. Work per item: two loads and
one interpolation; the float64 index (a few dozen integer operations) is computed once per q by the host for
`quantile` / `percentile` (ORDER_PICKED), and per item only for the nan* forms, whose lines each have their own count.
Nothing per element of the array, and no existing caller of the two bodies computes a float64 index.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canonical_nan
from x_prep.prims import quantile_lerp, order_median
from core.soft_f64 import (
    SF64_ONE, SF64_ZERO, SF64_SIGN, sf64_add, sf64_sub, sf64_mul, sf64_floor, sf64_neg, sf64_lt, sf64_gt, sf64_to_int,
    sf64_from_int, sf64_to_f32, sf64_div, SF64_INF,
)

#: numpy's methods, in the order of its `_QuantileMethods` (the schema's `method` spellings)
comptime ORDER_INVERTED_CDF = 0
comptime ORDER_AVERAGED_INVERTED_CDF = 1
comptime ORDER_CLOSEST_OBSERVATION = 2
comptime ORDER_INTERPOLATED_INVERTED_CDF = 3
comptime ORDER_HAZEN = 4
comptime ORDER_WEIBULL = 5
comptime ORDER_LINEAR = 6
comptime ORDER_MEDIAN_UNBIASED = 7
comptime ORDER_NORMAL_UNBIASED = 8
comptime ORDER_LOWER = 9
comptime ORDER_HIGHER = 10
comptime ORDER_MIDPOINT = 11
comptime ORDER_NEAREST = 12
comptime ORDER_METHODS = 13

#: SP_ORDER_QUANTILE's MODE word: the method in bits 0 .. 3, the nan* forms' rule, the median
comptime ORDER_METHOD_MASK = 15
comptime ORDER_OMIT_NAN = 16
comptime ORDER_MEDIAN = 32
#: MODE bit (audit w530-t20a): QW holds one pick per q (ORDER_PICK_WORDS int words: lo, hi, the float32 bits of t and
#: of 1 - t, the flags), order_pick run once per q by the host (every line of `quantile` / `percentile` has the same n);
#: without it QW holds each q's float64 bits and the unit picks per line (the nan* forms: n is the line's own count)
comptime ORDER_PICKED = 64
comptime ORDER_PICK_WORDS = 5
#: MODE bit: a stage of THE WEIGHTED QUANTILE (below), its kind in the method's bits
comptime ORDER_WEIGHT = 128
comptime ORDER_WEIGHT_PLACE = 0
comptime ORDER_WEIGHT_SUM = 1
comptime ORDER_WEIGHT_FOLD = 2
comptime ORDER_WEIGHT_TAKE = 3
#: OrderPick.flags
comptime ORDER_PICK_UPPER = 1
comptime ORDER_PICK_DISCRETE = 2

#: float64 words of numpy's constants: 0.5, 1 / 3.0, 3 / 8.0, -1.0
comptime _HALF = UInt64(0x3FE0000000000000)
comptime _THIRD = UInt64(0x3FD5555555555555)
comptime _THREE_EIGHTHS = UInt64(0x3FD8000000000000)
comptime _MINUS_ONE = UInt64(0xBFF0000000000000)


@always_inline
def _is_zero(a: UInt64) -> Bool:
    """+0.0 or -0.0 (numpy's `gamma == 0`)."""
    return (a & ~SF64_SIGN) == UInt64(0)


@always_inline
def _ceil(a: UInt64) -> UInt64:
    """numpy's `ceil`: -floor(-a), exact."""
    return sf64_neg(sf64_floor(sf64_neg(a)))


@always_inline
def order_is_discrete(method: Int) -> Bool:
    """The methods that take one order statistic (numpy's `fix_gamma` None: no interpolation)."""
    return (method == ORDER_INVERTED_CDF or method == ORDER_CLOSEST_OBSERVATION or method == ORDER_LOWER
            or method == ORDER_HIGHER or method == ORDER_NEAREST)


@always_inline
def _hf_virtual_index(nn: UInt64, qb: UInt64, alpha: UInt64, beta: UInt64) -> UInt64:
    """numpy's `_compute_virtual_index(n, q, alpha, beta)`: n * q + (alpha + q * (1 - alpha - beta)) - 1, in Python's
    order ((1 - alpha) - beta first)."""
    var c = sf64_sub(sf64_sub(SF64_ONE, alpha), beta)
    var corr = sf64_add(alpha, sf64_mul(qb, c))
    return sf64_sub(sf64_add(sf64_mul(nn, qb), corr), SF64_ONE)


@always_inline
def _discrete_index(nn: UInt64, n1: UInt64, qb: UInt64, method: Int) -> Int:
    """The order statistic a discrete method takes (numpy: `lower` floor((n - 1) q), `higher` its ceil, `nearest`
    np.around (half to even); `inverted_cdf` and `closest_observation` through `_discrete_interpolation_to_boundaries`
    of n q - 1 (- 0.5), an index below 0 taken as 0)."""
    if method == ORDER_LOWER:
        return sf64_to_int(sf64_floor(sf64_mul(n1, qb)))
    if method == ORDER_HIGHER:
        return sf64_to_int(_ceil(sf64_mul(n1, qb)))
    if method == ORDER_NEAREST:
        var x = sf64_mul(n1, qb)
        var fl = sf64_floor(x)
        var d = sf64_sub(x, fl)
        var k = sf64_to_int(fl)
        if sf64_gt(d, _HALF) or (d == _HALF and (k & 1) == 1):
            k += 1
        return k
    var index = sf64_sub(sf64_mul(nn, qb), SF64_ONE)
    if method == ORDER_CLOSEST_OBSERVATION:
        index = sf64_sub(index, _HALF)
    var prev = sf64_floor(index)
    var k = sf64_to_int(prev)
    var take_prev = _is_zero(sf64_sub(index, prev))
    if method == ORDER_CLOSEST_OBSERVATION:
        # "the nearest even order statistic at g = 0": numpy's floor(index) % 2 == 1 (two's complement: -1 is odd)
        take_prev = take_prev and (k & 1) == 1
    var r = k if take_prev else k + 1
    return r if r > 0 else 0


@fieldwise_init
struct OrderPick(Copyable, Movable):
    """What quantile q of n sorted values reads (order_pick): the two order statistics lo and hi, numpy's weight t
    rounded once to float32 and its float64 1 - t rounded once, and the flags (ORDER_PICK_UPPER: t >= 0.5 in float64;
    ORDER_PICK_DISCRETE: one order statistic, lo, taken exactly)."""
    var lo: Int
    var hi: Int
    var t: Float32
    var omt: Float32
    var flags: Int


def order_pick(n: Int, qb: UInt64, method: Int) -> OrderPick:
    """numpy's virtual index, clamped neighbours and gamma of quantile q (float64 bits `qb`, 0 <= q <= 1) among n >= 1
    sorted values by numpy's `method` (module note, THE ONE PINNED FORMULA). The host calls it once per q when every
    line has the same n (`quantile` / `percentile`: a line with a NaN answers NaN, so n is the line's length); the
    nan* forms' unit calls it per line, whose count of values that are not NaN is its own."""
    var nn = sf64_from_int(n)
    var n1 = sf64_from_int(n - 1)
    if order_is_discrete(method):
        var k = _discrete_index(nn, n1, qb, method)
        if k > n - 1:
            k = n - 1
        if k < 0:
            k = 0
        return OrderPick(k, k, Float32(0), Float32(1), ORDER_PICK_DISCRETE)
    var vi: UInt64
    if method == ORDER_LINEAR:
        # numpy prefers (n - 1) * q to the equivalent alpha = beta = 1 form "to avoid some rounding issues"
        vi = sf64_mul(n1, qb)
    elif method == ORDER_AVERAGED_INVERTED_CDF:
        vi = sf64_sub(sf64_mul(nn, qb), SF64_ONE)
    elif method == ORDER_MIDPOINT:
        var x = sf64_mul(n1, qb)
        vi = sf64_mul(_HALF, sf64_add(sf64_floor(x), _ceil(x)))
    elif method == ORDER_INTERPOLATED_INVERTED_CDF:
        vi = _hf_virtual_index(nn, qb, SF64_ZERO, SF64_ONE)
    elif method == ORDER_HAZEN:
        vi = _hf_virtual_index(nn, qb, _HALF, _HALF)
    elif method == ORDER_WEIBULL:
        vi = _hf_virtual_index(nn, qb, SF64_ZERO, SF64_ZERO)
    elif method == ORDER_MEDIAN_UNBIASED:
        vi = _hf_virtual_index(nn, qb, _THIRD, _THIRD)
    else:
        vi = _hf_virtual_index(nn, qb, _THREE_EIGHTHS, _THREE_EIGHTHS)
    # numpy's `_get_indexes`: at or past the last index both neighbours are the last value (previous index -1, which
    # numpy then subtracts in `_get_gamma`); below 0 both are the first (previous index 0)
    var lo: Int
    var hi: Int
    var prev_word: UInt64
    if not sf64_lt(vi, n1):
        lo = n - 1
        hi = n - 1
        prev_word = _MINUS_ONE
    elif sf64_lt(vi, SF64_ZERO):
        lo = 0
        hi = 0
        prev_word = SF64_ZERO
    else:
        prev_word = sf64_floor(vi)
        lo = sf64_to_int(prev_word)
        hi = lo + 1
    var gamma = sf64_sub(vi, prev_word)
    if method == ORDER_AVERAGED_INVERTED_CDF:
        gamma = _HALF if _is_zero(gamma) else SF64_ONE
    elif method == ORDER_MIDPOINT:
        gamma = SF64_ZERO if sf64_floor(vi) == vi else _HALF
    var flags = ORDER_PICK_UPPER if not sf64_lt(gamma, _HALF) else 0
    return OrderPick(lo, hi, sf64_to_f32(gamma), sf64_to_f32(sf64_sub(SF64_ONE, gamma)), flags)


@always_inline
def order_pick_value(f: FP, S: Int, lo: Int, hi: Int, t: Float32, omt: Float32, flags: Int) -> Float32:
    """The quantile a pick names, of the ascending words at S: order statistic lo exactly for a discrete method, else
    x_prep/prims.mojo quantile_lerp of lo and hi (numpy's `_lerp` in its operation order)."""
    if (flags & ORDER_PICK_DISCRETE) != 0:
        return ld(f, S + lo)
    return quantile_lerp(ld(f, S + lo), ld(f, S + hi), t, omt, (flags & ORDER_PICK_UPPER) != 0)


def order_quantile(f: FP, S: Int, n: Int, qb: UInt64, method: Int) -> Float32:
    """Quantile q (float64 bits `qb`, 0 <= q <= 1) of the n >= 1 ascending words at S by numpy's `method`."""
    var pk = order_pick(n, qb, method)
    return order_pick_value(f, S, pk.lo, pk.hi, pk.t, pk.omt, pk.flags)


def sp_order_gather_unit(t: Int, f: FP, q: IP):
    """q = [X, DESC, OUT]; t = element of the planned array. DESC (int words): the rank R, the R planned extents, the R
    source strides (the caller's C-order stride of each planned axis). OUT[t] = X at t's coordinates, copied raw."""
    var d = p(q, 1)
    var r = ldi(f, d)
    var rest = t
    var off = 0
    for kk in range(r):  # small-loop(the array's axes: at most 8)
        var k = r - 1 - kk
        var e = ldi(f, d + 1 + k)
        var c = rest % e
        rest = rest // e
        off += c * ldi(f, d + 1 + r + k)
    f.unsafe_store(p(q, 2) + t, raw(f, p(q, 0) + off))


# ---------------------------------------------------------------- THE WEIGHTED QUANTILE
# numpy's `weights` (numpy/lib/_function_base_impl.py `_quantile`: method 'inverted_cdf' alone): the first sorted value
# whose running weight over the line's total reaches q, a running weight of 0 never taken. The weights are binary64
# words (low, high), every sum and quotient correctly rounded over core/soft_f64.mojo, so every column has the same words.
#
# THE SUM ORDER: a line is cut into chunks of `order_weight_chunk` values, about the root of its length, so that no unit
# reads more than about that many words; a running weight is the chunks before it, added in order, plus its own chunk's
# running sum. Up to 64 values that is numpy's left-to-right cumsum. Both parts only grow, so the running weights do.
#
# These are four kinds of one op word (MODE's ORDER_WEIGHT): a START of an empty line sends a unit here from the exit an
# unweighted line without an answer takes, so an unweighted item runs what it ran before. Words 1, 2, 3 and 5 of every
# kind are the line's length, that START, 1, and MODE.


@always_inline
def order_weight_chunk(line: Int) -> Int:
    """Values per chunk of a weighted line: the smallest power of two from 64 whose square covers it."""
    var c = 64
    while c * c < line:  # small-loop(at most ten doublings: a line is below 2^31 values)
        c *= 2
    return c


@always_inline
def _word(f: FP, i: Int) -> UInt64:
    """An arena word's 32 bits, as `ldi` reads them."""
    return UInt64(bitcast[DType.uint32](f.unsafe_load(i)))


@always_inline
def _load64(f: FP, i: Int) -> UInt64:
    """A binary64 word as the arena holds it: low, high."""
    return _word(f, i) | (_word(f, i + 1) << UInt64(32))


@always_inline
def _store64(f: FP, i: Int, v: UInt64):
    f.unsafe_store(i, bitcast[DType.float32]((v & UInt64(0xFFFFFFFF)).cast[DType.uint32]()))
    f.unsafe_store(i + 1, bitcast[DType.float32]((v >> UInt64(32)).cast[DType.uint32]()))


@always_inline
def _reaches(run: UInt64, total: UInt64, qb: UInt64) -> Bool:
    """Whether the running weight `run` is positive and `run` / `total` is at least q."""
    return not _is_zero(run) and not sf64_lt(sf64_div(run, total), qb)


@always_inline
def _weight_place(t: Int, f: FP, q: IP, omit: Bool):
    """q = [RANK, L, -, 1, W, MODE, WS, SHARED, FLAG, REC, NCH]; t = value. Its weight (W's word t, or t's place in its line
    when one line of weights is SHARED) written at its rank in WS; a value without a rank (a NaN) writes none, but where the
    NaN counts and its weight is above 0 the line's last word in REC says so. FLAG[0]: a weight is negative; FLAG[1]: a weight
    that counts is not finite. (Every flag is the constant 1, so the items' order does not matter.)"""
    var line = p(q, 1)
    var first = (t // line) * line
    var v = _load64(f, p(q, 4) + 2 * (t - first if p(q, 7) != 0 else t))
    var size = v & ~SF64_SIGN
    var r = ldi(f, p(q, 0) + t)
    if v != size and size != UInt64(0) and size <= SF64_INF:
        sti(f, p(q, 8), 1)
    if size >= SF64_INF and (r >= 0 or not omit):
        sti(f, p(q, 8) + 1, 1)
    if r >= 0:
        _store64(f, p(q, 6) + 2 * (first + r), v)
    elif not omit and size != UInt64(0):
        var nch = p(q, 10)
        sti(f, p(q, 9) + 2 * ((t // line) * (nch + 2) + nch + 1), 1)


@always_inline
def _weight_sum(t: Int, f: FP, q: IP):
    """q = [WS, L, -, 1, CHUNK, MODE, REC, NCH]; t = b * NCH + c: the sum of chunk c of line b, at REC[b (NCH + 2) + c]."""
    var line = p(q, 1)
    var chunk = p(q, 4)
    var nch = p(q, 7)
    var b = t // nch
    var c = t - b * nch
    var s = SF64_ZERO
    for i in range(c * chunk, min(line, (c + 1) * chunk)):  # one chunk's weights
        s = sf64_add(s, _load64(f, p(q, 0) + 2 * (b * line + i)))
    _store64(f, p(q, 6) + 2 * (b * (nch + 2) + c), s)


@always_inline
def _weight_fold(t: Int, f: FP, q: IP):
    """q = [-, L, -, 1, -, MODE, REC, NCH]; t = line: its chunks' sums turned into the sums before each chunk, then the total."""
    var nch = p(q, 7)
    var at = p(q, 6) + 2 * t * (nch + 2)
    var s = SF64_ZERO
    for c in range(nch):  # the line's chunks
        var v = _load64(f, at + 2 * c)
        _store64(f, at + 2 * c, s)
        s = sf64_add(s, v)
    _store64(f, at + 2 * nch, s)


@always_inline
def _weight_take(t: Int, f: FP, q: IP, omit: Bool):
    """q = [SEG, L, -, 1, QW, MODE, OUT, NCH, FLAG, CHUNK, START, B, REC, WS]; t = j * B + b: quantile j (QW: its binary64
    bits as high, low) of line b. The chunk whose end first reaches q by a binary search, then the value in it. FLAG[1]:
    the line's weights add up to 0 or past the largest number, where the caller refuses the whole call as numpy does (with
    `omit` a line of NaN alone has no weights and answers NaN, as numpy's nanquantile does)."""
    var line = p(q, 1)
    var nch = p(q, 7)
    var nb = p(q, 11)
    var j = t // nb
    var b = t - j * nb
    var m = ldi(f, p(q, 10) + 2 * b + 1)
    var dst = p(q, 6) + t
    var rec = p(q, 12) + 2 * b * (nch + 2)
    var total = _load64(f, rec + 2 * nch)
    if (not omit and m < line) or m <= 0:
        if not omit and ((_is_zero(total) and ldi(f, rec + 2 * nch + 2) == 0) or (total & ~SF64_SIGN) >= SF64_INF):
            sti(f, p(q, 8) + 1, 1)
        f.unsafe_store(dst, canonical_nan())
        return
    if _is_zero(total) or (total & ~SF64_SIGN) >= SF64_INF:
        sti(f, p(q, 8) + 1, 1)
        f.unsafe_store(dst, canonical_nan())
        return
    var qb = (_word(f, p(q, 4) + 2 * j) << UInt64(32)) | _word(f, p(q, 4) + 2 * j + 1)
    var lo = 0
    var hi = nch - 1  # the last chunk's end is the total, which reaches every q
    while lo < hi:  # small-loop(a binary search over the line's chunks)
        var mid = (lo + hi) // 2
        if _reaches(_load64(f, rec + 2 * (mid + 1)), total, qb):
            hi = mid
        else:
            lo = mid + 1
    var before = _load64(f, rec + 2 * lo)
    var chunk = p(q, 9)
    var s = SF64_ZERO
    var at = m - 1
    for i in range(lo * chunk, min(m, (lo + 1) * chunk)):  # one chunk's weights
        s = sf64_add(s, _load64(f, p(q, 13) + 2 * (b * line + i)))
        if _reaches(sf64_add(before, s), total, qb):
            at = i
            break
    st(f, dst, ld(f, p(q, 0) + b * line + at))


@always_inline
def _weight_unit(t: Int, f: FP, q: IP, mode: Int):
    """One item of a stage of THE WEIGHTED QUANTILE."""
    var kind = mode & ORDER_METHOD_MASK
    var omit = (mode & ORDER_OMIT_NAN) != 0
    if kind == ORDER_WEIGHT_PLACE:
        _weight_place(t, f, q, omit)
    elif kind == ORDER_WEIGHT_SUM:
        _weight_sum(t, f, q)
    elif kind == ORDER_WEIGHT_FOLD:
        _weight_fold(t, f, q)
    else:
        _weight_take(t, f, q, omit)


def sp_order_quantile_unit(t: Int, f: FP, q: IP):
    """q = [SEG, L, START, B, QW, MODE, OUT]; t = j * B + b. SEG: each line's non-NaN values ascending (line b at
    SEG + b L), START (int words) THE RANK's group starts (START[2 b + 1] the line's non-NaN count), QW (int words)
    with ORDER_PICKED each q's pick (ORDER_PICK_WORDS words, the host's order_pick), else the float64 bits of each q as
    two words (high, low), MODE the method and flags (ORDER_*). OUT[t] = quantile j of line b (module note); a NaN
    answer is the one quiet NaN word."""
    var line = p(q, 1)
    var nb = p(q, 3)
    var mode = p(q, 5)
    var j = t // nb
    var b = t - j * nb
    var m = ldi(f, p(q, 2) + 2 * b + 1)
    var dst = p(q, 6) + t
    if ((mode & ORDER_OMIT_NAN) == 0 and m < line) or m <= 0:
        if (mode & ORDER_WEIGHT) != 0:
            _weight_unit(t, f, q, mode)  # THE WEIGHTED QUANTILE: its stages read an empty line at START
            return
        f.unsafe_store(dst, canonical_nan())
        return
    var S = p(q, 0) + b * line
    var r: Float32
    if (mode & ORDER_MEDIAN) != 0:
        r = order_median(f, S, m)
    elif (mode & ORDER_PICKED) != 0:
        # the host's pick of q j (here m == L: a shorter line answered NaN above)
        var at = p(q, 4) + ORDER_PICK_WORDS * j
        r = order_pick_value(f, S, ldi(f, at), ldi(f, at + 1), raw(f, at + 2), raw(f, at + 3), ldi(f, at + 4))
    else:
        var w = f.unsafe_bitcast[UInt32]()
        var qb = (UInt64(w.unsafe_load(p(q, 4) + 2 * j)) << 32) | UInt64(w.unsafe_load(p(q, 4) + 2 * j + 1))
        r = order_quantile(f, S, m, qb, mode & ORDER_METHOD_MASK)
    if is_nan(r):
        # inf - inf between two infinite order statistics (numpy's _lerp answers NaN there too)
        f.unsafe_store(dst, canonical_nan())
    else:
        st(f, dst, r)
