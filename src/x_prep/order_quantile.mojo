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
from x_prep.common import FP, IP, p, ld, raw, st, ldi, is_nan, canonical_nan
from x_prep.prims import quantile_lerp, order_median
from core.soft_f64 import (
    SF64_ONE, SF64_ZERO, SF64_SIGN, sf64_add, sf64_sub, sf64_mul, sf64_floor, sf64_neg, sf64_lt, sf64_gt, sf64_to_int,
    sf64_from_int, sf64_to_f32,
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
