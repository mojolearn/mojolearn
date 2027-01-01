# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The units of scikit-learn's numerical utilities (lane w818, 2026-12-24): `sklearn.utils`, `sklearn.utils.extmath` and
`sklearn.utils.sparsefuncs` over plain arrays (x_prep/utils_fn_entry.mojo builds their programs; core/schema/functions/
utils.json, utils_extmath.json, utils_sparsefuncs.json describe them).

The program model is x_prep/common.mojo's: one source, a GPU thread a unit on the device, the same function over the
host's pool on the CPU, so the words are the same by construction. Every float stored goes through `st` (flushed), every
int word through `sti`.

THE LINES. A reduction runs over L LINES of m elements: element i of line l is X[i * SE + l * SL]. A matrix's columns
are SE = d, SL = 1; its rows SE = 1, SL = d; a flattened array one line. No line is folded on one thread: a PART unit
folds one block of `XB` elements (x_prep/blocked.mojo's block, the scalers' own) ascending from zero, and a FOLD unit
folds the blocks' partials ascending. A partial table is nb rows of L words (nb the blocks): t = b * L + l.

These are the last kinds of the SP range (x_prep/sc_prep.mojo `run_sp_unit` calls `run_ut_unit`), after every older
one."""
from checks.numerics import ftz, identical_pow
from core.haversine_cell import as_asin, as_sin
from x_prep.blocked import XB
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canonical_nan
from x_prep.prims import add, sub, mul, div, sqrtf

#: The kinds, counted from the range's own base (x_prep/sc_prep.mojo SP_UT_BASE)
comptime UT_SUM = 0
comptime UT_FOLD = 1
comptime UT_SS = 2
comptime UT_VAR = 3
comptime UT_MINMAX = 4
comptime UT_MINMAX_FOLD = 5
comptime UT_SHIFT = 6
comptime UT_SCALE = 7
comptime UT_ROW_OF = 8
comptime UT_SIGN = 9
comptime UT_SIGN_FOLD = 10
comptime UT_MODE = 11
comptime UT_MODE_FOLD = 12
comptime UT_MERGE = 13
comptime UT_RDIST = 14
comptime UT_CARTESIAN = 15
comptime UT_SWAP = 16
comptime UT_N = 17

#: UT_SUM's KIND: the values that are not NaN, or 1 for each value that is not zero (a NaN is not zero)
comptime UT_TAKE_VALUES = 0
comptime UT_TAKE_NONZERO = 1

#: UT_FOLD's FORM: a sum; whole counts, summed exactly, stored as an int word or as a float; a sum's square root
comptime UT_FORM_SUM = 0
comptime UT_FORM_COUNT = 1
comptime UT_FORM_COUNT_FLOAT = 2
comptime UT_FORM_ROOT = 3

#: UT_RDIST's CODE: what turns a distance into the reduced distance a search compares, and back
comptime UT_RD_SAME = 0
comptime UT_RD_SQUARE = 1
comptime UT_RD_ROOT = 2
comptime UT_RD_POWER = 3
comptime UT_RD_POWER_ROOT = 4
comptime UT_RD_HAVERSINE = 5
comptime UT_RD_HAVERSINE_BACK = 6


@always_inline
def _kept(v: Float32) -> Float32:
    """A computed NaN as the one quiet NaN word."""
    return canonical_nan() if is_nan(v) else v


@always_inline
def _block(b: Int, m: Int) -> Tuple[Int, Int]:
    var lo = b * XB
    return (lo, min(m, lo + XB))


def ut_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, SE, SL, m, L, W, KIND, P, nb]; t = b * L + l. Over the block's elements ascending from zero: P[t] = the sum
    of w v and P[nb * L + t] = the sum of w, of the elements KIND takes (v the value, or 1); W < 0: every w is 1, and the
    second sum is a count, exact (a block is below 2^24)."""
    var L = p(q, 4)
    var b = t // L
    var se = p(q, 1)
    var x0 = p(q, 0) + (t - b * L) * p(q, 2)
    var W = p(q, 5)
    var nonzero = p(q, 6) == UT_TAKE_NONZERO
    var r = _block(b, p(q, 3))
    var s = Float32(0)
    var sw = Float32(0)
    var count = 0
    for i in range(r[0], r[1]):
        var v = ld(f, x0 + i * se)
        if nonzero:
            if v == Float32(0):
                continue
            v = Float32(1)
        elif is_nan(v):
            continue
        if W < 0:
            s = add(s, v)
            count += 1
        else:
            var w = ld(f, W + i)
            s = add(s, mul(w, v))
            sw = add(sw, w)
    st(f, p(q, 7) + t, s)
    st(f, p(q, 7) + p(q, 8) * L + t, Float32(count) if W < 0 else sw)


def ut_fold_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, L, OUT, FORM, DEN]; t = line. The nb partials P[b * L + t], b ascending: their sum (its square root),
    or their exact whole-number sum. DEN >= 0: divided by DEN[t], a line of no weight giving NaN (NumPy's 0 / 0)."""
    var nb = p(q, 1)
    var L = p(q, 2)
    var form = p(q, 4)
    if form == UT_FORM_COUNT or form == UT_FORM_COUNT_FLOAT:
        var total = 0
        for b in range(nb):
            total += Int(ld(f, p(q, 0) + b * L + t))
        if form == UT_FORM_COUNT:
            sti(f, p(q, 3) + t, total)
        else:
            st(f, p(q, 3) + t, Float32(total))
        return
    var s = Float32(0)
    for b in range(nb):
        s = add(s, ld(f, p(q, 0) + b * L + t))
    if form == UT_FORM_ROOT:
        s = sqrtf(s)
    if p(q, 5) >= 0:
        var den = ld(f, p(q, 5) + t)
        s = canonical_nan() if den == Float32(0) else div(s, den)
    f.unsafe_store(p(q, 3) + t, _kept(s))


def ut_ss_unit(t: Int, f: FP, q: IP):
    """q = [X, SE, SL, m, L, W, MEAN, P, nb]; t = b * L + l. The block's sum of w (x - MEAN[l])^2 into P[t] and of
    w (x - MEAN[l]) into P[nb * L + t], the elements that are not NaN. MEAN < 0: the sum of x^2 alone (a NaN stays)."""
    var L = p(q, 4)
    var b = t // L
    var l = t - b * L
    var se = p(q, 1)
    var x0 = p(q, 0) + l * p(q, 2)
    var W = p(q, 5)
    var centred = p(q, 6) >= 0
    var mean = ld(f, p(q, 6) + l) if centred else Float32(0)
    var r = _block(b, p(q, 3))
    var ss = Float32(0)
    var sd = Float32(0)
    for i in range(r[0], r[1]):
        var v = ld(f, x0 + i * se)
        if centred:
            if is_nan(v):
                continue
            v = sub(v, mean)
        var w = Float32(1)
        if W >= 0:
            w = ld(f, W + i)
            sd = add(sd, mul(w, v))
            ss = add(ss, mul(w, mul(v, v)))
        else:
            sd = add(sd, v)
            ss = add(ss, mul(v, v))
    f.unsafe_store(p(q, 7) + t, _kept(ss))
    f.unsafe_store(p(q, 7) + p(q, 8) * L + t, _kept(sd))


def ut_var_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, L, SW, OUT]; t = line. The variance from `ut_ss_unit`'s partials folded ascending: SS / SW less the
    square of SD / SW, what the rounding of the mean left (scikit-learn's own correction), never below zero; a line of
    no weight is NaN."""
    var nb = p(q, 1)
    var L = p(q, 2)
    var ss = Float32(0)
    var sd = Float32(0)
    for b in range(nb):
        ss = add(ss, ld(f, p(q, 0) + b * L + t))
        sd = add(sd, ld(f, p(q, 0) + (nb + b) * L + t))
    var sw = ld(f, p(q, 3) + t)
    if sw == Float32(0):
        f.unsafe_store(p(q, 4) + t, canonical_nan())
        return
    var off = div(sd, sw)
    var v = sub(div(ss, sw), mul(off, off))
    if v < Float32(0):
        v = Float32(0)
    f.unsafe_store(p(q, 4) + t, _kept(v))


def ut_minmax_unit(t: Int, f: FP, q: IP):
    """q = [X, SE, SL, m, L, P, nb]; t = b * L + l. The block's least and largest value that is not NaN into P[t] and
    P[nb * L + t], and into P[2 nb L + t] an int word: bit 0 a value was seen, bit 1 a NaN was."""
    var L = p(q, 4)
    var b = t // L
    var se = p(q, 1)
    var x0 = p(q, 0) + (t - b * L) * p(q, 2)
    var r = _block(b, p(q, 3))
    var lo = Float32(0)
    var hi = Float32(0)
    var seen = 0
    for i in range(r[0], r[1]):
        var v = ld(f, x0 + i * se)
        if is_nan(v):
            seen |= 2
            continue
        if (seen & 1) == 0:
            lo = v
            hi = v
            seen |= 1
        else:
            if v < lo:
                lo = v
            if v > hi:
                hi = v
    var part = p(q, 6) * L
    st(f, p(q, 5) + t, lo)
    st(f, p(q, 5) + part + t, hi)
    sti(f, p(q, 5) + 2 * part + t, seen)


def ut_minmax_fold_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, L, LO, HI, SKIP]; t = line. The least and the largest of the blocks' extremes. A line that holds a NaN
    is NaN unless SKIP; a line of NaN alone always is."""
    var nb = p(q, 1)
    var L = p(q, 2)
    var part = nb * L
    var lo = canonical_nan()
    var hi = canonical_nan()
    var seen = 0
    for b in range(nb):
        var at = p(q, 0) + b * L + t
        var flags = ldi(f, at + 2 * part)
        if (flags & 1) != 0:
            var bl = ld(f, at)
            var bh = ld(f, at + part)
            if (seen & 1) == 0:
                lo = bl
                hi = bh
            else:
                if bl < lo:
                    lo = bl
                if bh > hi:
                    hi = bh
        seen |= flags
    if (seen & 2) != 0 and p(q, 5) == 0:
        lo = canonical_nan()
        hi = canonical_nan()
    f.unsafe_store(p(q, 3) + t, lo)
    f.unsafe_store(p(q, 4) + t, hi)


def ut_shift_unit(t: Int, f: FP, q: IP):
    """q = [LO, LEAST, OUT]; one unit: LEAST - LO where LO is below LEAST, else 0 (a NaN is not below)."""
    var lo = ld(f, p(q, 0) + t)
    var least = ld(f, p(q, 1) + t)
    st(f, p(q, 2) + t, sub(least, lo) if lo < least else Float32(0))


def ut_scale_unit(t: Int, f: FP, q: IP):
    """q = [X, F, DIV, MOD, ADD, OUT, AT]; t = element. OUT = X[t] times F[(t // DIV) % MOD], or F[AT[t]] where AT >= 0
    (an int word an element: a CSR entry's column or row, a sample's class); F < 0: no factor. ADD >= 0: ADD's one word
    is added, and a zero one leaves the word as it is."""
    var v = raw(f, p(q, 0) + t)
    if p(q, 1) >= 0:
        var k = ldi(f, p(q, 6) + t) if p(q, 6) >= 0 else (t // p(q, 2)) % p(q, 3)
        v = _kept(mul(v, ld(f, p(q, 1) + k)))
    if p(q, 4) >= 0:
        var more = ld(f, p(q, 4))
        if more != Float32(0):
            v = _kept(add(v, more))
    f.unsafe_store(p(q, 5) + t, v)


def ut_row_of_unit(t: Int, f: FP, q: IP):
    """q = [INDPTR, OUT]; t = row of a CSR matrix: OUT[e] = t for the row's stored entries e."""
    var o = p(q, 1)
    for e in range(ldi(f, p(q, 0) + t), ldi(f, p(q, 0) + t + 1)):
        sti(f, o + e, t)


def ut_sign_unit(t: Int, f: FP, q: IP):
    """q = [X, SE, SL, m, L, P]; t = b * L + l: the block's first element of the largest |x| (a NaN is the largest, as
    NumPy's argmax takes it)."""
    var L = p(q, 4)
    var b = t // L
    var se = p(q, 1)
    var x0 = p(q, 0) + (t - b * L) * p(q, 2)
    var r = _block(b, p(q, 3))
    var best = ld(f, x0 + r[0] * se)
    for i in range(r[0] + 1, r[1]):
        if is_nan(best):
            break
        var v = ld(f, x0 + i * se)
        if is_nan(v) or abs(v) > abs(best):
            best = v
    f.unsafe_store(p(q, 5) + t, _kept(best))


def ut_sign_fold_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, L, OUT]; t = line: the sign (1, -1, 0 for a line of zeros, NaN) of the first of the blocks' largest."""
    var L = p(q, 2)
    var best = ld(f, p(q, 0) + t)
    for b in range(1, p(q, 1)):
        if is_nan(best):
            break
        var v = ld(f, p(q, 0) + b * L + t)
        if is_nan(v) or abs(v) > abs(best):
            best = v
    var sign = Float32(0)
    if is_nan(best):
        sign = canonical_nan()
    elif best > Float32(0):
        sign = Float32(1)
    elif best < Float32(0):
        sign = Float32(-1)
    f.unsafe_store(p(q, 3) + t, sign)


def ut_mode_unit(t: Int, f: FP, q: IP):
    """q = [SEG, WSEG, m, L, START, P, nb]; t = b * L + l. SEG[l * m ..] is line l sorted ascending, WSEG the weights in
    the same order, START[2 l + 1] the count of values that are not NaN. A RUN is the equal values side by side; its
    weight is their weights added ascending. The block writes five rows of nb * L words: the weight of its first run's
    part, the weight of its last run's part, the heaviest run that lies inside it (its value, its weight; the first of
    equals), and an int word: bit 0 the block holds a value, bit 1 it is one run, bit 2 a run lies inside it."""
    var m = p(q, 2)
    var L = p(q, 3)
    var b = t // L
    var l = t - b * L
    var r = _block(b, ldi(f, p(q, 4) + 2 * l + 1))
    var part = p(q, 6) * L
    var P = p(q, 5) + t
    var first = Float32(0)
    var best = Float32(0)
    var weight = Float32(0)
    var s = Float32(0)
    var flags = 0
    if r[1] > r[0]:
        flags = 3
        var value = ld(f, p(q, 0) + l * m + r[0])
        for i in range(r[0], r[1]):
            var v = ld(f, p(q, 0) + l * m + i)
            if v != value:  # the run that ends here
                if (flags & 2) != 0:
                    first = s
                    flags &= ~2
                elif (flags & 4) == 0 or s > weight:
                    best = value
                    weight = s
                    flags |= 4
                value = v
                s = Float32(0)
            s = add(s, ld(f, p(q, 1) + l * m + i))
        if (flags & 2) != 0:
            first = s
    st(f, P, first)
    st(f, P + part, s)
    st(f, P + 2 * part, best)
    st(f, P + 3 * part, weight)
    sti(f, P + 4 * part, flags)


def ut_mode_fold_unit(t: Int, f: FP, q: IP):
    """q = [SEG, m, L, START, P, nb, VALUE, SCORE]; t = line. The runs that cross blocks joined, blocks ascending, and
    the heaviest run: the smallest value of equal weights, and 0 with weight 0 when no run weighs more than nothing
    (scikit-learn's start)."""
    var m = p(q, 1)
    var L = p(q, 2)
    var nb = p(q, 5)
    var part = nb * L
    var held = ldi(f, p(q, 3) + 2 * t + 1)
    var seg = p(q, 0) + t * m
    var best = Float32(0)
    var weight = Float32(0)
    var value = Float32(0)
    var s = Float32(0)
    var running = False
    for b in range(nb):
        var at = p(q, 4) + b * L + t
        var flags = ldi(f, at + 4 * part)
        if (flags & 1) == 0:
            break
        var r = _block(b, held)
        var head = ld(f, seg + r[0])
        if running and head == value:
            s = add(s, ld(f, at))
        else:
            if running and s > weight:
                best = value
                weight = s
            value = head
            s = ld(f, at)
            running = True
        if (flags & 2) != 0:
            continue
        if s > weight:
            best = value
            weight = s
        if (flags & 4) != 0 and ld(f, at + 3 * part) > weight:
            best = ld(f, at + 2 * part)
            weight = ld(f, at + 3 * part)
        value = ld(f, seg + r[1] - 1)
        s = ld(f, at + part)
    if running and s > weight:
        best = value
        weight = s
    st(f, p(q, 6) + t, best)
    st(f, p(q, 7) + t, weight)


def ut_merge_unit(t: Int, f: FP, q: IP):
    """q = [LM, LV, LN, M, V, N, OM, OV, ON]; t = line. The mean, variance and weight of two parts together, the first
    held (LM, LV, LN), the second (M, V, N): Chan's update, scikit-learn's `_incr_mean_var_axis0` in the form that
    never squares a sum. A second part of no weight leaves the first."""
    var lm = ld(f, p(q, 0) + t)
    var lv = ld(f, p(q, 1) + t)
    var ln = ld(f, p(q, 2) + t)
    var n = ld(f, p(q, 5) + t)
    var mean = lm
    var variance = lv
    var total = ln
    if n > Float32(0):
        var m = ld(f, p(q, 3) + t)
        var v = ld(f, p(q, 4) + t)
        total = add(ln, n)
        if ln == Float32(0):
            mean = m
            variance = v
        else:
            var share = div(n, total)
            var held = div(ln, total)
            var step = sub(m, lm)
            mean = add(lm, mul(step, share))
            variance = add(add(mul(lv, held), mul(v, share)), mul(mul(mul(step, step), held), share))
    f.unsafe_store(p(q, 6) + t, _kept(mean))
    f.unsafe_store(p(q, 7) + t, _kept(variance))
    f.unsafe_store(p(q, 8) + t, _kept(total))


def ut_rdist_unit(t: Int, f: FP, q: IP):
    """q = [X, CODE, POWER, OUT]; t = element: a distance as its metric's reduced distance, or back (UT_RD_*); POWER's
    one word is the exponent (p, or 1 / p). The haversine pair: sin(d / 2)^2 and 2 asin(sqrt(r))."""
    var v = ld(f, p(q, 0) + t)
    var code = p(q, 1)
    if code == UT_RD_SQUARE:
        v = mul(v, v)
    elif code == UT_RD_ROOT:
        v = sqrtf(v)
    elif code == UT_RD_POWER or code == UT_RD_POWER_ROOT:
        v = ftz(identical_pow(v, ld(f, p(q, 2))))
    elif code == UT_RD_HAVERSINE:
        var s = as_sin(mul(Float32(0.5), v))
        v = mul(s, s)
    elif code == UT_RD_HAVERSINE_BACK:
        v = mul(Float32(2), as_asin(sqrtf(v)))
    f.unsafe_store(p(q, 3) + t, _kept(v))


def ut_cartesian_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DESC, K, WORDS, OUT]; t = (row * K + k) * WORDS + w. OUT[t] = word w of element (row // S_k) % N_k of
    array k, DESC's three int words an array: its first element in SRC, N_k and S_k (the rows one element fills). The
    words are moved, never read as numbers."""
    var words = p(q, 3)
    var K = p(q, 2)
    var cell = t // words
    var row = cell // K
    var at = p(q, 1) + 3 * (cell - row * K)
    var element = ldi(f, at) + (row // ldi(f, at + 2)) % ldi(f, at + 1)
    var word = f.unsafe_bitcast[UInt32]().unsafe_load(p(q, 0) + element * words + t - cell * words)
    f.unsafe_bitcast[UInt32]().unsafe_store(p(q, 4) + t, word)


@always_inline
def _swap_source(e: Int, a0: Int, a1: Int, b0: Int, b1: Int) -> Int:
    """The stored entry that comes to place e when the runs [a0, a1) and [b0, b1) (a1 <= b0) change places: the second
    run, what lay between them, the first run; every other place keeps its own."""
    if e < a0 or e >= b1:
        return e
    if e < a0 + (b1 - b0):
        return b0 + (e - a0)
    if e < b1 - (a1 - a0):
        return a1 + (e - a0 - (b1 - b0))
    return a0 + (e - (b1 - (a1 - a0)))


def ut_swap_unit(t: Int, f: FP, q: IP):
    """q = [SRC, WORDS, A0, A1, B0, B1, POS, ONE, TWO, OUT]; t = e * WORDS + w (lane w830: utils.sparsefuncs'
    inplace_swap_row and inplace_swap_column). Word w of the stored entry that comes to place e when the rows of entries
    [A0, A1) and [B0, B1) change places (all 0: none does), read at POS[entry] when POS >= 0. With ONE >= 0 the word is a
    column number and ONE and TWO change places. The words are moved, never read as numbers of the matrix."""
    var words = p(q, 1)
    var e = t // words
    var source = _swap_source(e, p(q, 2), p(q, 3), p(q, 4), p(q, 5))
    if p(q, 6) >= 0:
        source = ldi(f, p(q, 6) + source)
    var word = f.unsafe_bitcast[UInt32]().unsafe_load(p(q, 0) + source * words + t - e * words)
    if p(q, 7) >= 0:
        if Int(word) == p(q, 7):
            word = UInt32(p(q, 8))
        elif Int(word) == p(q, 8):
            word = UInt32(p(q, 7))
    f.unsafe_bitcast[UInt32]().unsafe_store(p(q, 9) + t, word)


def run_ut_unit[KIND: Int](t: Int, f: FP, q: IP):
    comptime if KIND == UT_SUM:
        ut_sum_unit(t, f, q)
    comptime if KIND == UT_FOLD:
        ut_fold_unit(t, f, q)
    comptime if KIND == UT_SS:
        ut_ss_unit(t, f, q)
    comptime if KIND == UT_VAR:
        ut_var_unit(t, f, q)
    comptime if KIND == UT_MINMAX:
        ut_minmax_unit(t, f, q)
    comptime if KIND == UT_MINMAX_FOLD:
        ut_minmax_fold_unit(t, f, q)
    comptime if KIND == UT_SHIFT:
        ut_shift_unit(t, f, q)
    comptime if KIND == UT_SCALE:
        ut_scale_unit(t, f, q)
    comptime if KIND == UT_ROW_OF:
        ut_row_of_unit(t, f, q)
    comptime if KIND == UT_SIGN:
        ut_sign_unit(t, f, q)
    comptime if KIND == UT_SIGN_FOLD:
        ut_sign_fold_unit(t, f, q)
    comptime if KIND == UT_MODE:
        ut_mode_unit(t, f, q)
    comptime if KIND == UT_MODE_FOLD:
        ut_mode_fold_unit(t, f, q)
    comptime if KIND == UT_MERGE:
        ut_merge_unit(t, f, q)
    comptime if KIND == UT_RDIST:
        ut_rdist_unit(t, f, q)
    comptime if KIND == UT_CARTESIAN:
        ut_cartesian_unit(t, f, q)
    comptime if KIND == UT_SWAP:
        ut_swap_unit(t, f, q)
