# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC OF A DISTRIBUTION GIVEN BY ITS DENSITY (lane w805, 2026-12-23): scipy.stats.rv_continuous whose _pdf is a saved
program, one function a launch, on the quadrature functions' columns (optimize/quad_column.mojo): the CPU column's and the device
kernel's call `density_cell` for the launches from DN_FIRST on.

AN ELEMENT is one value asked for: its own words (QC_SPREAD) x (a point or a probability), loc, scale, lb, ub, then the program's
inputs after its first; its state is a tanhsinh integral's (optimize/quad_words.mojo TS_*) and the DS_* words after it. Everything
is in the density's own variable y = (x - loc) / scale until the answer.

THE CDF is the integral of the density from the lower end of the support, the survival function that to the upper end, the
moments, the entropy and the expectations integrals over it, each optimize/quad_elementwise.mojo's tanhsinh. A QUANTILE is the
root of the cdf (or of the survival function) minus the probability: Newton's step, whose slope is the density, while it stays
inside the bracket and is at most half the last one; else the bracket's middle, or, where it has no end yet, a stride that grows
fourfold. A Newton step below 2^-30 of the point leaves an error of its square: the last one.

A SAMPLE'S LIKELIHOOD is summed in blocks of DN_BLOCK values, a unit a block and a row of parameters, into the records of the laws'
fits, whose search step (x_prep/stats_search_step.mojo `sf_search_step_unit`, scipy.optimize.fmin's) then moves the simplex.

One body for both columns, 64-bit words (core/d64_words.mojo); no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dge, dgt, dle, dlog,
    dfrom_int, dlt, dmax, dmin, disnan, dmul, dneg, dsqrt, dsub,
)
from core.uniform_midpoint import _uniform_midpoint
from optimize.quad_cells import (
    PW, _finite, _infinite, _int, _load_tail, _ts_abscissa, _ts_begin, _ts_change, _ts_inside, _value,
)
from optimize.quad_words import (
    QuadArgs, TS_FLIP, TS_FORM, TS_LEN, TS_S1, TS_STATUS, TSF_PLAIN, TSM_PLAIN, TSS_GOES_ON, TSS_IDLE, TSS_VALUE,
)
# (lane w815: the search step's leaf, in the place of x_prep/stats_fit.mojo and x_prep/stats_ktests.mojo, another library's units)
from x_prep.stats_search_step import SEARCH_BLOCK, SEARCH_REC, sf_search_step_unit

# ---- the launches (after optimize/quad_words.mojo's QC_*)
comptime DN_FIRST = 43
comptime DN_HEIGHT = 43   # one value of the density, or its logarithm: no integral
comptime DN_BEGIN = 44    # one integral's limits
comptime DN_POINT = 45    # one value of an integrand: QC_TS_POINT's, weighed
comptime DN_KEEP = 46     # an integral's value into the element's words
comptime DN_ROOT = 47     # a quantile's start
comptime DN_NEXT = 48     # one step of a quantile
comptime DN_ANSWER = 49   # an element's answer
comptime DN_LIKELY = 50   # one block of a sample's log likelihood at one row of parameters
comptime DN_LIKELIHOOD = 51  # nnlf: the blocks into the answer
comptime DN_SAMPLE = 52   # one block of a sample's sums, for a fit's start
comptime DN_GATHER = 53   # and their fold
comptime DN_SEARCH = 54   # one step of a fit's search
#: the last of them: the codes behind it, up to QC_LOGS, are `quad_cell`'s again (optimize/quad_words.mojo QC_RISING ..)
comptime DN_LAST = DN_SEARCH

#: a sample's values one unit reads, and the words of its record: the search step's (x_prep/stats_search_step.mojo), which reads them
comptime DN_BLOCK = SEARCH_BLOCK
comptime DN_RECORD = SEARCH_REC

#: an element's words before the program's other inputs
comptime DN_FIELDS = 5

# ---- the state after TS_LEN (float64 words but for the integers named)
comptime DS_STATUS = 0   # an integer: 1 while a quantile goes on
comptime DS_Y = 1        # the point
comptime DS_GIVEN = 2    # the probability
comptime DS_LOW = 3      # the bracket
comptime DS_HIGH = 4
comptime DS_LAST = 5     # the last step's length
comptime DS_STRIDE = 6
comptime DS_ROOT = 7     # the quantile, NaN where there is none
comptime DS_UNMET = 8    # an integer: 1 where an integral ended above its tolerance
comptime DS_KEPT = 9     # five integrals' values
comptime DS_LEN = 14

# ---- the settings, five words
comptime DG_A = 0        # the support
comptime DG_B = 1
comptime DG_XTOL = 2
comptime DG_SEED = 3     # an integer
comptime DG_LEN = 4

# ---- a launch's flags (bits)
comptime DF_NO_LOC = 1
comptime DF_NO_LB = 2
comptime DF_NO_UB = 4
comptime DF_LOG = 8
comptime DF_UPPER = 16
comptime DF_SHARE = 32   # expect's conditional

# ---- DN_BEGIN's ranges
comptime DB_LOWER = 0    # from the support's lower end to the element's x
comptime DB_UPPER = 1
comptime DB_ROOT = 2     # to, or (DF_UPPER) from, the quantile's point
comptime DB_WHOLE = 3
comptime DB_RANGE = 4    # from lb to ub

# ---- the weights of DN_POINT
comptime DW_PLAIN = 0    # f(y)
comptime DW_POWER = 1    # (y - m)^n f(y), m the first kept value
comptime DW_RAW = 2      # (loc + scale y)^n f(y)
comptime DW_ENTROPY = 3  # -f(y) log f(y)
comptime DW_SECOND = 4   # g(loc + scale y) f(y), g the second program

# ---- a probability from the element's first word (DN_ROOT)
comptime DP_GIVEN = 0
comptime DP_HALF = 1
comptime DP_LOW = 2      # (1 - x) / 2
comptime DP_HIGH = 3     # (1 + x) / 2
comptime DP_UNIFORM = 4  # the element's own uniform draw

# ---- the answers of DN_ANSWER
comptime DA_KEPT = 0     # the first kept value, or its logarithm
comptime DA_ROOT = 1
comptime DA_MEAN = 2
comptime DA_VARIANCE = 3
comptime DA_DEVIATION = 4
comptime DA_SKEWNESS = 5
comptime DA_KURTOSIS = 6
comptime DA_ENTROPY = 7
comptime DA_EXPECTED = 8

comptime _FOUR = UInt64(0x4010000000000000)
comptime _THREE = UInt64(0x4008000000000000)
comptime _NEWTON_LAST = UInt64(0x3E10000000000000)  # 2^-30
comptime _TIE = UInt64(0x3CC0000000000000)  # 2^-51


@always_inline
def _loc(src: PW, flags: Int) -> D64:
    return D64_ZERO if (flags & DF_NO_LOC) != 0 else src[unsafe_offset=1]


@always_inline
def _allowed(src: PW, flags: Int) -> Bool:
    """scipy's `_argcheck` of a distribution's own two: a scale above 0, no NaN."""
    return dgt(src[unsafe_offset=2], D64_ZERO) and not disnan(_loc(src, flags))


@always_inline
def _own(src: PW, k: Int, flags: Int) -> D64:
    """The element's word k in the density's variable."""
    return ddiv(dsub(src[unsafe_offset=k], _loc(src, flags)), src[unsafe_offset=2])


@always_inline
def _height(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """DN_HEIGHT. i2 the elements' words, i3 their stride, i4 the program's other inputs, i6 the settings, i7 the flags, i8 the
    answers, i9 the plan's place."""
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var set = w.unsafe_offset(a.i6)
    var y = _own(src, 0, a.i7)
    var r = D64_NAN
    if _allowed(src, a.i7) and not disnan(y):
        r = D64_ZERO
        if dge(y, set[unsafe_offset=DG_A]) and dle(y, set[unsafe_offset=DG_B]):
            _load_tail(scr, 1, src.unsafe_offset(DN_FIELDS), a.i4)
            r = _value(plan.unsafe_offset(a.i9), scr, y, TSM_PLAIN)
        if (a.i7 & DF_LOG) != 0:
            r = D64_NEG_INF if deq(r, D64_ZERO) else dsub(dlog(r), dlog(src[unsafe_offset=2]))
        else:
            r = ddiv(r, src[unsafe_offset=2])
    w[unsafe_offset=a.i8 + u] = dcanon(r)


@always_inline
def _idle(st: PW, value: D64):
    """An integral that is not taken, and what stands for it."""
    st[unsafe_offset=TS_STATUS] = UInt64(TSS_IDLE)
    st[unsafe_offset=TS_FLIP] = UInt64(0)
    st[unsafe_offset=TS_S1] = value


@always_inline
def _begin(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """DN_BEGIN. i0 the states, i1 their stride, i2 .. i4, i6, i7, i9 as DN_HEIGHT's, i5 the range (DB_*). scipy's values outside
    the support: 0 below it and 1 above it for the cdf, the other way round for the survival function."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ds = st.unsafe_offset(TS_LEN)
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var set = w.unsafe_offset(a.i6)
    var lo = set[unsafe_offset=DG_A]
    var hi = set[unsafe_offset=DG_B]
    var limits = a.i5
    if limits == DB_ROOT:
        if _int(ds[unsafe_offset=DS_STATUS]) == 0:
            _idle(st, D64_ZERO)
            return
        if (a.i7 & DF_UPPER) != 0:
            lo = ds[unsafe_offset=DS_Y]
        else:
            hi = ds[unsafe_offset=DS_Y]
    else:
        if not _allowed(src, a.i7):
            _idle(st, D64_NAN)
            return
        if limits == DB_LOWER or limits == DB_UPPER:
            var y = _own(src, 0, a.i7)
            if disnan(y):
                _idle(st, D64_NAN)
                return
            if dle(y, lo):
                _idle(st, D64_ZERO if limits == DB_LOWER else D64_ONE)
                return
            if dge(y, hi):
                _idle(st, D64_ONE if limits == DB_LOWER else D64_ZERO)
                return
            if limits == DB_LOWER:
                hi = y
            else:
                lo = y
        elif limits == DB_RANGE:  # (the density is 0 off the support: the ends go no further)
            var low = lo
            var high = hi
            if (a.i7 & DF_NO_LB) == 0:
                lo = dmin(dmax(_own(src, 3, a.i7), low), high)
            if (a.i7 & DF_NO_UB) == 0:
                hi = dmin(dmax(_own(src, 4, a.i7), low), high)
    _ts_begin(st, lo, hi, TSM_PLAIN, src.unsafe_offset(DN_FIELDS), a.i4, plan.unsafe_offset(a.i9), scr)


@always_inline
def _power(t: D64, n: Int) -> D64:
    """t^n by the squares of t."""
    var r = D64_ONE
    var s = t
    var rest = n
    while rest > 0:  # small-loop(the bits of the order)
        if rest % 2 == 1:
            r = dmul(r, s)
        rest //= 2
        if rest > 0:
            s = dmul(s, s)
    return r


@always_inline
def _weighed(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """DN_POINT. QC_TS_POINT's words (i2 the elements' other inputs, DN_FIELDS after their own words), i10 the weight (DW_*), i11 the
    second program's place, i12 the power. A density of 0 weighs nothing, whatever the weight; the flag of a loc not given is
    in the word i10 above its lowest eight bits."""
    var n = a.i6
    var o = u // n
    var e = o // 2
    var st = w.unsafe_offset(a.i0 + e * a.i1)
    if _int(st[unsafe_offset=TS_STATUS]) != TSS_GOES_ON:
        return
    var x = _ts_abscissa(st, o - 2 * e, w[unsafe_offset=a.i5 + 2 * (u - o * n)])
    if not _ts_inside(st, x):
        return
    var form = _int(st[unsafe_offset=TS_FORM])
    var factor = D64_ONE
    var y = x
    _ts_change(st, form, x, y, factor)
    var tail = w.unsafe_offset(a.i2 + e * a.i3)
    var src = tail.unsafe_offset(-Int(DN_FIELDS))
    _load_tail(scr, 1, tail, a.i4)
    var v = _value(plan.unsafe_offset(a.i9), scr, y, TSM_PLAIN)
    var kind = a.i10 % 256
    if deq(v, D64_ZERO):
        v = D64_ZERO
    elif kind == DW_ENTROPY:
        v = dneg(dmul(v, dlog(v)))
    elif kind == DW_POWER:
        v = dmul(v, _power(dsub(y, st[unsafe_offset=TS_LEN + DS_KEPT]) if a.i12 > 1 else y, a.i12))
    elif kind != DW_PLAIN:
        var t = dadd(_loc(src, a.i10 // 256), dmul(src[unsafe_offset=2], y))
        if kind == DW_RAW:
            v = dmul(v, _power(t, a.i12))
        else:
            v = dmul(v, _value(plan.unsafe_offset(a.i11), scr, t, TSM_PLAIN))
    w[unsafe_offset=a.i7 + u] = dmul(v, factor) if form != TSF_PLAIN else v


@always_inline
def _keep(u: Int, a: QuadArgs, w: PW):
    """DN_KEEP. i0 the states, i1 their stride, i5 which kept value takes the integral."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ds = st.unsafe_offset(TS_LEN)
    ds[unsafe_offset=DS_KEPT + a.i5] = dneg(st[unsafe_offset=TS_S1]) if st[unsafe_offset=TS_FLIP] != UInt64(0) else st[unsafe_offset=TS_S1]
    if a.i5 == 0:
        ds[unsafe_offset=DS_UNMET] = UInt64(0)
    var status = _int(st[unsafe_offset=TS_STATUS])
    if status == TSS_GOES_ON or status == TSS_VALUE:
        ds[unsafe_offset=DS_UNMET] = UInt64(1)


@always_inline
def _root(u: Int, a: QuadArgs, w: PW):
    """DN_ROOT. i5 how the probability is made (DP_*), i8 the first element; the rest as DN_BEGIN's."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ds = st.unsafe_offset(TS_LEN)
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var set = w.unsafe_offset(a.i6)
    var p = src[unsafe_offset=0]
    if a.i5 == DP_HALF:
        p = D64_HALF
    elif a.i5 == DP_LOW:
        p = dmul(D64_HALF, dsub(D64_ONE, p))
    elif a.i5 == DP_HIGH:
        p = dmul(D64_HALF, dadd(D64_ONE, p))
    elif a.i5 == DP_UNIFORM:
        p = _uniform_midpoint(set[unsafe_offset=DG_SEED], a.i8 + u)
    var low = set[unsafe_offset=DG_A]
    var high = set[unsafe_offset=DG_B]
    var upper = (a.i7 & DF_UPPER) != 0
    ds[unsafe_offset=DS_UNMET] = UInt64(0)
    ds[unsafe_offset=DS_STATUS] = UInt64(0)
    if not _allowed(src, a.i7) or not (dge(p, D64_ZERO) and dle(p, D64_ONE)):
        ds[unsafe_offset=DS_ROOT] = D64_NAN
        return
    if deq(p, D64_ZERO) or deq(p, D64_ONE):
        ds[unsafe_offset=DS_ROOT] = high if deq(p, D64_ZERO) == upper else low
        return
    var y = dmul(D64_HALF, dadd(low, high))
    if _infinite(low) and _infinite(high):
        y = D64_ZERO
    elif _infinite(low):
        y = dsub(high, D64_ONE)
    elif _infinite(high):
        y = dadd(low, D64_ONE)
    ds[unsafe_offset=DS_STATUS] = UInt64(1)
    ds[unsafe_offset=DS_Y] = y
    ds[unsafe_offset=DS_GIVEN] = p
    ds[unsafe_offset=DS_LOW] = low
    ds[unsafe_offset=DS_HIGH] = high
    ds[unsafe_offset=DS_LAST] = D64_INF
    ds[unsafe_offset=DS_STRIDE] = D64_ONE
    ds[unsafe_offset=DS_ROOT] = y


@always_inline
def _next(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """DN_NEXT. DN_BEGIN's words. The integral at the point is taken: the bracket's end moves there, and the next point is found
    (module note)."""
    var st = w.unsafe_offset(a.i0 + u * a.i1)
    var ds = st.unsafe_offset(TS_LEN)
    if _int(ds[unsafe_offset=DS_STATUS]) == 0:
        return
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var y = ds[unsafe_offset=DS_Y]
    var status = _int(st[unsafe_offset=TS_STATUS])
    if status == TSS_VALUE or disnan(st[unsafe_offset=TS_S1]):
        ds[unsafe_offset=DS_STATUS] = UInt64(0)
        ds[unsafe_offset=DS_ROOT] = D64_NAN
        ds[unsafe_offset=DS_UNMET] = UInt64(1)
        return
    ds[unsafe_offset=DS_UNMET] = UInt64(1 if status == TSS_GOES_ON else 0)
    # what the cdf has too much at y
    var over = dsub(ds[unsafe_offset=DS_GIVEN], st[unsafe_offset=TS_S1]) if (a.i7 & DF_UPPER) != 0 else dsub(st[unsafe_offset=TS_S1], ds[unsafe_offset=DS_GIVEN])
    ds[unsafe_offset=DS_ROOT] = y
    if deq(over, D64_ZERO):
        ds[unsafe_offset=DS_STATUS] = UInt64(0)
        return
    var rises = dlt(over, D64_ZERO)  # the root is above y
    if rises:
        ds[unsafe_offset=DS_LOW] = y
    else:
        ds[unsafe_offset=DS_HIGH] = y
    var low = ds[unsafe_offset=DS_LOW]
    var high = ds[unsafe_offset=DS_HIGH]
    var endless = _infinite(high) if rises else _infinite(low)
    _load_tail(scr, 1, src.unsafe_offset(DN_FIELDS), a.i4)
    var slope = _value(plan.unsafe_offset(a.i9), scr, y, TSM_PLAIN)
    var step = D64_INF
    if _finite(slope) and dgt(slope, D64_ZERO):
        step = dneg(ddiv(over, slope))
    var ahead = dadd(y, step)
    var near = dadd((w.unsafe_offset(a.i6))[unsafe_offset=DG_XTOL], dmul(_NEWTON_LAST, dabs(ahead)))
    var within = dle(dabs(step), dmul(D64_HALF, ds[unsafe_offset=DS_LAST])) and _finite(step)
    if endless:
        within = within and dle(dabs(step), ds[unsafe_offset=DS_STRIDE])
    else:
        within = within and dgt(ahead, low) and dlt(ahead, high)
    if within:
        ds[unsafe_offset=DS_LAST] = dabs(step)
        if dle(dabs(step), near):
            ds[unsafe_offset=DS_STATUS] = UInt64(0)
    elif endless:
        ahead = dadd(y, ds[unsafe_offset=DS_STRIDE]) if rises else dsub(y, ds[unsafe_offset=DS_STRIDE])
        ds[unsafe_offset=DS_STRIDE] = dmul(_FOUR, ds[unsafe_offset=DS_STRIDE])
        ds[unsafe_offset=DS_LAST] = D64_INF
        if not _finite(ahead):
            ds[unsafe_offset=DS_STATUS] = UInt64(0)
    else:
        ahead = dadd(low, dmul(D64_HALF, dsub(high, low)))
        ds[unsafe_offset=DS_LAST] = dabs(dsub(ahead, y))
        if dle(dsub(high, low), dadd((w.unsafe_offset(a.i6))[unsafe_offset=DG_XTOL], dmul(_TIE, dabs(ahead)))) or deq(ahead, y):
            ds[unsafe_offset=DS_STATUS] = UInt64(0)
    ds[unsafe_offset=DS_Y] = ahead
    ds[unsafe_offset=DS_ROOT] = ahead


@always_inline
def _answer(u: Int, a: QuadArgs, w: PW):
    """DN_ANSWER. i0 .. i3, i7 as DN_BEGIN's, i5 the answer (DA_*), i8 the answers' place. The kept values: 0 the mean of y (or an
    answer's one integral), 1 .. 3 the central moments of order 2 .. 4; expect's 1: the range's own probability."""
    var ds = w.unsafe_offset(a.i0 + u * a.i1 + TS_LEN)
    var src = w.unsafe_offset(a.i2 + u * a.i3)
    var kept = ds.unsafe_offset(DS_KEPT)
    var scale = src[unsafe_offset=2]
    var r = kept[unsafe_offset=0]
    if a.i5 == DA_ROOT:
        r = dadd(_loc(src, a.i7), dmul(scale, ds[unsafe_offset=DS_ROOT]))
    elif a.i5 == DA_MEAN:
        r = dadd(_loc(src, a.i7), dmul(scale, r))
    elif a.i5 == DA_VARIANCE:
        r = dmul(dmul(scale, scale), kept[unsafe_offset=1])
    elif a.i5 == DA_DEVIATION:
        r = dmul(scale, dsqrt(kept[unsafe_offset=1]))
    elif a.i5 == DA_SKEWNESS:
        r = ddiv(ddiv(kept[unsafe_offset=2], kept[unsafe_offset=1]), dsqrt(kept[unsafe_offset=1]))
    elif a.i5 == DA_KURTOSIS:
        r = dsub(ddiv(ddiv(kept[unsafe_offset=3], kept[unsafe_offset=1]), kept[unsafe_offset=1]), _THREE)
    elif a.i5 == DA_ENTROPY:
        r = dadd(r, dlog(scale))
    elif a.i5 == DA_EXPECTED and (a.i7 & DF_SHARE) != 0:
        r = ddiv(r, kept[unsafe_offset=1])
    if (a.i7 & DF_LOG) != 0:
        r = dlog(r)
    w[unsafe_offset=a.i8 + u] = dcanon(r)


@always_inline
def density_place(k: Int, shapes: Int) -> Int:
    """The word of a row of parameters (two shapes, loc, scale, then the other shapes: the laws' fits' order) that holds
    parameter k of SciPy's order, the shapes first."""
    if k >= shapes:
        return 2 + k - shapes
    return k + 2 if k >= 2 else k


@always_inline
def density_row(shapes: Int) -> Int:
    """The words of a row of parameters: the record's five, or more where a density has more than three shape parameters."""
    return max(DN_RECORD, shapes + 2)


@always_inline
def _likely(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """DN_LIKELY. i0 the sample, i1 its length, i2 its blocks nb, i3 the rows of parameters, i4 the shapes, i5 the records, i6 the
    settings, i9 the plan's place. Unit c nb + b: block b under row c. The record is x_prep/stats_ktests.mojo `_nll_block`'s: the
    sum of the finite log densities at (x - loc) / scale, how many values have none, how many an infinite density, 1 where the
    scale is no scale, 0."""
    var c = u // a.i2
    var b = u - c * a.i2
    var row = w.unsafe_offset(a.i3 + density_row(a.i4) * c)
    var set = w.unsafe_offset(a.i6)
    var loc = row[unsafe_offset=2]
    var scale = row[unsafe_offset=3]
    var total = D64_ZERO
    var lost = 0
    var above = 0
    var outside = D64_ONE
    if dgt(scale, D64_ZERO) and not disnan(loc):
        outside = D64_ZERO
        for k in range(a.i4):  # small-loop(the shape parameters)
            scr[unsafe_offset=1 + k] = row[unsafe_offset=density_place(k, a.i4)]
        for i in range(b * DN_BLOCK, min((b + 1) * DN_BLOCK, a.i1)):  # one block's values
            var y = ddiv(dsub(w[unsafe_offset=a.i0 + i], loc), scale)
            var v = D64_ZERO
            if dge(y, set[unsafe_offset=DG_A]) and dle(y, set[unsafe_offset=DG_B]):
                v = _value(plan.unsafe_offset(a.i9), scr, y, TSM_PLAIN)
            if not dgt(v, D64_ZERO):
                lost += 1
            elif deq(v, D64_INF):
                above += 1
            else:
                total = dadd(total, dlog(v))
    var rec = w.unsafe_offset(a.i5 + DN_RECORD * u)
    rec[unsafe_offset=0] = total
    rec[unsafe_offset=1] = dfrom_int(lost)
    rec[unsafe_offset=2] = dfrom_int(above)
    rec[unsafe_offset=3] = outside
    rec[unsafe_offset=4] = D64_ZERO


@always_inline
def _likelihood(a: QuadArgs, w: PW):
    """DN_LIKELIHOOD. DN_LIKELY's words of one row, i8 the answer: n log(scale) less the blocks' sums, ascending; infinite where a
    value has no log density or the scale is none (SciPy's nnlf)."""
    var total = D64_ZERO
    var bad = False
    for b in range(a.i2):  # the blocks
        var rec = w.unsafe_offset(a.i5 + DN_RECORD * b)
        total = dadd(total, rec[unsafe_offset=0])
        bad = bad or dgt(dadd(rec[unsafe_offset=1], rec[unsafe_offset=3]), D64_ZERO)
        if dgt(rec[unsafe_offset=2], D64_ZERO):
            total = D64_INF
    var r = dsub(dmul(dfrom_int(a.i1), dlog((w.unsafe_offset(a.i3))[unsafe_offset=3])), total)
    w[unsafe_offset=a.i8] = dcanon(D64_INF if bad else r)


@always_inline
def _sampled(b: Int, a: QuadArgs, w: PW):
    """DN_SAMPLE. i0 the sample, i1 its length, i5 the records, i7 the centre's word. Block b: the sums of x less the centre and of
    its square, the smallest and the largest value, how many are not finite."""
    var centre = w[unsafe_offset=a.i7]
    var sum = D64_ZERO
    var square = D64_ZERO
    var low = D64_INF
    var high = D64_NEG_INF
    var bad = 0
    for i in range(b * DN_BLOCK, min((b + 1) * DN_BLOCK, a.i1)):  # one block's values
        var x = w[unsafe_offset=a.i0 + i]
        if not _finite(x):
            bad += 1
        var e = dsub(x, centre)
        sum = dadd(sum, e)
        square = dadd(square, dmul(e, e))
        low = dmin(low, x)
        high = dmax(high, x)
    var rec = w.unsafe_offset(a.i5 + DN_RECORD * b)
    rec[unsafe_offset=0] = sum
    rec[unsafe_offset=1] = square
    rec[unsafe_offset=2] = low
    rec[unsafe_offset=3] = high
    rec[unsafe_offset=4] = dfrom_int(bad)


@always_inline
def _gathered(k: Int, a: QuadArgs, w: PW):
    """DN_GATHER. DN_SAMPLE's words, i2 the blocks, i8 the answers. Unit k: word k of the records over the blocks, ascending."""
    var r = w[unsafe_offset=a.i5 + k]
    for b in range(1, a.i2):  # the blocks
        var v = w[unsafe_offset=a.i5 + DN_RECORD * b + k]
        if k == 2:
            r = dmin(r, v)
        elif k == 3:
            r = dmax(r, v)
        else:
            r = dadd(r, v)
    w[unsafe_offset=a.i8 + k] = r


@always_inline
def density_cell[CELL: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """Unit u of the launch CELL (DN_*): `quad_cell`'s words."""
    comptime if CELL == DN_HEIGHT:
        _height(u, a, plan, w, scr)
    elif CELL == DN_BEGIN:
        _begin(u, a, plan, w, scr)
    elif CELL == DN_POINT:
        _weighed(u, a, plan, w, scr)
    elif CELL == DN_KEEP:
        _keep(u, a, w)
    elif CELL == DN_ROOT:
        _root(u, a, w)
    elif CELL == DN_NEXT:
        _next(u, a, plan, w, scr)
    elif CELL == DN_LIKELY:
        _likely(u, a, plan, w, scr)
    elif CELL == DN_LIKELIHOOD:
        _likelihood(a, w)
    elif CELL == DN_SAMPLE:
        _sampled(u, a, w)
    elif CELL == DN_GATHER:
        _gathered(u, a, w)
    elif CELL == DN_SEARCH:
        # the fits' own step (scipy.optimize.fmin's iteration), over the same words: a float64 is two 32-bit ones, low first; its
        # eight integers, then a free parameter's place each, are packed at i0
        sf_search_step_unit[True](0, w.unsafe_bitcast[Float32](), (w.unsafe_offset(a.i0)).unsafe_bitcast[Int32]())
    else:
        _answer(u, a, w)
