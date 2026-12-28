# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STEPS OF THE FILTER DESIGNS WHOSE WORK GROWS WITH THEIR SIZE (lane w793, 2026-12-23): firwin2, firls, remez and
minimum_phase, one function an element of a step (`design_cell[CELL]`), called by the host's tasks and by the kernels of
signal/design_run.mojo, so every column makes the same words. Before, but for firwin2, they were loops of the host.

A design's numbers are one run of 64-bit words: float64 bit patterns, plain integers where a line says so, complex values as
pairs. A driver (signal/dft64.mojo, signal/fir_design.mojo) lays them out and gives a step its places (`StepArgs`). A cell
writes its own element and reads words that no other cell of its step writes. Every product is pinned, every sum has one
order.

THE STEPS:
  the transform (signal/dft64.mojo)  DC_WAVE a turn's cosines and minus sines; DC_STAGE one butterfly of a radix-2 stage;
      DC_CHIRP_IN, DC_CHIRP_FILTER, DC_PRODUCT, DC_CHIRP_OUT Bluestein's convolution, for a length that is no power of two
  a fold  DC_SUM, DC_MOST, DC_LEAST, DC_MOST_SIZE, DC_LEAST_POSITIVE, DC_WHERE_LEAST: DESIGN_FOLD elements into one, in
      their order; a driver repeats it until one is left, so a sum is a tree of one shape on every column
  minimum_phase  DC_LOAD, DC_SIZE, DC_RIPPLES, DC_LIFT, DC_LOG, DC_CAUSAL, DC_EXP, DC_REAL
  firwin2  DC_MESH the wanted response on the mesh, DC_SPECTRUM turned by the filter's delay, DC_TAPS
  firls    DC_MOMENTS, DC_EQUATIONS, DC_CHOLESKY one column of the factor (the right side its last row, so that the forward
      substitution is the factor's own), DC_BACK one unknown, DC_SYMMETRIC; for equations that do not determine the unknowns
      DC_NORM_START, DC_NORM_IMAGE, DC_NORM_STEP, DC_NORM_TURN
  remez    DC_GRID, DC_PICKS, DC_GATHER, DC_WEIGH, DC_TERMS, DC_LEVEL, DC_ERRORS; the extremes: DC_RUNS those of one block of
      the grid, DC_JOIN two blocks' lists into one, DC_NEIGHBOURS, DC_DROP_PAIR and DC_DROP_END where there are too many,
      DC_MOVED; DC_RESPONSE, DC_RESPONSE_TAPS
  DC_COPY, DC_TWO words side by side
No state, no allocation, no launch."""
from core.d64_math import D64_PI, dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_int, dge, dgt, dlog,
    dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dw,
)
from cholesky.chol_cell import chol_rest_d64  # lane w886: what the columns before leave of an element
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from signal.design_words import (
    CW, DW, _dsinc, cw_abs, cw_add, cw_conj, cw_get, cw_mul, cw_scale, cw_set, cw_sub, dcos_sin,
)

comptime DC_WAVE = 0
comptime DC_STAGE = 1
comptime DC_CHIRP_IN = 2
comptime DC_CHIRP_FILTER = 3
comptime DC_PRODUCT = 4
comptime DC_CHIRP_OUT = 5
comptime DC_SUM = 6
comptime DC_MOST = 7
comptime DC_LEAST = 8
comptime DC_MOST_SIZE = 9
comptime DC_LEAST_POSITIVE = 10
comptime DC_WHERE_LEAST = 11
comptime DC_LOAD = 12
comptime DC_SIZE = 13
comptime DC_RIPPLES = 14
comptime DC_LIFT = 15
comptime DC_LOG = 16
comptime DC_CAUSAL = 17
comptime DC_EXP = 18
comptime DC_REAL = 19
comptime DC_MESH = 20
comptime DC_SPECTRUM = 21
comptime DC_TAPS = 22
comptime DC_MOMENTS = 23
comptime DC_EQUATIONS = 24
comptime DC_CHOLESKY = 25
comptime DC_BACK = 26
comptime DC_SYMMETRIC = 27
comptime DC_GRID = 28
comptime DC_PICKS = 29
comptime DC_GATHER = 30
comptime DC_WEIGH = 31
comptime DC_TERMS = 32
comptime DC_LEVEL = 33
comptime DC_ERRORS = 34
comptime DC_RUNS = 35
comptime DC_JOIN = 36
comptime DC_NEIGHBOURS = 37
comptime DC_DROP_PAIR = 38
comptime DC_DROP_END = 39
comptime DC_MOVED = 40
comptime DC_RESPONSE = 41
comptime DC_RESPONSE_TAPS = 42
comptime DC_COPY = 43
comptime DC_TWO = 44
comptime DC_NORM_START = 45
comptime DC_NORM_IMAGE = 46
comptime DC_NORM_STEP = 47
comptime DC_NORM_TURN = 48

#: the elements one cell of a fold takes
comptime DESIGN_FOLD = 32
#: the grid points one cell of DC_RUNS reads
comptime DESIGN_BLOCK = 64

comptime REMEZ_BANDPASS = 1
comptime REMEZ_DIFFERENTIATOR = 2
comptime REMEZ_HILBERT = 3

#: the grid's arrays, each of the grid's length, one after another: the cosine cos(2 pi f), the wanted response, the weight,
#: the weighted error
comptime RG_COSINE = 0
comptime RG_WANT = 1
comptime RG_WEIGHT = 2
comptime RG_ERROR = 3
comptime RG_ARRAYS = 4
#: the extremes' arrays, each of their number: the grid point (an integer), its cosine, wanted response and weight, the
#: weight of the barycentric form, the polynomial's value, two arrays of terms to add up
comptime RX_PICK = 0
comptime RX_COSINE = 1
comptime RX_WANT = 2
comptime RX_WEIGHT = 3
comptime RX_BARY = 4
comptime RX_VALUE = 5
comptime RX_ONE = 6
comptime RX_TWO = 7
comptime RX_ARRAYS = 8

comptime _TENTH_MILLIONTH = dw(1e-7)
comptime _FLOOR = dw(1e-10)
comptime _SLIGHT = dw(0.0001)
comptime _FOUR = dw(4.0)


struct StepArgs(ImplicitlyCopyable, Movable):
    """A step's integers and float64 words; each cell names those it reads."""

    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var i7: Int
    var d0: D64
    var d1: D64
    var d2: D64
    var d3: D64
    var d4: D64

    @always_inline
    def __init__(out self, i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0, i5: Int = 0, i6: Int = 0,
                 i7: Int = 0, d0: D64 = 0, d1: D64 = 0, d2: D64 = 0, d3: D64 = 0, d4: D64 = 0):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.i3 = i3
        self.i4 = i4
        self.i5 = i5
        self.i6 = i6
        self.i7 = i7
        self.d0 = d0
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.d4 = d4


@always_inline
def _whole(w: DW, at: Int) -> Int:
    return Int(w[unsafe_offset=at])


# ---------------------------------------------------------------- the transform


@always_inline
def _wave(e: Int, w: DW, a: StepArgs):
    """i0 the pairs' place, i1 a turn's angles: exp(-2 pi i e / i1)."""
    cw_set(w.unsafe_offset(a.i0), e, cw_conj(dcos_sin(e, a.i1)))


@always_inline
def _stage(e: Int, w: DW, a: StepArgs):
    """Butterfly e of i2: i0 the source, i1 the answer, i3 the length of the transforms already joined, i4 the wave of 2 i2
    angles, i5 1 for the inverse. Stockham's order: each stage reads one array and writes the other."""
    var k = e % a.i3
    var j = e // a.i3
    var turn = cw_get(w.unsafe_offset(a.i4), k * (a.i2 // a.i3))
    var v = cw_mul(cw_get(w.unsafe_offset(a.i0), e + a.i2), cw_conj(turn) if a.i5 != 0 else turn)
    var u = cw_get(w.unsafe_offset(a.i0), e)
    cw_set(w.unsafe_offset(a.i1), 2 * j * a.i3 + k, cw_add(u, v))
    cw_set(w.unsafe_offset(a.i1), (2 * j + 1) * a.i3 + k, cw_sub(u, v))


@always_inline
def _chirp(k: Int, n: Int, inverse: Bool) -> CW:
    """exp(-pi i k^2 / n), or its conjugate."""
    var turn = dcos_sin((k * k) % (2 * n), 2 * n)
    return turn if inverse else cw_conj(turn)


@always_inline
def _chirp_in(e: Int, w: DW, a: StepArgs):
    """i0 the source of i2 values, i1 the answer, zeros past them, i3 1 for the inverse."""
    var v = CW(D64_ZERO, D64_ZERO)
    if e < a.i2:
        v = cw_mul(cw_get(w.unsafe_offset(a.i0), e), _chirp(e, a.i2, a.i3 != 0))
    cw_set(w.unsafe_offset(a.i1), e, v)


@always_inline
def _chirp_filter(e: Int, w: DW, a: StepArgs):
    """i0 the answer, of i1 values, i2 the transform's length: the chirp both ways from 0."""
    var k = e if e < a.i2 else a.i1 - e
    cw_set(w.unsafe_offset(a.i0), e, cw_conj(_chirp(k, a.i2, False)) if k < a.i2 else CW(D64_ZERO, D64_ZERO))


@always_inline
def _product(e: Int, w: DW, a: StepArgs):
    """i0 times i1 in i0's place, or (i2 1, the inverse) times its conjugate: the filter is even, so the transform of its
    conjugate is its transform's conjugate."""
    var b = cw_get(w.unsafe_offset(a.i1), e)
    cw_set(w.unsafe_offset(a.i0), e, cw_mul(cw_get(w.unsafe_offset(a.i0), e), cw_conj(b) if a.i2 != 0 else b))


@always_inline
def _chirp_out(e: Int, w: DW, a: StepArgs):
    """i0 the source, i1 the answer, i2 the length, i3 1 for the inverse, d0 the convolution's scale."""
    cw_set(w.unsafe_offset(a.i1), e, cw_scale(cw_mul(cw_get(w.unsafe_offset(a.i0), e), _chirp(e, a.i2, a.i3 != 0)), a.d0))


# ---------------------------------------------------------------- the folds


@always_inline
def _fold[CELL: Int](e: Int, w: DW, a: StepArgs):
    """i0 the source, i1 the answer, i2 the source's count: elements DESIGN_FOLD e .. , ascending. DC_LEAST_POSITIVE: 0 for no
    positive one."""
    var at = DESIGN_FOLD * e
    var stop = min(at + DESIGN_FOLD, a.i2)
    var kept = w[unsafe_offset=a.i0 + at]
    comptime if CELL == DC_MOST_SIZE:
        kept = dabs(kept)
    elif CELL == DC_LEAST_POSITIVE:
        kept = kept if dgt(kept, D64_ZERO) else D64_ZERO
    for i in range(at + 1, stop):  # one cell's elements
        var v = w[unsafe_offset=a.i0 + i]
        comptime if CELL == DC_SUM:
            kept = dadd(kept, v)
        elif CELL == DC_MOST:
            kept = dmax(kept, v)
        elif CELL == DC_LEAST:
            kept = dmin(kept, v)
        elif CELL == DC_MOST_SIZE:
            kept = dmax(kept, dabs(v))
        else:
            if dgt(v, D64_ZERO) and (deq(kept, D64_ZERO) or dlt(v, kept)):
                kept = v
    w[unsafe_offset=a.i1 + e] = kept


@always_inline
def _where_least(e: Int, w: DW, a: StepArgs):
    """The place of the least key, the first of equal ones: i0 the source (places; -1: every place, in order), i1 the answer, i2
    the source's count, i3 the keys."""
    var at = DESIGN_FOLD * e
    var stop = min(at + DESIGN_FOLD, a.i2)
    var kept = at if a.i0 < 0 else _whole(w, a.i0 + at)
    for i in range(at + 1, stop):  # one cell's elements
        var place = i if a.i0 < 0 else _whole(w, a.i0 + i)
        if dlt(w[unsafe_offset=a.i3 + place], w[unsafe_offset=a.i3 + kept]):
            kept = place
    w[unsafe_offset=a.i1 + e] = UInt64(kept)


# ---------------------------------------------------------------- minimum_phase


@always_inline
def _load(e: Int, w: DW, a: StepArgs):
    """i0 the taps, i1 their count, i2 the answer: a real value as a complex one, zeros past the taps."""
    cw_set(w.unsafe_offset(a.i2), e, CW(w[unsafe_offset=a.i0 + e] if e < a.i1 else D64_ZERO, D64_ZERO))


@always_inline
def _size(e: Int, w: DW, a: StepArgs):
    """i0 the spectrum, i1 the answer; i2 1: not |v| but its real part with the linear phase of i3 taps taken out, i4 the
    length."""
    var v = cw_get(w.unsafe_offset(a.i0), e)
    if a.i2 != 0:
        w[unsafe_offset=a.i1 + e] = cw_mul(v, dcos_sin((e * a.i3) % a.i4, a.i4)).re
    else:
        w[unsafe_offset=a.i1 + e] = cw_abs(v)


@always_inline
def _ripples(e: Int, w: DW, a: StepArgs):
    """One cell: i0 the largest and i1 the smallest value of the response; at i2 the lift that makes the smallest 0, then the
    scale to a gain of 1 between the ripples."""
    var up = dsub(w[unsafe_offset=a.i0], D64_ONE)
    var down = dsub(D64_ZERO, w[unsafe_offset=a.i1])
    var root = dadd(dsqrt(dadd(dadd(D64_ONE, up), down)), dsqrt(dadd(dsub(D64_ONE, up), down)))
    w[unsafe_offset=a.i2] = down
    w[unsafe_offset=a.i2 + 1] = ddiv(_FOUR, dmul(root, root))


@always_inline
def _lift(e: Int, w: DW, a: StepArgs):
    """i0 the response, i1 the two words of `_ripples`."""
    w[unsafe_offset=a.i0 + e] = dadd(dsqrt(dmul(dadd(w[unsafe_offset=a.i0 + e], w[unsafe_offset=a.i1]), w[unsafe_offset=a.i1 + 1])), _FLOOR)


@always_inline
def _log(e: Int, w: DW, a: StepArgs):
    """i0 the magnitudes, i1 the answer, i2 the least positive of them, a tenth of a millionth of which is added first (-1:
    nothing), d0 the logarithm's factor."""
    var v = w[unsafe_offset=a.i0 + e]
    if a.i2 >= 0:
        v = dadd(v, dmul(_TENTH_MILLIONTH, w[unsafe_offset=a.i2]))
    cw_set(w.unsafe_offset(a.i1), e, CW(dmul(dlog(v), a.d0), D64_ZERO))


@always_inline
def _causal(e: Int, w: DW, a: StepArgs):
    """i0 an inverse transform of i1 values, not yet scaled, d0 its scale. i2 0: the causal part of a real sequence, its
    positive places twice, its negative ones not at all; 1: the Hilbert transform's signs."""
    var stop = a.i1 // 2
    var v = cw_scale(cw_get(w.unsafe_offset(a.i0), e), a.d0)
    if a.i2 != 0:
        if e == 0 or e == stop:
            v = CW(D64_ZERO, D64_ZERO)
        elif e > stop:
            v = CW(dneg(v.re), dneg(v.im))
    else:
        var by = D64_TWO
        if e == 0 or (e == stop and a.i1 % 2 == 0):
            by = D64_ONE
        elif e > stop:
            by = D64_ZERO
        v = CW(dmul(v.re, by), D64_ZERO)
    cw_set(w.unsafe_offset(a.i0), e, v)


@always_inline
def _exp(e: Int, w: DW, a: StepArgs):
    """i0 z, its exponential in its place; i1 a real factor of each (-1: none). The angle in turns first, so that the sine and
    cosine reduce exactly."""
    var z = cw_get(w.unsafe_offset(a.i0), e)
    var size = dexp(z.re)
    var t = ddiv(z.im, D64_PI)
    var v = CW(dmul(size, dcospi(t)), dmul(size, dsinpi(t)))
    cw_set(w.unsafe_offset(a.i0), e, v if a.i1 < 0 else cw_scale(v, w[unsafe_offset=a.i1 + e]))


@always_inline
def _real(e: Int, w: DW, a: StepArgs):
    """i0 the source, i1 the answer, d0 the scale."""
    w[unsafe_offset=a.i1 + e] = dcanon(dmul(w[unsafe_offset=a.i0 + 2 * e], a.d0))


# ---------------------------------------------------------------- firwin2


@always_inline
def _mesh(e: Int, w: DW, a: StepArgs):
    """The wanted response at mesh frequency e of i1: the line between the two given points beside it. i0 the answer, i2 the
    given points' count, i3 their frequencies, then their gains; d0 the last frequency."""
    var freq = w.unsafe_offset(a.i3)
    var gain = freq.unsafe_offset(a.i2)
    var x = dmul(a.d0, ddiv(dfrom_int(e), dfrom_int(a.i1)))
    var v = gain[unsafe_offset=a.i2 - 1]
    if dlt(x, freq[unsafe_offset=a.i2 - 1]):
        var lo = 0
        var hi = a.i2 - 2
        while lo < hi:  # the last given point that is not past x
            var at = (lo + hi + 1) // 2
            if dge(x, freq[unsafe_offset=at]):
                lo = at
            else:
                hi = at - 1
        var slope = ddiv(dsub(gain[unsafe_offset=lo + 1], gain[unsafe_offset=lo]), dsub(freq[unsafe_offset=lo + 1], freq[unsafe_offset=lo]))
        v = dadd(gain[unsafe_offset=lo], dmul(slope, dsub(x, freq[unsafe_offset=lo])))
    w[unsafe_offset=a.i0 + e] = v


@always_inline
def _spectrum(e: Int, w: DW, a: StepArgs):
    """Element e of the 2 i2 whose inverse transform begins with the taps: the mesh's response (i0) at a frequency k turned by
    the delay (i3 - 1) / 2 of i3 taps, exp(-2 pi i k (i3 - 1) / (4 i2)), or i times that for an odd symmetry (i4 1); past
    the middle the conjugate of the frequency it mirrors. i1 the answer."""
    var k = min(e, 2 * a.i2 - e)
    var r = w[unsafe_offset=a.i0 + k]
    var turn = dcos_sin((k * (a.i3 - 1)) % (4 * a.i2), 4 * a.i2)
    var v = CW(dmul(r, turn.re), dneg(dmul(r, turn.im)))
    if a.i4 != 0:
        v = CW(dmul(r, turn.im), dmul(r, turn.re))
    if k == 0 or k == a.i2:
        v = CW(v.re, D64_ZERO)  # (they are their own mirrors)
    elif e > a.i2:
        v = cw_conj(v)
    cw_set(w.unsafe_offset(a.i1), e, v)


@always_inline
def _taps(e: Int, w: DW, a: StepArgs):
    """Tap e of i2: i0 the inverse transform, d0 its scale; i1 the answer; i3 1 an odd symmetry, whose middle tap is 0; i4 the
    window (-1: none). A tap and its mirror are read from one element, so the filter is symmetric to the last bit."""
    var mirror = a.i2 - 1 - e
    var v = dmul(w[unsafe_offset=a.i0 + 2 * min(e, mirror)], a.d0)
    if a.i3 != 0:
        if e == mirror:
            v = D64_ZERO
        elif e > mirror:
            v = dneg(v)
    w[unsafe_offset=a.i1 + e] = dcanon(v if a.i4 < 0 else dmul(v, w[unsafe_offset=a.i4 + e]))


# ---------------------------------------------------------------- firls


@always_inline
def _moments(e: Int, w: DW, a: StepArgs):
    """The integrals of cos(pi e f) over the i7 bands: i0 the equations' (one a tap), i1 the right side's (the first i2 of
    them, over the wanted lines). i3 the bands' edges, i4 their weights, i5 and i6 their lines' slopes and values at 0."""
    var n = dfrom_int(e)
    var sum = D64_ZERO
    var side = D64_ZERO
    for i in range(a.i7):  # the bands
        var f1 = w[unsafe_offset=a.i3 + 2 * i]
        var f2 = w[unsafe_offset=a.i3 + 2 * i + 1]
        var by = w[unsafe_offset=a.i4 + i]
        var s1 = dmul(f1, _dsinc(dmul(f1, n)))
        var s2 = dmul(f2, _dsinc(dmul(f2, n)))
        sum = dadd(sum, dmul(by, dsub(s2, s1)))
        if e < a.i2:
            var slope = w[unsafe_offset=a.i5 + i]
            var base = w[unsafe_offset=a.i6 + i]
            var v = dsub(dmul(s2, dadd(dmul(slope, f2), base)), dmul(s1, dadd(dmul(slope, f1), base)))
            if e == 0:
                v = dsub(v, dmul(dmul(slope, dsub(dmul(f2, f2), dmul(f1, f1))), D64_HALF))
            else:
                var pn = dmul(D64_PI, n)
                v = dadd(v, ddiv(dmul(slope, dsub(dcospi(dmul(n, f2)), dcospi(dmul(n, f1)))), dmul(pn, pn)))
            side = dadd(side, dmul(by, v))
    w[unsafe_offset=a.i0 + e] = sum
    if e < a.i2:
        w[unsafe_offset=a.i1 + e] = side


@always_inline
def _equations(e: Int, w: DW, a: StepArgs):
    """The normal equations' lower triangle, Toeplitz plus Hankel: i0 the matrix of order i2, i1 the integrals, i3 the diagonal
    again, from which the factor's rows are taken off (the matrix keeps its own until the factor's pivot replaces it)."""
    var i = e // a.i2
    var j = e - i * a.i2
    if j > i:
        return
    var v = dadd(w[unsafe_offset=a.i1 + i - j], w[unsafe_offset=a.i1 + i + j])
    w[unsafe_offset=a.i0 + e] = v
    if i == j:
        w[unsafe_offset=a.i3 + i] = v


@always_inline
def _cholesky(e: Int, w: DW, a: StepArgs):
    """Row i3 + 1 + e of column i3 of the factor, in the matrix's place: i0 the matrix, i1 the diagonal's rest, i2 the order, i4
    a word set to 1 when a pivot is no more than the share d0 of its diagonal element, which is the rounding of what was taken
    off it: the equations do not determine the unknowns. Every sum ascends. The row under the pivot then makes the next
    column's pivot; column -1 is the first pivot alone. Row i2 is the right side: its elements are the forward
    substitution's."""
    var j = a.i3
    var i = j + 1 + e
    var row = w.unsafe_offset(a.i0).unsafe_offset(i * a.i2)
    if j >= 0:
        var pivot = w.unsafe_offset(a.i0).unsafe_offset(j * a.i2)
        var v = trsm_pivot_d64(chol_rest_d64(w, a.i0 + i * a.i2, a.i0 + j * a.i2, j, row[unsafe_offset=j]), pivot[unsafe_offset=j])
        row[unsafe_offset=j] = v
        if i < a.i2:
            w[unsafe_offset=a.i1 + i] = trsm_term_d64(v, v, w[unsafe_offset=a.i1 + i])
    if e == 0 and i < a.i2:
        var rest = w[unsafe_offset=a.i1 + i]
        if dgt(rest, dmul(row[unsafe_offset=i], a.d0)):
            row[unsafe_offset=i] = dsqrt(rest)
        else:
            row[unsafe_offset=i] = D64_NAN
            w[unsafe_offset=a.i4] = 1


@always_inline
def _back(e: Int, w: DW, a: StepArgs):
    """Unknown i3 of i2 is taken off the equations before it, and the last of those gives its own: i0 the factor (its last row
    the right side's rest), i1 the answer. i3 = i2: that last one alone, in one cell."""
    var rest = w.unsafe_offset(a.i0).unsafe_offset(a.i2 * a.i2)
    var at = e
    if a.i3 < a.i2:
        rest[unsafe_offset=e] = trsm_term_d64(w[unsafe_offset=a.i0 + a.i3 * a.i2 + e], w[unsafe_offset=a.i1 + a.i3], rest[unsafe_offset=e])
    else:
        at = a.i3 - 1
    if at == a.i3 - 1:
        w[unsafe_offset=a.i1 + at] = ddiv(rest[unsafe_offset=at], w[unsafe_offset=a.i0 + at * a.i2 + at])


@always_inline
def _symmetric(e: Int, w: DW, a: StepArgs):
    """Tap e of an odd number: i0 the cosines' coefficients, the first of them twice in the middle, i1 the answer, i2 the
    middle."""
    var k = abs(e - a.i2)
    var v = w[unsafe_offset=a.i0 + k]
    w[unsafe_offset=a.i1 + e] = dcanon(dmul(D64_TWO, v) if k == 0 else v)


# The conjugate gradient steps of equations that do not determine the unknowns (signal/design_steps.mojo
# `least_norm_steps`): i0 five arrays of i1 values, one after another: the unknowns, the rest of the right side, the direction,
# its image, and the terms of the next sum.


@always_inline
def _norm_start(e: Int, w: DW, a: StepArgs):
    """No unknown yet: the rest and the direction are the right side, at i2; the terms are its squares."""
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    var v = w[unsafe_offset=a.i2 + e]
    own[unsafe_offset=0] = D64_ZERO
    own[unsafe_offset=a.i1] = v
    own[unsafe_offset=2 * a.i1] = v
    own[unsafe_offset=4 * a.i1] = dmul(v, v)


@always_inline
def _norm_image(e: Int, w: DW, a: StepArgs):
    """Equation e of the direction, its coefficients the integrals at i2, Toeplitz plus Hankel; the terms are the two's
    products."""
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    var direction = w.unsafe_offset(a.i0).unsafe_offset(2 * a.i1)
    var s = D64_ZERO
    for j in range(a.i1):  # the unknowns
        s = dadd(s, dmul(dadd(w[unsafe_offset=a.i2 + abs(e - j)], w[unsafe_offset=a.i2 + e + j]), direction[unsafe_offset=j]))
    own[unsafe_offset=3 * a.i1] = s
    own[unsafe_offset=4 * a.i1] = dmul(s, direction[unsafe_offset=e])


@always_inline
def _norm_step(e: Int, w: DW, a: StepArgs):
    """d0 of the direction goes to the unknowns, and of its image off the rest; the terms are the rest's squares."""
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    var v = dsub(own[unsafe_offset=a.i1], dmul(a.d0, own[unsafe_offset=3 * a.i1]))
    own[unsafe_offset=0] = dadd(own[unsafe_offset=0], dmul(a.d0, own[unsafe_offset=2 * a.i1]))
    own[unsafe_offset=a.i1] = v
    own[unsafe_offset=4 * a.i1] = dmul(v, v)


@always_inline
def _norm_turn(e: Int, w: DW, a: StepArgs):
    """The next direction: the rest, and d0 of the last one."""
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    own[unsafe_offset=2 * a.i1] = dadd(own[unsafe_offset=a.i1], dmul(a.d0, own[unsafe_offset=2 * a.i1]))


# ---------------------------------------------------------------- remez


@always_inline
def _factor(f: D64, kind: Int, odd: Bool) -> D64:
    """What the response is over its sum of cosines, at the frequency f."""
    if kind == REMEZ_BANDPASS:
        return D64_ONE if odd else dcospi(f)
    return dsinpi(dmul(D64_TWO, f) if odd else f)


@always_inline
def _grid(e: Int, w: DW, a: StepArgs):
    """Point e of one band's grid: i0 the grid's arrays, i1 its length, i2 the band's first place, i3 the point that is moved
    to the upper edge, i4 the type, i5 1 for an odd number of taps; d0 and d1 the edges, d2 the step, d3 the wanted gain, d4
    the weight."""
    var f = a.d1 if e == a.i3 else dadd(a.d0, dmul(a.d2, dfrom_int(e)))
    var want = a.d3
    var by = a.d4
    if a.i4 == REMEZ_DIFFERENTIATOR:
        want = dmul(want, f)
        if dge(a.d3, _SLIGHT):
            by = ddiv(by, f)
    var factor = _factor(f, a.i4, a.i5 != 0)
    var at = a.i0 + a.i2 + e
    w[unsafe_offset=at + RG_COSINE * a.i1] = dcospi(dmul(D64_TWO, f))
    w[unsafe_offset=at + RG_WANT * a.i1] = ddiv(want, factor)
    w[unsafe_offset=at + RG_WEIGHT * a.i1] = dmul(by, factor)


@always_inline
def _gather(e: Int, w: DW, a: StepArgs):
    """The grid's words at extreme e: i0 the grid's arrays, i1 its length, i2 the extremes', i3 their number."""
    var at = a.i0 + _whole(w, a.i2 + RX_PICK * a.i3 + e)
    w[unsafe_offset=a.i2 + RX_COSINE * a.i3 + e] = w[unsafe_offset=at + RG_COSINE * a.i1]
    w[unsafe_offset=a.i2 + RX_WANT * a.i3 + e] = w[unsafe_offset=at + RG_WANT * a.i1]
    w[unsafe_offset=a.i2 + RX_WEIGHT * a.i3 + e] = w[unsafe_offset=at + RG_WEIGHT * a.i1]


@always_inline
def _weigh(e: Int, w: DW, a: StepArgs):
    """1 / prod 2 (x_e - x_j), i0 the extremes' arrays, i1 their number: the factors taken in turns from both ends keep the
    product in range."""
    var x = w.unsafe_offset(a.i0).unsafe_offset(RX_COSINE * a.i1)
    var stride = (a.i1 - 2) // 15 + 1
    var d = D64_ONE
    for begin in range(stride):  # the strides
        for j in range(begin, a.i1, stride):  # the other extremes
            if j != e:
                d = dmul(d, dmul(D64_TWO, dsub(x[unsafe_offset=e], x[unsafe_offset=j])))
    w[unsafe_offset=a.i0 + RX_BARY * a.i1 + e] = ddiv(D64_ONE, d)


@always_inline
def _terms(e: Int, w: DW, a: StepArgs):
    """The weights over their largest (i2) and the terms of the deviation's two sums: i0 the extremes' arrays, i1 their
    number."""
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    var v = ddiv(own[unsafe_offset=RX_BARY * a.i1], w[unsafe_offset=a.i2])
    own[unsafe_offset=RX_BARY * a.i1] = v
    own[unsafe_offset=RX_ONE * a.i1] = dmul(v, own[unsafe_offset=RX_WANT * a.i1])
    var other = ddiv(v, own[unsafe_offset=RX_WEIGHT * a.i1])
    own[unsafe_offset=RX_TWO * a.i1] = other if e % 2 == 0 else dneg(other)


@always_inline
def _level(e: Int, w: DW, a: StepArgs):
    """The polynomial's value at extreme e, the wanted one less or more the deviation: i0 the extremes' arrays, i1 their number,
    i2 and i3 the two sums, i4 the deviation's place."""
    var deviation = ddiv(w[unsafe_offset=a.i2], w[unsafe_offset=a.i3])
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    var part = ddiv(deviation if e % 2 == 0 else dneg(deviation), own[unsafe_offset=RX_WEIGHT * a.i1])
    own[unsafe_offset=RX_VALUE * a.i1] = dsub(own[unsafe_offset=RX_WANT * a.i1], part)
    if e == 0:
        w[unsafe_offset=a.i4] = deviation


@always_inline
def _lagrange(w: DW, at: Int, nz: Int, c: D64) -> D64:
    """The polynomial at the cosine c, by the barycentric form over the nz extremes at `at`."""
    var x = w.unsafe_offset(at).unsafe_offset(RX_COSINE * nz)
    var y = w.unsafe_offset(at).unsafe_offset(RX_VALUE * nz)
    var b = w.unsafe_offset(at).unsafe_offset(RX_BARY * nz)
    var num = D64_ZERO
    var den = D64_ZERO
    for i in range(nz):  # the extremes
        var d = dsub(c, x[unsafe_offset=i])
        if deq(d, D64_ZERO):
            return y[unsafe_offset=i]
        var part = ddiv(b[unsafe_offset=i], d)
        num = dadd(num, dmul(part, y[unsafe_offset=i]))
        den = dadd(den, part)
    return ddiv(num, den)


@always_inline
def _errors(e: Int, w: DW, a: StepArgs):
    """The weighted error at grid point e: i0 the grid's arrays, i1 its length, i2 the extremes', i3 their number."""
    var own = w.unsafe_offset(a.i0).unsafe_offset(e)
    var value = _lagrange(w, a.i2, a.i3, own[unsafe_offset=RG_COSINE * a.i1])
    own[unsafe_offset=RG_ERROR * a.i1] = dmul(own[unsafe_offset=RG_WEIGHT * a.i1], dsub(own[unsafe_offset=RG_WANT * a.i1], value))


@always_inline
def _runs(e: Int, w: DW, a: StepArgs):
    """The extremes of the error in block e of the grid, a run of one sign giving its largest, the first of equal ones: i0 the
    grid's arrays, i1 its length, i4 the lists (DESIGN_BLOCK places a block), i5 their counts. A run's largest is a local
    extreme of its band or a band's end, so no point is compared with its neighbours, nor with another block's."""
    var error = w.unsafe_offset(a.i0).unsafe_offset(RG_ERROR * a.i1)
    var place = w.unsafe_offset(a.i4).unsafe_offset(DESIGN_BLOCK * e)
    var count = 0
    var above = False
    var most = D64_ZERO
    for i in range(DESIGN_BLOCK * e, min(DESIGN_BLOCK * (e + 1), a.i1)):  # one block's points
        var v = error[unsafe_offset=i]
        if deq(v, D64_ZERO):
            continue
        var size = dabs(v)
        var sign = dgt(v, D64_ZERO)
        if count == 0 or sign != above:
            count += 1
        elif not dgt(size, most):
            continue
        above = sign
        most = size
        place[unsafe_offset=count - 1] = UInt64(i)
    w[unsafe_offset=a.i5 + e] = UInt64(count)


@always_inline
def _join(e: Int, w: DW, a: StepArgs):
    """Place e of the lists of two neighbouring parts, one after the other: where the first ends and the second begins on one
    sign the larger error of the two stands for both, the first of equal ones. i0 the lists, of i4 places a part, i1 their
    counts, i2 and i3 the answers', i5 the error, i6 the number of parts."""
    var p = e // (2 * a.i4)
    var at = e - 2 * a.i4 * p
    var one = w.unsafe_offset(a.i0).unsafe_offset(2 * a.i4 * p)
    var two = one.unsafe_offset(a.i4)
    var count = _whole(w, a.i1 + 2 * p)
    var more = _whole(w, a.i1 + 2 * p + 1) if 2 * p + 1 < a.i6 else 0
    var joined = 0
    var larger = False
    if count > 0 and more > 0:
        var last = w[unsafe_offset=a.i5 + Int(one[unsafe_offset=count - 1])]
        var after = w[unsafe_offset=a.i5 + Int(two[unsafe_offset=0])]
        if dgt(last, D64_ZERO) == dgt(after, D64_ZERO):
            joined = 1
            larger = dgt(dabs(after), dabs(last))
    if at == 0:
        w[unsafe_offset=a.i3 + p] = UInt64(count + more - joined)
    if at < count:
        w[unsafe_offset=a.i2 + e] = two[unsafe_offset=0] if larger and at == count - 1 else one[unsafe_offset=at]
    elif at < count + more - joined:
        w[unsafe_offset=a.i2 + e] = two[unsafe_offset=at - count + joined]


@always_inline
def _size_at(w: DW, places: Int, error: Int, i: Int) -> D64:
    return dabs(w[unsafe_offset=error + _whole(w, places + i)])


@always_inline
def _neighbours(e: Int, w: DW, a: StepArgs):
    """The larger error of extremes e and e + 1: i0 the list, i1 the answer, i2 the error."""
    w[unsafe_offset=a.i1 + e] = dmax(_size_at(w, a.i0, a.i2, e), _size_at(w, a.i0, a.i2, e + 1))


@always_inline
def _drop_pair(e: Int, w: DW, a: StepArgs):
    """A list (i0) without the two extremes from the place that i2 holds: i1 the answer."""
    w[unsafe_offset=a.i1 + e] = w[unsafe_offset=a.i0 + e + (0 if e < _whole(w, a.i2) else 2)]


@always_inline
def _drop_end(e: Int, w: DW, a: StepArgs):
    """A list (i0) of i3 + 1 extremes without the end whose error (i2) is the smaller, the last of equal ones: i1 the
    answer."""
    var first = dlt(_size_at(w, a.i0, a.i2, 0), _size_at(w, a.i0, a.i2, a.i3))
    w[unsafe_offset=a.i1 + e] = w[unsafe_offset=a.i0 + e + (1 if first else 0)]


@always_inline
def _moved(e: Int, w: DW, a: StepArgs):
    """Extreme e of the next exchange, whether it moved (1 or 0) and its error's size: i0 the list, i1 the error, i2 the
    extremes' arrays, i3 their number."""
    var place = w[unsafe_offset=a.i0 + e]
    var own = w.unsafe_offset(a.i2).unsafe_offset(e)
    own[unsafe_offset=RX_ONE * a.i3] = D64_ONE if own[unsafe_offset=RX_PICK * a.i3] != place else D64_ZERO
    own[unsafe_offset=RX_TWO * a.i3] = dabs(w[unsafe_offset=a.i1 + Int(place)])
    own[unsafe_offset=RX_PICK * a.i3] = place


@always_inline
def _response(e: Int, w: DW, a: StepArgs):
    """The response at frequency e of i2, a frequency and its negative; 0, and the frequency 1/2 of an even length, stand alone.
    i0 the extremes' arrays, i1 their number, i3 the type, i4 the answer."""
    var f = ddiv(dfrom_int(e), dfrom_int(a.i2))
    var v = dmul(_factor(f, a.i3, a.i2 % 2 == 1), _lagrange(w, a.i0, a.i1, dcospi(dmul(D64_TWO, f))))
    w[unsafe_offset=a.i4 + e] = v if e == 0 or 2 * e == a.i2 else dmul(D64_TWO, v)


@always_inline
def _response_taps(e: Int, w: DW, a: StepArgs):
    """Tap e of i2, the inverse cosine or (i4 1) sine sum over the frequencies up to i3, ascending: i0 the response, i1 the wave
    of 2 i2 angles, i5 the answer. A tap and its mirror are one sum, so the filter is symmetric to the last bit."""
    var mirror = a.i2 - 1 - e
    # the tap's phase at frequency k / i2, in units of 1 / (2 i2) of a turn
    var turns = 2 * a.i2
    var step = (2 * min(e, mirror) - (a.i2 - 1)) % turns
    if step < 0:
        step += turns
    var s = D64_ZERO if a.i4 != 0 else w[unsafe_offset=a.i0]
    var at = 0
    for k in range(1, a.i3 + 1):  # the frequencies
        at += step
        if at >= turns:
            at -= turns
        s = dadd(s, dmul(w[unsafe_offset=a.i0 + k], w[unsafe_offset=a.i1 + 2 * at + a.i4]))
    if a.i4 != 0 and e > mirror:
        s = dneg(s)
    w[unsafe_offset=a.i5 + e] = dcanon(ddiv(s, dfrom_int(a.i2)))


# ---------------------------------------------------------------- one step's element


@always_inline
def design_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL (module note)."""
    comptime if CELL == DC_WAVE:
        _wave(e, w, a)
    elif CELL == DC_STAGE:
        _stage(e, w, a)
    elif CELL == DC_CHIRP_IN:
        _chirp_in(e, w, a)
    elif CELL == DC_CHIRP_FILTER:
        _chirp_filter(e, w, a)
    elif CELL == DC_PRODUCT:
        _product(e, w, a)
    elif CELL == DC_CHIRP_OUT:
        _chirp_out(e, w, a)
    elif CELL >= DC_SUM and CELL <= DC_LEAST_POSITIVE:
        _fold[CELL](e, w, a)
    elif CELL == DC_WHERE_LEAST:
        _where_least(e, w, a)
    elif CELL == DC_LOAD:
        _load(e, w, a)
    elif CELL == DC_SIZE:
        _size(e, w, a)
    elif CELL == DC_RIPPLES:
        _ripples(e, w, a)
    elif CELL == DC_LIFT:
        _lift(e, w, a)
    elif CELL == DC_LOG:
        _log(e, w, a)
    elif CELL == DC_CAUSAL:
        _causal(e, w, a)
    elif CELL == DC_EXP:
        _exp(e, w, a)
    elif CELL == DC_REAL:
        _real(e, w, a)
    elif CELL == DC_MESH:
        _mesh(e, w, a)
    elif CELL == DC_SPECTRUM:
        _spectrum(e, w, a)
    elif CELL == DC_TAPS:
        _taps(e, w, a)
    elif CELL == DC_MOMENTS:
        _moments(e, w, a)
    elif CELL == DC_EQUATIONS:
        _equations(e, w, a)
    elif CELL == DC_CHOLESKY:
        _cholesky(e, w, a)
    elif CELL == DC_BACK:
        _back(e, w, a)
    elif CELL == DC_SYMMETRIC:
        _symmetric(e, w, a)
    elif CELL == DC_GRID:
        _grid(e, w, a)
    elif CELL == DC_PICKS:
        # i0 the answer, i1 the grid's length, i2 the cosines: the first extremes, evenly over the grid
        w[unsafe_offset=a.i0 + e] = UInt64((e * (a.i1 - 1)) // a.i2)
    elif CELL == DC_GATHER:
        _gather(e, w, a)
    elif CELL == DC_WEIGH:
        _weigh(e, w, a)
    elif CELL == DC_TERMS:
        _terms(e, w, a)
    elif CELL == DC_LEVEL:
        _level(e, w, a)
    elif CELL == DC_ERRORS:
        _errors(e, w, a)
    elif CELL == DC_RUNS:
        _runs(e, w, a)
    elif CELL == DC_JOIN:
        _join(e, w, a)
    elif CELL == DC_NEIGHBOURS:
        _neighbours(e, w, a)
    elif CELL == DC_DROP_PAIR:
        _drop_pair(e, w, a)
    elif CELL == DC_DROP_END:
        _drop_end(e, w, a)
    elif CELL == DC_MOVED:
        _moved(e, w, a)
    elif CELL == DC_RESPONSE:
        _response(e, w, a)
    elif CELL == DC_RESPONSE_TAPS:
        _response_taps(e, w, a)
    elif CELL == DC_COPY:
        w[unsafe_offset=a.i1 + e] = w[unsafe_offset=a.i0 + e]
    elif CELL == DC_TWO:
        # one cell: the words at i0 and i1 side by side at i2
        w[unsafe_offset=a.i2] = w[unsafe_offset=a.i0]
        w[unsafe_offset=a.i2 + 1] = w[unsafe_offset=a.i1]
    elif CELL == DC_NORM_START:
        _norm_start(e, w, a)
    elif CELL == DC_NORM_IMAGE:
        _norm_image(e, w, a)
    elif CELL == DC_NORM_STEP:
        _norm_step(e, w, a)
    else:  # DC_NORM_TURN
        _norm_turn(e, w, a)
