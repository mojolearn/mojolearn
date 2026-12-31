# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SHORT-TIME TRANSFORM'S WINDOW, ONE BODY FOR THE HOST AND THE DEVICE (lane w1281, 2026-12-31; the dual windows' sums lane w804,
2026-12-23, moved here from signal/more_cells.mojo): the steps signal/dual_window.mojo makes a window's facts and the windows that
undo it of, over one run of float64 words (signal/design_run.mojo `DesignRun`, which runs `window_cell[CELL]` for element e on the
host's cores or on one GPU thread each). A window is pairs of words.

  WC_LOOK, WC_LOOKED   what the host decides by (WF_*), of a run of WINDOW_RUN samples; of the whole window, from its runs
  WC_ONES              a window of ones
  WC_POWER, WC_CROSS   the samples a whole number of steps apart added up: their squared sizes, or against another window
  WC_COMBS             whether every such sum is large enough for the window to have an inverse
  WC_ROOT              a word's square root
  WC_DUAL, WC_CLOSEST  one sample of the canonical dual window, and of the dual window closest to another one
  WC_ABOVE, WC_BELOW   the two sums of that window's best factor over one run of samples; WC_FACTOR the factor

Every product is pinned and every sum runs with its index ascending, the runs' sums in order. Nothing here allocates, launches or
keeps state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dge, dgt, dmax, dmul, dsqrt, dsub
from signal.design_cells import StepArgs
from signal.design_words import CW, DW, cw_abs, cw_abs2, cw_add, cw_conj, cw_div, cw_get, cw_mul, cw_set, cw_sub

comptime WC_FIRST = 320
comptime WC_LOOK = 320
comptime WC_LOOKED = 321
comptime WC_ONES = 322
comptime WC_POWER = 323
comptime WC_CROSS = 324
comptime WC_COMBS = 325
comptime WC_ROOT = 326
comptime WC_DUAL = 327
comptime WC_CLOSEST = 328
comptime WC_ABOVE = 329
comptime WC_BELOW = 330
comptime WC_FACTOR = 331

#: the samples one element of WC_LOOK, WC_ABOVE or WC_BELOW reads
comptime WINDOW_RUN = 256

#: the words of WC_LOOK and WC_LOOKED: 1 where every number is finite; the first sample that is not 0 (the window's length where all
#: are) and the one after the last (0); the sums of the real parts, of the imaginary parts and of the squared sizes; the largest of
#: these
comptime WF_FINITE = 0
comptime WF_FIRST = 1
comptime WF_LAST = 2
comptime WF_RE = 3
comptime WF_IM = 4
comptime WF_POWER = 5
comptime WF_MOST = 6
comptime WF_WORDS = 7


@always_inline
def _look(e: Int, w: DW, a: StepArgs):
    """WC_LOOK: i0 the window, i1 its samples, i2 the runs' words."""
    var finite = UInt64(1)
    var first = a.i1
    var last = 0
    var sum = CW(D64_ZERO, D64_ZERO)
    var power = D64_ZERO
    var most = D64_ZERO
    for i in range(e * WINDOW_RUN, min((e + 1) * WINDOW_RUN, a.i1)):  # the run's samples, ascending
        var v = cw_get(w.unsafe_offset(a.i0), i)
        if not (deq(dsub(v.re, v.re), D64_ZERO) and deq(dsub(v.im, v.im), D64_ZERO)):
            finite = 0
        if not (deq(v.re, D64_ZERO) and deq(v.im, D64_ZERO)):
            first = min(first, i)
            last = i + 1
        var size = cw_abs2(v)
        sum = cw_add(sum, v)
        power = dadd(power, size)
        most = dmax(most, size)
    var at = a.i2 + WF_WORDS * e
    w[unsafe_offset=at + WF_FINITE] = finite
    w[unsafe_offset=at + WF_FIRST] = UInt64(first)
    w[unsafe_offset=at + WF_LAST] = UInt64(last)
    w[unsafe_offset=at + WF_RE] = sum.re
    w[unsafe_offset=at + WF_IM] = sum.im
    w[unsafe_offset=at + WF_POWER] = power
    w[unsafe_offset=at + WF_MOST] = most


@always_inline
def _looked(w: DW, a: StepArgs):
    """WC_LOOKED: i0 the runs' words, i1 of them, i2 the window's."""
    for k in range(WF_WORDS):  # the first run's words
        w[unsafe_offset=a.i2 + k] = w[unsafe_offset=a.i0 + k]
    for r in range(1, a.i1):  # the runs, in order
        var at = a.i0 + WF_WORDS * r
        w[unsafe_offset=a.i2 + WF_FINITE] = min(w[unsafe_offset=a.i2 + WF_FINITE], w[unsafe_offset=at + WF_FINITE])
        w[unsafe_offset=a.i2 + WF_FIRST] = min(w[unsafe_offset=a.i2 + WF_FIRST], w[unsafe_offset=at + WF_FIRST])
        w[unsafe_offset=a.i2 + WF_LAST] = max(w[unsafe_offset=a.i2 + WF_LAST], w[unsafe_offset=at + WF_LAST])
        for k in range(WF_RE, WF_MOST):  # the sums
            w[unsafe_offset=a.i2 + k] = dadd(w[unsafe_offset=a.i2 + k], w[unsafe_offset=at + k])
        w[unsafe_offset=a.i2 + WF_MOST] = dmax(w[unsafe_offset=a.i2 + WF_MOST], w[unsafe_offset=at + WF_MOST])


@always_inline
def _comb[CROSS: Bool](e: Int, w: DW, a: StepArgs) -> CW:
    """The sum over the samples e, e + i2, .. of the i1 at i0 of the window's squared size, or (CROSS) of its conjugate times the
    window's at i3."""
    var total = CW(D64_ZERO, D64_ZERO)
    var i = e
    while i < a.i1:  # the samples a whole number of steps apart, ascending
        var v = cw_get(w.unsafe_offset(a.i0), i)
        comptime if CROSS:
            total = cw_add(total, cw_mul(cw_conj(v), cw_get(w.unsafe_offset(a.i3), i)))
        else:
            total = CW(dadd(total.re, cw_abs2(v)), D64_ZERO)
        i += a.i2
    return total


@always_inline
def _dual_at(i: Int, w: DW, a: StepArgs) -> CW:
    """Sample i of the canonical dual window: the window at i0 over its comb's power (i2 words at i4)."""
    var v = cw_get(w.unsafe_offset(a.i0), i)
    var power = w[unsafe_offset=a.i4 + i % a.i2]
    return CW(ddiv(v.re, power), ddiv(v.im, power))


@always_inline
def _dual_part(i: Int, w: DW, a: StepArgs) -> CW:
    """Sample i of the second window's part that is a dual window's: the dual times the comb's cross sum (i2 pairs at i5)."""
    return cw_mul(_dual_at(i, w, a), cw_get(w.unsafe_offset(a.i5), i % a.i2))


@always_inline
def _dual_run[BELOW: Bool](e: Int, w: DW, a: StepArgs) -> CW:
    """Over the samples of run e: the sum of the part's conjugate times the dual, or (BELOW) of the part's squared size."""
    var total = CW(D64_ZERO, D64_ZERO)
    for i in range(e * WINDOW_RUN, min((e + 1) * WINDOW_RUN, a.i1)):  # the run's samples, ascending
        var part = _dual_part(i, w, a)
        comptime if BELOW:
            total = CW(dadd(total.re, cw_abs2(part)), D64_ZERO)
        else:
            total = cw_add(total, cw_mul(cw_conj(part), _dual_at(i, w, a)))
    return total


@always_inline
def _factor(w: DW, a: StepArgs):
    """WC_FACTOR: i0 the runs' sums of WC_ABOVE, i1 of them, i2 those of WC_BELOW, i3 the factor (a pair), i4 a word: 1 where the sums
    are large enough for it; d0 the least of the second."""
    var above = CW(D64_ZERO, D64_ZERO)
    var below = D64_ZERO
    for r in range(a.i1):  # the runs, in order
        above = cw_add(above, cw_get(w.unsafe_offset(a.i0), r))
        below = dadd(below, w[unsafe_offset=a.i2 + r])
    w[unsafe_offset=a.i4] = UInt64(1 if dgt(cw_abs(above), D64_ZERO) and dgt(below, a.d0) else 0)
    cw_set(w.unsafe_offset(a.i3), 0, cw_div(above, CW(below, D64_ZERO)))


@always_inline
def _combs(w: DW, a: StepArgs):
    """WC_COMBS: whether each of the i1 powers at i0 is large enough (1), at i2: not 0 and at least d0 times the largest of them, or
    (i3) a root above d1."""
    var most = D64_ZERO
    for i in range(a.i1):  # the step's places
        most = dmax(most, w[unsafe_offset=a.i0 + i])
    var least = dmul(a.d0, most)
    var enough = UInt64(1)
    for i in range(a.i1):  # the step's places
        var power = w[unsafe_offset=a.i0 + i]
        if a.i3 != 0:
            if not dgt(dsqrt(power), a.d1):
                enough = 0
        elif not dge(power, least) or deq(power, D64_ZERO):
            enough = 0
    w[unsafe_offset=a.i2] = enough


@always_inline
def window_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL (module note)."""
    comptime if CELL == WC_LOOK:
        _look(e, w, a)
    elif CELL == WC_LOOKED:
        _looked(w, a)
    elif CELL == WC_ONES:
        cw_set(w.unsafe_offset(a.i0), e, CW(D64_ONE, D64_ZERO))
    elif CELL == WC_POWER:
        w[unsafe_offset=a.i4 + e] = _comb[False](e, w, a).re
    elif CELL == WC_CROSS:
        cw_set(w.unsafe_offset(a.i5), e, _comb[True](e, w, a))
    elif CELL == WC_COMBS:
        _combs(w, a)
    elif CELL == WC_ROOT:
        # i0 the words, i1 where
        w[unsafe_offset=a.i1 + e] = dsqrt(w[unsafe_offset=a.i0 + e])
    elif CELL == WC_DUAL:
        cw_set(w.unsafe_offset(a.i6), e, _dual_at(e, w, a))
    elif CELL == WC_ABOVE:
        cw_set(w.unsafe_offset(a.i6), e, _dual_run[False](e, w, a))
    elif CELL == WC_BELOW:
        w[unsafe_offset=a.i6 + e] = _dual_run[True](e, w, a).re
    elif CELL == WC_FACTOR:
        _factor(w, a)
    else:
        comptime assert CELL == WC_CLOSEST, "signal/window_cells.mojo: no such step"
        # i7: the factor of the second window
        var away = cw_sub(cw_get(w.unsafe_offset(a.i3), e), _dual_part(e, w, a))
        cw_set(w.unsafe_offset(a.i6), e, cw_add(_dual_at(e, w, a), cw_mul(cw_get(w.unsafe_offset(a.i7), 0), away)))
