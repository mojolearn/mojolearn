# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's trapezoid, cumulative_trapezoid and simpson over sampled data (lane w530-t15, 2026-12-20), written
ONCE and called by the device kernels (signal/device/sig_device.mojo) and the host column (signal/host/sig_host.mojo).
No GPU import. Float64 WORDS (core/d64_words.mojo: the double unit on the host, NVIDIA and AMD, the correctly rounded
integer arithmetic in an Apple kernel), as SciPy answers in float64.

LINES. y is `outer` x n x `inner` words, the axis of integration in the middle (signal/sig_body.mojo's geometry). x is
absent (the spacing dx), or read at its own offset per line plus i times its stride along the axis (THE X GEOMETRY:
Int64 words [0] rank r, [1] the axis, [2 ..] y's extents, [2 + r ..] x's element strides per axis of y, 0 where x is
broadcast; a 1-D x has stride 1 along the axis and 0 elsewhere; [2 + 2 r] x's words, 0 without x; then what a rule
adds (lane w751): romb's weights, a word a level (below), or the float64 word of cumulative_simpson's `initial`).

THE TERMS of a line, t = 0 .. T - 1:
  trapezoid (T = n - 1)     core/trapezoid_body.mojo `tz_term`(d_i, y_i, y_{i-1}), i = t + 1, d_i = x_i - x_{i-1} or dx
  simpson   (T = (n-1)//2)  panel t over the samples 2t, 2t+1, 2t+2: without x, (y0 + 4 y1) + y2; with x, SciPy's
                            _basic_simpson word: (hsum / 6) ((y0 (2 - 1 / (h0 / h1)) + y1 (hsum (hsum / hprod))) +
                            y2 (2 - h0 / h1)), each quotient 0 where its divisor is 0, as SciPy's apply_where
  cumulative_simpson (T = n - 1, n >= 3; lane w751)  interval t of the parabola through samples t, t + 1, t + 2 for an
                            even t with a sample after it, else through t - 1, t, t + 1 (SciPy's h1 and h2 integrals):
                            from the end `a` of the interval that is an end of the three, b its other end, c the third:
                            (d / 3) (((5 a / 4) + 2 b) - c / 4), or with x, u = d / (d + e), v = u (d / e), d the
                            interval's width and e the other's: (d / 6) (((3 - u) a + ((3 + v) + u) b) - v c)
  romb (T = n = 2^k + 1; lane w751)  sample j times the weight of its level: 0 the two ends, l the odd multiples of
                            2^(k - l). Romberg's table is linear in the samples: the weights are its last entry's
THE SUM (one fixed order on every column): runs of INTEG_CHUNK terms, each a float-float from +0 ascending
(`tz_add`), met ascending (`tz_meet`), the answer `tz_value` (trapezoid_body.mojo). simpson then multiplies by dx / 3
without x, and for an even n adds Cartwright's correction for the last interval in SciPy's words (n = 2: the one
trapezoid 0.5 last_dx (y_1 + y_0)). cumulative_trapezoid: the running float-float of each run starts from the meet of
the runs before it (the prefix stage) and every term's answer is written (`tz_value` of the running sum).
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, dadd, dsub, dmul, ddiv, deq,
)
from core.trapezoid_body import tz_term, tz_add, tz_meet, tz_value

comptime IntegPtr = MutPointer[UInt64, MutAnyOrigin]
comptime IntegGeo = MutPointer[Int64, MutAnyOrigin]

#: Terms per run of an integral's sum (the fixed order of every column).
comptime INTEG_CHUNK = 1024
#: Words of a run record: hi, lo, flags.
comptime INTEG_REC = 3
comptime INTEG_TRAPEZOID = 0
comptime INTEG_SIMPSON = 1
comptime INTEG_CUMULATIVE_SIMPSON = 2
comptime INTEG_ROMB = 3

comptime _W_QUARTER = UInt64(0x3FD0000000000000)
comptime _W_FIVE = UInt64(0x4014000000000000)
comptime _W_THREE = UInt64(0x4008000000000000)
comptime _W_FOUR = UInt64(0x4010000000000000)
comptime _W_SIX = UInt64(0x4018000000000000)


@always_inline
def integ_terms(kind: Int, n: Int) -> Int:
    """T, the terms of a line of n samples (module note)."""
    if kind == INTEG_SIMPSON:
        return max((n - 1) // 2, 0)
    if kind == INTEG_ROMB:
        return n
    return max(n - 1, 0)


@always_inline
def integ_runs(kind: Int, n: Int) -> Int:
    """The runs of a line (at least one: an empty run sums to +0)."""
    return max((integ_terms(kind, n) + INTEG_CHUNK - 1) // INTEG_CHUNK, 1)


@always_inline
def integ_at(line: Int, i: Int, length: Int, inner: Int) -> Int:
    var o = line // inner
    var q = line - o * inner
    return (o * length + i) * inner + q


@always_inline
def integ_x_base(g: IntegGeo, line: Int, inner: Int) -> Int:
    """x's word of sample 0 of line `line` (THE X GEOMETRY): the line's index on every other axis times x's strides."""
    var r = Int(g.unsafe_load(0))
    var axis = Int(g.unsafe_load(1))
    var o = line // inner
    var rest = line - o * inner
    var off = 0
    var d = r - 1
    while d > axis:  # driver-loop: over the axes after the axis (at most 8)
        var yd = Int(g.unsafe_load(2 + d))
        off += (rest % yd) * Int(g.unsafe_load(2 + r + d))
        rest = rest // yd
        d -= 1
    rest = o
    d = axis - 1
    while d >= 0:  # driver-loop: over the axes before the axis
        var yd = Int(g.unsafe_load(2 + d))
        off += (rest % yd) * Int(g.unsafe_load(2 + r + d))
        rest = rest // yd
        d -= 1
    return off


@always_inline
def integ_x_step(g: IntegGeo) -> Int:
    var r = Int(g.unsafe_load(0))
    return Int(g.unsafe_load(2 + r + Int(g.unsafe_load(1))))


@always_inline
def _quot0(a: D64, b: D64) -> D64:
    """a / b, 0 where b == 0 (SciPy's apply_where(b != 0, ..., divide, fill_value=0.))."""
    if deq(b, D64_ZERO):
        return D64_ZERO
    return ddiv(a, b)


@always_inline
def _spacing(x: IntegPtr, has_x: Bool, dx: D64, xb: Int, xs: Int, i: Int) -> D64:
    """x_i - x_{i-1} (or dx)."""
    if not has_x:
        return dx
    return dsub(x.unsafe_load(xb + i * xs), x.unsafe_load(xb + (i - 1) * xs))


@always_inline
def integ_term(kind: Int, y: IntegPtr, x: IntegPtr, has_x: Bool, dx: D64, xb: Int, xs: Int, line: Int, n: Int,
               inner: Int, t: Int) -> D64:
    """Term t of line `line` (module note: THE TERMS; romb's is `_romb_term`)."""
    if kind == INTEG_CUMULATIVE_SIMPSON and n >= 3:
        var forward = t % 2 == 0 and t + 2 < n
        var first = t if forward else t + 1
        var second = t + 1 if forward else t
        var third = t + 2 if forward else t - 1
        var ya = y.unsafe_load(integ_at(line, first, n, inner))
        var yb = y.unsafe_load(integ_at(line, second, n, inner))
        var yc = y.unsafe_load(integ_at(line, third, n, inner))
        var d = _spacing(x, has_x, dx, xb, xs, t + 1)
        if not has_x:
            return dmul(ddiv(d, _W_THREE), dsub(dadd(ddiv(dmul(_W_FIVE, ya), _W_FOUR), dmul(D64_TWO, yb)),
                                                dmul(_W_QUARTER, yc)))
        var e = _spacing(x, True, dx, xb, xs, t + 2 if forward else t)
        var u = ddiv(d, dadd(d, e))
        var v = dmul(u, ddiv(d, e))
        var near = dmul(dsub(_W_THREE, u), ya)
        var far = dmul(dadd(dadd(_W_THREE, v), u), yb)
        return dmul(ddiv(d, _W_SIX), dsub(dadd(near, far), dmul(v, yc)))
    if kind == INTEG_TRAPEZOID or kind == INTEG_CUMULATIVE_SIMPSON:  # (two samples have no parabola: SciPy's rule)
        var i = t + 1
        return tz_term(_spacing(x, has_x, dx, xb, xs, i), y.unsafe_load(integ_at(line, i, n, inner)),
                       y.unsafe_load(integ_at(line, i - 1, n, inner)))
    var i0 = 2 * t
    var y0 = y.unsafe_load(integ_at(line, i0, n, inner))
    var y1 = y.unsafe_load(integ_at(line, i0 + 1, n, inner))
    var y2 = y.unsafe_load(integ_at(line, i0 + 2, n, inner))
    if not has_x:
        return dadd(dadd(y0, dmul(_W_FOUR, y1)), y2)
    var h0 = _spacing(x, True, dx, xb, xs, i0 + 1)
    var h1 = _spacing(x, True, dx, xb, xs, i0 + 2)
    var hsum = dadd(h0, h1)
    var hprod = dmul(h0, h1)
    var h0divh1 = _quot0(h0, h1)
    var a = dmul(y0, dsub(D64_TWO, _quot0(D64_ONE, h0divh1)))
    var b = dmul(y1, dmul(hsum, _quot0(hsum, hprod)))
    var c = dmul(y2, dsub(D64_TWO, h0divh1))
    return dmul(ddiv(hsum, _W_SIX), dadd(dadd(a, b), c))


@always_inline
def _romb_term(y: IntegPtr, g: IntegGeo, line: Int, n: Int, inner: Int, j: Int) -> D64:
    """Sample j of line `line` times the weight of its level (module note)."""
    var level = 0
    if j > 0 and j < n - 1:
        var step = n - 1
        while j % step != 0:  # small-loop(the levels: at most log2 of the samples)
            step = step // 2
            level += 1
    var weights = 3 + 2 * Int(g.unsafe_load(0))
    return dmul(g.unsafe_load(weights + level).cast[DType.uint64](), y.unsafe_load(integ_at(line, j, n, inner)))


@always_inline
def integ_run_point(kind: Int, y: IntegPtr, x: IntegPtr, has_x: Bool, dx: D64, g: IntegGeo, rec: IntegPtr,
                    line: Int, c: Int, runs: Int, n: Int, inner: Int):
    """Run c of line `line`: its terms' float-float sum and flags into rec[INTEG_REC (line runs + c) ..]."""
    var xb = integ_x_base(g, line, inner) if has_x else 0
    var xs = integ_x_step(g) if has_x else 0
    var hi = D64_ZERO
    var lo = D64_ZERO
    var flags = 0
    var t_end = min(integ_terms(kind, n), (c + 1) * INTEG_CHUNK)
    for t in range(c * INTEG_CHUNK, t_end):  # the run's terms, ascending (one fixed order)
        if kind == INTEG_ROMB:
            flags |= tz_add(_romb_term(y, g, line, n, inner, t), hi, lo)
        else:
            flags |= tz_add(integ_term(kind, y, x, has_x, dx, xb, xs, line, n, inner, t), hi, lo)
    var at = INTEG_REC * (line * runs + c)
    rec.unsafe_store(at, hi)
    rec.unsafe_store(at + 1, lo)
    rec.unsafe_store(at + 2, UInt64(flags))


@always_inline
def _simpson_finish(s: D64, y: IntegPtr, x: IntegPtr, has_x: Bool, dx: D64, xb: Int, xs: Int, line: Int, n: Int,
                    inner: Int) -> D64:
    """simpson's answer from the panels' sum s (module note)."""
    var result = s if has_x else dmul(ddiv(dx, _W_THREE), s)
    if n % 2 != 0:
        return result
    var y1 = y.unsafe_load(integ_at(line, n - 1, n, inner))
    var y2 = y.unsafe_load(integ_at(line, n - 2, n, inner))
    if n == 2:
        var last = _spacing(x, has_x, dx, xb, xs, 1)
        return dadd(D64_ZERO, dmul(dmul(UInt64(0x3FE0000000000000), last), dadd(y1, y2)))
    var y3 = y.unsafe_load(integ_at(line, n - 3, n, inner))
    var h0 = _spacing(x, has_x, dx, xb, xs, n - 2)
    var h1 = _spacing(x, has_x, dx, xb, xs, n - 1)
    var h1sq = dmul(h1, h1)
    var three_h0h1 = dmul(dmul(_W_THREE, h0), h1)
    var alpha = _quot0(dadd(dmul(D64_TWO, h1sq), three_h0h1), dmul(_W_SIX, dadd(h1, h0)))
    var beta = _quot0(dadd(h1sq, three_h0h1), dmul(_W_SIX, h0))
    var eta = _quot0(dmul(D64_ONE, dmul(h1sq, h1)), dmul(dmul(_W_SIX, h0), dadd(h0, h1)))
    # SciPy: result += alpha y[-1] + beta y[-2] - eta y[-3], then result += val with val = 0.0 (a -0 becomes +0)
    return dadd(dadd(result, dsub(dadd(dmul(alpha, y1), dmul(beta, y2)), dmul(eta, y3))), D64_ZERO)


@always_inline
def integ_final_point(kind: Int, y: IntegPtr, x: IntegPtr, has_x: Bool, dx: D64, g: IntegGeo, rec: IntegPtr,
                      dst: IntegPtr, line: Int, runs: Int, n: Int, inner: Int):
    """Line `line`'s integral: its runs met ascending, the answer (simpson: finished) into dst[line]."""
    var hi = D64_ZERO
    var lo = D64_ZERO
    var flags = 0
    for c in range(runs):  # the runs, ascending
        var at = INTEG_REC * (line * runs + c)
        flags |= Int(rec.unsafe_load(at + 2))
        flags |= tz_meet(hi, lo, rec.unsafe_load(at), rec.unsafe_load(at + 1))
    var v = tz_value(hi, lo, flags)
    if kind == INTEG_SIMPSON:
        var xb = integ_x_base(g, line, inner) if has_x else 0
        var xs = integ_x_step(g) if has_x else 0
        v = _simpson_finish(v, y, x, has_x, dx, xb, xs, line, n, inner)
    elif kind == INTEG_ROMB:
        v = dmul(dx, v)
    dst.unsafe_store(line, v)


@always_inline
def integ_prefix_point(rec: IntegPtr, pre: IntegPtr, line: Int, runs: Int):
    """cumulative_trapezoid's prefix stage, line `line`: pre[run c] = the meet of runs 0 .. c - 1 (from +0)."""
    var hi = D64_ZERO
    var lo = D64_ZERO
    var flags = 0
    for c in range(runs):  # the runs, ascending
        var at = INTEG_REC * (line * runs + c)
        pre.unsafe_store(at, hi)
        pre.unsafe_store(at + 1, lo)
        pre.unsafe_store(at + 2, UInt64(flags))
        flags |= Int(rec.unsafe_load(at + 2))
        flags |= tz_meet(hi, lo, rec.unsafe_load(at), rec.unsafe_load(at + 1))


@always_inline
def integ_cumulative_point(kind: Int, y: IntegPtr, x: IntegPtr, has_x: Bool, dx: D64, g: IntegGeo, pre: IntegPtr,
                           dst: IntegPtr, line: Int, c: Int, runs: Int, n: Int, inner: Int, initial: Bool):
    """cumulative_trapezoid or cumulative_simpson, run c of line `line`: from the prefix of the runs before it, each
    term added and its running answer written (output length n - 1, or n with `initial`, whose word 0 is +0;
    cumulative_simpson's is the number given, which every answer then has added)."""
    var xb = integ_x_base(g, line, inner) if has_x else 0
    var xs = integ_x_step(g) if has_x else 0
    var at = INTEG_REC * (line * runs + c)
    var hi = pre.unsafe_load(at)
    var lo = pre.unsafe_load(at + 1)
    var flags = Int(pre.unsafe_load(at + 2))
    var off = 1 if initial else 0
    var m = n - 1 + off
    var start = D64_ZERO
    var shifted = kind == INTEG_CUMULATIVE_SIMPSON and initial
    if shifted:
        start = g.unsafe_load(3 + 2 * Int(g.unsafe_load(0))).cast[DType.uint64]()
    if initial and c == 0:
        dst.unsafe_store(integ_at(line, 0, m, inner), start)
    var t_end = min(integ_terms(kind, n), (c + 1) * INTEG_CHUNK)
    for t in range(c * INTEG_CHUNK, t_end):  # the run's terms, ascending
        flags |= tz_add(integ_term(kind, y, x, has_x, dx, xb, xs, line, n, inner, t), hi, lo)
        var v = tz_value(hi, lo, flags)
        dst.unsafe_store(integ_at(line, t + off, m, inner), dadd(v, start) if shifted else v)
