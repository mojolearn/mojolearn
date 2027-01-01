# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SOLUTION SO FAR AS A FUNCTION OF THE TIME: the interpolant of a step the history buffer holds, its derivative in the time, and
its transpose, which the gradient needs.

A step from (t, y) of length h with the slopes K_s has the interpolant y(t + x h) = y + h sum_s w_s(x) K_s: each pair's own dense output
(core/rk_tableau.mojo holds its numbers), written by the weights w_s of the slopes. pkpd/ode_bodies.mojo evaluates the same
polynomials for the ordinary equations (`ode_eval`) and forms no weights: what is needed here is the weights themselves, for the
transpose (a gradient v in y(t + x h) is v in y and h w_s(x) v in K_s) and their derivatives w_s'(x) (y'(t + x h) = sum_s w_s'(x) K_s).
So this module evaluates by the weights throughout, and the native check sets it beside `ode_eval`.

  RK45, RK23   w_s is row s of P at (x, x^2, ..)
  DOP853       its interpolant is nested in x and 1 - x over seven rows made of the state's difference and the slopes; with c_0 = x,
               c_1 = x (1 - x), c_2 = x c_1, c_3 = c_1^2, c_4 = x c_3, c_5 = c_1 c_3, c_6 = x c_5, B the step's own weights and D the four
               rows of its table: w_s = B_s (c_0 - c_1 + 2 c_2) + sum_r c_(3+r) D_rs, and c_1 - c_2 more for s = 0, c_2 less for s = 12

One thread; the caller's words only; no allocation."""
from core.rk_tableau import rk45_p
from dde.words import DP_AT_ROWS, DP_N, DP_ROW, R_H, R_START, dd_row_state, dp
from pkpd.bodies import FPtr, IPtr, pk_a, pk_fma, pk_m, pk_q, pk_s
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK45
from pkpd.ode_bodies import ode_rk_rows, ode_rk_stages, ode_tab_dense


@always_inline
def _power_row[M: Int](prm: FPtr, at: Int, s: Int, q: Int) -> Float32:
    """P[s, q] of RK45 or RK23."""
    comptime if M == PK_METHOD_RK45:
        return rk45_p(s, q)
    else:
        return prm[unsafe_offset=at + 3 * s + q]


@always_inline
def dd_weights[M: Int, SLOPE: Bool](prm: FPtr, tab: Int, x: Float32, dst: FPtr):
    """w_s(x), or with SLOPE w_s'(x), of every row of slopes; `tab`: the pair's words in the float block."""
    comptime ROWS = ode_rk_rows(M)
    comptime if M == PK_METHOD_DOP853:
        var x1 = pk_s(Float32(1), x)
        var both = pk_m(x, x1)
        var c0 = x
        var c1 = both
        var c2 = pk_m(x, both)
        var c3 = pk_m(both, both)
        var c4 = pk_m(x, c3)
        var c5 = pk_m(both, c3)
        var c6 = pk_m(x, c5)
        comptime if SLOPE:
            var turn = pk_fma(Float32(-2), x, Float32(1))
            c4 = pk_m(pk_m(x, both), pk_fma(Float32(-5), x, Float32(3)))
            c5 = pk_m(pk_m(Float32(3), c3), turn)
            c6 = pk_m(pk_m(x, c3), pk_fma(Float32(-7), x, Float32(4)))
            c3 = pk_m(pk_m(Float32(2), both), turn)
            c2 = pk_m(x, pk_fma(Float32(-3), x, Float32(2)))
            c1 = turn
            c0 = Float32(1)
        var step = pk_fma(Float32(2), c2, pk_s(c0, c1))
        var d_at = tab + ode_tab_dense(M, ROWS)
        var b_at = tab + ode_rk_stages(M) * ROWS
        for s in range(ROWS):
            var w = pk_m(prm[unsafe_offset=b_at + s], step)
            w = pk_fma(c3, prm[unsafe_offset=d_at + s], w)
            w = pk_fma(c4, prm[unsafe_offset=d_at + ROWS + s], w)
            w = pk_fma(c5, prm[unsafe_offset=d_at + 2 * ROWS + s], w)
            w = pk_fma(c6, prm[unsafe_offset=d_at + 3 * ROWS + s], w)
            dst[unsafe_offset=s] = w
        dst[unsafe_offset=0] = pk_a(dst[unsafe_offset=0], pk_s(c1, c2))
        dst[unsafe_offset=ode_rk_stages(M)] = pk_s(dst[unsafe_offset=ode_rk_stages(M)], c2)
    else:
        comptime POWERS = 4 if M == PK_METHOD_RK45 else 3
        var at = tab + ode_tab_dense(M, ROWS)
        var p1 = x
        var p2 = pk_m(x, x)
        var p3 = pk_m(p2, x)
        var p4 = pk_m(p3, x)
        comptime if SLOPE:
            p4 = pk_m(Float32(4), p3)
            p3 = pk_m(Float32(3), p2)
            p2 = pk_m(Float32(2), x)
            p1 = Float32(1)
        for s in range(ROWS):
            var w = pk_m(_power_row[M](prm, at, s, 0), p1)
            w = pk_fma(_power_row[M](prm, at, s, 1), p2, w)
            w = pk_fma(_power_row[M](prm, at, s, 2), p3, w)
            comptime if POWERS == 4:
                w = pk_fma(_power_row[M](prm, at, s, 3), p4, w)
            dst[unsafe_offset=s] = w


@always_inline
def dd_row_at(spec: IPtr, row: Int) -> Int:
    """Row `row` of the history buffer in the workspace."""
    return dp(spec, DP_AT_ROWS) + row * dp(spec, DP_ROW)


@always_inline
def dd_find[SIDED: Bool = False](spec: IPtr, ws: FPtr, rows: Int, s: Float32, left: Bool = False) -> Int:
    """The row whose step holds the time s, of `rows` >= 1: the last one that starts at s or before; the first where none does. SIDED and
    `left` (a call with resets): the last one that starts before s, whose end is the state before a reset at s."""
    var low = 0
    var high = rows - 1
    while low < high:
        var middle = (low + high + 1) // 2
        var start = ws[unsafe_offset=dd_row_at(spec, middle) + R_START]
        var before = start <= s
        comptime if SIDED:
            before = before and not (left and start == s)
        if before:
            low = middle
        else:
            high = middle - 1
    return low


@always_inline
def dd_place(ws: FPtr, row: Int, s: Float32) -> Float32:
    """x of the time s in the step at ws[row ..]."""
    return pk_q(pk_s(s, ws[unsafe_offset=row + R_START]), ws[unsafe_offset=row + R_H])


@always_inline
def dd_eval[M: Int](prm: FPtr, tab: Int, spec: IPtr, ws: FPtr, row: Int, s: Float32, weights: FPtr, dst: FPtr):
    """The state at the time s by the step at ws[row ..], n words at dst; `weights`: words for the weights."""
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var y = row + dd_row_state(spec)
    var h = ws[unsafe_offset=row + R_H]
    dd_weights[M, False](prm, tab, dd_place(ws, row, s), weights)
    for i in range(n):
        var acc = Float32(0)
        for r in range(ROWS):
            acc = pk_fma(ws[unsafe_offset=y + n + r * n + i], weights[unsafe_offset=r], acc)
        dst[unsafe_offset=i] = pk_fma(h, acc, ws[unsafe_offset=y + i])


@always_inline
def dd_along[M: Int](prm: FPtr, tab: Int, spec: IPtr, ws: FPtr, row: Int, s: Float32, weights: FPtr, v: FPtr) -> Float32:
    """v . y'(s) by the same step."""
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var slopes = row + dd_row_state(spec) + n
    dd_weights[M, True](prm, tab, dd_place(ws, row, s), weights)
    var total = Float32(0)
    for i in range(n):
        var acc = Float32(0)
        for r in range(ROWS):
            acc = pk_fma(ws[unsafe_offset=slopes + r * n + i], weights[unsafe_offset=r], acc)
        total = pk_fma(v[unsafe_offset=i], acc, total)
    return total


@always_inline
def dd_spread[M: Int, MADE: Bool = False](prm: FPtr, tab: Int, spec: IPtr, ws: FPtr, row: Int, s: Float32, weights: FPtr, v: FPtr):
    """`dd_eval` transposed: the gradient v in the state at s added to the row's gradients in its state and its slopes. MADE: that
    `dd_eval` left its weights there."""
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var bars = row + dd_row_state(spec) + (1 + ROWS) * n
    var h = ws[unsafe_offset=row + R_H]
    comptime if not MADE:
        dd_weights[M, False](prm, tab, dd_place(ws, row, s), weights)
    for i in range(n):
        ws[unsafe_offset=bars + i] = pk_a(ws[unsafe_offset=bars + i], v[unsafe_offset=i])
    for r in range(ROWS):
        var w = pk_m(h, weights[unsafe_offset=r])
        for i in range(n):
            var cell = bars + n + r * n + i
            ws[unsafe_offset=cell] = pk_fma(w, v[unsafe_offset=i], ws[unsafe_offset=cell])
