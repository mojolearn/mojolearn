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

Everything here is over the word W of the integration (lane S10b; pkpd/width_steps.mojo), float32 or a binary64 in 64 bits; what the gradient
alone reads (`dd_along`, `dd_spread`) too (lane w1464).

One thread; the caller's words only; no allocation."""
from core.rk_tableau import rk45_p
from core.width_words import ueq, ule
from dde.words import DP_AT_ROWS, DP_N, DP_ROW, R_H, R_START, dd_row_state, dp
from pkpd.bodies import IPtr
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK45
from pkpd.ode_bodies import ode_rk_rows, ode_rk_stages, ode_tab_dense
from pkpd.width_steps import WPtr, oa, ofma, om, onum, oq, os


@always_inline
def _power_row[M: Int, W: DType](prm: WPtr[W], at: Int, s: Int, q: Int) -> Scalar[W]:
    """P[s, q] of RK45 or RK23."""
    comptime if M == PK_METHOD_RK45:
        return rk45_p[W](s, q)
    else:
        return prm[unsafe_offset=at + 3 * s + q]


@always_inline
def dd_weights[W: DType, //, M: Int, SLOPE: Bool](prm: WPtr[W], tab: Int, x: Scalar[W], dst: WPtr[W]):
    """w_s(x), or with SLOPE w_s'(x), of every row of slopes; `tab`: the pair's words in the float block."""
    comptime ROWS = ode_rk_rows(M)
    comptime if M == PK_METHOD_DOP853:
        var x1 = os(onum[W, 1.0](), x)
        var both = om(x, x1)
        var c0 = x
        var c1 = both
        var c2 = om(x, both)
        var c3 = om(both, both)
        var c4 = om(x, c3)
        var c5 = om(both, c3)
        var c6 = om(x, c5)
        comptime if SLOPE:
            var turn = ofma(onum[W, -2.0](), x, onum[W, 1.0]())
            c4 = om(om(x, both), ofma(onum[W, -5.0](), x, onum[W, 3.0]()))
            c5 = om(om(onum[W, 3.0](), c3), turn)
            c6 = om(om(x, c3), ofma(onum[W, -7.0](), x, onum[W, 4.0]()))
            c3 = om(om(onum[W, 2.0](), both), turn)
            c2 = om(x, ofma(onum[W, -3.0](), x, onum[W, 2.0]()))
            c1 = turn
            c0 = onum[W, 1.0]()
        var step = ofma(onum[W, 2.0](), c2, os(c0, c1))
        var d_at = tab + ode_tab_dense(M, ROWS)
        var b_at = tab + ode_rk_stages(M) * ROWS
        for s in range(ROWS):
            var w = om(prm[unsafe_offset=b_at + s], step)
            w = ofma(c3, prm[unsafe_offset=d_at + s], w)
            w = ofma(c4, prm[unsafe_offset=d_at + ROWS + s], w)
            w = ofma(c5, prm[unsafe_offset=d_at + 2 * ROWS + s], w)
            w = ofma(c6, prm[unsafe_offset=d_at + 3 * ROWS + s], w)
            dst[unsafe_offset=s] = w
        dst[unsafe_offset=0] = oa(dst[unsafe_offset=0], os(c1, c2))
        dst[unsafe_offset=ode_rk_stages(M)] = os(dst[unsafe_offset=ode_rk_stages(M)], c2)
    else:
        comptime POWERS = 4 if M == PK_METHOD_RK45 else 3
        var at = tab + ode_tab_dense(M, ROWS)
        var p1 = x
        var p2 = om(x, x)
        var p3 = om(p2, x)
        var p4 = om(p3, x)
        comptime if SLOPE:
            p4 = om(onum[W, 4.0](), p3)
            p3 = om(onum[W, 3.0](), p2)
            p2 = om(onum[W, 2.0](), x)
            p1 = onum[W, 1.0]()
        for s in range(ROWS):
            var w = om(_power_row[M, W](prm, at, s, 0), p1)
            w = ofma(_power_row[M, W](prm, at, s, 1), p2, w)
            w = ofma(_power_row[M, W](prm, at, s, 2), p3, w)
            comptime if POWERS == 4:
                w = ofma(_power_row[M, W](prm, at, s, 3), p4, w)
            dst[unsafe_offset=s] = w


@always_inline
def dd_row_at(spec: IPtr, row: Int) -> Int:
    """Row `row` of the history buffer in the workspace."""
    return dp(spec, DP_AT_ROWS) + row * dp(spec, DP_ROW)


@always_inline
def dd_find[W: DType, //, SIDED: Bool = False](spec: IPtr, ws: WPtr[W], rows: Int, s: Scalar[W], left: Bool = False) -> Int:
    """The row whose step holds the time s, of `rows` >= 1: the last one that starts at s or before; the first where none does. SIDED and
    `left` (a call with resets): the last one that starts before s, whose end is the state before a reset at s."""
    var low = 0
    var high = rows - 1
    while low < high:
        var middle = (low + high + 1) // 2
        var start = ws[unsafe_offset=dd_row_at(spec, middle) + R_START]
        var before = ule(start, s)
        comptime if SIDED:
            before = before and not (left and ueq(start, s))
        if before:
            low = middle
        else:
            high = middle - 1
    return low


@always_inline
def dd_place[W: DType, //](ws: WPtr[W], row: Int, s: Scalar[W]) -> Scalar[W]:
    """x of the time s in the step at ws[row ..]."""
    return oq(os(s, ws[unsafe_offset=row + R_START]), ws[unsafe_offset=row + R_H])


@always_inline
def dd_eval[W: DType, //, M: Int](prm: WPtr[W], tab: Int, spec: IPtr, ws: WPtr[W], row: Int, s: Scalar[W], weights: WPtr[W], dst: WPtr[W]):
    """The state at the time s by the step at ws[row ..], n words at dst; `weights`: words for the weights."""
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var y = row + dd_row_state(spec)
    var h = ws[unsafe_offset=row + R_H]
    dd_weights[M, False](prm, tab, dd_place(ws, row, s), weights)
    for i in range(n):
        var acc = onum[W, 0.0]()
        for r in range(ROWS):
            acc = ofma(ws[unsafe_offset=y + n + r * n + i], weights[unsafe_offset=r], acc)
        dst[unsafe_offset=i] = ofma(h, acc, ws[unsafe_offset=y + i])


@always_inline
def dd_along[W: DType, //, M: Int](prm: WPtr[W], tab: Int, spec: IPtr, ws: WPtr[W], row: Int, s: Scalar[W], weights: WPtr[W], v: WPtr[W]) -> Scalar[W]:
    """v . y'(s) by the same step."""
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var slopes = row + dd_row_state(spec) + n
    dd_weights[M, True](prm, tab, dd_place(ws, row, s), weights)
    var total = onum[W, 0.0]()
    for i in range(n):
        var acc = onum[W, 0.0]()
        for r in range(ROWS):
            acc = ofma(ws[unsafe_offset=slopes + r * n + i], weights[unsafe_offset=r], acc)
        total = ofma(v[unsafe_offset=i], acc, total)
    return total


@always_inline
def dd_spread[W: DType, //, M: Int, MADE: Bool = False](prm: WPtr[W], tab: Int, spec: IPtr, ws: WPtr[W], row: Int, s: Scalar[W], weights: WPtr[W],
                                                        v: WPtr[W]):
    """`dd_eval` transposed: the gradient v in the state at s added to the row's gradients in its state and its slopes. MADE: that
    `dd_eval` left its weights there."""
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var bars = row + dd_row_state(spec) + (1 + ROWS) * n
    var h = ws[unsafe_offset=row + R_H]
    comptime if not MADE:
        dd_weights[M, False](prm, tab, dd_place(ws, row, s), weights)
    for i in range(n):
        ws[unsafe_offset=bars + i] = oa(ws[unsafe_offset=bars + i], v[unsafe_offset=i])
    for r in range(ROWS):
        var w = om(h, weights[unsafe_offset=r])
        for i in range(n):
            var cell = bars + n + r * n + i
            ws[unsafe_offset=cell] = ofma(w, v[unsafe_offset=i], ws[unsafe_offset=cell])
