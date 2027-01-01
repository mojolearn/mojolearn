# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE INTERPOLANTS OF AN INTEGRATION'S STEPS (lane w813, 2026-12-24; scipy/integrate/_ivp/common.py OdeSolution and the
solvers' DenseOutput): what solve_ivp(dense_output=True) keeps of every step while it integrates, and their values at any
times afterwards, without the function.

A STEP'S ROW, DS_HEAD words and then 1 + ds_rows(M) rows of n words, c_0 first, those a step does not use 0:
  DS_KIND  DS_POWERS    y(t) = sum_j c_j x^j, x = (t - DS_FROM) / DS_H: RK45, RK23 and Radau from the step's start (Q of
                        RkDenseOutput times h, in powers), LSODA from its end (the Nordsieck history)
           DS_TURNS     DOP853's: c_0 + x (c_1 + (1 - x) (c_2 + x (c_3 + ..)))
           DS_NEWTON    BDF's: the backward differences over t_n, t_n - h, ..
  DS_OLD, DS_T          the step's two ends
  DS_ROWS               the rows in use after c_0
  DS_NEXT               1: a time that ends a step is the next step's (SciPy's alt_segment, of BDF and LSODA)
  DS_MOST               ds_rows of the method: n is what is left of a row over 1 + DS_MOST
Times are those since t0 along the integration, as the solver keeps them.

`ds_keep` writes a row in the thread of its state, `dense_unit` answers one time a thread: the step by a binary search of
the ends (SciPy's searchsorted; before the first and past the last step their polynomials go on), then its polynomial. The
same words on every column. No allocation, no state.

THE WORD W of a row is its integration's (lane S10b): float32, or a binary64 in 64 bits (pkpd/width_steps.mojo), the head's
counts as numbers of that word. Both functions take it."""
from core.width_words import ueq, ugt
from optimize.linalg_body import PI
from optimize.lsoda_body import lsoda_step_rows
from optimize.words import IVP_METHOD_LSODA
from pkpd.bodies import FPtr
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_DOP853, PK_METHOD_RADAU, PK_METHOD_RK23, PK_METHOD_RK45
from pkpd.ode_bodies import OdeState, PkOde, ode_tab_dense
from pkpd.width_steps import WPtr, oa, ocount, ofma, oint, om, oq, os
from core.rk_tableau import rk45_p as _dp_p  # lane w883: the tableaus' one home

comptime DS_KIND = 0
comptime DS_OLD = 1
comptime DS_T = 2
comptime DS_FROM = 3
comptime DS_H = 4
comptime DS_ROWS = 5
comptime DS_NEXT = 6
comptime DS_MOST = 7
comptime DS_HEAD = 8

comptime DS_POWERS = 0
comptime DS_TURNS = 1
comptime DS_NEWTON = 2

# the ints of an evaluation; its floats: the rows, then the times
comptime DQ_N = 0
comptime DQ_STEPS = 1
comptime DQ_WIDTH = 2
comptime DQ_COUNT = 3
comptime DQ_LEN = 4


@always_inline
def ds_rows(method: Int) -> Int:
    """The most rows after c_0."""
    if method == PK_METHOD_RK45:
        return 4
    if method == PK_METHOD_BDF:
        return 5
    if method == PK_METHOD_DOP853:
        return 7
    if method == IVP_METHOD_LSODA:
        return 12
    return 3


@always_inline
def ds_words(method: Int, n: Int) -> Int:
    return DS_HEAD + (1 + ds_rows(method)) * n


def ds_keep[M: Int, W: DType = DType.float32](o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, moved: Bool, tl: Scalar[W], y_at: Int,
                                              row: WPtr[W]):
    """The interpolant of the step that has just ended at tl, into `row`; `moved` False: no step (t0 = tf, or the state a reset
    left: lane S5), y itself."""
    var n = o.n
    var c = row.unsafe_offset(DS_HEAD)
    for k in range(ds_words(M, n)):
        row[unsafe_offset=k] = Scalar[W](0)
    row[unsafe_offset=DS_OLD] = o.t_old if moved else tl
    row[unsafe_offset=DS_T] = tl
    row[unsafe_offset=DS_H] = oint[W](1)
    row[unsafe_offset=DS_MOST] = oint[W](ds_rows(M))
    comptime if M == IVP_METHOD_LSODA or M == PK_METHOD_BDF:  # (of a row without a step too: the first row's word is every row's)
        row[unsafe_offset=DS_NEXT] = oint[W](1)
    if not moved:
        for i in range(n):
            c[unsafe_offset=i] = ws[unsafe_offset=y_at + i]
        return
    row[unsafe_offset=DS_FROM] = o.t_old
    row[unsafe_offset=DS_H] = o.h_prev
    comptime if M == IVP_METHOD_LSODA:
        comptime assert W == DType.float32, "LSODA's steps are float32's alone"
        row[unsafe_offset=DS_FROM] = o.t
        row[unsafe_offset=DS_ROWS] = oint[W](lsoda_step_rows(rebind[PkOde](o), rebind[FPtr](ws), rebind[FPtr](c),
                                                             rebind[FPtr](row.unsafe_offset(DS_H))))
    elif M == PK_METHOD_BDF:
        row[unsafe_offset=DS_KIND] = oint[W](DS_NEWTON)
        row[unsafe_offset=DS_FROM] = o.t
        row[unsafe_offset=DS_H] = o.h_abs
        row[unsafe_offset=DS_ROWS] = oint[W](o.order)
        for k in range((1 + o.order) * n):
            c[unsafe_offset=k] = ws[unsafe_offset=o.dd + k]
    else:
        for i in range(n):
            c[unsafe_offset=i] = ws[unsafe_offset=o.yo + i]
        row[unsafe_offset=DS_ROWS] = oint[W](ds_rows(M))
        comptime if M == PK_METHOD_DOP853 or M == PK_METHOD_RADAU:
            for k in range(ds_rows(M) * n):
                c[unsafe_offset=n + k] = ws[unsafe_offset=o.dd + k]
            comptime if M == PK_METHOD_DOP853:
                row[unsafe_offset=DS_KIND] = oint[W](DS_TURNS)
        else:
            comptime stages = 7 if M == PK_METHOD_RK45 else 4
            var at = pb + 2 * n + ode_tab_dense(PK_METHOD_RK23, 4)
            for j in range(ds_rows(M)):
                for i in range(n):
                    var acc = Scalar[W](0)
                    for s in range(stages):
                        var w: Scalar[W]
                        comptime if M == PK_METHOD_RK45:
                            w = _dp_p[W](s, j)
                        else:
                            w = prm[unsafe_offset=at + 3 * s + j]
                        acc = ofma(ws[unsafe_offset=o.k + s * n + i], w, acc)
                    c[unsafe_offset=(1 + j) * n + i] = om(o.h_prev, acc)


@always_inline
def _value[W: DType](row: WPtr[W], n: Int, i: Int, tl: Scalar[W]) -> Scalar[W]:
    """Component i of a step's interpolant at tl."""
    var c = row.unsafe_offset(DS_HEAD)
    var rows = ocount[W](row[unsafe_offset=DS_ROWS])
    var h = row[unsafe_offset=DS_H]
    var kind = ocount[W](row[unsafe_offset=DS_KIND])
    if kind == DS_NEWTON:
        var acc = c[unsafe_offset=i]
        var p = oint[W](1)
        for j in range(rows):
            var back = os(row[unsafe_offset=DS_FROM], om(h, oint[W](j)))
            p = om(p, oq(os(tl, back), om(h, oint[W](1 + j))))
            acc = ofma(c[unsafe_offset=(1 + j) * n + i], p, acc)
        return acc
    var x = oq(os(tl, row[unsafe_offset=DS_FROM]), h)
    var acc = Scalar[W](0)
    if kind == DS_TURNS:
        var x1 = os(oint[W](1), x)
        for r in range(rows):  # the rows, last to first, by x and 1 - x in turn
            acc = om(oa(acc, c[unsafe_offset=(rows - r) * n + i]), x if r % 2 == 0 else x1)
        return oa(acc, c[unsafe_offset=i])
    for j in range(rows, -1, -1):
        acc = ofma(acc, x, c[unsafe_offset=j * n + i])
    return acc


@always_inline
def dense_unit[W: DType](t: Int, a: WPtr[W], q: PI, s: WPtr[W]):
    """The state at time t of the call, a component a row of s."""
    var n = Int(q[unsafe_offset=DQ_N])
    var steps = Int(q[unsafe_offset=DQ_STEPS])
    var width = Int(q[unsafe_offset=DQ_WIDTH])
    var count = Int(q[unsafe_offset=DQ_COUNT])
    var tl = a[unsafe_offset=steps * width + t]
    var next = not ueq(a[unsafe_offset=DS_NEXT], Scalar[W](0))
    var lo = 0
    var hi = steps - 1
    while lo < hi:  # the first step that ends at tl or later (`next`: later)
        var mid = (lo + hi) // 2
        var end = a[unsafe_offset=mid * width + DS_T]
        if ugt(end, tl) or (ueq(end, tl) and not next):
            hi = mid
        else:
            lo = mid + 1
    for i in range(n):
        s[unsafe_offset=i * count + t] = _value[W](a.unsafe_offset(lo * width), n, i, tl)
