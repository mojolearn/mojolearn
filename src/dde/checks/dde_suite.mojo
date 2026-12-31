# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the delay equations' bodies on the host (suite bodies only, `run_checks`; the TestSuite entry is
checks/native_tests/dde_check.mojo). One trajectory of y'(t) = sin(y(t - 1)) - y(t) / 2 from the history cos(t) is solved over (0, 1.75) by each
of the three pairs; then on its last step, whose row the history buffer and whose slopes the ordinary solver's own words still hold:

    one interpolant     dde/extension.mojo's evaluation by weights beside pkpd/ode_bodies.mojo `ode_eval`, at five times
    its derivative      dd_along beside the central difference of the same polynomial
    its transpose       v . (the interpolant's change along a change of the row) = (the spread gradient) . that change
"""
from checks.native_tests.testsuite_cases import require
from core.rk_tableau import dop853_words, rk23_words
from dde.extension import dd_along, dd_eval, dd_row_at, dd_spread
from dde.solve_body import dd_solve
from dde.words import (
    DC_GAP, DC_HEAD, DC_MAX_STEP, DC_REACH, DC_SPAN, DD_DONE, DI_STATE, DI_TAKEN, DP_AT_SOLVER, DP_AT_WEIGHTS, DP_BREAKS, DP_COUNT, DP_F,
    DP_F_SLOTS, DP_HIST, DP_HIST_SLOTS, DP_KEEP, DP_LAGS, DP_LAUNCH, DP_LEN, DP_METHOD, DP_N, DP_NBREAKS, DP_ORDER, DP_PB, DP_PULL,
    DP_ROOM, DP_TAU, DP_WORDS, R_END, R_H, R_START, W_H_PREV, W_T, W_T_OLD, dd_ints, dd_layout, dd_row_state,
)
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK23, PK_METHOD_RK45
from pkpd.ode_bodies import ode_eval, ode_layout, ode_rk_rows
from usermodel.lower import um_lower_record, um_plan_header
from usermodel.words import UH_SLOTS

# a program record's operations (usermodel/lower.mojo THE LANGUAGE)
comptime _SUB = 3
comptime _SCALE = 12
comptime _SIN = 61
comptime _COS = 62


def _right() raises -> List[Float32]:
    """The plan of (t, y, z) -> sin(z) - y / 2."""
    var xi: List[Int64] = [
        1,                    # version
        3, 1, 1, 1, 1, 1, 1,  # three inputs, (1,) each
        0,                    # no parameter
        3,                    # three nodes
        _SIN, 1, 2, 0, 0,     # node 0 (ref 3)
        _SCALE, 1, 1, 0, 1,   # node 1 (ref 4)
        _SUB, 2, 3, 4, 0, 0,  # node 2 (ref 5)
        1, 5, 1, 1,           # one output, node 2, (1,)
    ]
    var xf: List[Float32] = [0.5]
    var held = List[Float32]()
    return um_lower_record(xi, xf, held, "dde check")


def _past() raises -> List[Float32]:
    """The plan of t -> cos(t)."""
    var xi: List[Int64] = [
        1,                    # version
        1, 1, 1,              # one input, (1,)
        0,                    # no parameter
        1,                    # one node
        _COS, 1, 0, 0, 0,     # node 0 (ref 1)
        1, 1, 1, 1,           # one output, node 0, (1,)
    ]
    var xf = List[Float32]()
    var held = List[Float32]()
    return um_lower_record(xi, xf, held, "dde check")


def _near(got: Float32, wanted: Float32, apart: Float32, text: String) raises:
    var off = got - wanted
    require(off <= apart and off >= -apart, text + ": " + String(got) + " for " + String(wanted))


def _check[M: Int](name: String, var tableau: List[Float32], order: Int) raises:
    var p = List[Int](length=DP_LEN, fill=0)
    var c = List[Float32](length=DC_HEAD, fill=Float32(0))
    c[DC_SPAN] = Float32(1.75)
    c[DC_MAX_STEP] = Float32(1)
    c[DC_REACH] = Float32(1)
    c[DC_GAP] = Float32(1.6e-6)
    p[DP_N] = 1
    p[DP_LAGS] = 1
    p[DP_METHOD] = M
    p[DP_PB] = len(c)
    c.append(Float32(1e-3))
    c.append(Float32(1e-5))
    c.extend(tableau^)
    var right = _right()
    var past = _past()
    p[DP_F_SLOTS] = um_plan_header(right, UH_SLOTS)
    p[DP_HIST_SLOTS] = um_plan_header(past, UH_SLOTS)
    p[DP_F] = len(c)
    c.extend(right^)
    p[DP_HIST] = len(c)
    c.extend(past^)
    p[DP_TAU] = len(c)
    c.append(Float32(1))
    p[DP_BREAKS] = len(c)
    p[DP_NBREAKS] = 1
    c.append(Float32(1))
    p[DP_ORDER] = order
    p[DP_LAUNCH] = 1000
    p[DP_KEEP] = 1
    p[DP_PULL] = 1
    p[DP_ROOM] = 1000
    p[DP_COUNT] = 1
    dd_layout(p)
    var ints = List[Int32](capacity=len(p))
    for k in range(len(p)):  # small-loop(the call's ints)
        ints.append(Int32(p[k]))
    var words = List[Float32](length=p[DP_WORDS], fill=Float32(0))
    var own = List[Int32](length=dd_ints(0), fill=Int32(0))
    var none = List[Float32](length=1, fill=Float32(0))
    var spec = IPtr(unsafe_from_address=Int(ints.unsafe_ptr()))
    var prm = FPtr(unsafe_from_address=Int(c.unsafe_ptr()))
    var ws = FPtr(unsafe_from_address=Int(words.unsafe_ptr()))
    var iw = IPtr(unsafe_from_address=Int(own.unsafe_ptr()))
    var no = FPtr(unsafe_from_address=Int(none.unsafe_ptr()))
    dd_solve[M](no, no, no, prm, spec, ws, iw, no, True)
    require(Int(iw[unsafe_offset=DI_STATE]) == DD_DONE, name + ": the solve did not come to its end")
    var row = dd_row_at(spec, Int(iw[unsafe_offset=DI_TAKEN]) - 1)
    var tab = p[DP_PB] + 2
    var o = ode_layout[M](1, p[DP_AT_SOLVER], 0, Float32(1e-3), Float32(1), Float32(0))
    o.t = ws[unsafe_offset=W_T]
    o.t_old = ws[unsafe_offset=W_T_OLD]
    o.h_prev = ws[unsafe_offset=W_H_PREV]
    require(o.t_old == ws[unsafe_offset=row + R_START] and o.t == ws[unsafe_offset=row + R_END], name + ": the last row is not the last step")
    var start = ws[unsafe_offset=row + R_START]
    var h = ws[unsafe_offset=row + R_H]
    var weights = ws.unsafe_offset(p[DP_AT_WEIGHTS])
    var got = List[Float32](length=3, fill=Float32(0))
    var at = FPtr(unsafe_from_address=Int(got.unsafe_ptr()))
    var one = List[Float32](length=1, fill=Float32(1))
    var v = FPtr(unsafe_from_address=Int(one.unsafe_ptr()))
    for k in range(1, 6):  # small-loop(five times inside the step)
        var s = start + h * Float32(k) / Float32(6)
        dd_eval[M](prm, tab, spec, ws, row, s, weights, at)
        ode_eval[M](o, ws, prm, p[DP_PB], s, at, 1)
        _near(got[0], got[1], Float32(4e-6),name + ", the interpolant at " + String(s))
        var e = h / Float32(32)
        dd_eval[M](prm, tab, spec, ws, row, s + e, weights, at)
        dd_eval[M](prm, tab, spec, ws, row, s - e, weights, at.unsafe_offset(1))
        # (the difference errs by e^2 / 6 times a third derivative below 1, and by the rounding over 2 e)
        var slope = (got[0] - got[1]) / (e + e)
        _near(dd_along[M](prm, tab, spec, ws, row, s, weights, v), slope, e * e + Float32(1e-6) / e, name + ", its derivative at " + String(s))
    # the transpose: the state and slope r of the row changed by 0.5 + r / 8
    var s = start + h * Float32(0.375)
    var state = row + dd_row_state(spec)
    var count = 1 + ode_rk_rows(M)
    dd_eval[M](prm, tab, spec, ws, row, s, weights, at)
    var before = got[0]
    for r in range(count):  # small-loop(the state and the slopes)
        ws[unsafe_offset=state + count + r] = Float32(0)
    dd_spread[M](prm, tab, spec, ws, row, s, weights, v)
    var along = Float32(0)
    for r in range(count):  # small-loop(as above)
        var change = Float32(0.5) + Float32(r) / Float32(8)
        along += ws[unsafe_offset=state + count + r] * change
        ws[unsafe_offset=state + r] += change
    dd_eval[M](prm, tab, spec, ws, row, s, weights, at)
    _near(got[0] - before, along, Float32(1e-5), name + ", the transpose")
    _ = len(c)
    _ = len(ints)
    _ = len(words)
    _ = len(own)
    _ = len(none)
    _ = len(got)
    _ = len(one)


def run_checks() raises:
    _check[PK_METHOD_RK45]("RK45", List[Float32](), 5)
    _check[PK_METHOD_RK23]("RK23", rk23_words(), 3)
    _check[PK_METHOD_DOP853]("DOP853", dop853_words(), 8)
