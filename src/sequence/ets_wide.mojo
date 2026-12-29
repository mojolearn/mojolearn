# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ETS WITH A LONG SEASON: the fit of sequence/ets.mojo for more than ETS_NM_SEASON seasons (hourly data with a weekly
season, daily data with a yearly one), whose simplex of 6 + m - 1 coordinates does not fit one thread's registers. The
same start, objective, Nelder-Mead iterations and outputs (`ets_fit_open`, `nm_simplex`, `nm_values`, `nm_steps`,
`ets_fit_close`); the vertices' order is in the series' scratch row (`NMOrder` with CAP 0).

THE FIT RESUMES. An iteration that shrinks the simplex evaluates every vertex, and an evaluation walks the series, so a
long season's fit is too long for one launch. Every series keeps where it stands in its row's record and a launch takes
it a bounded number of evaluations further (sequence/ets_wide_impl.mojo): the slices are at the boundaries of vertices
and iterations and never enter the arithmetic, so the words are those of one uninterrupted fit.

An element is one (candidate, series) pair, as in sequence/ets_forms.mojo, and its model is read from the table, so one
kernel fits every model."""
from sequence.ets import ETS_NM_SEASON, SEAS_N, EtsObj, ets_final_width, ets_fit_close, ets_fit_open, ets_scratch
from sequence.ets_forms import ETS_TREND_M, ets_form_damped, ets_form_error, ets_form_season, ets_form_trend
from sequence.fit_team import TEAM_REC, _ldi, _nm_load, _nm_save, _sti
from sequence.nm import NMState, nm_finish, nm_simplex, nm_steps, nm_values
from sequence.ops import FP, Args, ld, st

comptime OP_ETS_WIDE = 7848

#: a series' record: word 0 its phase, word 1 the vertices evaluated, words 3 .. 11 the iterations' state (`_nm_save`)
comptime _VERTICES = 0
comptime _ITERATIONS = 1
comptime _DONE = 2


@always_inline
def ets_wide_applies(m: Int) -> Bool:
    return m > ETS_NM_SEASON


@always_inline
def _coordinates(m: Int) -> Int:
    return 6 + m - 1


@always_inline
def ets_wide_scratch(n: Int, m: Int) -> Int:
    """Words of one element's scratch row: the fit's own, the vertices' order, the record."""
    return ets_scratch(n, m) + _coordinates(m) + 1 + TEAM_REC


@always_inline
def _advance[MT: Bool](s: Int, a: Args, form: Int, f: FP, info: FP, sc: FP, states: FP, fin: FP):
    """Series s's fit of model `form`, further by the launch's budget; the outputs when it ends."""
    var order = sc.unsafe_offset(ets_scratch(a.i0, a.i7))
    var rec = order.unsafe_offset(_coordinates(a.i7) + 1)
    var first = a.i2 != 0
    var phase = _VERTICES if first else _ldi(rec, 0)
    if phase == _DONE:
        return
    var fit = ets_fit_open[MT](s, a, ets_form_error(form), ets_form_trend(form), ets_form_damped(form),
                               ets_form_season(form), sc, first)
    var x = fit.x
    var lo = fit.lo
    var hi = fit.hi
    var nm_scr = fit.nm_scr
    var k = fit.k
    if phase == _VERTICES:
        var at = 0
        if first:
            nm_simplex(x, lo, hi, k, nm_scr, Float32(0.05), Float32(1e-4))
        else:
            at = _ldi(rec, 1)
        var end = min(at + a.i3, k + 1)
        nm_values(fit.obj, k, nm_scr, at, end)
        _sti(rec, 1, end)
        if end == k + 1:
            _nm_save(rec, NMState())
            phase = _ITERATIONS
    else:
        var state = _nm_load(rec)
        # i9 / f4: the FAST stall stop (sequence/nm.mojo), as every ETS fit's
        _ = nm_steps[EtsObj[MT], 0](fit.obj, state, lo, hi, k, nm_scr, 1000, Float32(1e-4), stall_iters=a.i9,
                                    stall_rel=a.f4, budget=a.i4, order_at=order)
        _nm_save(rec, state)
        if state.done:
            ets_fit_close[MT](fit, nm_finish(x, k, nm_scr, state), a.i1, f, info, states, fin)
            phase = _DONE
    _sti(rec, 0, phase)
    if phase != _DONE:
        st(a.p7, 0, Float32(1.0))  # (every element that has more to do writes the same word)


def op_ets_wide(t: Int, a: Args):
    """One fit of a candidate, further by one launch: element e = i6 + t = r x B + series, r the row of p6 (two words a row:
    the candidate's place, its form). p0 y [B, n]; p1 forecasts [C, B, h] out; p2 info [C, B, 10] out; p3 scratch [the
    launch's elements, i8], kept between its launches; p4 initial seasonal states [C, B, m] out; p5 final states out, as
    `_ets_forms`; p7 one word, 1 where an element has more to do. i0 n, i1 h, i2 1 at an element's first launch, i3 the
    vertices and i4 the iterations a launch takes, i5 fixed mask, i6 the first element, i7 m, i8 `ets_wide_scratch`, i10
    B; f0 .. f4 and i9 as op_ets."""
    var b = a.i10
    var e = a.i6 + t
    var r = e // b
    var s = e - r * b
    var at = Int(ld(a.p6, 2 * r)) * b
    var form = Int(ld(a.p6, 2 * r + 1))
    var row = at + s
    var own = ets_final_width(a.i7 if ets_form_season(form) != SEAS_N else 1)
    var f = a.p1.unsafe_offset(row * a.i1)
    var info = a.p2.unsafe_offset(row * 10)
    var sc = a.p3.unsafe_offset(t * a.i8)
    var states = a.p4.unsafe_offset(row * a.i7)
    var fin = a.p5.unsafe_offset(at * ets_final_width(a.i7) + s * own)
    if ets_form_trend(form) == ETS_TREND_M:
        _advance[True](s, a, form, f, info, sc, states, fin)
    else:
        _advance[False](s, a, form, f, info, sc, states, fin)
