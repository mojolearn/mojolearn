# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF THE STEPS THAT READ A FINITE ELEMENT FUNCTION AT PLACES (lane S12, 2027-01-01): `EvaluateBody.step[STEP]`, which fem/cells.mojo `FemBody`
runs for the numbers from FV_FIRST on; fem/evaluate.mojo issues them. An item is a place x with the cell that holds it.

WHERE x STANDS IN ITS CELL. The reference point s with X(s) = x, X the cell's map: Newton's method from the cell's middle, s <- s + J^-1 (x - X(s)). On a
straight simplex or a parallelogram the first step is exact and the second finds nothing left; on another cell it takes a few. It ends where a step is
below 1e-14 of the cell, or after 20; a place where it does not come to rest, or where the map turns over on the way, is refused. A place outside the cell
is taken as it comes: the cell's polynomial goes on. Along a surface J^-1 is that of J completed by the normal, so s is the foot of x on it.

THE WAY BACK. Of a number g . u(x): an unknown a gets g phi_a(s); x gets xbar = sum over the components of g grad u; and a node v of the cell's map, which
moves the point that stands at a given x the other way, gets - g_v(s) xbar.

Every number is a float64 word. An item writes its own words, or takes an atomic maximum. No launch, no allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_int, dgt, dle, dmul, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from fem.form_cells import FormItem, _fm_functions, _fm_values, fm_frame, fm_gradients
from fem.form_words import (
    FF_BASE, FF_BS, FF_COMP, FF_LOCAL, FF_MAP, FF_NB, FF_NODE, FF_ROW, FF_TAB, FG_BAD, FG_GMAP, FG_GPTS, FG_GTAB, FG_NV, ff, fg,
)
from fem.words import FB_PLACE, FB_VOLUME, numw, putw

comptime FV_FIRST = 450
comptime FV_LOCATE = 450     # a1 x at, a2 the cells at, a3 word at: three numbers a place, s
comptime FV_VALUES = 451     # a1 the unknowns' numbers at, a2 the cells at, a3 s, a4 the values out at, a5 the gradients out at
comptime FV_TO_UNKNOWNS = 452  # a1 g at, a2 the cells at, a3 s, a4 word at: a number an unknown of the cell, a5 the unknowns at
comptime FV_TO_PLACES = 453  # a1 g at, a2 the cells at, a3 s, a4 the unknowns' numbers at, a5 xbar out at, a6 word at: a number a coordinate of the map's
# nodes, a7 those coordinates at

comptime _ROUNDS = 20
#: 2^-93, the square of about 1e-14
comptime _SMALL = UInt64(0x3A20000000000000)
#: 2^-40, the square of about 1e-6 of the cell: a last step above it did not come to rest, and the place is refused; below it the values are right
#: to float32, whatever the rounding of large coordinates leaves
comptime _AT_REST = UInt64(0x3D70000000000000)


@always_inline
def _fv_row(m: FormItem) -> Int:
    """The words of the item where a table's row is made (fem/form_cells.mojo `fm_beside`)."""
    return m.scr + 2 * m.side


@always_inline
def fv_open[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, cell: Int, s: Int) -> D64:
    """The functions, the frame and the gradients at the reference point at word s; det J."""
    var row = _fv_row(m)
    var x0 = u.load(s)
    var x1 = u.load(s + 1)
    var x2 = u.load(s + 2)
    _fm_functions(i, u, fg(i, m.g, FG_GTAB), m.ng, x0, x1, x2, row + 1)
    for f in range(m.fields):
        _fm_functions(i, u, ff(i, m.g, f, FF_TAB), ff(i, m.g, f, FF_NB), x0, x1, x2, row + ff(i, m.g, f, FF_ROW))
    var det = fm_frame[WIDE](i, u, m, cell, row, m.frame(0))
    fm_gradients(i, u, m, row, m.frame(0))
    return det


@always_inline
def fv_locate[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    var m = FormItem(i, q.a0, t)
    var cell = Int(i.load(q.a2 + t))
    var row = _fv_row(m)
    var s = q.a3 + 3 * t
    var middle = ddiv(D64_ONE, dfrom_int(m.td + 1)) if fg(i, m.g, FG_NV) == m.td + 1 else D64_HALF
    for r in range(3):
        u.store(s + r, middle if r < m.td else D64_ZERO)
    var map = fg(i, m.g, FG_GMAP) + cell * m.ng
    var size = D64_ZERO
    for turn in range(_ROUNDS):
        _fm_functions(i, u, fg(i, m.g, FG_GTAB), m.ng, u.load(s), u.load(s + 1), u.load(s + 2), row + 1)
        if not dgt(fm_frame[WIDE](i, u, m, cell, row, m.frame(0)), D64_ZERO):  # (in the middle the cell's fault; later the place's)
            i.raise_to(fg(i, m.g, FG_BAD) + (FB_VOLUME if turn == 0 else FB_PLACE), Int32(1))
            return
        for k in range(m.gd):  # what is left
            var left = numw[WIDE](i, q.a1 + t * m.gd + k)
            for v in range(m.ng):
                left = dsub(left, dmul(u.load(row + 1 + v), numw[WIDE](i, fg(i, m.g, FG_GPTS) + Int(i.load(map + v)) * m.gd + k)))
            u.store(m.tmp + k, left)
        size = D64_ZERO
        for r in range(m.td):
            var move = D64_ZERO
            for k in range(m.gd):
                move = dadd(move, dmul(u.load(m.frame(0) + 9 + 3 * r + k), u.load(m.tmp + k)))
            u.store(s + r, dadd(u.load(s + r), move))
            size = dadd(size, dmul(move, move))
        if dle(size, _SMALL):
            return
    if not dle(size, _AT_REST):
        i.raise_to(fg(i, m.g, FG_BAD) + FB_PLACE, Int32(1))


@always_inline
def fv_to_unknowns[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    var m = FormItem(i, q.a0, t)
    var cell = Int(i.load(q.a2 + t))
    _ = fv_open[WIDE](i, u, m, cell, q.a3 + 3 * t)
    for f in range(m.fields):
        var nb = ff(i, m.g, f, FF_NB)
        var bs = ff(i, m.g, f, FF_BS)
        var phi = _fv_row(m) + ff(i, m.g, f, FF_ROW)
        for a in range(nb):
            var node = Int(i.load(ff(i, m.g, f, FF_MAP) + cell * nb + a))
            for c in range(bs):
                var to = t * m.locals + ff(i, m.g, f, FF_LOCAL) + a * bs + c
                u.store(q.a4 + to, dmul(u.load(phi + a), numw[WIDE](i, q.a1 + t * m.comps + ff(i, m.g, f, FF_COMP) + c)))
                i.store(q.a5 + to, Int32(ff(i, m.g, f, FF_BASE) + node * bs + c))


@always_inline
def fv_to_places[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    var m = FormItem(i, q.a0, t)
    var cell = Int(i.load(q.a2 + t))
    _ = fv_open[WIDE](i, u, m, cell, q.a3 + 3 * t)
    for k in range(m.gd):
        var total = D64_ZERO
        for f in range(m.fields):
            var nb = ff(i, m.g, f, FF_NB)
            var bs = ff(i, m.g, f, FF_BS)
            var slopes = m.frame(0) + 18 + 3 * ff(i, m.g, f, FF_NODE)
            for c in range(bs):
                var along = D64_ZERO
                for a in range(nb):
                    var node = Int(i.load(ff(i, m.g, f, FF_MAP) + cell * nb + a))
                    along = dadd(along, dmul(u.load(slopes + 3 * a + k), numw[WIDE](i, q.a4 + ff(i, m.g, f, FF_BASE) + node * bs + c)))
                total = dadd(total, dmul(along, numw[WIDE](i, q.a1 + t * m.comps + ff(i, m.g, f, FF_COMP) + c)))
        putw[WIDE](i, q.a5 + t * m.gd + k, total)
        for v in range(m.ng):
            var to = (t * m.ng + v) * m.gd + k
            u.store(q.a6 + to, dsub(D64_ZERO, dmul(u.load(_fv_row(m) + 1 + v), total)))
            i.store(q.a7 + to, Int32(Int(i.load(fg(i, m.g, FG_GMAP) + cell * m.ng + v)) * m.gd + k))


struct EvaluateBody:
    @staticmethod
    @always_inline
    def step[STEP: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        """Item t of a step from FV_FIRST on. WIDE: the call's numbers are float64 (fem/words.mojo A FLOAT64 CALL)."""
        comptime if STEP == FV_LOCATE:
            fv_locate[WIDE](i, u, t, q)
        elif STEP == FV_VALUES:
            var m = FormItem(i, q.a0, t)
            var cell = Int(i.load(q.a2 + t))
            _ = fv_open[WIDE](i, u, m, cell, q.a3 + 3 * t)
            _fm_values[WIDE](i, u, m, cell, _fv_row(m), m.frame(0), q.a1, q.a4 + t * m.comps, q.a5 + t * m.comps * m.gd)
        elif STEP == FV_TO_UNKNOWNS:
            fv_to_unknowns[WIDE](i, u, t, q)
        else:
            comptime assert STEP == FV_TO_PLACES, "fem/evaluate_cells.mojo: a step"
            fv_to_places[WIDE](i, u, t, q)
