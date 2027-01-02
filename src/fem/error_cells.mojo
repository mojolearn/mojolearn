# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF THE STEPS OF AN ERROR ESTIMATE (lane S12, 2027-01-01): `ErrorBody.step[STEP]`, which fem/cells.mojo `FemBody` runs for the numbers from
FX_FIRST on; fem/estimate.mojo issues them. The items, the frames and the rows are fem/form_cells.mojo's.

THE RESIDUAL OF THE STRONG EQUATION. A form f0 . v + f1 : grad v over the cells is, integrated by parts in each, (f0 - div f1) . v in the cell and
(f1+ - f1-) n . v on a facet between two, and (f1 n + g0) . v on the boundary where a boundary program answers g0. The program's tangent gives div
f1: along the direction (e_k, d_k u, d_k grad u, d_k fields) its answers change as they do along axis k at the point (FX_ALONG_AXIS makes that
direction, the second derivatives by `fe_basis_curve` and J, which is taken as constant over the cell: exact on a straight simplex or a
parallelogram), and div f1 is the sum over k of the change of f1's column k. Of cell K, h its longest distance between two vertices,

  eta_K^2 = h^2 |f0 - div f1|^2_K + (h / 2) sum over its facets between cells of |f1+ n+ + f1- n-|^2 + h sum over its boundary facets of |f1 n + g0|^2

(I. Babuska and W. C. Rheinboldt 1978; R. Verfuerth, A Posteriori Error Estimation Techniques for Finite Element Methods, 2013).

THE RECOVERED GRADIENT. At a node the cells' gradients differ; their mean weighed by det J is G, a field of the element itself, and eta_K^2 is the
integral over K of |G - grad u|^2 (O. C. Zienkiewicz and J. Z. Zhu, Int. J. Numer. Meth. Eng. 24 (1987) 337).

No launch, no allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, dgt, dmul, dsqrt, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from fem.form_cells import (
    FormItem, FormPoint, _fm_functions, _fm_values, fm_cell, fm_frame, fm_given_values, fm_normal, fm_open, fm_owner, fm_place_of,
)
from fem.form_words import (
    FF_BASE, FF_BS, FF_COMP, FF_MAP, FF_NB, FF_NODE, FF_ROW, FF_TAB, FG_GIVEN, FG_GIVEN_MODE, FG_GIVEN_N, FG_GMAP, FG_GPTS, FG_GTAB, FG_NV, FG_ROW,
    FP_BETWEEN, FP_BOUNDARY, FP_CELLS, FT_NQ, FX_ALONG_AXIS, FX_BOUNDARY_JUMP, FX_CELL_SUM, FX_DIVIDE, FX_JUMP, FX_KEY, FX_MARK, FX_NODE_SLOPES,
    FX_RECOVERED, FX_ROOT, FX_SQUARES, FX_TRACE, ff, fg, ft,
)
from formats.sparse_make_body import sort_key
from fem.reference import FE_NODE_WORDS, fe_basis_curve
from fem.forms import fe_turn
from fem.words import FM_CELL, FM_CONSTANT, FM_NONE, numw, putw


@always_inline
def fx_size[WIDE: Bool](i: StepInt32s, m: FormItem, cell: Int) -> D64:
    """The square of the longest distance between two vertices of the cell."""
    var first = 0
    var second = 0
    return fx_longest[WIDE](i, m, cell, first, second)


@always_inline
def fx_longest[WIDE: Bool](i: StepInt32s, m: FormItem, cell: Int, mut first: Int, mut second: Int) -> D64:
    """`fx_size`, and the two vertices of the cell it lies between: of equal distances the first."""
    var nv = fg(i, m.g, FG_NV)
    var map = fg(i, m.g, FG_GMAP) + cell * m.ng
    var points = fg(i, m.g, FG_GPTS)
    var most = D64_ZERO
    for a in range(1, nv):
        for b in range(a):
            var square = D64_ZERO
            for k in range(m.gd):  # (the geometry's first nodes are the vertices)
                var apart = dsub(numw[WIDE](i, points + Int(i.load(map + a)) * m.gd + k), numw[WIDE](i, points + Int(i.load(map + b)) * m.gd + k))
                square = dadd(square, dmul(apart, apart))
            if dgt(square, most):
                most = square
                first = a
                second = b
    return most


@always_inline
def fx_normals[P: Int](i: StepInt32s, u: StepUInt64s, m: FormItem, t: Int, at: FormPoint):
    """Over a facet between cells each side's own N out of it, the - side's behind the other: along a bent surface they are not opposite. (A boundary
    facet's stands there.)"""
    comptime if P == FP_BETWEEN:
        _ = fm_normal(i, u, m, fm_owner[P](i, m, t, 1), m.frame(1), at.other)
        for k in range(3):
            u.store(m.tmp + 3 + k, u.load(m.tmp + k))
        _ = fm_normal(i, u, m, fm_owner[P](i, m, t, 0), m.frame(0), at.det)


@always_inline
def fx_apart[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, ds: D64, flux: Int, hop: Int, other: Int) -> D64:
    """One component of f1+ . n+ + f1- . n- at a facet's point, or of f1 . n + g0: its f1 stands at `flux`, the - side's `hop` behind it, g0 at `other`
    (below 0: none). After `fx_normals`."""
    var apart = D64_ZERO
    for side in range(2 if P == FP_BETWEEN else 1):
        for k in range(m.gd):
            apart = dadd(apart, dmul(numw[WIDE](i, flux + side * hop + k), ddiv(u.load(m.tmp + 3 * side + k), ds)))
    comptime if P == FP_BOUNDARY:
        if other >= 0:
            apart = dadd(apart, numw[WIDE](i, other))
    return apart


@always_inline
def fx_left[WIDE: Bool](i: StepInt32s, answers: Int, moved: Int, each: Int, place: Int, gd: Int) -> D64:
    """f0 - div f1 of the component whose answers stand at `place`: `moved` the answers' moves along the axes, `each` of them an axis."""
    var left = numw[WIDE](i, answers + place)
    for k in range(gd):
        left = dsub(left, numw[WIDE](i, moved + k * each + place + 1 + k))
    return left


@always_inline
def fx_at_node[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, t: Int, f: Int, nb: Int, place: Int, row: Int, slopes: Int) -> D64:
    """Cell t's frame, and at word `slopes` the gradients of field f's nb functions, at the reference point at word `place`, a node of that field, the
    point's row made at word `row`; det J."""
    _fm_functions(i, u, fg(i, m.g, FG_GTAB), m.ng, u.load(place), u.load(place + 1), u.load(place + 2), row + 1)
    var phi = row + ff(i, m.g, f, FF_ROW)
    _fm_functions(i, u, ff(i, m.g, f, FF_TAB), nb, u.load(place), u.load(place + 1), u.load(place + 2), phi)
    var det = fm_frame[WIDE](i, u, m, t, row, m.frame(0))
    fe_turn(u, m.frame(0) + 9, phi + nb, nb, m.gd, m.td, slopes)
    return det


@always_inline
def fx_slope_apart[WIDE: Bool](i: StepInt32s, u: StepUInt64s, cols: Int, nb: Int, bs: Int, first: Int, map: Int, phi: Int, slopes: Int, k: Int, state: Int,
                               table: Int) -> D64:
    """(G - grad u) of one component of a field along axis k at a point of a cell: `first` the component's unknown at the field's node 0, `map` the cell's
    nodes, `phi` and `slopes` the functions there, `state` the unknowns' numbers, `table` word at the recovered slopes, `cols` an unknown."""
    var apart = D64_ZERO
    for a in range(nb):
        var unknown = first + Int(i.load(map + a)) * bs
        apart = dadd(apart, dmul(u.load(phi + a), u.load(table + unknown * cols + 1 + k)))
        apart = dsub(apart, dmul(u.load(slopes + 3 * a + k), numw[WIDE](i, state + unknown)))
    return apart


@always_inline
def fx_trace[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """The inputs of the cells' program at the points of a facet, from each side: side s of item t is item t sides + s there."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var sides = 2 if P == FP_BETWEEN else 1
    var n = fg(i, m.g, FG_GIVEN_N)
    var width = m.gd + m.comps * (1 + m.gd) + n
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        for side in range(sides):
            var cell = fm_cell[P](i, m, t, side)
            var to = q.a2 + ((t * sides + side) * nq + p) * width
            fm_place_of[WIDE](i, u, m, fm_cell[P](i, m, t, 0), at.row, to)
            _fm_values[WIDE](i, u, m, cell, at.row_of(side), m.frame(side), q.a1, to + m.gd, to + m.gd + m.comps)
            fm_given_values[WIDE](i, u, m, cell, at.row_of(side), to + m.gd + m.comps * (1 + m.gd))


@always_inline
def fx_jump[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """A facet's term of eta^2 for each of its cells: a1 the cells' program's answers there, a2 the values word at (a cell a word), a3 the rows at, a4 the
    columns at, a5 the boundary program's answers (or -1), a6 its answers a component."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var sides = 2 if P == FP_BETWEEN else 1
    var cols = 1 + m.gd
    var hop = nq * m.comps * cols
    var total = D64_ZERO
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        if p == 0 or not m.steady:
            fx_normals[P](i, u, m, t, at)
        for c in range(m.comps):
            var other = q.a5 + ((t * nq + p) * m.comps + c) * q.a6 if q.a5 >= 0 else -1
            var apart = fx_apart[P, WIDE](i, u, m, at.ds, q.a1 + ((t * sides * nq + p) * m.comps + c) * cols + 1, hop, other)
            total = dadd(total, dmul(at.w, dmul(apart, apart)))
    for side in range(sides):
        var cell = fm_cell[P](i, m, t, side)
        var h = dsqrt(fx_size[WIDE](i, m, cell))
        comptime if P == FP_BETWEEN:
            h = dmul(D64_HALF, h)  # (the other cell has the other half)
        u.store(q.a2 + t * sides + side, dmul(h, total))
        i.store(q.a3 + t * sides + side, Int32(cell))
        i.store(q.a4 + t * sides + side, Int32(0))


@always_inline
def fx_along_axis[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """The direction in which the inputs of cell t's points move along axis q.a3: a1 the unknowns' numbers, a2 out at."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var n = fg(i, m.g, FG_GIVEN_N)
    var mode = fg(i, m.g, FG_GIVEN_MODE)
    var axis = q.a3
    var width = m.gd + m.comps * (1 + m.gd) + n
    var at = FormPoint()
    var inverse = m.frame(0) + 9
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        var to = q.a2 + (t * nq + p) * width
        var place = at.row + fg(i, m.g, FG_ROW) - 3
        for k in range(m.gd):  # the axis, of a surface its part along it: J times the cell's rows of J^-1
            var part = D64_ONE if k == axis else D64_ZERO
            if m.td < m.gd:
                part = D64_ZERO
                for r in range(m.td):
                    part = dadd(part, dmul(u.load(m.frame(0) + 3 * k + r), u.load(inverse + 3 * r + axis)))
            putw[WIDE](i, to + k, part)
        for f in range(m.fields):
            var nb = ff(i, m.g, f, FF_NB)
            var bs = ff(i, m.g, f, FF_BS)
            var map = ff(i, m.g, f, FF_MAP) + t * nb
            var first = q.a1 + ff(i, m.g, f, FF_BASE)
            var slopes = m.frame(0) + 18 + 3 * ff(i, m.g, f, FF_NODE)
            for c in range(bs):
                var comp = ff(i, m.g, f, FF_COMP) + c
                var by_axis = D64_ZERO
                var second: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]
                for a in range(nb):
                    var x = numw[WIDE](i, first + Int(i.load(map + a)) * bs + c)
                    by_axis = dadd(by_axis, dmul(u.load(slopes + 3 * a + axis), x))
                    var curve = fe_basis_curve(i, ff(i, m.g, f, FF_TAB) + FE_NODE_WORDS * a, u.load(place), u.load(place + 1), u.load(place + 2))
                    for k in range(m.gd):  # entry (axis, k) of J^-T H J^-1
                        var total = D64_ZERO
                        for r in range(m.td):
                            for s in range(m.td):
                                var entry = curve[r] if r == s else (curve[3] if r + s == 1 else (curve[4] if r + s == 2 else curve[5]))
                                total = dadd(total, dmul(dmul(u.load(inverse + 3 * r + axis), u.load(inverse + 3 * s + k)), entry))
                        second[k] = dadd(second[k], dmul(total, x))
                putw[WIDE](i, to + m.gd + comp, by_axis)
                for k in range(m.gd):
                    putw[WIDE](i, to + m.gd + m.comps + comp * m.gd + k, second[k])
        for c in range(n):
            var x = D64_ZERO
            if mode != FM_CONSTANT and mode != FM_CELL and mode != FM_NONE:  # (a row a node of the first field)
                var nb = ff(i, m.g, 0, FF_NB)
                for a in range(nb):
                    var node = Int(i.load(ff(i, m.g, 0, FF_MAP) + t * nb + a))
                    x = dadd(x, dmul(u.load(m.frame(0) + 18 + 3 * ff(i, m.g, 0, FF_NODE) + 3 * a + axis), numw[WIDE](i, fg(i, m.g, FG_GIVEN) + node * n + c)))
            putw[WIDE](i, to + m.gd + m.comps * (1 + m.gd) + c, x)


@always_inline
def fx_cell_sum[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """h^2 |f0 - div f1|^2 over cell t: a1 the program's answers, a2 its moves along the axes (axis after axis, each as the answers), a3 the values word
    at, a4 the rows at, a5 the columns at, a6 the answers of all cells (an axis' part)."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var cols = 1 + m.gd
    var total = D64_ZERO
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        for c in range(m.comps):
            var left = fx_left[WIDE](i, q.a1, q.a2, q.a6, (t * nq + p) * m.comps * cols + c * cols, m.gd)
            total = dadd(total, dmul(at.w, dmul(left, left)))
    u.store(q.a3 + t, dmul(fx_size[WIDE](i, m, t), total))
    i.store(q.a4 + t, Int32(t))
    i.store(q.a5 + t, Int32(0))


@always_inline
def fx_node_slopes[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """det J grad u at every node of cell t, and det J: a1 the unknowns' numbers, a2 the values word at (1 + gd an unknown of the cell), a3 the rows at, a4
    the columns at; the row of an unknown's entry e is (1 + gd) times it + e. a5 word at: the nodes' places, field after field."""
    var m = FormItem(i, q.a0, t)
    var cols = 1 + m.gd
    var first = t * m.locals * cols
    var place = q.a5
    var local = 0
    for f in range(m.fields):
        var nb = ff(i, m.g, f, FF_NB)
        var bs = ff(i, m.g, f, FF_BS)
        var map = ff(i, m.g, f, FF_MAP) + t * nb
        var slopes = m.frame(0) + 18 + 3 * ff(i, m.g, f, FF_NODE)
        for n in range(nb):  # the nodes, each a point of the cell
            var det = fx_at_node[WIDE](i, u, m, t, f, nb, place, m.scr + 2 * m.side, slopes)
            place += 3
            for c in range(bs):
                var unknown = ff(i, m.g, f, FF_BASE) + Int(i.load(map + n)) * bs + c
                for e in range(cols):
                    var x = det
                    if e > 0:
                        x = D64_ZERO
                        for a in range(nb):
                            x = dadd(x, dmul(u.load(slopes + 3 * a + e - 1),
                                             numw[WIDE](i, q.a1 + ff(i, m.g, f, FF_BASE) + Int(i.load(map + a)) * bs + c)))
                        x = dmul(det, x)
                    u.store(q.a2 + first + local * cols + e, x)
                    i.store(q.a3 + first + local * cols + e, Int32(unknown * cols + e))
                    i.store(q.a4 + first + local * cols + e, Int32(0))
                local += 1


@always_inline
def fx_recovered[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """The integral over cell t of |G - grad u|^2: a1 the unknowns' numbers, a2 word at: the recovered slopes (1 + gd an unknown, the first its weight), a3
    the values word at."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var cols = 1 + m.gd
    var total = D64_ZERO
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        for f in range(m.fields):
            var nb = ff(i, m.g, f, FF_NB)
            var bs = ff(i, m.g, f, FF_BS)
            var map = ff(i, m.g, f, FF_MAP) + t * nb
            var phi = at.row + ff(i, m.g, f, FF_ROW)
            var slopes = m.frame(0) + 18 + 3 * ff(i, m.g, f, FF_NODE)
            var base = ff(i, m.g, f, FF_BASE)
            for c in range(bs):
                for k in range(m.gd):
                    var apart = fx_slope_apart[WIDE](i, u, cols, nb, bs, base + c, map, phi, slopes, k, q.a1, q.a2)
                    total = dadd(total, dmul(at.w, dmul(apart, apart)))
    u.store(q.a3 + t, total)


struct ErrorBody:
    @staticmethod
    @always_inline
    def step[STEP: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        """Item t of a step from FX_FIRST on. WIDE: the call's numbers are float64 (fem/words.mojo A FLOAT64 CALL)."""
        comptime if STEP == FX_TRACE + FP_BOUNDARY or STEP == FX_TRACE + FP_BETWEEN:
            fx_trace[STEP - FX_TRACE, WIDE](i, u, t, q)
        elif STEP == FX_BOUNDARY_JUMP:
            fx_jump[FP_BOUNDARY, WIDE](i, u, t, q)
        elif STEP == FX_JUMP:
            fx_jump[FP_BETWEEN, WIDE](i, u, t, q)
        elif STEP == FX_ALONG_AXIS:
            fx_along_axis[WIDE](i, u, t, q)
        elif STEP == FX_CELL_SUM:
            fx_cell_sum[WIDE](i, u, t, q)
        elif STEP == FX_NODE_SLOPES:
            fx_node_slopes[WIDE](i, u, t, q)
        elif STEP == FX_DIVIDE:  # a1 word at, a2 the words a row: a row's words but the first divided by it
            var weight = u.load(q.a1 + t * q.a2)
            for e in range(1, q.a2):
                u.store(q.a1 + t * q.a2 + e, ddiv(u.load(q.a1 + t * q.a2 + e), weight))
        elif STEP == FX_RECOVERED:
            fx_recovered[WIDE](i, u, t, q)
        elif STEP == FX_ROOT:  # a1 word at, a2 out at
            putw[WIDE](i, q.a2 + t, dsqrt(u.load(q.a1 + t)))
        elif STEP == FX_KEY:  # a1 at, a2 the key word at: the largest size first
            u.store(q.a2 + t, sort_key(0x7FFFFFFF - (Int(i.load(q.a1 + t)) & 0x7FFFFFFF)))
        elif STEP == FX_SQUARES:  # a1 at, a2 the order at, a3 word at
            var x = numw[WIDE](i, q.a1 + Int(i.load(q.a2 + t)))
            u.store(q.a3 + t, dmul(x, x))
        else:
            comptime assert STEP == FX_MARK, "fem/error_cells.mojo: a step"
            # a1 the order at (the largest first), a2 how many are taken, a3 out at, a4 the sizes at: a cell of size 0 is never taken
            var cell = Int(i.load(q.a1 + t))
            i.store(q.a3 + cell, Int32(1) if t < q.a2 and (Int(i.load(q.a4 + cell)) & 0x7FFFFFFF) != 0 else Int32(0))
