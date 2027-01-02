# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF EVERY STEP OF A FORM GIVEN AS A PROGRAM (lane S12, 2027-01-01): `FormBody.step[STEP]`, which fem/cells.mojo `FemBody` runs for the
numbers from FM_FIRST on. The words are fem/form_words.mojo's; the program itself runs between two of these steps (fem/form_program.mojo).

AN ITEM is a cell, a tagged facet of the boundary or a facet between two cells, by the step's part. At a point q of the item's rule, on each
of its sides: J = sum over the geometry's nodes of X_v (grad g_v)^T, completed to 3 x 3 by unit vectors normal to the cell where the points have
more coordinates than the cell has dimensions, so that one inverse gives the gradients along a surface and det J its measure; G_a = J^-T grad phi_a;
over a facet N = det J J^-T N_ref, N_ref the reference cell's outward normal times the facet's measure, ds = |N|, n = N / ds, h = det J / ds.
W is the weight times det J or ds. With T_a = (phi_a, G_a) and U = (u, grad u):

  FM_SUM        r_(a,i) = sum over q of W f_i . T_a                       f the program's answers
  FM_MATRIX     K_(a,i)(b,j) = sum over q of W T_a . (d f_i / d U_j) T_b    the slopes the program's own (usermodel/eval.mojo)
  FM_COTANGENT  W (v, grad v), what reaches the answers of a number v . R
  FM_BACK       what reached U, to the unknowns: sum over q of Ubar_j . T_b
  FM_PLACE      what reached the geometry, to its nodes

THE WAY BACK TO THE GEOMETRY. At a point the number is W q1, q1 = sum of f . (v, grad v). A gradient g = J^-T ghat that b reached gives J the
matrix -g (J^-1 b)^T, grad v among them with b = W f1; det J that d reached gives d det J J^-T; N that b reached gives
(N . b) J^-T - N (J^-1 b)^T. ds gets w q1, and from h: d h = d det / ds - h d ds / ds; n gives N (nbar - n (n . nbar)) / ds. X_v gets
Jbar grad g_v, and xbar g_v for the place. Of a surface J^-1 stands for J's pseudo-inverse J+, and g = J+^T ghat turns with the surface:
d g = -J+^T dJ^T g + C C^T dJ J+ g, C the unit normals, which gives J the further matrix C (C^T b) (J+ g)^T.

THE - SIDE'S POINT. Two cells list a shared facet's vertices in orders of their own. The point has the same shares of the facet's vertices on
both sides, so its place in the - cell is the sum of those shares times that cell's corners, and the - side's row is made there by `fe_basis`.

Every number is a float64 word, every sum in the order written. An item writes its own words, or takes an atomic maximum. No launch, no
allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, dlt, dmin, dmul, dsqrt, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from std.memory import bitcast
from fem.forms import FemCell, fe_add, fe_invert, fe_tagged, fe_turn, fe_zero
from fem.form_words import (
    FF_BASE, FF_BS, FF_COMP, FF_LOCAL, FF_MAP, FF_NB, FF_NODE, FF_ROW, FF_TAB, FG_BAD, FG_COMPS, FG_CORNERS, FG_FIELDS_N, FG_FVERTS, FG_GD,
    FG_GIVEN, FG_GIVEN_MODE, FG_GIVEN_N, FG_GMAP, FG_GPTS, FG_GTAB, FG_LOCALS, FG_NF, FG_NFV, FG_NG, FG_NODES, FG_NORMALS, FG_NV, FG_ROW,
    FG_SCR, FG_SCRW, FG_SIDE, FG_TD, FG_VERTS, FM_AXPY, FM_BACK, FM_COTANGENT, FM_DIAGONAL, FM_DIVIDE, FM_GATHER, FM_GIVEN_BACK, FM_GIVEN_ROWS,
    FM_FROM_SINGLE, FM_TO_SINGLE, FM_HAS_TAG, FM_HOLD, FM_INPUTS, FM_MASK, FM_MATRIX, FM_MATRIX_ROWS, FM_OWNER, FM_PAIR, FM_PLACE, FM_PLACE_ROWS,
    FM_ROWS, FM_SQUARE, FM_STARTS, FM_SUM, FM_TAKE_PAIR, FM_TAKE_TAG, FM_TURN_BACK, FORM_PARTS, FP_BETWEEN, FP_CELLS, FT_COLS, FT_IN, FT_NQ,
    FT_OUT, FT_OWN, FT_TABLE, ff, fg, form_first_u, form_sides, form_slopes, ft,
)
from fem.reference import FE_NODE_WORDS, fe_basis, fe_share
from fem.words import (
    FB_FOLDED, FB_VOLUME, FM_CELL, FM_CONSTANT, FQ_FACETS, FQ_NF, FQ_NFV, FQ_TAG, FQ_TAGS, FQ_THITS, copyw, f32w, numw,
    put32, putw, sp, zerow,
)
from formats.sparse_make_body import sort_key


struct FormItem(ImplicitlyCopyable, Movable):
    """What an item reads of the description once."""
    var g: Int
    var gd: Int
    var td: Int
    var ng: Int
    var comps: Int
    var locals: Int
    var nodes: Int
    var fields: Int
    var scr: Int     # its words
    var side: Int    # of one side
    var tmp: Int     # nine words
    var steady: Bool  # a straight simplex: one J for every point
    var level: Bool   # and one gradient of every function

    @always_inline
    def __init__(out self, i: StepInt32s, g: Int, t: Int):
        self.g = g
        self.gd = fg(i, g, FG_GD)
        self.td = fg(i, g, FG_TD)
        self.ng = fg(i, g, FG_NG)
        self.comps = fg(i, g, FG_COMPS)
        self.locals = fg(i, g, FG_LOCALS)
        self.nodes = fg(i, g, FG_NODES)
        self.fields = fg(i, g, FG_FIELDS_N)
        var words = fg(i, g, FG_SCRW)
        self.scr = fg(i, g, FG_SCR) + t * words
        self.side = fg(i, g, FG_SIDE)
        self.tmp = self.scr + words - 9
        self.steady = self.ng == self.td + 1
        self.level = self.steady and self.nodes == self.fields * self.ng

    @always_inline
    def frame(self, side: Int) -> Int:
        """A side's words: J, its inverse, its functions' gradients."""
        return self.scr + side * self.side


@always_inline
def fm_owner[P: Int](i: StepInt32s, m: FormItem, t: Int, side: Int) -> Int:
    """Of a facet: a side's cell times the facets of a cell, plus the facet's number there."""
    return Int(i.load(ft(i, m.g, P, FT_OWN) + t * form_sides(P) + side)) - 1


@always_inline
def fm_cell[P: Int](i: StepInt32s, m: FormItem, t: Int, side: Int) -> Int:
    comptime if P == FP_CELLS:
        return t
    else:
        return fm_owner[P](i, m, t, side) // fg(i, m.g, FG_NF)


@always_inline
def fm_row[P: Int](i: StepInt32s, m: FormItem, t: Int, p: Int) -> Int:
    """The table's row of point p on the item's first side."""
    var at = p
    comptime if P != FP_CELLS:
        at += (fm_owner[P](i, m, t, 0) % fg(i, m.g, FG_NF)) * ft(i, m.g, P, FT_NQ)
    return ft(i, m.g, P, FT_TABLE) + at * fg(i, m.g, FG_ROW)


@always_inline
def fm_beside(i: StepInt32s, u: StepUInt64s, m: FormItem, t: Int, row: Int) -> Int:
    """The row of the same point on the - side (module note), made in the item's words."""
    var g = m.g
    var nf = fg(i, g, FG_NF)
    var nv = fg(i, g, FG_NV)
    var nfv = fg(i, g, FG_NFV)
    var mine = fm_owner[FP_BETWEEN](i, m, t, 0)
    var other = fm_owner[FP_BETWEEN](i, m, t, 1)
    var verts = fg(i, g, FG_VERTS)
    var local = fg(i, g, FG_FVERTS)
    var corners = fg(i, g, FG_CORNERS)
    var here = row + fg(i, g, FG_ROW) - 3
    var x0 = D64_ZERO
    var x1 = D64_ZERO
    var x2 = D64_ZERO
    for j in range(nfv):
        var a = Int(i.load(local + (mine % nf) * nfv + j))
        var vertex = i.load(verts + (mine // nf) * nv + a)
        var b = 0
        for l in range(nfv):
            var near = Int(i.load(local + (other % nf) * nfv + l))
            if i.load(verts + (other // nf) * nv + near) == vertex:
                b = near
        var share = fe_share(nv == m.td + 1, m.td, a, u.load(here), u.load(here + 1), u.load(here + 2))
        x0 = dadd(x0, dmul(share, u.load(corners + 3 * b)))
        x1 = dadd(x1, dmul(share, u.load(corners + 3 * b + 1)))
        x2 = dadd(x2, dmul(share, u.load(corners + 3 * b + 2)))
    var to = m.scr + 2 * m.side
    u.store(to, u.load(row))
    _fm_functions(i, u, fg(i, g, FG_GTAB), m.ng, x0, x1, x2, to + 1)
    for f in range(m.fields):
        _fm_functions(i, u, ff(i, g, f, FF_TAB), ff(i, g, f, FF_NB), x0, x1, x2, to + ff(i, g, f, FF_ROW))
    return to


@always_inline
def _fm_functions(i: StepInt32s, u: StepUInt64s, tab: Int, nb: Int, x0: D64, x1: D64, x2: D64, to: Int):
    """An element's values and, behind them, its reference gradients, as a table's row holds them."""
    for a in range(nb):
        var one = fe_basis(i, tab + FE_NODE_WORDS * a, x0, x1, x2)
        u.store(to + a, one[0])
        for k in range(3):
            u.store(to + nb + 3 * a + k, one[1 + k])


@always_inline
def fm_frame[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, cell: Int, row: Int, at: Int) -> D64:
    """J at the row's point, completed (module note), and its inverse into the eighteen words at `at`; its determinant."""
    var map = fg(i, m.g, FG_GMAP) + cell * m.ng
    var points = fg(i, m.g, FG_GPTS)
    var slopes = row + 1 + m.ng
    for a in range(3):
        for r in range(3):
            var total = D64_ONE if a == r else D64_ZERO
            if a < m.gd and r < m.td:
                total = D64_ZERO
                for v in range(m.ng):
                    total = dadd(total, dmul(numw[WIDE](i, points + Int(i.load(map + v)) * m.gd + a), u.load(slopes + 3 * v + r)))
            u.store(at + 3 * a + r, total)
    if m.gd > m.td:
        var ax = u.load(at)
        var ay = u.load(at + 3)
        var az = u.load(at + 6)
        if m.gd == 2:  # a curve in the plane: the second column is its unit normal
            var size = dsqrt(dadd(dmul(ax, ax), dmul(ay, ay)))
            u.store(at + 1, ddiv(dsub(D64_ZERO, ay), size))
            u.store(at + 4, ddiv(ax, size))
        else:
            if m.td == 1:  # a curve in space: a unit vector across it, by the axis it leans on least
                var least = 0
                var lean = dabs(ax)
                if dlt(dabs(ay), lean):
                    least = 1
                    lean = dabs(ay)
                if dlt(dabs(az), lean):
                    least = 2
                var bx = D64_ZERO
                var by = D64_ZERO
                var bz = D64_ZERO
                if least == 0:
                    by = az
                    bz = dsub(D64_ZERO, ay)
                elif least == 1:
                    bx = dsub(D64_ZERO, az)
                    bz = ax
                else:
                    bx = ay
                    by = dsub(D64_ZERO, ax)
                var size = dsqrt(dadd(dadd(dmul(bx, bx), dmul(by, by)), dmul(bz, bz)))
                u.store(at + 1, ddiv(bx, size))
                u.store(at + 4, ddiv(by, size))
                u.store(at + 7, ddiv(bz, size))
            var sx = u.load(at + 1)
            var sy = u.load(at + 4)
            var sz = u.load(at + 7)
            var nx = dsub(dmul(ay, sz), dmul(az, sy))
            var ny = dsub(dmul(az, sx), dmul(ax, sz))
            var nz = dsub(dmul(ax, sy), dmul(ay, sx))
            var size = dsqrt(dadd(dadd(dmul(nx, nx), dmul(ny, ny)), dmul(nz, nz)))
            u.store(at + 2, ddiv(nx, size))
            u.store(at + 5, ddiv(ny, size))
            u.store(at + 8, ddiv(nz, size))
    return fe_invert(u, at)


@always_inline
def fm_normal(i: StepInt32s, u: StepUInt64s, m: FormItem, owner: Int, frame: Int, det: D64) -> D64:
    """N = det J J^-T N_ref of the facet (module note) into the item's words tmp .. tmp + 2; ds, its length."""
    var ref_normal = fg(i, m.g, FG_NORMALS) + 3 * (owner % fg(i, m.g, FG_NF))
    var square = D64_ZERO
    for k in range(3):
        var total = D64_ZERO
        for r in range(3):
            total = dadd(total, dmul(u.load(frame + 9 + 3 * r + k), u.load(ref_normal + r)))
        total = dmul(total, det)
        u.store(m.tmp + k, total)
        square = dadd(square, dmul(total, total))
    return dsqrt(square)


struct FormPoint(ImplicitlyCopyable, Movable):
    """A point of an item: its rows, its determinants, ds (1 over a cell), its weight, and its height h over a facet."""
    var row: Int
    var beside: Int
    var det: D64
    var other: D64
    var ds: D64
    var w: D64
    var h: D64
    var far: Bool  # h is the - side's

    @always_inline
    def __init__(out self):
        self.row = 0
        self.beside = 0
        self.det = D64_ONE
        self.other = D64_ONE
        self.ds = D64_ONE
        self.w = D64_ZERO
        self.h = D64_ZERO
        self.far = False

    @always_inline
    def row_of(self, side: Int) -> Int:
        return self.row if side == 0 else self.beside


@always_inline
def fm_gradients(i: StepInt32s, u: StepUInt64s, m: FormItem, row: Int, frame: Int):
    """G_a of every field's functions, behind the side's J and inverse."""
    for f in range(m.fields):
        var nb = ff(i, m.g, f, FF_NB)
        fe_turn(u, frame + 9, row + ff(i, m.g, f, FF_ROW) + nb, nb, m.gd, m.td, frame + 18 + 3 * ff(i, m.g, f, FF_NODE))


@always_inline
def fm_open[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, t: Int, p: Int, mut at: FormPoint) -> Bool:
    """Point p of item t: `at`, and the sides' frames in the item's words; over a facet N in tmp .. tmp + 2, the + side's. False: a cell or a facet
    of no or of negative extent. What is one for all points of a straight simplex is made at its first."""
    at.row = fm_row[P](i, m, t, p)
    var sound = True
    if p == 0 or not m.steady:
        at.det = fm_frame[WIDE](i, u, m, fm_cell[P](i, m, t, 0), at.row, m.frame(0))
        sound = dgt(at.det, D64_ZERO)
    if p == 0 or not m.level:
        fm_gradients(i, u, m, at.row, m.frame(0))
    comptime if P == FP_BETWEEN:
        at.beside = fm_beside(i, u, m, t, at.row)
        if p == 0 or not m.steady:
            at.other = fm_frame[WIDE](i, u, m, fm_cell[P](i, m, t, 1), at.beside, m.frame(1))
            sound = sound and dgt(at.other, D64_ZERO)
        if p == 0 or not m.level:
            fm_gradients(i, u, m, at.beside, m.frame(1))
    comptime if P == FP_CELLS:
        at.w = dmul(u.load(at.row), at.det)
    else:
        if p == 0 or not m.steady:
            var far = D64_ZERO
            comptime if P == FP_BETWEEN:
                far = ddiv(at.other, fm_normal(i, u, m, fm_owner[P](i, m, t, 1), m.frame(1), at.other))
            at.ds = fm_normal(i, u, m, fm_owner[P](i, m, t, 0), m.frame(0), at.det)
            sound = sound and dgt(at.ds, D64_ZERO)
            at.h = ddiv(at.det, at.ds)
            comptime if P == FP_BETWEEN:
                at.far = dlt(far, at.h)
                at.h = dmin(far, at.h)
        at.w = dmul(u.load(at.row), at.ds)
    return sound


@always_inline
def fm_unknown[P: Int](i: StepInt32s, m: FormItem, t: Int, r: Int) -> Int:
    """The unknown of the item's local one r: side after side, field after field, node after node, component after component."""
    var side = r // m.locals
    var within = r - side * m.locals
    var f = 0
    while f + 1 < m.fields and within >= ff(i, m.g, f + 1, FF_LOCAL):
        f += 1
    within -= ff(i, m.g, f, FF_LOCAL)
    var bs = ff(i, m.g, f, FF_BS)
    var node = Int(i.load(ff(i, m.g, f, FF_MAP) + fm_cell[P](i, m, t, side) * ff(i, m.g, f, FF_NB) + within // bs))
    return ff(i, m.g, f, FF_BASE) + node * bs + within % bs


@always_inline
def fm_inputs[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """A point's inputs (fem/form_words.mojo), for every point of the item."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var width = ft(i, m.g, P, FT_IN)
    var given_n = fg(i, m.g, FG_GIVEN_N)
    var along = q.a3 != 0  # a direction: the rest does not move
    var at = FormPoint()
    var flat = False
    for p in range(nq):
        if not fm_open[P, WIDE](i, u, m, t, p, at):
            flat = True
        var to = q.a2 + (t * nq + p) * width
        if along:
            for k in range(m.gd):
                zerow[WIDE](i, to + k)
        else:
            fm_place_of[WIDE](i, u, m, fm_cell[P](i, m, t, 0), at.row, to)
        for side in range(form_sides(P)):
            var first = to + form_first_u(m.gd, m.comps, side)
            _fm_values[WIDE](i, u, m, fm_cell[P](i, m, t, side), at.row_of(side), m.frame(side), q.a1, first, first + m.comps)
        var behind = to + m.gd + form_slopes(m.gd, m.comps, P)
        comptime if P != FP_CELLS:
            for k in range(m.gd):
                putw[WIDE](i, behind + k, D64_ZERO if along else ddiv(u.load(m.tmp + k), at.ds))
            putw[WIDE](i, behind + m.gd, D64_ZERO if along else at.h)
            behind += m.gd + 1
        for side in range(form_sides(P)):
            if along:
                for c in range(given_n):
                    zerow[WIDE](i, behind + side * given_n + c)
            else:
                fm_given_values[WIDE](i, u, m, fm_cell[P](i, m, t, side), at.row_of(side), behind + side * given_n)
    if flat:
        i.raise_to(fg(i, m.g, FG_BAD) + FB_VOLUME, Int32(1))


@always_inline
def fm_place_of[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, cell: Int, row: Int, to: Int):
    """Where the row's point of the cell stands."""
    var map = fg(i, m.g, FG_GMAP) + cell * m.ng
    for k in range(m.gd):
        var x = D64_ZERO
        for v in range(m.ng):
            x = dadd(x, dmul(u.load(row + 1 + v), numw[WIDE](i, fg(i, m.g, FG_GPTS) + Int(i.load(map + v)) * m.gd + k)))
        putw[WIDE](i, to + k, x)


@always_inline
def fm_given_values[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, cell: Int, row: Int, to: Int):
    """The given fields' values at the row's point of the cell."""
    var n = fg(i, m.g, FG_GIVEN_N)
    var mode = fg(i, m.g, FG_GIVEN_MODE)
    var given = fg(i, m.g, FG_GIVEN)
    for c in range(n):
        var x = D64_ZERO
        if mode == FM_CONSTANT:
            x = numw[WIDE](i, given + c)
        elif mode == FM_CELL:
            x = numw[WIDE](i, given + cell * n + c)
        else:  # a row a node of the first field
            var nb = ff(i, m.g, 0, FF_NB)
            for a in range(nb):
                var node = Int(i.load(ff(i, m.g, 0, FF_MAP) + cell * nb + a))
                x = dadd(x, dmul(u.load(row + ff(i, m.g, 0, FF_ROW) + a), numw[WIDE](i, given + node * n + c)))
        putw[WIDE](i, to + c, x)


@always_inline
def _fm_values[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, cell: Int, row: Int, frame: Int, state: Int, to: Int, slopes_to: Int):
    """u (at `to`) and grad u (at `slopes_to`, a row a component) at a side's point, from the unknowns' numbers at `state`."""
    for f in range(m.fields):
        var nb = ff(i, m.g, f, FF_NB)
        var bs = ff(i, m.g, f, FF_BS)
        var map = ff(i, m.g, f, FF_MAP) + cell * nb
        var first = state + ff(i, m.g, f, FF_BASE)
        var comp = ff(i, m.g, f, FF_COMP)
        var phi = row + ff(i, m.g, f, FF_ROW)
        var slopes = frame + 18 + 3 * ff(i, m.g, f, FF_NODE)
        for c in range(bs):
            var total = D64_ZERO
            for a in range(nb):
                total = dadd(total, dmul(u.load(phi + a), numw[WIDE](i, first + Int(i.load(map + a)) * bs + c)))
            putw[WIDE](i, to + comp + c, total)
            for k in range(m.gd):
                total = D64_ZERO
                for a in range(nb):
                    total = dadd(total, dmul(u.load(slopes + 3 * a + k), numw[WIDE](i, first + Int(i.load(map + a)) * bs + c)))
                putw[WIDE](i, slopes_to + (comp + c) * m.gd + k, total)


@always_inline
def _fm_scatter(i: StepInt32s, u: StepUInt64s, m: FormItem, f: Int, c: Int, row: Int, frame: Int, first: D64, rest: Int, gd: Int, to: Int):
    """`first` phi_a + sum over k < gd of word rest + k times G_ak, added to the words `to` + a bs + c of field f's nodes a."""
    var nb = ff(i, m.g, f, FF_NB)
    var bs = ff(i, m.g, f, FF_BS)
    var phi = row + ff(i, m.g, f, FF_ROW)
    var slopes = frame + 18 + 3 * ff(i, m.g, f, FF_NODE)
    for a in range(nb):
        var total = dmul(first, u.load(phi + a))
        for k in range(gd):
            total = dadd(total, dmul(u.load(rest + k), u.load(slopes + 3 * a + k)))
        fe_add(u, to + a * bs + c, total)


@always_inline
def fm_sum[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """The item's numbers of the residual from the program's answers."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var outs = ft(i, m.g, P, FT_OUT)
    var cols = ft(i, m.g, P, FT_COLS)
    var n = form_sides(P) * m.locals
    var values = q.a2 + t * n
    fe_zero(u, values, n)
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        for side in range(form_sides(P)):
            for f in range(m.fields):
                for c in range(ff(i, m.g, f, FF_BS)):
                    var answer = q.a1 + (t * nq + p) * outs + (side * m.comps + ff(i, m.g, f, FF_COMP) + c) * cols
                    for k in range(cols - 1):
                        u.store(m.tmp + 3 + k, dmul(at.w, numw[WIDE](i, answer + 1 + k)))
                    _fm_scatter(i, u, m, f, c, at.row_of(side), m.frame(side), dmul(at.w, numw[WIDE](i, answer)), m.tmp + 3, cols - 1,
                                values + side * m.locals + ff(i, m.g, f, FF_LOCAL))


@always_inline
def fm_matrix[P: Int, DIAGONAL: Bool, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """The item's matrix, or its diagonal, from the program's slopes: of every trial function first the column W (d f / d U) T_b, once, then its
    products with the test functions."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var outs = ft(i, m.g, P, FT_OUT)
    var cols = ft(i, m.g, P, FT_COLS)
    var slopes_n = form_slopes(m.gd, m.comps, P)
    var n = form_sides(P) * m.locals
    var size = n if DIAGONAL else n * n
    var values = q.a2 + t * size
    fe_zero(u, values, size)
    var column = m.scr + 2 * m.side + fg(i, m.g, FG_ROW)
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        var table = q.a1 + (t * nq + p) * slopes_n * outs
        for s2 in range(form_sides(P)):
            for f2 in range(m.fields):
                var nb2 = ff(i, m.g, f2, FF_NB)
                var bs2 = ff(i, m.g, f2, FF_BS)
                var phi2 = at.row_of(s2) + ff(i, m.g, f2, FF_ROW)
                var g2 = m.frame(s2) + 18 + 3 * ff(i, m.g, f2, FF_NODE)
                for c2 in range(bs2):
                    var comp2 = ff(i, m.g, f2, FF_COMP) + c2
                    var by_value = table + (s2 * m.comps * (1 + m.gd) + comp2) * outs
                    var by_slope = table + (s2 * m.comps * (1 + m.gd) + m.comps + comp2 * m.gd) * outs
                    for b in range(nb2):
                        var trial = s2 * m.locals + ff(i, m.g, f2, FF_LOCAL) + b * bs2 + c2
                        for o in range(outs):
                            var total = dmul(numw[WIDE](i, by_value + o), u.load(phi2 + b))
                            for k in range(m.gd):
                                total = dadd(total, dmul(numw[WIDE](i, by_slope + k * outs + o), u.load(g2 + 3 * b + k)))
                            u.store(column + o, dmul(at.w, total))
                        comptime if DIAGONAL:
                            var mine = column + (s2 * m.comps + comp2) * cols
                            var total = dmul(u.load(mine), u.load(phi2 + b))
                            for k in range(cols - 1):
                                total = dadd(total, dmul(u.load(mine + 1 + k), u.load(g2 + 3 * b + k)))
                            fe_add(u, values + trial, total)
                        else:
                            for side in range(form_sides(P)):
                                for f in range(m.fields):
                                    var nb = ff(i, m.g, f, FF_NB)
                                    var bs = ff(i, m.g, f, FF_BS)
                                    var phi = at.row_of(side) + ff(i, m.g, f, FF_ROW)
                                    var g1 = m.frame(side) + 18 + 3 * ff(i, m.g, f, FF_NODE)
                                    for c in range(bs):
                                        var mine = column + (side * m.comps + ff(i, m.g, f, FF_COMP) + c) * cols
                                        for a in range(nb):
                                            var total = dmul(u.load(mine), u.load(phi + a))
                                            for k in range(cols - 1):
                                                total = dadd(total, dmul(u.load(mine + 1 + k), u.load(g1 + 3 * a + k)))
                                            fe_add(u, values + (side * m.locals + ff(i, m.g, f, FF_LOCAL) + a * bs + c) * n + trial, total)


@always_inline
def fm_cotangent[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """W (v, grad v) as the answers lie, from the test function's inputs."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var outs = ft(i, m.g, P, FT_OUT)
    var cols = ft(i, m.g, P, FT_COLS)
    var width = ft(i, m.g, P, FT_IN)
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        for side in range(form_sides(P)):
            var v = q.a1 + (t * nq + p) * width + form_first_u(m.gd, m.comps, side)
            for c in range(m.comps):
                var to = q.a2 + (t * nq + p) * outs + (side * m.comps + c) * cols
                putw[WIDE](i, to, dmul(at.w, numw[WIDE](i, v + c)))
                for k in range(cols - 1):
                    putw[WIDE](i, to + 1 + k, dmul(at.w, numw[WIDE](i, v + m.comps + c * m.gd + k)))


@always_inline
def fm_back[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What reached u and grad u at the item's points, to its unknowns."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var width = ft(i, m.g, P, FT_IN)
    var n = form_sides(P) * m.locals
    var values = q.a2 + t * n
    fe_zero(u, values, n)
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        for side in range(form_sides(P)):
            var reached = q.a1 + (t * nq + p) * width + form_first_u(m.gd, m.comps, side)
            for f in range(m.fields):
                for c in range(ff(i, m.g, f, FF_BS)):
                    var comp = ff(i, m.g, f, FF_COMP) + c
                    for k in range(m.gd):
                        u.store(m.tmp + 3 + k, numw[WIDE](i, reached + m.comps + comp * m.gd + k))
                    _fm_scatter(i, u, m, f, c, at.row_of(side), m.frame(side), numw[WIDE](i, reached + comp), m.tmp + 3, m.gd,
                                values + side * m.locals + ff(i, m.g, f, FF_LOCAL))


@always_inline
def _fm_turned(u: StepUInt64s, inverse: Int, r: Int, b0: D64, b1: D64, b2: D64) -> D64:
    """Component r of J^-1 b."""
    return dadd(dadd(dmul(u.load(inverse + 3 * r), b0), dmul(u.load(inverse + 3 * r + 1), b1)), dmul(u.load(inverse + 3 * r + 2), b2))


@always_inline
def _fm_gradient_back(u: StepUInt64s, m: FormItem, frame: Int, row: Int, g0: D64, g1: D64, g2: D64, b0: D64, b1: D64, b2: D64, xbar: Int):
    """A gradient g = J^-T ghat that b reached: J gets -g (J^-1 b)^T, the nodes of the geometry that times their slopes."""
    for r in range(m.td):
        var turned = _fm_turned(u, frame + 9, r, b0, b1, b2)
        for a in range(m.gd):
            var g = g0 if a == 0 else (g1 if a == 1 else g2)
            var amount = dmul(g, turned)
            for v in range(m.ng):
                var to = xbar + v * m.gd + a
                u.store(to, dsub(u.load(to), dmul(amount, u.load(row + 1 + m.ng + 3 * v + r))))
    for c in range(m.td, m.gd):  # a surface turns: along each unit normal c of it, c (c . b) (J^-1 g)^T
        var lift = dadd(dadd(dmul(u.load(frame + c), b0), dmul(u.load(frame + 3 + c), b1)), dmul(u.load(frame + 6 + c), b2))
        for r in range(m.td):
            var amount = dmul(lift, _fm_turned(u, frame + 9, r, g0, g1, g2))
            for a in range(m.gd):
                var part = dmul(u.load(frame + 3 * a + c), amount)
                for v in range(m.ng):
                    fe_add(u, xbar + v * m.gd + a, dmul(part, u.load(row + 1 + m.ng + 3 * v + r)))


@always_inline
def _fm_size_back(u: StepUInt64s, m: FormItem, frame: Int, row: Int, amount: D64, xbar: Int):
    """J gets amount J^-T."""
    for a in range(m.gd):
        for r in range(m.td):
            var part = dmul(amount, u.load(frame + 9 + 3 * r + a))
            for v in range(m.ng):
                fe_add(u, xbar + v * m.gd + a, dmul(part, u.load(row + 1 + m.ng + 3 * v + r)))


@always_inline
def _word_or_zero[WIDE: Bool](i: StepInt32s, at: Int, k: Int, gd: Int) -> D64:
    return numw[WIDE](i, at + k) if k < gd else D64_ZERO


@always_inline
def fm_place[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What reached the geometry of the item's cells, to their nodes (module note)."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var outs = ft(i, m.g, P, FT_OUT)
    var cols = ft(i, m.g, P, FT_COLS)
    var width = ft(i, m.g, P, FT_IN)
    var each = m.ng * m.gd
    var xbar = q.a5 + t * form_sides(P) * each
    fe_zero(u, xbar, form_sides(P) * each)
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        var point = (t * nq + p) * width
        var total = D64_ZERO  # q1
        for side in range(form_sides(P)):
            var frame = m.frame(side)
            var row = at.row_of(side)
            var mine = xbar + side * each
            var first = form_first_u(m.gd, m.comps, side)
            for c in range(m.comps):
                var answer = q.a2 + (t * nq + p) * outs + (side * m.comps + c) * cols
                total = dadd(total, dmul(numw[WIDE](i, answer), numw[WIDE](i, q.a3 + point + first + c)))
                var behind = point + first + m.comps + c * m.gd
                if cols > 1:
                    for k in range(m.gd):
                        total = dadd(total, dmul(numw[WIDE](i, answer + 1 + k), numw[WIDE](i, q.a3 + behind + k)))
                    _fm_gradient_back(u, m, frame, row, _word_or_zero[WIDE](i, q.a3 + behind, 0, m.gd), _word_or_zero[WIDE](i, q.a3 + behind, 1, m.gd),
                                      _word_or_zero[WIDE](i, q.a3 + behind, 2, m.gd), dmul(at.w, _word_or_zero[WIDE](i, answer + 1, 0, m.gd)),
                                      dmul(at.w, _word_or_zero[WIDE](i, answer + 1, 1, m.gd)), dmul(at.w, _word_or_zero[WIDE](i, answer + 1, 2, m.gd)), mine)
                _fm_gradient_back(u, m, frame, row, _word_or_zero[WIDE](i, q.a4 + behind, 0, m.gd), _word_or_zero[WIDE](i, q.a4 + behind, 1, m.gd),
                                  _word_or_zero[WIDE](i, q.a4 + behind, 2, m.gd), _word_or_zero[WIDE](i, q.a1 + behind, 0, m.gd),
                                  _word_or_zero[WIDE](i, q.a1 + behind, 1, m.gd), _word_or_zero[WIDE](i, q.a1 + behind, 2, m.gd), mine)
        for v in range(m.ng):  # the place
            for k in range(m.gd):
                fe_add(u, xbar + v * m.gd + k, dmul(u.load(at.row + 1 + v), numw[WIDE](i, q.a1 + point + k)))
        var reached = dmul(u.load(at.row), total)
        comptime if P == FP_CELLS:
            _fm_size_back(u, m, m.frame(0), at.row, dmul(reached, at.det), xbar)
        else:
            var behind = point + m.gd + form_slopes(m.gd, m.comps, P)
            var by_h = numw[WIDE](i, q.a1 + behind + m.gd)
            # h is the nearer side's det / ds: that side's det and that side's own ds take it
            var far = 1 if at.far else 0
            var side_det = at.other if at.far else at.det
            var by_det = ddiv(by_h, at.ds)
            _fm_size_back(u, m, m.frame(far), at.row_of(far), dmul(by_det, side_det), xbar + far * each)
            var by_ds = dsub(D64_ZERO, ddiv(dmul(by_h, at.h), at.ds))
            comptime if P == FP_BETWEEN:
                if at.far:  # (the - side's own N, whose length is the same ds)
                    _ = fm_normal(i, u, m, fm_owner[P](i, m, t, 1), m.frame(1), at.other)
                    _fm_normal_back(u, m, m.frame(1), at.beside, at.ds, by_ds, D64_ZERO, D64_ZERO, D64_ZERO, xbar + each)
                    _ = fm_normal(i, u, m, fm_owner[P](i, m, t, 0), m.frame(0), at.det)
                    by_ds = D64_ZERO
            _fm_normal_back(u, m, m.frame(0), at.row, at.ds, dadd(reached, by_ds), _word_or_zero[WIDE](i, q.a1 + behind, 0, m.gd),
                            _word_or_zero[WIDE](i, q.a1 + behind, 1, m.gd), _word_or_zero[WIDE](i, q.a1 + behind, 2, m.gd), xbar)


@always_inline
def _fm_normal_back(u: StepUInt64s, m: FormItem, frame: Int, row: Int, ds: D64, by_ds: D64, n0: D64, n1: D64, n2: D64, xbar: Int):
    """What reached ds and the unit normal (n0, n1, n2), through N (the item's words tmp .. tmp + 2), to the geometry."""
    var u0 = ddiv(u.load(m.tmp), ds)
    var u1 = ddiv(u.load(m.tmp + 1), ds)
    var u2 = ddiv(u.load(m.tmp + 2), ds)
    var along = dadd(dadd(dmul(u0, n0), dmul(u1, n1)), dmul(u2, n2))
    var b0 = dadd(ddiv(dsub(n0, dmul(u0, along)), ds), dmul(by_ds, u0))
    var b1 = dadd(ddiv(dsub(n1, dmul(u1, along)), ds), dmul(by_ds, u1))
    var b2 = dadd(ddiv(dsub(n2, dmul(u2, along)), ds), dmul(by_ds, u2))
    var size = dadd(dadd(dmul(u.load(m.tmp), b0), dmul(u.load(m.tmp + 1), b1)), dmul(u.load(m.tmp + 2), b2))
    _fm_size_back(u, m, frame, row, size, xbar)
    _fm_gradient_back(u, m, frame, row, u.load(m.tmp), u.load(m.tmp + 1), u.load(m.tmp + 2), b0, b1, b2, xbar)


@always_inline
def fm_given_width(i: StepInt32s, m: FormItem, sides: Int) -> Int:
    """The words of an item's gradient in the given numbers: one number all over gets both sides' together."""
    var mode = fg(i, m.g, FG_GIVEN_MODE)
    var n = fg(i, m.g, FG_GIVEN_N)
    if mode == FM_CONSTANT:
        return n
    return sides * n * (1 if mode == FM_CELL else ff(i, m.g, 0, FF_NB))


@always_inline
def fm_given_back[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What reached the given fields' values at the item's points, to their numbers."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var width = ft(i, m.g, P, FT_IN)
    var n = fg(i, m.g, FG_GIVEN_N)
    var mode = fg(i, m.g, FG_GIVEN_MODE)
    var size = fm_given_width(i, m, form_sides(P))
    var nb = ff(i, m.g, 0, FF_NB)
    var values = q.a2 + t * size
    fe_zero(u, values, size)
    for p in range(nq):
        var row = fm_row[P](i, m, t, p)
        for side in range(form_sides(P)):
            var reached = q.a1 + (t * nq + p) * width + width - (form_sides(P) - side) * n
            if mode == FM_CONSTANT or mode == FM_CELL:
                var to = values + (side * n if mode == FM_CELL else 0)
                for c in range(n):
                    fe_add(u, to + c, numw[WIDE](i, reached + c))
                continue
            if side == 1:
                row = fm_beside(i, u, m, t, row)
            for a in range(nb):
                for c in range(n):
                    fe_add(u, values + (side * nb + a) * n + c, dmul(u.load(row + ff(i, m.g, 0, FF_ROW) + a), numw[WIDE](i, reached + c)))


@always_inline
def fm_given_rows[P: Int](i: StepInt32s, t: Int, q: StepInts):
    """Where each of the item's given numbers stands (a number a cell, or a row a node)."""
    var m = FormItem(i, q.a0, t)
    var n = fg(i, m.g, FG_GIVEN_N)
    var nb = 1 if fg(i, m.g, FG_GIVEN_MODE) == FM_CELL else ff(i, m.g, 0, FF_NB)
    var first = t * form_sides(P) * nb * n
    for side in range(form_sides(P)):
        var cell = fm_cell[P](i, m, t, side)
        for a in range(nb):
            var place = cell if fg(i, m.g, FG_GIVEN_MODE) == FM_CELL else Int(i.load(ff(i, m.g, 0, FF_MAP) + cell * nb + a))
            for c in range(n):
                i.store(q.a1 + first + (side * nb + a) * n + c, Int32(place * n + c))
                i.store(q.a2 + first + (side * nb + a) * n + c, Int32(0))


@always_inline
def form_part_step[FIRST: Int, P: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of the step FIRST over part P."""
    comptime if FIRST == FM_ROWS:
        var m = FormItem(i, q.a0, t)
        var n = form_sides(P) * m.locals
        for r in range(n):
            i.store(q.a1 + t * n + r, Int32(fm_unknown[P](i, m, t, r)))
            i.store(q.a2 + t * n + r, Int32(0))
    elif FIRST == FM_INPUTS:
        fm_inputs[P, WIDE](i, u, t, q)
    elif FIRST == FM_SUM:
        fm_sum[P, WIDE](i, u, t, q)
    elif FIRST == FM_MATRIX:
        fm_matrix[P, False, WIDE](i, u, t, q)
    elif FIRST == FM_DIAGONAL:
        fm_matrix[P, True, WIDE](i, u, t, q)
    elif FIRST == FM_MATRIX_ROWS:
        var m = FormItem(i, q.a0, t)
        var n = form_sides(P) * m.locals
        var first = t * n * n
        var turned = q.a3 != 0
        for r in range(n):
            var unknown = Int32(fm_unknown[P](i, m, t, r))
            for k in range(n):
                i.store((q.a2 if turned else q.a1) + first + r * n + k, unknown)
                i.store((q.a1 if turned else q.a2) + first + k * n + r, unknown)
    elif FIRST == FM_COTANGENT:
        fm_cotangent[P, WIDE](i, u, t, q)
    elif FIRST == FM_BACK:
        fm_back[P, WIDE](i, u, t, q)
    elif FIRST == FM_PLACE:
        fm_place[P, WIDE](i, u, t, q)
    elif FIRST == FM_PLACE_ROWS:
        var m = FormItem(i, q.a0, t)
        var first = t * form_sides(P) * m.ng * m.gd
        for side in range(form_sides(P)):
            var map = fg(i, m.g, FG_GMAP) + fm_cell[P](i, m, t, side) * m.ng
            for v in range(m.ng):
                for k in range(m.gd):
                    i.store(q.a1 + first + (side * m.ng + v) * m.gd + k, Int32(Int(i.load(map + v)) * m.gd + k))
                    i.store(q.a2 + first + (side * m.ng + v) * m.gd + k, Int32(0))
    elif FIRST == FM_GIVEN_BACK:
        fm_given_back[P, WIDE](i, u, t, q)
    else:
        comptime assert FIRST == FM_GIVEN_ROWS, "fem/form_cells.mojo: a step over a part"
        fm_given_rows[P](i, t, q)


struct FormBody:
    @staticmethod
    @always_inline
    def step[STEP: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        """Item t of a step from FM_FIRST on. WIDE: the call's numbers are float64 (fem/words.mojo A FLOAT64 CALL)."""
        comptime if STEP < FM_STARTS:
            comptime P = (STEP - FM_ROWS) % FORM_PARTS
            form_part_step[STEP - P, P, WIDE](t, q, i, u)
        elif STEP == FM_STARTS:
            var key = sort_key(t)
            var lo = 0
            var hi = q.a3
            while lo < hi:  # the first entry of row t or after it
                var mid = (lo + hi) // 2
                if u.load(q.a1 + Int(i.load(q.a2 + mid))) < key:
                    lo = mid + 1
                else:
                    hi = mid
            i.store(q.a4 + t, Int32(lo))
        elif STEP == FM_GATHER:
            if q.a5 >= 0 and i.load(q.a5 + t) != Int32(0):
                if q.a6 >= 0:
                    copyw[WIDE](i, q.a6 + t, q.a4 + t)
                else:
                    zerow[WIDE](i, q.a4 + t)
                return
            var total = D64_ZERO
            for p in range(Int(i.load(q.a1 + t)), Int(i.load(q.a1 + t + 1))):  # the row's entries, in the order of the items
                total = dadd(total, u.load(q.a3 + Int(i.load(q.a2 + p))))
            putw[WIDE](i, q.a4 + t, total)
        elif STEP == FM_HOLD:
            var row = Int(i.load(q.a1 + t))
            var column = Int(i.load(q.a2 + t))
            if i.load(q.a4 + row) != Int32(0) or i.load(q.a4 + column) != Int32(0):
                u.store(q.a3 + t, D64_ONE if row == column else D64_ZERO)
        elif STEP == FM_AXPY:
            var a = bitcast[DType.uint64](Int64(q.a4))
            putw[WIDE](i, q.a3 + t, dadd(numw[WIDE](i, q.a2 + t), dmul(a, numw[WIDE](i, q.a1 + t))))
        elif STEP == FM_SQUARE:
            var x = numw[WIDE](i, q.a1 + t)
            if q.a3 >= 0 and i.load(q.a3 + t) != Int32(0):
                x = D64_ZERO
            u.store(q.a2 + t, dmul(x, x))
        elif STEP == FM_MASK:
            var held = i.load(q.a2 + t) != Int32(0)
            if held == (q.a4 != 0):
                copyw[WIDE](i, q.a1 + t, q.a3 + t)
            else:
                zerow[WIDE](i, q.a3 + t)
        elif STEP == FM_TO_SINGLE:
            put32(i, q.a2 + t, dmul(numw[WIDE](i, q.a1 + t), bitcast[DType.uint64](Int64(q.a3))))
        elif STEP == FM_FROM_SINGLE:
            putw[WIDE](i, q.a2 + t, dmul(f32w(i, q.a1 + t), bitcast[DType.uint64](Int64(q.a3))))
        elif STEP == FM_OWNER:
            var c = FemCell(i, 0, t)
            var nf = sp(i, 0, FQ_NF)
            for lf in range(nf):
                var place = fe_tagged(i, u, 0, c, lf)
                if place >= 0:
                    _ = i.add_to(sp(i, 0, FQ_THITS) + place, Int32(1))
                    i.raise_to(q.a1 + place, Int32(t * nf + lf + 1))
        elif STEP == FM_HAS_TAG:
            i.store(q.a1 + t, Int32(1) if Int(i.load(sp(i, 0, FQ_TAGS) + t)) == sp(i, 0, FQ_TAG) else Int32(0))
        elif STEP == FM_TAKE_TAG:
            if i.load(q.a1 + t + 1) != i.load(q.a1 + t):
                var nfv = sp(i, 0, FQ_NFV)
                for k in range(nfv):
                    i.store(q.a2 + Int(i.load(q.a1 + t)) * nfv + k, i.load(sp(i, 0, FQ_FACETS) + t * nfv + k))
        elif STEP == FM_PAIR:
            var first = i.load(q.a1 + t + 1) != i.load(q.a1 + t)
            var two = t + 1 < q.a3 and i.load(q.a1 + t + 2) == i.load(q.a1 + t + 1)
            i.store(q.a2 + t, Int32(1) if first and two else Int32(0))
            if first and two and t + 2 < q.a3 and i.load(q.a1 + t + 3) == i.load(q.a1 + t + 2):
                i.raise_to(q.a4 + FB_FOLDED, Int32(1))
        elif STEP == FM_TAKE_PAIR:
            if i.load(q.a2 + t + 1) != i.load(q.a2 + t):
                var to = q.a3 + 2 * Int(i.load(q.a2 + t))
                i.store(to, i.load(q.a1 + t) + Int32(1))
                i.store(to + 1, i.load(q.a1 + t + 1) + Int32(1))
        elif STEP == FM_TURN_BACK:  # the gradient in the value an unknown is held at: what reached it less the transposed product
            putw[WIDE](i, q.a4 + t, dsub(numw[WIDE](i, q.a1 + Int(i.load(q.a3 + t))), numw[WIDE](i, q.a2 + Int(i.load(q.a3 + t)))))
        else:
            comptime assert STEP == FM_DIVIDE, "fem/form_cells.mojo: a step"
            var y = numw[WIDE](i, q.a2 + t)
            putw[WIDE](i, q.a3 + t, numw[WIDE](i, q.a1 + t) if deq(y, D64_ZERO) else ddiv(numw[WIDE](i, q.a1 + t), y))
