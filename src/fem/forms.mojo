# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS OF ONE CELL (lane w1234, 2026-12-31): what a cell gives to a matrix or a vector, and what a gradient in those
numbers gives back to the coefficients and to the cell's vertices. One body for the host and every GPU; fem/cells.mojo runs
a cell an item. Every number is a float64 word (core/d64_words.mojo) made by IEEE operations in the order written here.

AT A POINT q OF THE CELL'S RULE, with the row of the table (fem/reference.mojo): J = sum over the vertices of x_v (grad g_v)^T,
its determinant and inverse; G_a = J^-T grad phi_a the gradients of the element's functions; w the rule's weight, c the
coefficient and p the program's value there.

  mass          K_ab += w det c p  phi_a phi_b                                     (each component of a vector unknown alike)
  stiffness     K_ab += w det c p  G_a . G_b
  advection     K_ab += w det c p  phi_a (beta . G_b)
  elasticity    K_(a,i)(b,j) += w det p [ lambda G_ai G_bj + mu (G_aj G_bi + delta_ij G_a . G_b) ]
  source        F_(a,i) += w det p c_i  phi_a
  robin         K_ab += w ds c p  phi_a phi_b      over the cell's tagged facets, ds the facet's measure at the point
  neumann       F_(a,i) += w ds p c_i  phi_a

J is padded to 3 x 3 by the identity, so one formula inverts it in 1, 2 and 3 dimensions and gives the same words as the short
ones (a product with 1 and a sum with 0 are exact). ds^2 = (a.a)(b.b) - (a.b)^2 for the images a, b of the facet's tangents, with
a.a = 1 or b.b = 1, a.b = 0 where a facet has no such tangent.

THE WAY BACK (`*_pull`). With Q the sum over the form's numbers of what reached each times the number, at one point:
  the coefficient       dQ/dc, to the cell's number or, by g_v, to its vertices' numbers
  the determinant       dJ gets Q J^-T                                   (d det = det tr(J^-1 dJ))
  the gradients         dJ gets -G^T Gbar J^-T, Gbar what reached G      (dG = -G dJ J^-1)
  the facet's measure   dJ gets (dQ/dds / ds) [ ((b.b) a - (a.b) b) t1^T + ((a.a) b - (a.b) a) t2^T ]
  the vertices          x_v gets dJ grad g_v
Derived in ~/mojolearn-evidence/w1234/design.md; docs/families/fem.md states it.

A cell writes its own words alone: its entries, its scratch (fem/words.mojo `fem_scratch_words`), its partial gradients. A
cell of no or negative volume raises a flag (an atomic maximum). No launch, no allocation, no state.

WIDE: the mesh's and the coefficients' numbers are float64 (fem/words.mojo A FLOAT64 CALL), and the gradient's on the way back."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dgt, dmul, dsqrt, dsub
from core.step_words import StepInt32s, StepUInt64s
from formats.sparse_make_body import sort_key
from fem.reference import fr_dphi, fr_gd, fr_phi, fr_tangents
from fem.words import (
    FB_VOLUME, FE_ADVECTION, FE_ELASTICITY, FE_MASS, FE_NEUMANN, FE_ROBIN, FE_SOURCE, FE_STIFFNESS, FM_CELL, FM_CONSTANT,
    FM_NONE, FM_VERTEX, FQ_BAD, FQ_BS, FQ_CBAR, FQ_CELLS, FQ_COEF, FQ_COEF_COMPS, FQ_COEF_MODE, FQ_COLS, FQ_D, FQ_DOFMAP,
    FQ_FTABLE, FQ_FVERTS, FQ_GRAD, FQ_LAM, FQ_LAM_MODE, FQ_LBAR, FQ_NB, FQ_NF, FQ_NFQ, FQ_NFV, FQ_NQ, FQ_NV, FQ_PBAR,
    FQ_PLACE, FQ_POINTS, FQ_PROGRAM, FQ_PROWS, FQ_PVAL, FQ_ROW, FQ_ROWS, FQ_SCRATCH, FQ_SCRATCH_WORDS, FQ_TABLE, FQ_TCOUNT,
    FQ_THITS, FQ_TKEY, FQ_TKEY1, FQ_TORDER, FQ_TORDER1, FQ_TPREFIX1, FQ_VALUES, FQ_VBAR, FQ_VEL, FQ_VEL_MODE, FQ_VERTS_N,
    FQ_XBAR, numw, putw, sp,
)


struct FemCell(ImplicitlyCopyable, Movable):
    """What an item reads of the description once: the cell, its sizes and where its words stand."""
    var e: Int
    var d: Int
    var nv: Int
    var nb: Int
    var bs: Int
    var n: Int       # its unknowns
    var points: Int
    var cells: Int
    var dofmap: Int
    var rw: Int      # a table row's words
    var scr: Int     # its scratch, word at
    var steady: Bool  # a simplex: one J for every point of it
    var level: Bool   # and one gradient for every function (degree 1)

    @always_inline
    def __init__(out self, i: StepInt32s, s: Int, e: Int):
        self.e = e
        self.d = sp(i, s, FQ_D)
        self.nv = sp(i, s, FQ_NV)
        self.nb = sp(i, s, FQ_NB)
        self.bs = sp(i, s, FQ_BS)
        self.n = self.nb * self.bs
        self.points = sp(i, s, FQ_POINTS)
        self.cells = sp(i, s, FQ_CELLS)
        self.dofmap = sp(i, s, FQ_DOFMAP)
        self.rw = sp(i, s, FQ_ROW)
        self.scr = sp(i, s, FQ_SCRATCH) + e * sp(i, s, FQ_SCRATCH_WORDS)
        self.steady = self.nv == self.d + 1
        self.level = self.steady and self.nb == self.nv


@always_inline
def fe_vertex(i: StepInt32s, c: FemCell, v: Int) -> Int:
    """The mesh's vertex that is the cell's local vertex v."""
    return Int(i.load(c.cells + c.e * c.nv + v))


@always_inline
def fe_unknown(i: StepInt32s, c: FemCell, r: Int) -> Int:
    """The unknown of the cell's local unknown r: component r % bs of node r // bs."""
    return Int(i.load(c.dofmap + c.e * c.nb + r // c.bs)) * c.bs + r % c.bs


@always_inline
def fe_jacobian[WIDE: Bool](i: StepInt32s, u: StepUInt64s, c: FemCell, row: Int) -> D64:
    """J at the row's point into the cell's words 0 .. 8, its inverse into 9 .. 17; its determinant (module note)."""
    var gd = row + fr_gd(c.nv)
    for a in range(3):
        for r in range(3):
            var total = D64_ONE if a == r else D64_ZERO
            if a < c.d and r < c.d:
                total = D64_ZERO
                for v in range(c.nv):
                    total = dadd(total, dmul(numw[WIDE](i, c.points + fe_vertex(i, c, v) * c.d + a), u.load(gd + 3 * v + r)))
            u.store(c.scr + 3 * a + r, total)
    return fe_invert(u, c.scr)


@always_inline
def fe_invert(u: StepUInt64s, j: Int) -> D64:
    """The inverse of the 3 x 3 matrix at word j, row by row, into the nine words behind it; its determinant."""
    var c00 = dsub(dmul(u.load(j + 4), u.load(j + 8)), dmul(u.load(j + 5), u.load(j + 7)))
    var c01 = dsub(dmul(u.load(j + 5), u.load(j + 6)), dmul(u.load(j + 3), u.load(j + 8)))
    var c02 = dsub(dmul(u.load(j + 3), u.load(j + 7)), dmul(u.load(j + 4), u.load(j + 6)))
    var c10 = dsub(dmul(u.load(j + 2), u.load(j + 7)), dmul(u.load(j + 1), u.load(j + 8)))
    var c11 = dsub(dmul(u.load(j), u.load(j + 8)), dmul(u.load(j + 2), u.load(j + 6)))
    var c12 = dsub(dmul(u.load(j + 1), u.load(j + 6)), dmul(u.load(j), u.load(j + 7)))
    var c20 = dsub(dmul(u.load(j + 1), u.load(j + 5)), dmul(u.load(j + 2), u.load(j + 4)))
    var c21 = dsub(dmul(u.load(j + 2), u.load(j + 3)), dmul(u.load(j), u.load(j + 5)))
    var c22 = dsub(dmul(u.load(j), u.load(j + 4)), dmul(u.load(j + 1), u.load(j + 3)))
    var det = dadd(dadd(dmul(u.load(j), c00), dmul(u.load(j + 1), c01)), dmul(u.load(j + 2), c02))
    u.store(j + 9, ddiv(c00, det))
    u.store(j + 10, ddiv(c10, det))
    u.store(j + 11, ddiv(c20, det))
    u.store(j + 12, ddiv(c01, det))
    u.store(j + 13, ddiv(c11, det))
    u.store(j + 14, ddiv(c21, det))
    u.store(j + 15, ddiv(c02, det))
    u.store(j + 16, ddiv(c12, det))
    u.store(j + 17, ddiv(c22, det))
    return det


@always_inline
def fe_gradients(u: StepUInt64s, c: FemCell, row: Int):
    """G_a = J^-T grad phi_a, three words a function from the cell's word 18 on."""
    fe_turn(u, c.scr + 9, row + fr_dphi(c.nv, c.nb), c.nb, c.d, c.d, c.scr + 18)


@always_inline
def fe_turn(u: StepUInt64s, inverse: Int, dp: Int, nb: Int, gd: Int, td: Int, to: Int):
    """J^-T times each of the nb reference gradients at word dp (three words each, td of them not 0), gd numbers each, to word `to`."""
    for a in range(nb):
        for k in range(3):
            var total = D64_ZERO
            if k < gd:
                for r in range(td):
                    total = dadd(total, dmul(u.load(dp + 3 * a + r), u.load(inverse + 3 * r + k)))
            u.store(to + 3 * a + k, total)


@always_inline
def fe_field[WIDE: Bool](i: StepInt32s, u: StepUInt64s, c: FemCell, mode: Int, at: Int, comps: Int, comp: Int, row: Int) -> D64:
    """Component `comp` of a coefficient at the row's point: 1, one number, the cell's, or its vertices' by the geometry's
    functions."""
    if mode == FM_NONE:
        return D64_ONE
    if mode == FM_CONSTANT:
        return numw[WIDE](i, at + comp)
    if mode == FM_CELL:
        return numw[WIDE](i, at + c.e * comps + comp)
    var total = D64_ZERO
    for v in range(c.nv):
        total = dadd(total, dmul(u.load(row + 1 + v), numw[WIDE](i, at + fe_vertex(i, c, v) * comps + comp)))
    return total


@always_inline
def fe_velocity[WIDE: Bool](i: StepInt32s, u: StepUInt64s, c: FemCell, mode: Int, at: Int, row: Int, q: Int) -> Int:
    """The velocity at the row's point, point q of the cell, into three words of the cell's; where they stand. Read once a
    point, and once a cell where it is one number or the cell's."""
    var to = c.scr + 18 + 6 * c.nb
    if q == 0 or mode == FM_VERTEX:
        for k in range(c.d):
            u.store(to + k, fe_field[WIDE](i, u, c, mode, at, c.d, k, row))
    return to


@always_inline
def fe_field_width(c: FemCell, mode: Int, comps: Int) -> Int:
    """The words of a cell's partial gradient in a coefficient."""
    return (c.nv if mode == FM_VERTEX else 1) * comps


@always_inline
def fe_field_back(u: StepUInt64s, c: FemCell, mode: Int, at: Int, comps: Int, comp: Int, row: Int, amount: D64):
    """`amount` reached component `comp` of a coefficient at the row's point: to the cell's partial gradient at word `at`."""
    if mode == FM_NONE:
        return
    if mode != FM_VERTEX:
        u.store(at + comp, dadd(u.load(at + comp), amount))
        return
    for v in range(c.nv):
        var to = at + v * comps + comp
        u.store(to, dadd(u.load(to), dmul(amount, u.load(row + 1 + v))))


@always_inline
def fe_zero(u: StepUInt64s, at: Int, count: Int):
    for k in range(count):
        u.store(at + k, D64_ZERO)


@always_inline
def fe_open_matrix(i: StepInt32s, u: StepUInt64s, s: Int, c: FemCell) -> Int:
    """The cell's n x n entries: their rows and columns written, their values 0; where the values stand."""
    var n = c.n
    var first = c.e * n * n
    var rows = sp(i, s, FQ_ROWS) + first
    var cols = sp(i, s, FQ_COLS) + first
    var values = sp(i, s, FQ_VALUES) + first
    for r in range(n):
        var g = Int32(fe_unknown(i, c, r))
        for k in range(n):
            i.store(rows + r * n + k, g)
            i.store(cols + k * n + r, g)
            u.store(values + r * n + k, D64_ZERO)
    return values


@always_inline
def fe_open_vector(i: StepInt32s, u: StepUInt64s, s: Int, c: FemCell) -> Int:
    """The cell's n entries of a vector, a matrix of one column."""
    var first = c.e * c.n
    var values = sp(i, s, FQ_VALUES) + first
    for r in range(c.n):
        i.store(sp(i, s, FQ_ROWS) + first + r, Int32(fe_unknown(i, c, r)))
        i.store(sp(i, s, FQ_COLS) + first + r, Int32(0))
        u.store(values + r, D64_ZERO)
    return values


@always_inline
def fe_add(u: StepUInt64s, at: Int, x: D64):
    u.store(at, dadd(u.load(at), x))


@always_inline
def fe_mirror(u: StepUInt64s, c: FemCell, values: Int):
    """The entries above the diagonal of a symmetric form's cell matrix, from the ones below: the same products of the same
    words, added in the same order, so each was made twice before."""
    for a in range(1, c.nb):
        for b in range(a):
            for p in range(c.bs):
                for r in range(c.bs):
                    u.store(values + (b * c.bs + r) * c.n + a * c.bs + p, u.load(values + (a * c.bs + p) * c.n + b * c.bs + r))


@always_inline
def fe_volume[FORM: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, s: Int, e: Int):
    """The cell's part of a form over its volume (module note)."""
    var c = FemCell(i, s, e)
    var n = c.n
    var values: Int
    comptime if FORM == FE_SOURCE:
        values = fe_open_vector(i, u, s, c)
    else:
        values = fe_open_matrix(i, u, s, c)
    var table = sp(i, s, FQ_TABLE)
    var mode = sp(i, s, FQ_COEF_MODE)
    var coef = sp(i, s, FQ_COEF)
    var comps = sp(i, s, FQ_COEF_COMPS)
    var pval = sp(i, s, FQ_PVAL) + e * sp(i, s, FQ_PROWS) if sp(i, s, FQ_PROGRAM) != 0 else -1
    var flat = False
    var det = D64_ZERO
    for q in range(sp(i, s, FQ_NQ)):
        var row = table + q * c.rw
        if q == 0 or not c.steady:
            det = fe_jacobian[WIDE](i, u, c, row)
            if not dgt(det, D64_ZERO):
                flat = True
        var w = dmul(u.load(row), det)
        if pval >= 0:
            w = dmul(w, numw[WIDE](i, pval + q))
        var phi = row + fr_phi(c.nv)
        var g = c.scr + 18
        comptime if FORM == FE_SOURCE:
            for k in range(c.bs):
                var wk = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, k, row))
                for a in range(c.nb):
                    fe_add(u, values + a * c.bs + k, dmul(wk, u.load(phi + a)))
        elif FORM == FE_MASS:
            w = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, 0, row))
            for a in range(c.nb):
                for b in range(a + 1):  # (up to the diagonal: `fe_mirror`)
                    var m = dmul(w, dmul(u.load(phi + a), u.load(phi + b)))
                    for k in range(c.bs):
                        fe_add(u, values + (a * c.bs + k) * n + b * c.bs + k, m)
        elif FORM == FE_STIFFNESS:
            if q == 0 or not c.level:
                fe_gradients(u, c, row)
            w = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, 0, row))
            for a in range(c.nb):
                for b in range(a + 1):  # (up to the diagonal: `fe_mirror`)
                    var dot = D64_ZERO
                    for k in range(c.d):
                        dot = dadd(dot, dmul(u.load(g + 3 * a + k), u.load(g + 3 * b + k)))
                    var m = dmul(w, dot)
                    for k in range(c.bs):
                        fe_add(u, values + (a * c.bs + k) * n + b * c.bs + k, m)
        elif FORM == FE_ADVECTION:
            if q == 0 or not c.level:
                fe_gradients(u, c, row)
            w = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, 0, row))
            var beta = fe_velocity[WIDE](i, u, c, sp(i, s, FQ_VEL_MODE), sp(i, s, FQ_VEL), row, q)
            for b in range(c.nb):
                var along = D64_ZERO
                for k in range(c.d):
                    along = dadd(along, dmul(u.load(beta + k), u.load(g + 3 * b + k)))
                var wb = dmul(w, along)
                for a in range(c.nb):
                    fe_add(u, values + a * n + b, dmul(wb, u.load(phi + a)))
        else:
            comptime assert FORM == FE_ELASTICITY, "fem/forms.mojo: a form over a cell's volume"
            if q == 0 or not c.level:
                fe_gradients(u, c, row)
            var mu = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, 0, row))
            var lam = dmul(w, fe_field[WIDE](i, u, c, sp(i, s, FQ_LAM_MODE), sp(i, s, FQ_LAM), 1, 0, row))
            for a in range(c.nb):
                for b in range(a + 1):  # (the nodes' blocks up to the diagonal: `fe_mirror`)
                    var dot = D64_ZERO
                    for k in range(c.d):
                        dot = dadd(dot, dmul(u.load(g + 3 * a + k), u.load(g + 3 * b + k)))
                    for p in range(c.d):
                        for r in range(c.d):
                            var first = dmul(lam, dmul(u.load(g + 3 * a + p), u.load(g + 3 * b + r)))
                            var second = dmul(u.load(g + 3 * a + r), u.load(g + 3 * b + p))
                            if p == r:
                                second = dadd(second, dot)
                            fe_add(u, values + (a * c.d + p) * n + b * c.d + r, dadd(first, dmul(mu, second)))
    comptime if FORM == FE_MASS or FORM == FE_STIFFNESS or FORM == FE_ELASTICITY:
        fe_mirror(u, c, values)
    if flat:
        i.raise_to(sp(i, s, FQ_BAD) + FB_VOLUME, Int32(1))


# ---------------------------------------------------------------- the tagged facets


@always_inline
def fe_facet_key(nfv: Int, nvert: Int, v0: Int, v1: Int, v2: Int, v3: Int) -> Int:
    """What names a facet whatever the order of its vertices: its vertex; its two, the lesser first; of a triangle its two
    least (the third makes a second key, `fe_third`); of a quadrilateral its least vertex and the one opposite, the two that
    no other face of a mesh shares."""
    if nfv == 1:
        return v0
    if nfv == 2:
        return min(v0, v1) * nvert + max(v0, v1)
    if nfv == 3:
        var least = min(v0, min(v1, v2))
        var most = max(v0, max(v1, v2))
        return least * nvert + (v0 + v1 + v2 - least - most)
    var least = min(min(v0, v1), min(v2, v3))
    var other = v3
    if v1 == least:
        other = v2
    elif v2 == least:
        other = v1
    elif v3 == least:
        other = v0
    return least * nvert + other


@always_inline
def fe_third(v0: Int, v1: Int, v2: Int) -> Int:
    return max(v0, max(v1, v2))


@always_inline
def fe_find(i: StepInt32s, u: StepUInt64s, keys: Int, order: Int, count: Int, key: UInt64) -> Int:
    """The first sorted place whose key is `key`; -1: none."""
    var lo = 0
    var hi = count
    while lo < hi:
        var mid = (lo + hi) // 2
        if u.load(keys + Int(i.load(order + mid))) < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < count and u.load(keys + Int(i.load(order + lo))) == key:
        return lo
    return -1


@always_inline
def fe_tagged(i: StepInt32s, u: StepUInt64s, s: Int, c: FemCell, lf: Int) -> Int:
    """The sorted place of the cell's facet lf among the tagged facets; -1: it is none of them."""
    var nfv = sp(i, s, FQ_NFV)
    var local = sp(i, s, FQ_FVERTS) + lf * nfv
    var v0 = fe_vertex(i, c, Int(i.load(local)))
    var v1 = fe_vertex(i, c, Int(i.load(local + 1))) if nfv > 1 else 0
    var v2 = fe_vertex(i, c, Int(i.load(local + 2))) if nfv > 2 else 0
    var v3 = fe_vertex(i, c, Int(i.load(local + 3))) if nfv > 3 else 0
    var nvert = sp(i, s, FQ_VERTS_N)
    var count = sp(i, s, FQ_TCOUNT)
    var key = fe_facet_key(nfv, nvert, v0, v1, v2, v3)
    if nfv == 3:
        var first = fe_find(i, u, sp(i, s, FQ_TKEY1), sp(i, s, FQ_TORDER1), count, sort_key(key))
        if first < 0:
            return -1
        key = (Int(i.load(sp(i, s, FQ_TPREFIX1) + first + 1)) - 1) * nvert + fe_third(v0, v1, v2)
    return fe_find(i, u, sp(i, s, FQ_TKEY), sp(i, s, FQ_TORDER), count, sort_key(key))


@always_inline
def fe_measure(u: StepUInt64s, c: FemCell, row: Int, nfv: Int) -> SIMD[DType.uint64, 4]:
    """(ds, a.a, b.b, a.b) of the facet at the row's point, a and b the images of its tangents, left in the cell's words from
    18 + 3 nb on (three each). After `fe_jacobian` of the row."""
    var t = row + fr_tangents(c.nv, c.nb)
    var a = c.scr + 18 + 3 * c.nb
    var aa = D64_ZERO
    var bb = D64_ZERO
    var ab = D64_ZERO
    for k in range(3):
        var x = D64_ZERO
        var y = D64_ZERO
        for r in range(3):
            x = dadd(x, dmul(u.load(c.scr + 3 * k + r), u.load(t + r)))
            y = dadd(y, dmul(u.load(c.scr + 3 * k + r), u.load(t + 3 + r)))
        u.store(a + k, x)
        u.store(a + 3 + k, y)
        aa = dadd(aa, dmul(x, x))
        bb = dadd(bb, dmul(y, y))
        ab = dadd(ab, dmul(x, y))
    if nfv < 2:
        aa = D64_ONE
    if nfv < 3:
        bb = D64_ONE
        ab = D64_ZERO
    var ds = dsqrt(dsub(dmul(aa, bb), dmul(ab, ab)))
    return SIMD[DType.uint64, 4](ds, aa, bb, ab)


@always_inline
def fe_facets[FORM: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, s: Int, e: Int):
    """The cell's part of a form over its tagged facets, facet after facet (module note). Counts, for each tagged facet it
    finds, one more cell that has it."""
    var c = FemCell(i, s, e)
    var n = c.n
    var values: Int
    comptime if FORM == FE_NEUMANN:
        values = fe_open_vector(i, u, s, c)
    else:
        values = fe_open_matrix(i, u, s, c)
    var table = sp(i, s, FQ_FTABLE)
    var nfq = sp(i, s, FQ_NFQ)
    var nfv = sp(i, s, FQ_NFV)
    var mode = sp(i, s, FQ_COEF_MODE)
    var coef = sp(i, s, FQ_COEF)
    var comps = sp(i, s, FQ_COEF_COMPS)
    var pval = sp(i, s, FQ_PVAL) + e * sp(i, s, FQ_PROWS) if sp(i, s, FQ_PROGRAM) != 0 else -1
    var flat = False
    var ds = D64_ZERO
    var tagged = False
    for lf in range(sp(i, s, FQ_NF)):
        var place = fe_tagged(i, u, s, c, lf)
        if place < 0:
            continue
        tagged = True
        _ = i.add_to(sp(i, s, FQ_THITS) + place, Int32(1))
        for fq in range(nfq):
            var row = table + (lf * nfq + fq) * c.rw
            if fq == 0 or not c.steady:  # (a facet of a simplex has one measure)
                _ = fe_jacobian[WIDE](i, u, c, row)
                ds = fe_measure(u, c, row, nfv)[0]
                if not dgt(ds, D64_ZERO):
                    flat = True
            var w = dmul(u.load(row), ds)
            if pval >= 0:
                w = dmul(w, numw[WIDE](i, pval + lf * nfq + fq))
            var phi = row + fr_phi(c.nv)
            comptime if FORM == FE_NEUMANN:
                for k in range(c.bs):
                    var wk = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, k, row))
                    for a in range(c.nb):
                        fe_add(u, values + a * c.bs + k, dmul(wk, u.load(phi + a)))
            else:
                comptime assert FORM == FE_ROBIN, "fem/forms.mojo: a form over a cell's facets"
                w = dmul(w, fe_field[WIDE](i, u, c, mode, coef, comps, 0, row))
                for a in range(c.nb):
                    for b in range(a + 1):  # (up to the diagonal: `fe_mirror`)
                        var m = dmul(w, dmul(u.load(phi + a), u.load(phi + b)))
                        for k in range(c.bs):
                            fe_add(u, values + (a * c.bs + k) * n + b * c.bs + k, m)
    comptime if FORM == FE_ROBIN:
        if tagged:  # (a cell without a tagged facet holds zeros)
            fe_mirror(u, c, values)
    if flat:
        i.raise_to(sp(i, s, FQ_BAD) + FB_VOLUME, Int32(1))


# ---------------------------------------------------------------- the way back


@always_inline
def fe_place_back[WITH_GRADIENTS: Bool](u: StepUInt64s, c: FemCell, row: Int, sigma: D64, xbar: Int):
    """What reached J at the row's point, to the cell's vertices (module note): `sigma` by the determinant, and what reached
    the gradients (the cell's words from 18 + 3 nb on) by them."""
    var g = c.scr + 18
    var gb = g + 3 * c.nb
    var line = c.scr + 21 + 6 * c.nb
    var gd = row + fr_gd(c.nv)
    for a in range(c.d):
        comptime if WITH_GRADIENTS:
            for k in range(c.d):  # row a of G^T Gbar
                var m = D64_ZERO
                for b in range(c.nb):
                    m = dadd(m, dmul(u.load(g + 3 * b + a), u.load(gb + 3 * b + k)))
                u.store(line + k, m)
        for r in range(c.d):
            var total = dmul(sigma, u.load(c.scr + 9 + 3 * r + a))
            comptime if WITH_GRADIENTS:
                for k in range(c.d):
                    total = dsub(total, dmul(u.load(line + k), u.load(c.scr + 9 + 3 * r + k)))
            for v in range(c.nv):
                fe_add(u, xbar + v * c.d + a, dmul(total, u.load(gd + 3 * v + r)))


@always_inline
def fe_entry_bar[WIDE: Bool](i: StepInt32s, grad: Int, place: Int, at: Int) -> D64:
    """What reached entry `at` of the cell's entries: the gradient of the stored entry it was added to."""
    return numw[WIDE](i,grad + Int(i.load(place + at)))


@always_inline
def fe_volume_pull[FORM: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, s: Int, e: Int):
    """The gradient of a form over the cell's volume, back to the cell's partial gradients (module note)."""
    var c = FemCell(i, s, e)
    var n = c.n
    var table = sp(i, s, FQ_TABLE)
    var mode = sp(i, s, FQ_COEF_MODE)
    var coef = sp(i, s, FQ_COEF)
    var comps = sp(i, s, FQ_COEF_COMPS)
    var cbar = sp(i, s, FQ_CBAR) + e * fe_field_width(c, mode, comps)
    if mode != FM_NONE:
        fe_zero(u, cbar, fe_field_width(c, mode, comps))
    var xbar = sp(i, s, FQ_XBAR) + e * c.nv * c.d
    fe_zero(u, xbar, c.nv * c.d)
    var grad = sp(i, s, FQ_GRAD)
    var place = sp(i, s, FQ_PLACE) + e * n * n
    var prows = sp(i, s, FQ_PROWS)
    var with_program = sp(i, s, FQ_PROGRAM) != 0
    var pval = sp(i, s, FQ_PVAL) + e * prows
    var pbar = sp(i, s, FQ_PBAR) + e * prows
    var g = c.scr + 18
    var gb = g + 3 * c.nb
    # (the velocity's and lambda's words: read by their forms alone)
    var vmode = FM_NONE
    var vel = 0
    var vbar = 0
    var lmode = FM_NONE
    var lam_at = 0
    var lbar = 0
    comptime if FORM == FE_ADVECTION:
        vmode = sp(i, s, FQ_VEL_MODE)
        vel = sp(i, s, FQ_VEL)
        vbar = sp(i, s, FQ_VBAR) + e * fe_field_width(c, vmode, c.d)
        if vmode != FM_NONE:
            fe_zero(u, vbar, fe_field_width(c, vmode, c.d))
    comptime if FORM == FE_ELASTICITY:
        lmode = sp(i, s, FQ_LAM_MODE)
        lam_at = sp(i, s, FQ_LAM)
        lbar = sp(i, s, FQ_LBAR) + e * fe_field_width(c, lmode, 1)
        if lmode != FM_NONE:
            fe_zero(u, lbar, fe_field_width(c, lmode, 1))
    var flat = False
    var det = D64_ZERO
    for q in range(sp(i, s, FQ_NQ)):
        var row = table + q * c.rw
        if q == 0 or not c.steady:
            det = fe_jacobian[WIDE](i, u, c, row)
            if not dgt(det, D64_ZERO):  # (as the form itself: no gradient of a cell of no or of negative volume)
                flat = True
        var w0 = dmul(u.load(row), det)
        var p = numw[WIDE](i,pval + q) if with_program else D64_ONE
        var phi = row + fr_phi(c.nv)
        var sigma = D64_ZERO
        var to_program = D64_ZERO
        comptime if FORM == FE_SOURCE:
            for k in range(c.bs):
                var reached = D64_ZERO
                for a in range(c.nb):
                    reached = dadd(reached, dmul(numw[WIDE](i,grad + fe_unknown(i, c, a * c.bs + k)), u.load(phi + a)))
                var ck = fe_field[WIDE](i, u, c, mode, coef, comps, k, row)
                fe_field_back(u, c, mode, cbar, comps, k, row, dmul(dmul(w0, p), reached))
                to_program = dadd(to_program, dmul(dmul(w0, ck), reached))
                sigma = dadd(sigma, dmul(dmul(dmul(w0, p), ck), reached))
            fe_place_back[False](u, c, row, sigma, xbar)
        elif FORM == FE_MASS:
            var reached = D64_ZERO
            for a in range(c.nb):
                for b in range(c.nb):
                    var both = D64_ZERO
                    for k in range(c.bs):
                        both = dadd(both, fe_entry_bar[WIDE](i,grad, place, (a * c.bs + k) * n + b * c.bs + k))
                    reached = dadd(reached, dmul(both, dmul(u.load(phi + a), u.load(phi + b))))
            var ck = fe_field[WIDE](i, u, c, mode, coef, comps, 0, row)
            fe_field_back(u, c, mode, cbar, comps, 0, row, dmul(dmul(w0, p), reached))
            to_program = dmul(dmul(w0, ck), reached)
            sigma = dmul(dmul(dmul(w0, p), ck), reached)
            fe_place_back[False](u, c, row, sigma, xbar)
        elif FORM == FE_STIFFNESS:
            if q == 0 or not c.level:
                fe_gradients(u, c, row)
            fe_zero(u, gb, 3 * c.nb)
            var ck = fe_field[WIDE](i, u, c, mode, coef, comps, 0, row)
            var w = dmul(dmul(w0, p), ck)
            var reached = D64_ZERO
            for a in range(c.nb):
                for b in range(c.nb):
                    var both = D64_ZERO
                    for k in range(c.bs):
                        both = dadd(both, fe_entry_bar[WIDE](i,grad, place, (a * c.bs + k) * n + b * c.bs + k))
                    var wb = dmul(w, both)
                    var dot = D64_ZERO
                    for k in range(c.d):
                        dot = dadd(dot, dmul(u.load(g + 3 * a + k), u.load(g + 3 * b + k)))
                        fe_add(u, gb + 3 * a + k, dmul(wb, u.load(g + 3 * b + k)))
                        fe_add(u, gb + 3 * b + k, dmul(wb, u.load(g + 3 * a + k)))
                    reached = dadd(reached, dmul(both, dot))
            fe_field_back(u, c, mode, cbar, comps, 0, row, dmul(dmul(w0, p), reached))
            to_program = dmul(dmul(w0, ck), reached)
            sigma = dmul(w, reached)
            fe_place_back[True](u, c, row, sigma, xbar)
        elif FORM == FE_ADVECTION:
            if q == 0 or not c.level:
                fe_gradients(u, c, row)
            fe_zero(u, gb, 3 * c.nb)
            var ck = fe_field[WIDE](i, u, c, mode, coef, comps, 0, row)
            var w = dmul(dmul(w0, p), ck)
            var beta_at = fe_velocity[WIDE](i, u, c, vmode, vel, row, q)
            var reached = D64_ZERO
            for b in range(c.nb):
                var both = D64_ZERO  # what reached column b's entries, by phi_a
                for a in range(c.nb):
                    both = dadd(both, dmul(fe_entry_bar[WIDE](i,grad, place, a * n + b), u.load(phi + a)))
                var wb = dmul(w, both)
                for k in range(c.d):
                    var beta = u.load(beta_at + k)
                    reached = dadd(reached, dmul(both, dmul(beta, u.load(g + 3 * b + k))))
                    fe_field_back(u, c, vmode, vbar, c.d, k, row, dmul(wb, u.load(g + 3 * b + k)))
                    fe_add(u, gb + 3 * b + k, dmul(wb, beta))
            fe_field_back(u, c, mode, cbar, comps, 0, row, dmul(dmul(w0, p), reached))
            to_program = dmul(dmul(w0, ck), reached)
            sigma = dmul(w, reached)
            fe_place_back[True](u, c, row, sigma, xbar)
        else:
            comptime assert FORM == FE_ELASTICITY, "fem/forms.mojo: a form over a cell's volume"
            if q == 0 or not c.level:
                fe_gradients(u, c, row)
            fe_zero(u, gb, 3 * c.nb)
            var mu = fe_field[WIDE](i, u, c, mode, coef, comps, 0, row)
            var lam = fe_field[WIDE](i, u, c, lmode, lam_at, 1, 0, row)
            var w = dmul(w0, p)
            var w_lam = dmul(w, lam)
            var w_mu = dmul(w, mu)
            var by_lam = D64_ZERO
            var by_mu = D64_ZERO
            for a in range(c.nb):
                for b in range(c.nb):
                    var trace = D64_ZERO  # what reached the entries (a, x), (b, x), which all hold mu G_a . G_b
                    for x in range(c.d):
                        for y in range(c.d):
                            var bar = fe_entry_bar[WIDE](i,grad, place, (a * c.d + x) * n + b * c.d + y)
                            var gax = u.load(g + 3 * a + x)
                            var gay = u.load(g + 3 * a + y)
                            var gbx = u.load(g + 3 * b + x)
                            var gby = u.load(g + 3 * b + y)
                            by_lam = dadd(by_lam, dmul(bar, dmul(gax, gby)))
                            by_mu = dadd(by_mu, dmul(bar, dmul(gay, gbx)))
                            if x == y:
                                trace = dadd(trace, bar)
                            var wl = dmul(w_lam, bar)
                            var wm = dmul(w_mu, bar)
                            fe_add(u, gb + 3 * a + x, dmul(wl, gby))
                            fe_add(u, gb + 3 * b + y, dmul(wl, gax))
                            fe_add(u, gb + 3 * a + y, dmul(wm, gbx))
                            fe_add(u, gb + 3 * b + x, dmul(wm, gay))
                    var w_trace = dmul(w_mu, trace)
                    var dot = D64_ZERO
                    for k in range(c.d):
                        dot = dadd(dot, dmul(u.load(g + 3 * a + k), u.load(g + 3 * b + k)))
                        fe_add(u, gb + 3 * a + k, dmul(w_trace, u.load(g + 3 * b + k)))
                        fe_add(u, gb + 3 * b + k, dmul(w_trace, u.load(g + 3 * a + k)))
                    by_mu = dadd(by_mu, dmul(trace, dot))
            fe_field_back(u, c, mode, cbar, comps, 0, row, dmul(w, by_mu))
            fe_field_back(u, c, lmode, lbar, 1, 0, row, dmul(w, by_lam))
            var whole = dadd(dmul(lam, by_lam), dmul(mu, by_mu))
            to_program = dmul(w0, whole)
            sigma = dmul(w, whole)
            fe_place_back[True](u, c, row, sigma, xbar)
        if with_program:
            putw[WIDE](i,pbar + q, to_program)
    if flat:
        i.raise_to(sp(i, s, FQ_BAD) + FB_VOLUME, Int32(1))


@always_inline
def fe_facets_pull[FORM: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, s: Int, e: Int):
    """The gradient of a form over the cell's tagged facets, back to the cell's partial gradients (module note)."""
    var c = FemCell(i, s, e)
    var n = c.n
    var table = sp(i, s, FQ_FTABLE)
    var nfq = sp(i, s, FQ_NFQ)
    var nfv = sp(i, s, FQ_NFV)
    var mode = sp(i, s, FQ_COEF_MODE)
    var coef = sp(i, s, FQ_COEF)
    var comps = sp(i, s, FQ_COEF_COMPS)
    var cbar = sp(i, s, FQ_CBAR) + e * fe_field_width(c, mode, comps)
    if mode != FM_NONE:
        fe_zero(u, cbar, fe_field_width(c, mode, comps))
    var xbar = sp(i, s, FQ_XBAR) + e * c.nv * c.d
    fe_zero(u, xbar, c.nv * c.d)
    var grad = sp(i, s, FQ_GRAD)
    var place = sp(i, s, FQ_PLACE) + e * n * n
    var prows = sp(i, s, FQ_PROWS)
    var with_program = sp(i, s, FQ_PROGRAM) != 0
    var pval = sp(i, s, FQ_PVAL) + e * prows
    var pbar = sp(i, s, FQ_PBAR) + e * prows
    var gd_at = fr_gd(c.nv)
    var tan_at = fr_tangents(c.nv, c.nb)
    var ab_at = c.scr + 18 + 3 * c.nb
    var flat = False
    var size = SIMD[DType.uint64, 4](D64_ZERO)
    for lf in range(sp(i, s, FQ_NF)):
        var place_of = fe_tagged(i, u, s, c, lf)
        var tagged = place_of >= 0
        if tagged:  # (counted as the form itself counts it, for the same refusals)
            _ = i.add_to(sp(i, s, FQ_THITS) + place_of, Int32(1))
        for fq in range(nfq):
            var at = lf * nfq + fq
            if not tagged:
                if with_program:
                    putw[WIDE](i,pbar + at, D64_ZERO)
                continue
            var row = table + at * c.rw
            if fq == 0 or not c.steady:
                _ = fe_jacobian[WIDE](i, u, c, row)
                size = fe_measure(u, c, row, nfv)
            var w0 = u.load(row)
            var p = numw[WIDE](i,pval + at) if with_program else D64_ONE
            var phi = row + fr_phi(c.nv)
            var by_measure = D64_ZERO  # dQ / dds
            var to_program = D64_ZERO
            comptime if FORM == FE_NEUMANN:
                for k in range(c.bs):
                    var reached = D64_ZERO
                    for a in range(c.nb):
                        reached = dadd(reached, dmul(numw[WIDE](i,grad + fe_unknown(i, c, a * c.bs + k)), u.load(phi + a)))
                    var ck = fe_field[WIDE](i, u, c, mode, coef, comps, k, row)
                    fe_field_back(u, c, mode, cbar, comps, k, row, dmul(dmul(dmul(w0, size[0]), p), reached))
                    to_program = dadd(to_program, dmul(dmul(dmul(w0, size[0]), ck), reached))
                    by_measure = dadd(by_measure, dmul(dmul(dmul(w0, p), ck), reached))
            else:
                comptime assert FORM == FE_ROBIN, "fem/forms.mojo: a form over a cell's facets"
                var reached = D64_ZERO
                for a in range(c.nb):
                    for b in range(c.nb):
                        var both = D64_ZERO
                        for k in range(c.bs):
                            both = dadd(both, fe_entry_bar[WIDE](i,grad, place, (a * c.bs + k) * n + b * c.bs + k))
                        reached = dadd(reached, dmul(both, dmul(u.load(phi + a), u.load(phi + b))))
                var ck = fe_field[WIDE](i, u, c, mode, coef, comps, 0, row)
                fe_field_back(u, c, mode, cbar, comps, 0, row, dmul(dmul(dmul(w0, size[0]), p), reached))
                to_program = dmul(dmul(dmul(w0, size[0]), ck), reached)
                by_measure = dmul(dmul(dmul(w0, p), ck), reached)
            if with_program:
                putw[WIDE](i,pbar + at, to_program)
            if not dgt(size[0], D64_ZERO):
                flat = True
                continue
            # dJ = (by_measure / ds) [ (bb a - ab b) t1^T + (aa b - ab a) t2^T ], then to the vertices
            var scale = ddiv(by_measure, size[0])
            for x in range(c.d):
                var first = dsub(dmul(size[2], u.load(ab_at + x)), dmul(size[3], u.load(ab_at + 3 + x)))
                var second = dsub(dmul(size[1], u.load(ab_at + 3 + x)), dmul(size[3], u.load(ab_at + x)))
                for r in range(c.d):
                    var total = dmul(scale, dadd(dmul(first, u.load(row + tan_at + r)), dmul(second, u.load(row + tan_at + 3 + r))))
                    for v in range(c.nv):
                        fe_add(u, xbar + v * c.d + x, dmul(total, u.load(row + gd_at + 3 * v + r)))
    if flat:
        i.raise_to(sp(i, s, FQ_BAD) + FB_VOLUME, Int32(1))
