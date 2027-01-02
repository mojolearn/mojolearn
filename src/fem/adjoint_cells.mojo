# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF THE STEPS BACKWARD THROUGH AN ERROR ESTIMATE AND THROUGH A MESH'S MADE POINTS (lane w1484, 2027-01-02): `AdjointBody.step[STEP]`, which
fem/cells.mojo `FemBody` runs for the numbers from FA_FIRST on; fem/estimate_back.mojo and fem/points_back.mojo issue them. The items, the frames and
the rows are fem/form_cells.mojo's, the terms of the estimate fem/error_cells.mojo's (`fx_left`, `fx_apart`, `fx_slope_apart`, `fx_size`: one body).

THE ESTIMATE. With g_K what reached eta_K, eta_K^2 gets s_K = g_K / (2 eta_K) (0 where eta_K is 0: there its square is least and does not move).

  The cell's part h^2 sum W |f0 - div f1|^2. f0 - div f1 = r_c gets 2 W r_c h^2 s: f0_c that, and the move of f1_ck along axis k minus that. The move is
  (the program's slopes J) times the direction d_k = (e_k, d_k u, d_k grad u, d_k fields): what reaches d_k and, through J, the inputs is the program's
  (fem/form_program.mojo PV_BACK_ALONG). d_k is made of the unknowns, the given fields and P = J^-1 of the cell's map (FA_AXIS_BACK): with w_r = sum over b
  of (d_r phi_b) u_b and H_rs = sum over b of (d_r d_s phi_b) u_b in the reference coordinates,
      d_k u = sum_r P_rk w_r        d_k (grad u)_l = sum_rs P_rk P_sl H_rs        and of a surface d_k x = J P e_k.
  The facet's part (h / 2, or h at the boundary) sum W |a_c|^2, a_c = f1+ . n+ + f1- . n- (or f1 . n + g0): a_c gets 2 W a_c t, t the sum over the facet's
  cells of s times their h / 2 (or h); f1 and n get it times the other.
  W moves with det J or ds, h with the two vertices it lies between (of a cell with several longest sides the first).
  What reaches P goes to J by dP = - P dJ P + P P^T dJ^T C C^T, C the unit normals of a surface (nothing of a cell of full dimension), and to the nodes by J =
  sum over v of x_v (grad g_v)^T.

THE RECOVERED GRADIENT. G - grad u at a point gets 2 W (G - grad u) s. G = sum of phi_a R_a; R_a = A_a / w_a, A_a and w_a the sums over the cells of
det J grad u and of det J at node a (FA_DIVIDE, FA_SLOPES).

A MESH'S POINTS. The middle of an edge gives half of what reached it to each end; a node inside an edge, a face or a cell gives each vertex its
function's value there, once, from the least cell that holds it.

An item adds to its own words, or writes them. No launch, no allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_TWO, D64_ZERO, dadd, ddiv, dgt, dmul, dneg, dsqrt, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from fem.error_cells import fx_apart, fx_at_node, fx_left, fx_longest, fx_normals, fx_size, fx_slope_apart
from fem.form_cells import FormItem, FormPoint, _fm_gradient_back, _fm_normal_back, _fm_size_back, fm_cell, fm_open
from fem.form_words import (
    FA_AXIS_BACK, FA_CELL_PLACE, FA_CELL_SEED, FA_DIVIDE, FA_FACET_PLACE, FA_FACET_SEED, FA_FACET_TURN, FA_MIDDLE, FA_OWN_POINT, FA_RECOVERED,
    FA_SHARES, FA_SLOPES, FA_WEIGHT, FF_BASE, FF_BS, FF_COMP, FF_LOCAL, FF_MAP, FF_NB, FF_NODE, FF_ROW, FF_TAB, FG_GIVEN, FG_GIVEN_N, FG_GMAP, FG_GPTS, FG_ROW,
    FP_BETWEEN, FP_BOUNDARY, FP_CELLS, FT_IN, FT_NQ, ff, fg, form_first_u, form_sides, form_slopes, ft,
)
from fem.forms import FemCell, fe_add, fe_zero
from fem.reference import FE_NODE_WORDS, fe_basis_curve
from fem.words import numw, putw, zerow


@always_inline
def _fa_length_back[WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, cell: Int, amount: D64, xbar: Int):
    """What reached h^2 of the cell, to the two vertices it lies between, among the cell's nodes at word `xbar`."""
    var a = 0
    var b = 0
    if not dgt(fx_longest[WIDE](i, m, cell, a, b), D64_ZERO):
        return
    var map = fg(i, m.g, FG_GMAP) + cell * m.ng
    var points = fg(i, m.g, FG_GPTS)
    for k in range(m.gd):
        var apart = dsub(numw[WIDE](i, points + Int(i.load(map + a)) * m.gd + k), numw[WIDE](i, points + Int(i.load(map + b)) * m.gd + k))
        var part = dmul(dmul(D64_TWO, apart), amount)
        fe_add(u, xbar + a * m.gd + k, part)
        fe_add(u, xbar + b * m.gd + k, dneg(part))


@always_inline
def _fa_map_back(u: StepUInt64s, m: FormItem, frame: Int, row: Int, pbar: Int, jbar: Int, xbar: Int):
    """What reached P = J^-1 (nine words at `pbar`, row r and column a at 3 r + a) and J itself (at `jbar`, row a and column r at 3 a + r) at the row's
    point, to the geometry's nodes (module note)."""
    var inverse = frame + 9
    for a in range(m.gd):
        for r in range(m.td):
            var total = u.load(jbar + 3 * a + r)
            for s in range(m.td):
                for k in range(m.gd):
                    var reached = u.load(pbar + 3 * s + k)
                    total = dsub(total, dmul(dmul(u.load(inverse + 3 * s + a), reached), u.load(inverse + 3 * r + k)))
                    for c in range(m.td, m.gd):  # a surface turns
                        var both = D64_ZERO
                        for e in range(m.gd):
                            both = dadd(both, dmul(u.load(inverse + 3 * s + e), u.load(inverse + 3 * r + e)))
                        total = dadd(total, dmul(dmul(both, reached), dmul(u.load(frame + 3 * k + c), u.load(frame + 3 * a + c))))
            for v in range(m.ng):
                fe_add(u, xbar + v * m.gd + a, dmul(total, u.load(row + 1 + m.ng + 3 * v + r)))


@always_inline
def fa_cell_seed[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What reaches the cells' program's answers, and behind them, axis after axis, what reaches their moves along it: a1 the answers, a2 their moves, a3
    s word at, a4 out at, a5 the answers of all cells (an axis' part)."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var cols = 1 + m.gd
    var part = dmul(D64_TWO, dmul(fx_size[WIDE](i, m, t), u.load(q.a3 + t)))
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        for c in range(m.comps):
            var place = ((t * nq + p) * m.comps + c) * cols
            var reached = dmul(dmul(at.w, part), fx_left[WIDE](i, q.a1, q.a2, q.a5, place, m.gd))
            for which in range(cols):  # f0, then the moves along each axis
                for e in range(cols):
                    var own = e == which
                    putw[WIDE](i, q.a4 + which * q.a5 + place + e, (reached if which == 0 else dneg(reached)) if own else D64_ZERO)


@always_inline
def fa_axis_back[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What reached the direction along axis q.a3 at cell t's points (a1, as fem/error_cells.mojo `fx_along_axis` makes it), added to the cell's unknowns
    (a2 word at), its nodes' coordinates (a4 word at) and its given numbers (a5 word at, a row a node; below 0: they do not move). a6 the unknowns'
    numbers."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var n = fg(i, m.g, FG_GIVEN_N)
    var axis = q.a3
    var width = m.gd + m.comps * (1 + m.gd) + n
    var at = FormPoint()
    var frame = m.frame(0)
    var inverse = frame + 9
    var pbar = m.frame(1)  # (a cell has one side: the other's words are free)
    var jbar = pbar + 9
    var xbar = q.a4 + t * m.ng * m.gd
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        var src = q.a1 + (t * nq + p) * width
        var place = at.row + fg(i, m.g, FG_ROW) - 3
        fe_zero(u, pbar, 18)
        if m.td < m.gd:
            for k in range(m.gd):
                var x = numw[WIDE](i, src + k)
                for r in range(m.td):
                    fe_add(u, jbar + 3 * k + r, dmul(x, u.load(inverse + 3 * r + axis)))
                    fe_add(u, pbar + 3 * r + axis, dmul(x, u.load(frame + 3 * k + r)))
        for f in range(m.fields):
            var nb = ff(i, m.g, f, FF_NB)
            var bs = ff(i, m.g, f, FF_BS)
            var map = ff(i, m.g, f, FF_MAP) + t * nb
            var first = q.a6 + ff(i, m.g, f, FF_BASE)
            var slopes = frame + 18 + 3 * ff(i, m.g, f, FF_NODE)
            var steep = at.row + ff(i, m.g, f, FF_ROW) + nb  # the functions' gradients in the reference coordinates
            var unknowns = q.a2 + t * m.locals + ff(i, m.g, f, FF_LOCAL)
            for c in range(bs):
                var comp = ff(i, m.g, f, FF_COMP) + c
                var by_value = numw[WIDE](i, src + m.gd + comp)
                var by_slope = src + m.gd + m.comps + comp * m.gd
                var turned: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]  # P times what reached d_k grad u
                for s in range(m.td):
                    for k in range(m.gd):
                        turned[s] = dadd(turned[s], dmul(u.load(inverse + 3 * s + k), numw[WIDE](i, by_slope + k)))
                for a in range(nb):
                    var x = numw[WIDE](i, first + Int(i.load(map + a)) * bs + c)
                    var total = dmul(u.load(slopes + 3 * a + axis), by_value)
                    var curve = fe_basis_curve(i, ff(i, m.g, f, FF_TAB) + FE_NODE_WORDS * a, u.load(place), u.load(place + 1), u.load(place + 2))
                    for r in range(m.td):
                        var lean = u.load(inverse + 3 * r + axis)
                        fe_add(u, pbar + 3 * r + axis, dmul(dmul(u.load(steep + 3 * a + r), x), by_value))
                        for s in range(m.td):
                            var entry = curve[r] if r == s else (curve[3] if r + s == 1 else (curve[4] if r + s == 2 else curve[5]))
                            total = dadd(total, dmul(dmul(lean, entry), turned[s]))
                            var bent = dmul(entry, x)
                            fe_add(u, pbar + 3 * r + axis, dmul(bent, turned[s]))
                            for k in range(m.gd):
                                fe_add(u, pbar + 3 * s + k, dmul(dmul(lean, bent), numw[WIDE](i, by_slope + k)))
                    fe_add(u, unknowns + a * bs + c, total)
        if q.a5 >= 0:  # (a row a node of the first field)
            var nb = ff(i, m.g, 0, FF_NB)
            var slopes = frame + 18 + 3 * ff(i, m.g, 0, FF_NODE)
            var steep = at.row + ff(i, m.g, 0, FF_ROW) + nb
            for c in range(n):
                var reached = numw[WIDE](i, src + m.gd + m.comps * (1 + m.gd) + c)
                for a in range(nb):
                    var x = numw[WIDE](i, fg(i, m.g, FG_GIVEN) + Int(i.load(ff(i, m.g, 0, FF_MAP) + t * nb + a)) * n + c)
                    fe_add(u, q.a5 + (t * nb + a) * n + c, dmul(u.load(slopes + 3 * a + axis), reached))
                    for r in range(m.td):
                        fe_add(u, pbar + 3 * r + axis, dmul(dmul(u.load(steep + 3 * a + r), x), reached))
        _fa_map_back(u, m, frame, at.row, pbar, jbar, xbar)


@always_inline
def fa_cell_place[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What det J and h of the cell's part get, added to cell t's nodes: a1 the answers, a2 their moves, a3 s word at, a4 the nodes' word at, a5 as of
    `fa_cell_seed`."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var cols = 1 + m.gd
    var given = u.load(q.a3 + t)
    var part = dmul(fx_size[WIDE](i, m, t), given)
    var xbar = q.a4 + t * m.ng * m.gd
    var total = D64_ZERO
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        var square = D64_ZERO
        for c in range(m.comps):
            var left = fx_left[WIDE](i, q.a1, q.a2, q.a5, ((t * nq + p) * m.comps + c) * cols, m.gd)
            square = dadd(square, dmul(left, left))
        total = dadd(total, dmul(at.w, square))
        _fm_size_back(u, m, m.frame(0), at.row, dmul(dmul(at.w, square), part), xbar)
    _fa_length_back[WIDE](i, u, m, t, dmul(total, given), xbar)


@always_inline
def _fa_share[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, m: FormItem, t: Int, given: Int) -> D64:
    """What one unit of a facet's sum gives the number: over its cells s (at word `given`) times h / 2, or h at the boundary."""
    var total = D64_ZERO
    for side in range(form_sides(P)):
        var cell = fm_cell[P](i, m, t, side)
        var h = dsqrt(fx_size[WIDE](i, m, cell))
        comptime if P == FP_BETWEEN:
            h = dmul(D64_HALF, h)
        total = dadd(total, dmul(u.load(given + cell), h))
    return total


@always_inline
def fa_facet_seed[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What reaches the programs' answers at a facet's points: a1 the cells' program's answers there, a2 s word at, a3 what reaches them out at, a4 what
    reaches a_c word at (a number a component), a5 the boundary program's answers, a6 its answers a component, a7 what reaches them out at."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var sides = form_sides(P)
    var cols = 1 + m.gd
    var hop = nq * m.comps * cols
    var part = dmul(D64_TWO, _fa_share[P, WIDE](i, u, m, t, q.a2))
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        if p == 0 or not m.steady:
            fx_normals[P](i, u, m, t, at)
        for c in range(m.comps):
            var one = (t * nq + p) * m.comps + c
            var place = ((t * sides * nq + p) * m.comps + c) * cols
            var apart = fx_apart[P, WIDE](i, u, m, at.ds, q.a1 + place + 1, hop, q.a5 + one * q.a6 if P == FP_BOUNDARY else -1)
            var reached = dmul(dmul(at.w, part), apart)
            u.store(q.a4 + one, reached)
            for side in range(sides):
                zerow[WIDE](i, q.a3 + place + side * hop)
                for k in range(m.gd):
                    putw[WIDE](i, q.a3 + place + side * hop + 1 + k, dmul(reached, ddiv(u.load(m.tmp + 3 * side + k), at.ds)))
            comptime if P == FP_BOUNDARY:
                for e in range(q.a6):
                    putw[WIDE](i, q.a7 + one * q.a6 + e, reached if e == 0 else D64_ZERO)


@always_inline
def fa_facet_turn[P: Int, WIDE: Bool](i: StepInt32s, t: Int, q: StepInts, u: StepUInt64s):
    """What reached the cells' program's inputs at a facet's points, from each side (a1), put where a facets' program has the same numbers (a2; of the
    boundary added to what reached that program's own), and what reached the + side's n: a3 what reached a_c word at, a4 the cells' program's answers."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var sides = form_sides(P)
    var n = fg(i, m.g, FG_GIVEN_N)
    var cols = 1 + m.gd
    var wide = m.comps * cols
    var width = ft(i, m.g, P, FT_IN)
    var each = m.gd + wide + n
    var behind = m.gd + form_slopes(m.gd, m.comps, P)
    for p in range(nq):
        var to = q.a2 + (t * nq + p) * width
        comptime if P == FP_BETWEEN:
            for e in range(width):
                zerow[WIDE](i, to + e)
        for side in range(sides):
            var src = q.a1 + ((t * sides + side) * nq + p) * each
            for k in range(m.gd):  # (both sides' place is the + side's)
                putw[WIDE](i, to + k, dadd(numw[WIDE](i, to + k), numw[WIDE](i, src + k)))
            var mine = to + form_first_u(m.gd, m.comps, side)
            for e in range(wide):
                putw[WIDE](i, mine + e, dadd(numw[WIDE](i, mine + e), numw[WIDE](i, src + m.gd + e)))
            mine = to + behind + m.gd + 1 + side * n
            for c in range(n):
                putw[WIDE](i, mine + c, dadd(numw[WIDE](i, mine + c), numw[WIDE](i, src + m.gd + wide + c)))
        for k in range(m.gd):
            var total = numw[WIDE](i, to + behind + k)
            for c in range(m.comps):
                var flux = q.a4 + ((t * sides * nq + p) * m.comps + c) * cols + 1 + k
                total = dadd(total, dmul(u.load(q.a3 + (t * nq + p) * m.comps + c), numw[WIDE](i, flux)))
            putw[WIDE](i, to + behind + k, total)


@always_inline
def fa_facet_place[P: Int, WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """What ds, the - side's own n and the cells' h get of a facet's part, added to the nodes of its cells (a4 word at): a1 the cells' program's answers
    there, a2 s word at, a3 what reached a_c word at, a5 the boundary program's answers, a6 its answers a component."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, P, FT_NQ)
    var sides = form_sides(P)
    var cols = 1 + m.gd
    var hop = nq * m.comps * cols
    var each = m.ng * m.gd
    var xbar = q.a4 + t * sides * each
    var part = _fa_share[P, WIDE](i, u, m, t, q.a2)
    var total = D64_ZERO
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[P, WIDE](i, u, m, t, p, at)
        if p == 0 or not m.steady:
            fx_normals[P](i, u, m, t, at)
        var square = D64_ZERO
        var turned: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]  # what reaches the - side's n
        for c in range(m.comps):
            var one = (t * nq + p) * m.comps + c
            var flux = q.a1 + ((t * sides * nq + p) * m.comps + c) * cols + 1
            var apart = fx_apart[P, WIDE](i, u, m, at.ds, flux, hop, q.a5 + one * q.a6 if P == FP_BOUNDARY else -1)
            square = dadd(square, dmul(apart, apart))
            comptime if P == FP_BETWEEN:
                for k in range(m.gd):
                    turned[k] = dadd(turned[k], dmul(u.load(q.a3 + one), numw[WIDE](i, flux + hop + k)))
        total = dadd(total, dmul(at.w, square))
        _fm_normal_back(u, m, m.frame(0), at.row, at.ds, dmul(dmul(u.load(at.row), square), part), D64_ZERO, D64_ZERO, D64_ZERO, xbar)
        comptime if P == FP_BETWEEN:
            for turn in range(2):  # the - side's N to the front, where `_fm_normal_back` reads it, and back
                if turn == 1:
                    _fm_normal_back(u, m, m.frame(1), at.beside, at.ds, D64_ZERO, turned[0], turned[1], turned[2], xbar + each)
                for k in range(3):
                    var held = u.load(m.tmp + k)
                    u.store(m.tmp + k, u.load(m.tmp + 3 + k))
                    u.store(m.tmp + 3 + k, held)
    for side in range(sides):
        var cell = fm_cell[P](i, m, t, side)
        var h = dsqrt(fx_size[WIDE](i, m, cell))
        var amount = dmul(u.load(q.a2 + cell), total)
        comptime if P == FP_BETWEEN:
            amount = dmul(D64_HALF, amount)
        _fa_length_back[WIDE](i, u, m, cell, ddiv(amount, dmul(D64_TWO, h)), xbar + side * each)  # d h = d h^2 / (2 h)


@always_inline
def fa_recovered[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """Back from the sum over cell t's points: a1 the unknowns' numbers, a2 the recovered slopes' word at, a3 s word at; out, each written whole, a4 word at
    what reaches the recovered slopes of the cell's unknowns (1 + gd each, the first 0), a5 word at the unknowns', a6 word at the nodes'."""
    var m = FormItem(i, q.a0, t)
    var nq = ft(i, m.g, FP_CELLS, FT_NQ)
    var cols = 1 + m.gd
    var given = u.load(q.a3 + t)
    var table = q.a4 + t * m.locals * cols
    var unknowns = q.a5 + t * m.locals
    var xbar = q.a6 + t * m.ng * m.gd
    fe_zero(u, table, m.locals * cols)
    fe_zero(u, unknowns, m.locals)
    fe_zero(u, xbar, m.ng * m.gd)
    var at = FormPoint()
    for p in range(nq):
        _ = fm_open[FP_CELLS, WIDE](i, u, m, t, p, at)
        var part = dmul(at.w, given)
        var square = D64_ZERO
        for f in range(m.fields):
            var nb = ff(i, m.g, f, FF_NB)
            var bs = ff(i, m.g, f, FF_BS)
            var map = ff(i, m.g, f, FF_MAP) + t * nb
            var phi = at.row + ff(i, m.g, f, FF_ROW)
            var slopes = m.frame(0) + 18 + 3 * ff(i, m.g, f, FF_NODE)
            var base = ff(i, m.g, f, FF_BASE)
            var local = ff(i, m.g, f, FF_LOCAL)
            for c in range(bs):
                var slope: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]
                var less: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]  # what reaches grad u
                for k in range(m.gd):
                    var apart = fx_slope_apart[WIDE](i, u, cols, nb, bs, base + c, map, phi, slopes, k, q.a1, q.a2)
                    square = dadd(square, dmul(apart, apart))
                    var reached = dmul(dmul(D64_TWO, part), apart)
                    less[k] = dneg(reached)
                    for a in range(nb):
                        slope[k] = dadd(slope[k], dmul(u.load(slopes + 3 * a + k), numw[WIDE](i, q.a1 + base + Int(i.load(map + a)) * bs + c)))
                        fe_add(u, table + (local + a * bs + c) * cols + 1 + k, dmul(reached, u.load(phi + a)))
                        fe_add(u, unknowns + local + a * bs + c, dmul(less[k], u.load(slopes + 3 * a + k)))
                _fm_gradient_back(u, m, m.frame(0), at.row, slope[0], slope[1], slope[2], less[0], less[1], less[2], xbar)
        _fm_size_back(u, m, m.frame(0), at.row, dmul(part, square), xbar)


@always_inline
def fa_slopes[WIDE: Bool](i: StepInt32s, u: StepUInt64s, t: Int, q: StepInts):
    """Back from the sums over the cells at every node: a1 the unknowns' numbers, a2 word at what reached the sums (1 + gd an unknown: det J's, then those of
    det J grad u), a3 the nodes' places word at, a4 word at the cell's unknowns, a5 word at its nodes, each added to."""
    var m = FormItem(i, q.a0, t)
    var cols = 1 + m.gd
    var row = m.scr + 2 * m.side
    var place = q.a3
    var xbar = q.a5 + t * m.ng * m.gd
    for f in range(m.fields):
        var nb = ff(i, m.g, f, FF_NB)
        var bs = ff(i, m.g, f, FF_BS)
        var map = ff(i, m.g, f, FF_MAP) + t * nb
        var slopes = m.frame(0) + 18 + 3 * ff(i, m.g, f, FF_NODE)
        var base = ff(i, m.g, f, FF_BASE)
        var unknowns = q.a4 + t * m.locals + ff(i, m.g, f, FF_LOCAL)
        for n in range(nb):  # the nodes, each a point of the cell
            var det = fx_at_node[WIDE](i, u, m, t, f, nb, place, row, slopes)
            place += 3
            for c in range(bs):
                var mine = q.a2 + (base + Int(i.load(map + n)) * bs + c) * cols
                var slope: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]
                var reached: Array[D64, 3] = [D64_ZERO, D64_ZERO, D64_ZERO]
                var size = u.load(mine)
                for k in range(m.gd):
                    reached[k] = dmul(det, u.load(mine + 1 + k))
                    for a in range(nb):
                        slope[k] = dadd(slope[k], dmul(u.load(slopes + 3 * a + k), numw[WIDE](i, q.a1 + base + Int(i.load(map + a)) * bs + c)))
                        fe_add(u, unknowns + a * bs + c, dmul(reached[k], u.load(slopes + 3 * a + k)))
                    size = dadd(size, dmul(u.load(mine + 1 + k), slope[k]))
                _fm_gradient_back(u, m, m.frame(0), row, slope[0], slope[1], slope[2], reached[0], reached[1], reached[2], xbar)
                _fm_size_back(u, m, m.frame(0), row, dmul(size, det), xbar)


struct AdjointBody:
    @staticmethod
    @always_inline
    def step[STEP: Int, WIDE: Bool](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        """Item t of a step from FA_FIRST on. WIDE: the call's numbers are float64 (fem/words.mojo A FLOAT64 CALL)."""
        comptime if STEP == FA_WEIGHT:  # a1 the squares word at, a2 what reached their roots at, a3 s word at
            var root = dsqrt(u.load(q.a1 + t))
            u.store(q.a3 + t, ddiv(numw[WIDE](i, q.a2 + t), dmul(D64_TWO, root)) if dgt(root, D64_ZERO) else D64_ZERO)
        elif STEP == FA_CELL_SEED:
            fa_cell_seed[WIDE](i, u, t, q)
        elif STEP == FA_AXIS_BACK:
            fa_axis_back[WIDE](i, u, t, q)
        elif STEP == FA_CELL_PLACE:
            fa_cell_place[WIDE](i, u, t, q)
        elif STEP == FA_FACET_SEED + FP_BOUNDARY or STEP == FA_FACET_SEED + FP_BETWEEN:
            fa_facet_seed[STEP - FA_FACET_SEED, WIDE](i, u, t, q)
        elif STEP == FA_FACET_TURN + FP_BOUNDARY or STEP == FA_FACET_TURN + FP_BETWEEN:
            fa_facet_turn[STEP - FA_FACET_TURN, WIDE](i, t, q, u)
        elif STEP == FA_FACET_PLACE + FP_BOUNDARY or STEP == FA_FACET_PLACE + FP_BETWEEN:
            fa_facet_place[STEP - FA_FACET_PLACE, WIDE](i, u, t, q)
        elif STEP == FA_RECOVERED:
            fa_recovered[WIDE](i, u, t, q)
        elif STEP == FA_SLOPES:
            fa_slopes[WIDE](i, u, t, q)
        elif STEP == FA_OWN_POINT:  # a vertex of the mesh: a1 what reached the made points at, a2 the values word at, a3 the rows at, a4 d
            for k in range(q.a4):
                u.store(q.a2 + t * q.a4 + k, numw[WIDE](i, q.a1 + t * q.a4 + k))
                i.store(q.a3 + t * q.a4 + k, Int32(t * q.a4 + k))
        elif STEP == FA_MIDDLE:  # a cut edge: a1 what reached its middle at, a2 the edges' two vertices at, a3 the values word at, a4 the rows at, a5 d
            for e in range(2):
                var vertex = Int(i.load(q.a2 + 2 * t + e))
                for k in range(q.a5):
                    u.store(q.a3 + (2 * t + e) * q.a5 + k, dmul(D64_HALF, numw[WIDE](i, q.a1 + t * q.a5 + k)))
                    i.store(q.a4 + (2 * t + e) * q.a5 + k, Int32(vertex * q.a5 + k))
        elif STEP == FA_SHARES:
            # a cell: a1 what reached the nodes at, a2 every node's least cell at, a3 the values word at, a4 the rows at, a5 the functions' values word at (of
            # vertex v at the nodes that are none)
            var c = FemCell(i, q.a0, t)
            var more = c.nb - c.nv
            for a in range(more):
                var node = Int(i.load(c.dofmap + t * c.nb + c.nv + a))
                var mine = Int(i.load(q.a2 + node)) == t
                for v in range(c.nv):
                    var vertex = Int(i.load(c.cells + t * c.nv + v))
                    var share = u.load(q.a5 + v * more + a) if mine else D64_ZERO
                    for k in range(c.d):
                        var to = ((t * more + a) * c.nv + v) * c.d + k
                        u.store(q.a3 + to, dmul(share, numw[WIDE](i, q.a1 + node * c.d + k)))
                        i.store(q.a4 + to, Int32(vertex * c.d + k))
        else:
            comptime assert STEP == FA_DIVIDE, "fem/adjoint_cells.mojo: a step"
            # an unknown's row, 1 + gd words: a1 word at what reached (w, A / w), a2 the words a row, a3 word at (w, A / w): what reaches (w, A) in its place
            var weight = u.load(q.a3 + t * q.a2)
            var total = D64_ZERO
            for e in range(1, q.a2):
                var part = ddiv(u.load(q.a1 + t * q.a2 + e), weight)
                u.store(q.a1 + t * q.a2 + e, part)
                total = dsub(total, dmul(part, u.load(q.a3 + t * q.a2 + e)))
            u.store(q.a1 + t * q.a2, total)
