# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT THE SOLVE AND THE BACKWARD OF A CONVEX PROGRAM SHARE, in cells: the caller's numbers into 64-bit words, their scaling by powers of
two, and the factor of the symmetric quasidefinite system with its substitutions and refinements.

A STAGE is a compile-time number and a range of cells that no two of which write one word; every loop over cells may run in any order,
in one thread or one cell a thread, and gives the same words. Sums are folded ascending from +0.

THE SCALING. Row i is multiplied by rho_i, 2 to the power that brings its greatest coefficient into [1, 2), a second-order cone's rows by
one number (another would leave the cone); the objective by kappa, the same of the greatest number of P and c. Powers of two: exact. With
A' = rho A, b' = rho b, P' = kappa P, c' = kappa c the solution x is the same, s' = rho s and y' = kappa y / rho.

THE FACTOR is L D L' without pivoting, right-looking, a column a step. Its matrix has a positive definite block and a negative definite
one (2^-30 on their diagonals makes them so), and every such matrix has this factor in any order (Vanderbei 1995). L stands below the
diagonal, D on it, and L D above it (row j right of the diagonal), which the trailing step reads along a row. What 2^-30 changes in the
solution is taken back by the refinements, whose residual is that of the matrix without it."""
from std.sys import is_defined
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, deq, dfrom_f32, dmax, dmul, dneg,
)
from cvxlayers.words import (
    CvLayout, CvShape, FORM_IDENTITY, FORM_MATRIX, FORM_SQUARES, PW_FORM, PW_JOIN, PW_ROWS, PW_SA, PW_SB, PW_SC, PW_SG, PW_SH, PW_SP,
    SC_KAPPA,
)
from optimize.simplex_body import VF, VI, VW

#: 2^-30: above the rounding of a factor of entries near 1 by six digits, and small enough that a refinement gains nine
comptime CV_SHIFT = UInt64(0x3E10000000000000)

# ---- the stages of the factor; their cells and `arg`
comptime SY_COLUMN = 0   # (rows below j) arg j: the column over its pivot
comptime SY_TRAIL = 1    # (rows below j) arg j: what the column takes from the rows behind it
comptime SY_COPY = 2     # (nr) the right side into the solution
comptime SY_FORWARD = 3  # (rows below j) arg which nr + j; which 0: the solution, 1: the residual
comptime SY_PIVOTS = 4   # (nr) arg which
comptime SY_BACK = 5     # (rows above j) arg which nr + j
comptime SY_ADD = 6      # (nr) the correction
#: OWED A/B (lane w1442; w1357 3): -D MOJOLEARN_CVXLAYERS_FAST_BLOCKED_SYSTEM, default off. Of a problem spread over the device's threads the
#: factor and its substitutions go CV_BLOCK columns a turn, in three launches and two, where the default takes two launches and one a
#: column. Each number loses the same products in the same order, so the words are the same; nothing was run
comptime CV_BLOCKED = is_defined["MOJOLEARN_CVXLAYERS_FAST_BLOCKED_SYSTEM"]()
#: the columns of a turn: what one thread does of a block by itself, CV_BLOCK^3 / 3 numbers, costs less than the launches it stands for
#: (optimize/words.mojo OPT_LP_LAUNCH_WORDS)
comptime CV_BLOCK = 32
# its stages: j is a block's first column
comptime SY_BLOCK = 7          # (one) arg j: the block's own rows
comptime SY_PANEL = 8          # (rows below the block) arg j: the block's columns
comptime SY_REST = 9           # (rows below the block) arg j: what they take from the columns behind it
comptime SY_FORWARD_BLOCK = 10  # (one) arg which nr + j
comptime SY_FORWARD_REST = 11   # (rows below the block) arg which nr + j
comptime SY_BACK_BLOCK = 12     # (one) arg which nr + j
comptime SY_BACK_REST = 13      # (rows above the block) arg which nr + j


@fieldwise_init
struct CvProgram(ImplicitlyCopyable, Movable):
    """The caller's arrays of a program, float32 (cvxlayers/words.mojo PW_S* their steps between problems), and its one number."""
    var p: VF
    var c: VF
    var a: VF
    var b: VF
    var g: VF
    var h: VF
    var weight: D64


# ================================================================================================ the caller's numbers


@always_inline
def program_quadratic(C: CvProgram, pi: VI, which: Int, n: Int, i: Int, j: Int) -> D64:
    """Entry (i, j) of the quadratic term."""
    var form = Int(pi[PW_FORM])
    var at = which * Int(pi[PW_SP])
    if form == FORM_MATRIX:
        return dmul(D64_HALF, dadd(dfrom_f32(C.p[at + i * n + j]), dfrom_f32(C.p[at + j * n + i])))
    if form == FORM_SQUARES:
        var acc = D64_ZERO
        for r in range(Int(pi[PW_ROWS])):  # native data loop (over the rows of C)
            acc = dadd(acc, dmul(dfrom_f32(C.p[at + r * n + i]), dfrom_f32(C.p[at + r * n + j])))
        return acc
    var entry = C.weight if i == j else D64_ZERO
    return entry


@always_inline
def program_linear(C: CvProgram, pi: VI, which: Int, n: Int, i: Int) -> D64:
    """Entry i of the linear term."""
    var form = Int(pi[PW_FORM])
    var at = which * Int(pi[PW_SC])
    if form == FORM_SQUARES:
        var from_p = which * Int(pi[PW_SP])
        var acc = D64_ZERO
        for r in range(Int(pi[PW_ROWS])):  # native data loop (over the rows of C)
            acc = dadd(acc, dmul(dfrom_f32(C.p[from_p + r * n + i]), dfrom_f32(C.c[at + r])))
        return dneg(acc)
    var v = dfrom_f32(C.c[at + i])
    return v if form == FORM_MATRIX or form == FORM_IDENTITY else dneg(v)


@always_inline
def program_constant(C: CvProgram, pi: VI, which: Int, n: Int) -> D64:
    """What the objective has beside its two terms: |d|^2 / 2 of least squares, |v|^2 / 2 of a nearest point; else 0."""
    var form = Int(pi[PW_FORM])
    if form == FORM_MATRIX or form == FORM_IDENTITY:
        return D64_ZERO
    var at = which * Int(pi[PW_SC])
    var acc = D64_ZERO
    for i in range(Int(pi[PW_ROWS]) if form == FORM_SQUARES else n):  # native data loop (over the numbers of d, or of v)
        var v = dfrom_f32(C.c[at + i])
        acc = dadd(acc, dmul(v, v))
    return dmul(D64_HALF, acc)


@always_inline
def program_row(C: CvProgram, pi: VI, which: Int, g: CvShape, row: Int) -> VF:
    """The coefficients of a row."""
    if row < g.z or pi[PW_JOIN] != 0:
        return C.a.words_from(which * Int(pi[PW_SA]) + row * g.n)
    return C.g.words_from(which * Int(pi[PW_SG]) + (row - g.z) * g.n)


@always_inline
def program_side(C: CvProgram, pi: VI, which: Int, g: CvShape, row: Int) -> D64:
    """A row's right side."""
    if row < g.z or pi[PW_JOIN] != 0:
        return dfrom_f32(C.b[which * Int(pi[PW_SB]) + row])
    return dfrom_f32(C.h[which * Int(pi[PW_SH]) + row - g.z])


# ================================================================================================ the scaling


@always_inline
def two_over(v: D64) -> D64:
    """2^-e for a positive v in [2^e, 2^(e + 1)); 1 for 0 and for what is no such number."""
    var e = Int((v >> 52) & 0x7FF)
    return UInt64(2046 - e) << 52 if e > 0 and e < 2046 else D64_ONE


@always_inline
def row_loaded(L: CvLayout, g: CvShape, C: CvProgram, pi: VI, ws: VW, which: Int, row: Int):
    """A row's coefficients, and the greatest of their sizes in rho's place."""
    var src = program_row(C, pi, which, g, row)
    var most = D64_ZERO
    for j in range(g.n):  # native data loop (over the variables)
        var v = dfrom_f32(src[j])
        ws[L.a + row * g.n + j] = v
        most = dmax(most, dabs(v))
    ws[L.rho + row] = most


@always_inline
def scales_set(L: CvLayout, g: CvShape, pi: VI, ws: VW):
    """rho out of the rows' greatest sizes and kappa out of `rx`'s, which holds the objective's by variable. One cell."""
    var most = D64_ZERO
    for j in range(g.n):  # native data loop (over the variables)
        most = dmax(most, ws[L.rx + j])
    ws[L.sc + SC_KAPPA] = two_over(most)
    for i in range(g.z):  # native data loop (over the equations)
        ws[L.rho + i] = two_over(ws[L.rho + i])
    for u in range(g.blocks()):  # native data loop (over the blocks)
        var first = g.first(pi, u)
        var end = g.end(pi, u)
        var size = D64_ZERO
        for i in range(first, end):  # native data loop (over a block's rows)
            size = dmax(size, ws[L.rho + i])
        for i in range(first, end):  # native data loop (as above)
            ws[L.rho + i] = two_over(size)


@always_inline
def row_scaled(L: CvLayout, g: CvShape, ws: VW, row: Int):
    var rho = ws[L.rho + row]
    for j in range(g.n):  # native data loop (over the variables)
        ws[L.a + row * g.n + j] = dmul(rho, ws[L.a + row * g.n + j])


# ================================================================================================ the factor


@always_inline
def sy_first[S: Int](nr: Int, arg: Int) -> Int:
    """The stage's first cell with work."""
    comptime if S == SY_COLUMN or S == SY_TRAIL:
        return arg + 1
    elif S == SY_FORWARD:
        return arg % nr + 1
    elif S == SY_PANEL or S == SY_REST or S == SY_FORWARD_REST:
        return _block_end(nr, arg % nr)
    else:
        return 0


@always_inline
def sy_end[S: Int](nr: Int, arg: Int) -> Int:
    comptime if S == SY_BACK or S == SY_BACK_REST:
        return arg % nr
    elif S == SY_BLOCK or S == SY_FORWARD_BLOCK or S == SY_BACK_BLOCK:
        return 1
    else:
        return nr


@always_inline
def _block_end(nr: Int, j: Int) -> Int:
    """The column behind the block that begins at column j."""
    return min(j + CV_BLOCK, nr)


@always_inline
def _trailed(L: CvLayout, ws: VW, j: Int, t: Int, first: Int, end: Int):
    """What column j takes from columns first .. end - 1 of row t."""
    var l = ws[L.kk + t * L.nr + j]
    if deq(l, D64_ZERO):
        return
    for k in range(first, end):  # native data loop (along the row)
        ws[L.kk + t * L.nr + k] = trsm_term_d64(l, ws[L.kk + j * L.nr + k], ws[L.kk + t * L.nr + k])


@always_inline
def sy_cell[S: Int](L: CvLayout, ws: VW, arg: Int, t: Int):
    """Cell t of stage S of the factor and its solves."""
    var nr = L.nr
    comptime if S == SY_COLUMN:
        var held = ws[L.kk + t * nr + arg]
        ws[L.kk + arg * nr + t] = held
        ws[L.kk + t * nr + arg] = trsm_pivot_d64(held, ws[L.kk + arg * nr + arg])
    elif S == SY_TRAIL:
        _trailed(L, ws, arg, t, arg + 1, t + 1)
    elif S == SY_COPY:
        ws[L.sol + t] = ws[L.rhs + t]
    elif S == SY_FORWARD:
        var j = arg % nr
        var v = L.sol if arg < nr else L.res
        ws[v + t] = trsm_term_d64(ws[L.kk + t * nr + j], ws[v + j], ws[v + t])
    elif S == SY_PIVOTS:
        var v = L.sol if arg == 0 else L.res
        ws[v + t] = trsm_pivot_d64(ws[v + t], ws[L.kk + t * nr + t])
    elif S == SY_BACK:
        var j = arg % nr
        var v = L.sol if arg < nr else L.res
        ws[v + t] = trsm_term_d64(ws[L.kk + j * nr + t], ws[v + j], ws[v + t])
    else:
        ws[L.sol + t] = dadd(ws[L.sol + t], ws[L.res + t])


@always_inline
def sy_block_cell[S: Int](L: CvLayout, ws: VW, arg: Int, t: Int):
    """Cell t of stage S of a turn of CV_BLOCK columns (CV_BLOCKED): `sy_cell`'s own statements, a column after another."""
    var nr = L.nr
    comptime if S == SY_BLOCK:
        var end = _block_end(nr, arg)
        for c in range(arg, end):  # native data loop (over the block's columns)
            for r in range(c + 1, end):  # native data loop (over the rows below, in the block)
                sy_cell[SY_COLUMN](L, ws, c, r)
            for r in range(c + 1, end):  # native data loop (as above)
                _trailed(L, ws, c, r, c + 1, r + 1)
    elif S == SY_PANEL:
        var end = _block_end(nr, arg)
        for c in range(arg, end):  # native data loop (over the block's columns)
            sy_cell[SY_COLUMN](L, ws, c, t)
            _trailed(L, ws, c, t, c + 1, end)
    elif S == SY_REST:
        var end = _block_end(nr, arg)
        for c in range(arg, end):  # native data loop (over the block's columns)
            _trailed(L, ws, c, t, end, t + 1)
    elif S == SY_FORWARD_BLOCK:
        var from_ = arg - arg % nr
        var end = _block_end(nr, arg % nr)
        for c in range(arg % nr, end):  # native data loop (over the block's columns)
            for r in range(c + 1, end):  # native data loop (over the rows below, in the block)
                sy_cell[SY_FORWARD](L, ws, from_ + c, r)
    elif S == SY_FORWARD_REST:
        var from_ = arg - arg % nr
        for c in range(arg % nr, _block_end(nr, arg % nr)):  # native data loop (over the block's columns)
            sy_cell[SY_FORWARD](L, ws, from_ + c, t)
    elif S == SY_BACK_BLOCK:
        var from_ = arg - arg % nr
        var first = arg % nr
        var end = _block_end(nr, first)
        for back in range(end - first):  # native data loop (over the block's columns, the last first)
            var c = end - 1 - back
            for r in range(first, c):  # native data loop (over the rows above, in the block)
                sy_cell[SY_BACK](L, ws, from_ + c, r)
    else:  # SY_BACK_REST
        var from_ = arg - arg % nr
        var first = arg % nr
        var end = _block_end(nr, first)
        for back in range(end - first):  # native data loop (over the block's columns, the last first)
            sy_cell[SY_BACK](L, ws, from_ + end - 1 - back, t)


@always_inline
def sy_go[S: Int, PAR: Bool](L: CvLayout, ws: VW, arg: Int):
    """Stage S, its cells one after another, or (`PAR`: one large problem on the host) across the host's cores."""
    var first = sy_first[S](L.nr, arg)
    var count = sy_end[S](L.nr, arg) - first
    comptime if PAR:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm L, imm ws, imm arg, imm first}:
            sy_cell[S](L, ws, arg, first + t)

        host_parallelize(unit, count, count * (count if S == SY_TRAIL else 1))
    else:
        for t in range(first, first + count):  # native data loop (over the cells of one stage)
            sy_cell[S](L, ws, arg, t)


@always_inline
def sy_factor[PAR: Bool](L: CvLayout, ws: VW):
    for j in range(L.nr - 1):  # native data loop (over the columns)
        sy_go[SY_COLUMN, PAR](L, ws, j)
        sy_go[SY_TRAIL, PAR](L, ws, j)


@always_inline
def sy_solve[PAR: Bool](L: CvLayout, ws: VW, which: Int):
    """In place: the solution (`which` 0) or the residual (1) becomes the factored matrix' inverse times it."""
    var nr = L.nr
    for j in range(nr - 1):  # native data loop (forward, a column at a time)
        sy_go[SY_FORWARD, PAR](L, ws, which * nr + j)
    sy_go[SY_PIVOTS, PAR](L, ws, which)
    for back in range(nr - 1):  # native data loop (backward, the last column first)
        sy_go[SY_BACK, PAR](L, ws, which * nr + nr - 1 - back)
