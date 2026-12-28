# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the revised simplex method of one linear program, two phases, with BLAND'S RULE (lane nf-lpqp,
2026-12-01; moved out of optimize/host/simplex_host.mojo into the shared body by lane cov-nf-b, GPU-gap round,
2026-12-01). The device kernel (optimize/device.mojo `opt_simplex_kernel`, one thread per problem of a batch) and
the host column (optimize/host/host.mojo, one task per chunk of problems) both call `opt_simplex_problem`, so the
two columns compute the same words by construction. A simplex method is a chain of pivots, each decided by the
last: the parallel unit is the PROBLEM (a batch of LPs fills the device, one LP per thread).

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

NUMBERS. Every value is a binary64 number held as its UInt64 word (core/d64_words.mojo, lane cov-nf-c): on the host
each operation is the native double operation (the products `identical_mul64`, never fused), in a kernel it is
core/soft_f64.mojo's correctly rounded integer arithmetic; IEEE-754 fixes add, sub, mul and div, so both spellings
give the same word and the device columns equal the host column, Apple included (Metal has no Float64). The caller's
float64 arrays are read and written in place as words (a bitcast): no conversion. BITS: the host column keeps the
words of the float64 host body this replaces, operation for operation in the same order; only a NaN output is now
the one canonical quiet word (`dcanon`) on every column.

THE STANDARD FORM. Each variable becomes nonnegative columns: x = lb + s (lb finite; a finite ub adds the row
s <= ub - lb), x = ub - s (only ub finite), x = s+ - s- (free). Inequality and bound rows take a slack; a row whose
right-hand side is negative is multiplied by -1 (its sign word records it); every row takes an artificial column
and the artificials are the first basis (B^-1 = I).

THE METHOD (revised: the explicit inverse B^-1, M x M, updated by the pivot's elementary row operations):
  phase 1 minimizes the sum of the artificials; a sum above tol * max(1, sum |rhs|) is infeasible (status 2). The
  artificials still basic at zero are pivoted out on the smallest nonartificial column with |(B^-1 S)_rj| > tol (a
  row with none is redundant and keeps its artificial at zero). Phase 2 minimizes c with the artificials barred
  from entering. Unbounded (status 3): an entering column with no entry above tol. Iteration limit (status 1):
  maxiter pivots over both phases.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  S1 entering (BLAND'S RULE): the SMALLEST column index j with reduced cost d_j = c_j - pi' S_j < -tol, reduced
     costs formed in column order, pi folded over the basis rows ascending, each d_j folded over the rows ascending.
  S2 leaving (BLAND'S RULE): among rows with (B^-1 S_q)_r > tol, the smallest ratio x_B,r / a_r by an exact `<`;
     an exactly equal ratio (the degenerate zeros are exact) goes to the row whose basic COLUMN index is smallest.
  S3 the phase 1 verdict: infeasible when the artificial sum > tol_p * max(1, sum |rhs|), tol_p a word of its own
     (lane w741: HiGHS's primal_feasibility_tolerance; tol, its dual one, by default).
  S4 every product is `dmul` (never fused into the following add); adds and divisions are IEEE binary64.
Bland's rule never cycles; it is not the fastest pricing, so this method is the exact-vertex reference of the family,
and PDLP (optimize/lp_body.mojo) the large-problem GPU method.

THE BASIS IS FACTORED AGAIN (lane w747a, 2026-12-23; `sx_refactor`, this method's. Since lane w996 the dual method
of optimize/dual_simplex_body.mojo, and through it every node of optimize/milp_body.mojo and the interior-point
method's crossover, factors by its own stages, a cell a row, with this rule S5 / S6 and these terms in this order). Each pivot's row
operations add rounding to B^-1, and nothing took it out again. Now B^-1 is recomputed from the basis columns
themselves by Gaussian elimination with partial pivoting (the float64-word form: the family's device LU,
x_decomp/lu_fast.mojo, is float32 and launches kernels, so it cannot run inside one problem's thread):
  S5 WHEN: after every m pivots since the last factorization (m the rows of the basis: an integer rule of the
     problem's own size; one factorization costs about 2 m^3 products, the m pivots before it 2 m^3, so the work per
     pivot keeps its order), and once between two of them, after ceil(m / 2) pivots, when the residual
     max_k |b_k - (B x_B)_k| (each row folded over the basis ascending) is above the phase 1 feasibility limit
     tol_p * max(1, sum |b|).
  S6 HOW: column j's pivot is the largest |entry| at or below the diagonal by an exact `>` (a tie keeps the upper
     row); rows are exchanged; each elimination and each substitution is `dsub` of a `dmul` (S4), inner folds
     ascending. A basis with a zero or NaN pivot keeps the B^-1 it had (the factors are built in their own words).
     Then x_B = B^-1 b, folded ascending.
BITS: every answer of the primal method that takes m or more pivots changes, on every column together.

THE WORKSPACE. One problem's words: a UInt64 slice (one word per number) and an Int32 slice, sized from the call's
(n, mub, meq) by `opt_simplex_scratch` / `opt_simplex_iscratch` for the largest standard form (rows <= mub + meq + n,
columns <= 2 n + mub + n); the problem's own rows and columns are its strides. On the device each thread's slices
are its own part of one launch-sized workspace (never the thread's frame: AGENTS.md part 6). No allocation, no
launch, no Python.
"""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, dw, dadd, dsub, dmul, ddiv, dlt, dgt, deq, dneg, dabs, dcanon, dfrom_int,
)
from optimize.words import LI_STATUS, LI_ITER, LI_FUN, LI_PRI, LI_DUA, LI_GAP, LI_RESTARTS, LI_LEN
from optimize.words import LP_SUCCESS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ, SW_SL, SW_SU
from optimize.words import SW_BATCH  # lane w641 (T1): the bounds' block sits after the batch's row blocks
from optimize.words import SF_PRIMAL
from optimize.words import LI_SOLVER, LP_SOLVER_PRIMAL_SIMPLEX  # lane w747: the info row names the solver that ran

#: binary64 numbers as their words (the caller's float64 arrays, read in place)
comptime PW = MutPointer[UInt64, MutAnyOrigin]
#: the Int32 words (the plan, the basis), the type optimize/linalg_body.mojo names PI too. Stated here (lane w747a)
#: so the float64 linear-program bodies import only the floor, optimize/words.mojo and each other: another family
#: runs them inside its own kernels (QuantileRegressor's linear program, x_linear/quantile_lp.mojo), and
#: linalg_body.mojo brings the float32 solvers of this family with it
comptime PI = MutPointer[Int32, MutAnyOrigin]
#: 1e300, the bound beyond which a bound is infinite (the word of Float64(1.0e300))
comptime SX_INF = UInt64(0x7E37E43C8800759C)

# the column kinds of an original variable
comptime SX_LOWER = 0
comptime SX_UPPER = 1
comptime SX_FREE = 2


@always_inline
def _finite(v: D64) -> Bool:
    return dgt(v, dneg(SX_INF)) and dlt(v, SX_INF)


@always_inline
def _sx_rows_max(n: Int, mub: Int, meq: Int) -> Int:
    return mub + meq + n


@always_inline
def _sx_cols_max(n: Int, mub: Int) -> Int:
    return 2 * n + mub + n


@always_inline
def opt_simplex_scratch(n: Int, mub: Int, meq: Int) -> Int:
    """UInt64 words of one problem: s (R x C), rhs, sign, B^-1 (R x R), x_B, cost (C), pi, col, vals (C), and the
    factors of the basis (R x R; `sx_refactor`)."""
    var r = _sx_rows_max(n, mub, meq)
    var c = _sx_cols_max(n, mub)
    return r * c + 5 * r + 2 * r * r + 2 * c


@always_inline
def opt_simplex_iscratch(n: Int, mub: Int, meq: Int) -> Int:
    """Int32 words of one problem: kind, first, bound_row (n each), the basis (R), the factorization's row order (R)
    and each column's mark, 1 while it is basic (C)."""
    return 3 * n + 2 * _sx_rows_max(n, mub, meq) + _sx_cols_max(n, mub)


@fieldwise_init
struct SxLayout(ImplicitlyCopyable, Movable):
    """One problem's standard-form sizes and the offsets of its numbers in the UInt64 slice (Int words only: no
    pointer field)."""
    var rows: Int
    var cols: Int
    var s: Int
    var rhs: Int
    var sign: Int
    var binv: Int
    var xb: Int
    var cost: Int
    var pi: Int
    var col: Int
    var vals: Int
    var lu: Int  # the factors of the basis, rows x rows (`sx_refactor`)


@always_inline
def _layout(rows: Int, cols: Int) -> SxLayout:
    return _layout_at(0, rows, cols)


@always_inline
def lp_width(count: Int) -> Int:
    """THE CHUNK OF A FOLD (lane w996; docs/plans/OPEN_WORK_0.9.2.md E3): the terms one thread folds of a sum of
    `count` terms that many device threads share: the least power of two whose square is at least `count`, so a
    chunk's fold and the fold of the chunks' partial sums are each at most about the square root of the sum. A rule
    of the count alone. A sum cut this way is THE BLOCKED FOLD: each chunk's terms ascending from +0, then the
    chunks' partial sums ascending; every column runs these statements, so the words are the same."""
    var w = 1
    while w * w < count:  # small-loop(at most 31 doublings)
        w = w * 2
    return w


@always_inline
def lp_chunks(count: Int) -> Int:
    """The chunks of a blocked fold over `count` terms (at least one)."""
    if count < 1:
        return 1
    var w = lp_width(count)
    return (count + w - 1) // w


@always_inline
def _layout_at(base: Int, rows: Int, cols: Int) -> SxLayout:
    """`_layout` whose words begin at word `base` of the slice (lane w996: a method that keeps this layout behind
    words of its own, the interior-point method's crossover, addresses both through one pointer)."""
    var s = base
    var rhs = s + rows * cols
    var sign = rhs + rows
    var binv = sign + rows
    var xb = binv + rows * rows
    var cost = xb + rows
    var pi = cost + cols
    var col = pi + rows
    var vals = col + rows
    var lu = vals + cols
    return SxLayout(rows, cols, s, rhs, sign, binv, xb, cost, pi, col, vals, lu)


@always_inline
def _phase_cost(L: SxLayout, ws: PW, j: Int, phase: Int) -> D64:
    """The cost of column j (an artificial when j >= cols) in a phase."""
    if j >= L.cols:
        if phase == 1:
            return D64_ONE
        return D64_ZERO
    if phase == 1:
        return D64_ZERO
    return ws[unsafe_offset=L.cost + j]


@always_inline
def _column_entry(L: SxLayout, ws: PW, k: Int, j: Int) -> D64:
    """S[k][j], with the artificial columns the identity."""
    if j >= L.cols:
        if j - L.cols == k:
            return D64_ONE
        return D64_ZERO
    return ws[unsafe_offset=L.s + k * L.cols + j]


@always_inline
def _prices(L: SxLayout, ws: PW, basis: PI, phase: Int):
    """pi_k = sum over basis rows r (ascending) of c_basis[r] B^-1[r][k], a row of B^-1 at a time (its cost read once;
    a row of cost 0 adds only zeros and is passed over)."""
    var m = L.rows
    for k in range(m):  # native data loop (over the rows of one problem)
        ws[unsafe_offset=L.pi + k] = D64_ZERO
    for r in range(m):  # native data loop (over the basis rows, ascending)
        var c = _phase_cost(L, ws, Int(basis[unsafe_offset=r]), phase)
        if deq(c, D64_ZERO):
            continue
        for k in range(m):  # native data loop (over row r of B^-1)
            ws[unsafe_offset=L.pi + k] = dadd(ws[unsafe_offset=L.pi + k], dmul(c, ws[unsafe_offset=L.binv + r * m + k]))


@always_inline
def _entering(L: SxLayout, ws: PW, mark: PI, phase: Int, tol: D64) -> Int:
    """S1: the smallest nonbasic nonartificial column with d_j < -tol, or -1. `mark`: 1 for a basic column."""
    var m = L.rows
    for j in range(L.cols):  # native data loop (over the columns, in index order: Bland)
        if mark[unsafe_offset=j] != Int32(0):
            continue
        var acc = D64_ZERO
        for k in range(m):  # native data loop (over the rows, ascending)
            acc = dadd(acc, dmul(ws[unsafe_offset=L.pi + k], ws[unsafe_offset=L.s + k * L.cols + j]))
        var d = dsub(_phase_cost(L, ws, j, phase), acc)
        if dlt(d, dneg(tol)):
            return j
    return -1


@always_inline
def _load_column(L: SxLayout, ws: PW, q: Int):
    """col = B^-1 S_q, each row folded over k ascending; an artificial or logical q (the identity's column) takes its
    column of B^-1. S_q is gathered once, into the factorization's words (free between two `sx_refactor` calls)."""
    var m = L.rows
    if q >= L.cols:
        for r in range(m):  # native data loop (over the rows)
            ws[unsafe_offset=L.col + r] = dadd(D64_ZERO, ws[unsafe_offset=L.binv + r * m + q - L.cols])  # + 0: the fold's word of a -0
        return
    for k in range(m):  # native data loop (over the rows)
        ws[unsafe_offset=L.lu + k] = ws[unsafe_offset=L.s + k * L.cols + q]
    for r in range(m):  # native data loop (over the rows)
        ws[unsafe_offset=L.col + r] = _binv_row(L, ws, r)


@always_inline
def _binv_row(L: SxLayout, ws: PW, r: Int) -> D64:
    """Row r of B^-1 against the column gathered in the factorization's words, ascending."""
    var acc = D64_ZERO
    for k in range(L.rows):  # native data loop (over the rows, ascending)
        acc = dadd(acc, dmul(ws[unsafe_offset=L.binv + r * L.rows + k], ws[unsafe_offset=L.lu + k]))
    return acc


@always_inline
def _leaving(L: SxLayout, ws: PW, basis: PI, tol: D64) -> Int:
    """S2: the row of the smallest ratio x_B,r / a_r over a_r > tol (exact `<`); an equal ratio goes to the smaller
    basic column index. -1 when no entry is above tol."""
    var best = -1
    var best_ratio = D64_ZERO
    for r in range(L.rows):  # native data loop (over the rows)
        var a = ws[unsafe_offset=L.col + r]
        if not dgt(a, tol):
            continue
        var ratio = ddiv(ws[unsafe_offset=L.xb + r], a)
        var take = best < 0
        if not take:
            take = dlt(ratio, best_ratio) or (deq(ratio, best_ratio) and basis[unsafe_offset=r] < basis[unsafe_offset=best])
        if take:
            best = r
            best_ratio = ratio
    return best


@always_inline
def _pivot(L: SxLayout, ws: PW, basis: PI, p: Int, q: Int):
    """Row p leaves, column q enters: row p of B^-1 and x_B divided by the pivot, every other row less a_r times
    it (rows ascending)."""
    var m = L.rows
    var piv = ws[unsafe_offset=L.col + p]
    for k in range(m):  # native data loop (over row p)
        ws[unsafe_offset=L.binv + p * m + k] = ddiv(ws[unsafe_offset=L.binv + p * m + k], piv)
    ws[unsafe_offset=L.xb + p] = ddiv(ws[unsafe_offset=L.xb + p], piv)
    for r in range(m):  # native data loop (over the other rows)
        if r == p:
            continue
        var a = ws[unsafe_offset=L.col + r]
        if deq(a, D64_ZERO):
            continue
        for k in range(m):  # native data loop (over row r)
            ws[unsafe_offset=L.binv + r * m + k] = dsub(ws[unsafe_offset=L.binv + r * m + k], dmul(a, ws[unsafe_offset=L.binv + p * m + k]))
        ws[unsafe_offset=L.xb + r] = dsub(ws[unsafe_offset=L.xb + r], dmul(a, ws[unsafe_offset=L.xb + p]))
    basis[unsafe_offset=p] = Int32(q)


@always_inline
def _exchange(L: SxLayout, ws: PW, basis: PI, mark: PI, p: Int, q: Int):
    """`_pivot`, the marks of the leaving column (an artificial has none) and the entering one with it."""
    var gone = Int(basis[unsafe_offset=p])
    if gone < L.cols:
        mark[unsafe_offset=gone] = Int32(0)
    mark[unsafe_offset=q] = Int32(1)
    _pivot(L, ws, basis, p, q)


@always_inline
def sx_refactor(L: SxLayout, ws: PW, basis: PI, perm: PI) -> Bool:
    """S6: B^-1 again from the basis columns (module note): B (its column r the basis column of row r; an artificial
    or logical column the identity's) into the layout's own `lu` words, eliminated with partial pivoting (`perm` the
    row order, m Int32 words), then each column of B^-1 by the two substitutions, through `col`. False, and B^-1
    as it was, for a basis with a zero or NaN pivot. Called by the primal method here, the dual method
    (optimize/dual_simplex_body.mojo `_ds_run`) and through it every node of optimize/milp_body.mojo and the
    interior-point method's crossover."""
    var m = L.rows
    for r in range(m):  # native data loop (over the basis)
        var j = Int(basis[unsafe_offset=r])
        if j < L.cols:
            for k in range(m):  # native data loop (over the rows of B)
                ws[unsafe_offset=L.lu + k * m + r] = ws[unsafe_offset=L.s + k * L.cols + j]
        else:
            for k in range(m):  # native data loop (over the rows of B)
                ws[unsafe_offset=L.lu + k * m + r] = D64_ONE if j - L.cols == k else D64_ZERO
        perm[unsafe_offset=r] = Int32(r)
    for j in range(m):  # native data loop (over the columns of the factors)
        var p = j
        var big = dabs(ws[unsafe_offset=L.lu + j * m + j])
        for i in range(j + 1, m):  # native data loop (over the rows below the diagonal): the pivot row
            var v = dabs(ws[unsafe_offset=L.lu + i * m + j])
            if dgt(v, big):
                p = i
                big = v
        if not dgt(big, D64_ZERO):
            return False
        if p != j:
            for k in range(m):  # native data loop (over the two rows exchanged)
                var held = ws[unsafe_offset=L.lu + j * m + k]
                ws[unsafe_offset=L.lu + j * m + k] = ws[unsafe_offset=L.lu + p * m + k]
                ws[unsafe_offset=L.lu + p * m + k] = held
            var held_row = perm[unsafe_offset=j]
            perm[unsafe_offset=j] = perm[unsafe_offset=p]
            perm[unsafe_offset=p] = held_row
        var piv = ws[unsafe_offset=L.lu + j * m + j]
        for i in range(j + 1, m):  # native data loop (over the rows below the pivot)
            var mult = ddiv(ws[unsafe_offset=L.lu + i * m + j], piv)
            ws[unsafe_offset=L.lu + i * m + j] = mult
            if deq(mult, D64_ZERO):
                continue
            for k in range(j + 1, m):  # native data loop (over row i, ascending)
                ws[unsafe_offset=L.lu + i * m + k] = dsub(ws[unsafe_offset=L.lu + i * m + k], dmul(mult, ws[unsafe_offset=L.lu + j * m + k]))
    for kc in range(m):  # native data loop (over the columns of B^-1): L U z = P e_kc
        var start = 0  # P e_kc is 0 above its one: so is z, and the substitution begins there
        while start < m - 1 and Int(perm[unsafe_offset=start]) != kc:  # native data loop (over the rows, to the one)
            ws[unsafe_offset=L.col + start] = D64_ZERO
            start += 1
        ws[unsafe_offset=L.col + start] = D64_ONE
        for i in range(start + 1, m):  # native data loop (forward substitution)
            var t = D64_ZERO
            for k in range(start, i):  # native data loop (over the solved components, ascending)
                t = trsm_term_d64(ws[unsafe_offset=L.lu + i * m + k], ws[unsafe_offset=L.col + k], t)
            ws[unsafe_offset=L.col + i] = t
        for ii in range(m):  # native data loop (back substitution, last row first)
            var i = m - 1 - ii
            var t = ws[unsafe_offset=L.col + i]
            for k in range(i + 1, m):  # native data loop (over the solved components, ascending)
                t = trsm_term_d64(ws[unsafe_offset=L.lu + i * m + k], ws[unsafe_offset=L.col + k], t)
            ws[unsafe_offset=L.col + i] = ddiv(t, ws[unsafe_offset=L.lu + i * m + i])
        for r in range(m):  # native data loop (over the basis rows)
            ws[unsafe_offset=L.binv + r * m + kc] = ws[unsafe_offset=L.col + r]
    return True


@always_inline
def _sx_basic_values(L: SxLayout, ws: PW):
    """x_B = B^-1 b of the standard form (every nonbasic column is 0), each row folded ascending."""
    var m = L.rows
    for r in range(m):  # native data loop (over the basis rows)
        var acc = D64_ZERO
        for k in range(m):  # native data loop (over the rows, ascending)
            acc = dadd(acc, dmul(ws[unsafe_offset=L.binv + r * m + k], ws[unsafe_offset=L.rhs + k]))
        ws[unsafe_offset=L.xb + r] = acc


@always_inline
def _sx_residual(L: SxLayout, ws: PW, basis: PI) -> D64:
    """S5's test: max_k |b_k - (B x_B)_k|, each row folded over the basis ascending."""
    var m = L.rows
    var worst = D64_ZERO
    for k in range(m):  # native data loop (over the rows)
        var acc = ws[unsafe_offset=L.rhs + k]
        for r in range(m):  # native data loop (over the basis, ascending)
            acc = dsub(acc, dmul(_column_entry(L, ws, k, Int(basis[unsafe_offset=r])), ws[unsafe_offset=L.xb + r]))
        var size = dabs(acc)
        if dgt(size, worst):
            worst = size
    return worst


@always_inline
def _run_phase(L: SxLayout, ws: PW, basis: PI, mark: PI, phase: Int, tol: D64, rlimit: D64, maxiter: Int,
               mut nit: Int) -> Int:
    """Pivots until optimal (0), unbounded (LP_UNBOUNDED) or the iteration limit (LP_ITERATION_LIMIT). `rlimit` is
    S5's residual limit; the basis is factored again as S5 says (one integer compare a pivot otherwise). `mark`: 1 for
    a basic column, kept by the pivots."""
    var m = L.rows
    var since = 0
    while True:  # native data loop (over the pivots of one phase, at most maxiter in all)
        _prices(L, ws, basis, phase)
        var q = _entering(L, ws, mark, phase, tol)
        if q < 0:
            return 0
        if nit >= maxiter:
            return LP_ITERATION_LIMIT
        _load_column(L, ws, q)
        var p = _leaving(L, ws, basis, tol)
        if p < 0:
            return LP_UNBOUNDED
        _exchange(L, ws, basis, mark, p, q)
        nit += 1
        since += 1
        var again = since >= m
        if not again and 2 * since == m + (m & 1):
            again = dgt(_sx_residual(L, ws, basis), rlimit)
        if again:
            since = 0
            if sx_refactor(L, ws, basis, basis.unsafe_offset(m)):
                _sx_basic_values(L, ws)


@always_inline
def opt_simplex_problem(bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW,
                        info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """Problem `bidx` of the batch (the plan words `pw`: sizes, maxiter and the input strides in elements; `pf`
    the two tolerance words, SF_*); writes x_out[bidx], dual_out[bidx] (marginals d fun / d b, scipy's sign) and info[bidx].
    `ws` / `wi` are this problem's own workspace slices."""
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var maxiter = Int(pw[unsafe_offset=SW_MAX_ITER])
    var tol = pf[unsafe_offset=0]
    var cb = c_in.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SC]))
    var aubb = aub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAUB]))
    var bubb = bub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBUB]))
    var aeqb = aeq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAEQ]))
    var beqb = beq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBEQ]))
    var lbb = lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU]))
    var xob = xo.unsafe_offset(bidx * n)
    var db = dual.unsafe_offset(bidx * 2 * (mub + meq))
    var ib = info.unsafe_offset(bidx * LI_LEN)
    # the Int32 slice: kind, first, bound_row (n each), then the basis
    var kind = wi
    var first = wi.unsafe_offset(n)
    var bound_row = wi.unsafe_offset(2 * n)
    var basis = wi.unsafe_offset(3 * n)
    var ncol = 0
    var nb = 0
    for j in range(n):  # native data loop (over the variables)
        var lf = _finite(lbb[unsafe_offset=j])
        var uf = _finite(ubb[unsafe_offset=j])
        first[unsafe_offset=j] = Int32(ncol)
        bound_row[unsafe_offset=j] = Int32(-1)
        if lf:
            kind[unsafe_offset=j] = Int32(SX_LOWER)
            ncol += 1
            if uf:
                bound_row[unsafe_offset=j] = Int32(nb)
                nb += 1
        elif uf:
            kind[unsafe_offset=j] = Int32(SX_UPPER)
            ncol += 1
        else:
            kind[unsafe_offset=j] = Int32(SX_FREE)
            ncol += 2
    var rows = mub + nb + meq
    var cols = ncol + mub + nb
    var L = _layout(rows, cols)
    var mark = basis.unsafe_offset(2 * rows)  # after the basis and the factorization's row order
    for j in range(cols):  # native data loop (over the columns): the first basis is the artificial one
        mark[unsafe_offset=j] = Int32(0)
    # a fresh tableau: zeros, signs +1
    for k in range(L.vals + cols):  # native data loop (over this problem's words)
        ws[unsafe_offset=k] = D64_ZERO
    for r in range(rows):  # native data loop (over the rows)
        ws[unsafe_offset=L.sign + r] = D64_ONE
    # the phase 2 costs
    for j in range(n):  # native data loop (over the variables)
        var cj = cb[unsafe_offset=j]
        var f = Int(first[unsafe_offset=j])
        if Int(kind[unsafe_offset=j]) == SX_LOWER:
            ws[unsafe_offset=L.cost + f] = cj
        elif Int(kind[unsafe_offset=j]) == SX_UPPER:
            ws[unsafe_offset=L.cost + f] = dneg(cj)
        else:
            ws[unsafe_offset=L.cost + f] = cj
            ws[unsafe_offset=L.cost + f + 1] = dneg(cj)
    # the rows: inequality, bound, equality
    for i in range(mub + meq):  # native data loop (over the constraint rows)
        var is_ub = i < mub
        var row = mub + nb + (i - mub)
        var src = aeqb.unsafe_offset((i - mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
        var r = D64_ZERO
        if is_ub:
            row = i
            src = aubb.unsafe_offset(i * n)
            r = bubb[unsafe_offset=i]
        else:
            r = beqb[unsafe_offset=i - mub]
        for j in range(n):  # native data loop (over row i, ascending)
            var a = src[unsafe_offset=j]
            var f = Int(first[unsafe_offset=j])
            if Int(kind[unsafe_offset=j]) == SX_LOWER:
                ws[unsafe_offset=L.s + row * cols + f] = a
                r = dsub(r, dmul(a, lbb[unsafe_offset=j]))
            elif Int(kind[unsafe_offset=j]) == SX_UPPER:
                ws[unsafe_offset=L.s + row * cols + f] = dneg(a)
                r = dsub(r, dmul(a, ubb[unsafe_offset=j]))
            else:
                ws[unsafe_offset=L.s + row * cols + f] = a
                ws[unsafe_offset=L.s + row * cols + f + 1] = dneg(a)
        if is_ub:
            ws[unsafe_offset=L.s + row * cols + ncol + i] = D64_ONE
        ws[unsafe_offset=L.rhs + row] = r
    for j in range(n):  # native data loop (over the bounded variables)
        if Int(bound_row[unsafe_offset=j]) >= 0:
            var row = mub + Int(bound_row[unsafe_offset=j])
            ws[unsafe_offset=L.s + row * cols + Int(first[unsafe_offset=j])] = D64_ONE
            ws[unsafe_offset=L.s + row * cols + ncol + mub + Int(bound_row[unsafe_offset=j])] = D64_ONE
            ws[unsafe_offset=L.rhs + row] = dsub(ubb[unsafe_offset=j], lbb[unsafe_offset=j])
    var rhs_sum = D64_ZERO
    for r in range(rows):  # native data loop (over the rows): a negative right-hand side flips its row
        if dlt(ws[unsafe_offset=L.rhs + r], D64_ZERO):
            ws[unsafe_offset=L.sign + r] = dneg(D64_ONE)
            ws[unsafe_offset=L.rhs + r] = dneg(ws[unsafe_offset=L.rhs + r])
            for j in range(cols):  # native data loop (over row r)
                ws[unsafe_offset=L.s + r * cols + j] = dneg(ws[unsafe_offset=L.s + r * cols + j])
        rhs_sum = dadd(rhs_sum, ws[unsafe_offset=L.rhs + r])
        basis[unsafe_offset=r] = Int32(cols + r)
        ws[unsafe_offset=L.binv + r * rows + r] = D64_ONE
        ws[unsafe_offset=L.xb + r] = ws[unsafe_offset=L.rhs + r]
    var nit = 0
    var scale = D64_ONE
    if dgt(rhs_sum, D64_ONE):
        scale = rhs_sum
    var feas_tol = dmul(pf[unsafe_offset=SF_PRIMAL], scale)
    var status = _run_phase(L, ws, basis, mark, 1, tol, feas_tol, maxiter, nit)
    var w = D64_ZERO
    for r in range(rows):  # native data loop (over the basis): the artificial sum
        if Int(basis[unsafe_offset=r]) >= cols:
            w = dadd(w, ws[unsafe_offset=L.xb + r])
    if status == 0 and dgt(w, feas_tol):
        status = LP_INFEASIBLE
    if status == 0:
        # the artificials still basic (at zero) leave on the smallest nonartificial column with an entry above tol
        for r in range(rows):  # native data loop (over the basis rows)
            if Int(basis[unsafe_offset=r]) < cols:
                continue
            for j in range(cols):  # native data loop (over the columns, in index order)
                if mark[unsafe_offset=j] != Int32(0):
                    continue
                for k in range(rows):  # native data loop (over the rows): the column, for its one entry of row r
                    ws[unsafe_offset=L.lu + k] = ws[unsafe_offset=L.s + k * cols + j]
                var a = _binv_row(L, ws, r)
                if dgt(a, tol) or dlt(a, dneg(tol)):
                    _load_column(L, ws, j)
                    _exchange(L, ws, basis, mark, r, j)
                    break
        status = _run_phase(L, ws, basis, mark, 2, tol, feas_tol, maxiter, nit)
    # the standard-form values, then x
    for r in range(rows):  # native data loop (over the basis)
        if Int(basis[unsafe_offset=r]) < cols:
            ws[unsafe_offset=L.vals + Int(basis[unsafe_offset=r])] = ws[unsafe_offset=L.xb + r]
    for j in range(n):  # native data loop (over the variables)
        var f = Int(first[unsafe_offset=j])
        if Int(kind[unsafe_offset=j]) == SX_LOWER:
            xob[unsafe_offset=j] = dcanon(dadd(lbb[unsafe_offset=j], ws[unsafe_offset=L.vals + f]))
        elif Int(kind[unsafe_offset=j]) == SX_UPPER:
            xob[unsafe_offset=j] = dcanon(dsub(ubb[unsafe_offset=j], ws[unsafe_offset=L.vals + f]))
        else:
            xob[unsafe_offset=j] = dcanon(dsub(ws[unsafe_offset=L.vals + f], ws[unsafe_offset=L.vals + f + 1]))
    # the marginals: d fun / d b_i = sign_i pi_i (phase 2 prices; NaN unless solved)
    if status == 0:
        _prices(L, ws, basis, 2)
    for i in range(mub + meq):  # native data loop (over the constraint rows)
        var row = mub + nb + (i - mub)
        if i < mub:
            row = i
        if status == 0:
            db[unsafe_offset=i] = dcanon(dmul(ws[unsafe_offset=L.sign + row], ws[unsafe_offset=L.pi + row]))
        else:
            db[unsafe_offset=i] = D64_NAN
    lp64_publish(status, nit, w, D64_ZERO, D64_ZERO, LP_SOLVER_PRIMAL_SIMPLEX, n, mub, meq, cb, aubb, bubb, aeqb,
                 beqb, lbb, ubb, xob, db, dual.unsafe_offset(Int(pw[unsafe_offset=SW_BATCH]) * 2 * (mub + meq)).unsafe_offset(bidx * 4 * n), ib)


@always_inline
def lp64_publish(status: Int, nit: Int, w: D64, dua: D64, gap: D64, solver: Int, n: Int, mub: Int, meq: Int, cb: PW,
                 aubb: PW, bubb: PW, aeqb: PW, beqb: PW, lbb: PW, ubb: PW, xob: PW, db: PW, bnd: PW, ib: PW):
    """What every float64 method of linprog publishes after its solve (lane w747: the primal simplex's own lines,
    moved here unchanged so the dual simplex, optimize/dual_simplex_body.mojo, and the interior-point method,
    optimize/ipm_body.mojo, publish through the same words): from x (`xob`) and the rows' marginals (`db`, already
    written) the residuals, the bounds' blocks `bnd`, fun and the info row, whose LI_SOLVER names the body that ran.
    `status` 0 is solved; `w`, `dua`, `gap` the method's primal, dual and gap figures."""
    # the residuals b - A x on the caller's data (scipy's slack and con), each row folded ascending
    var m = mub + meq
    for i in range(m):  # native data loop (over the constraint rows)
        lp64_row_cell(i, n, mub, meq, aubb, bubb, aeqb, beqb, xob, db)
    # lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): scipy's lower / upper (its HiGHS result's
    # residual and marginals of the bounds), after every problem's row block (at batch * 2 m + bidx * 4 n): x - lb,
    # ub - x, then the reduced cost r_j = c_j - sum_i A_ub[i, j] lam_i - sum_k A_eq[k, j] nu_k (lam, nu the row
    # marginals above, d fun / d b) split by its sign: d fun / d lb_j = r_j where r_j > 0, d fun / d ub_j = r_j where
    # r_j < 0, else 0 (NaN unless solved, as the rows' marginals). Every fold ascending; one pass per variable
    for j in range(n):  # native data loop (over the variables)
        lp64_var_cell(j, status == 0, n, mub, meq, cb, aubb, aeqb, lbb, ubb, xob, db, bnd)
    lp64_info_cell(status, nit, w, dua, gap, solver, n, cb, xob, ib)


@always_inline
def lp64_row_cell(i: Int, n: Int, mub: Int, meq: Int, aubb: PW, bubb: PW, aeqb: PW, beqb: PW, xob: PW, db: PW):
    """Row i's residual b_i - (A x)_i into db[m + i], the row folded ascending (lane w996: `lp64_publish`'s own lines,
    one row a call, so a device thread a row writes what the one thread wrote)."""
    var m = mub + meq
    var src = aeqb.unsafe_offset((i - mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
    var bi = D64_ZERO
    if i < mub:
        src = aubb.unsafe_offset(i * n)
        bi = bubb[unsafe_offset=i]
    else:
        bi = beqb[unsafe_offset=i - mub]
    var acc = D64_ZERO
    for j in range(n):  # native data loop (over row i, ascending)
        acc = dadd(acc, dmul(src[unsafe_offset=j], xob[unsafe_offset=j]))
    db[unsafe_offset=m + i] = dcanon(dsub(bi, acc))


@always_inline
def lp64_var_cell(j: Int, solved: Bool, n: Int, mub: Int, meq: Int, cb: PW, aubb: PW, aeqb: PW, lbb: PW, ubb: PW,
                  xob: PW, db: PW, bnd: PW):
    """Variable j's four words of the bounds' block (`lp64_publish`'s own lines, one variable a call)."""
    if True:  # (one level in: these lines keep the form the fault arm t1_bound_marginals_swapped.patch names)
        bnd[unsafe_offset=j] = dcanon(dsub(xob[unsafe_offset=j], lbb[unsafe_offset=j]))
        bnd[unsafe_offset=n + j] = dcanon(dsub(ubb[unsafe_offset=j], xob[unsafe_offset=j]))
        if solved:
            var r = cb[unsafe_offset=j]
            for i in range(mub):  # native data loop (over the inequality rows, ascending)
                r = dsub(r, dmul(aubb[unsafe_offset=i * n + j], db[unsafe_offset=i]))
            for k in range(meq):  # native data loop (over the equality rows, ascending)
                r = dsub(r, dmul(aeqb[unsafe_offset=k * n + j], db[unsafe_offset=mub + k]))
            r = dcanon(r)
            bnd[unsafe_offset=2 * n + j] = r if dgt(r, D64_ZERO) else D64_ZERO
            bnd[unsafe_offset=3 * n + j] = r if dlt(r, D64_ZERO) else D64_ZERO
        else:
            bnd[unsafe_offset=2 * n + j] = D64_NAN
            bnd[unsafe_offset=3 * n + j] = D64_NAN


@always_inline
def lp64_info_cell(status: Int, nit: Int, w: D64, dua: D64, gap: D64, solver: Int, n: Int, cb: PW, xob: PW, ib: PW):
    """fun (the costs against x, ascending) and the info row (`lp64_publish`'s own lines)."""
    var fun = D64_ZERO
    for j in range(n):  # native data loop (over the variables, ascending)
        fun = dadd(fun, dmul(cb[unsafe_offset=j], xob[unsafe_offset=j]))
    # (a NaN in x, of data whose products overflow, makes fun NaN whatever the cost: never "optimal")
    var code = LP_SUCCESS if status == 0 else status
    if code == LP_SUCCESS and disnan(fun):
        code = LP_NUMERICAL
    ib[unsafe_offset=LI_STATUS] = dfrom_int(code)
    ib[unsafe_offset=LI_ITER] = dfrom_int(nit)
    ib[unsafe_offset=LI_FUN] = dcanon(fun)
    ib[unsafe_offset=LI_PRI] = dcanon(w)
    ib[unsafe_offset=LI_DUA] = dcanon(dua)
    ib[unsafe_offset=LI_GAP] = dcanon(gap)
    ib[unsafe_offset=LI_RESTARTS] = D64_ZERO
    ib[unsafe_offset=LI_SOLVER] = dfrom_int(solver)
