# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the DUAL simplex method of one linear program (lane w747, 2026-12-23: scipy.optimize.linprog's
method='highs-ds', and what method='highs' chooses). The device kernel (optimize/device.mojo
`opt_dual_simplex_kernel`, one thread per problem of a batch) and the host column (optimize/host/host.mojo, one task
per chunk of problems) both call `opt_dual_simplex_problem`, so the two columns compute the same words. A simplex
method is a chain of pivots, each decided by the last: the parallel unit is the PROBLEM.

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

NUMBERS. binary64 words (core/d64_words.mojo), as the primal simplex body (optimize/simplex_body.mojo): the native
double operation on the host, NVIDIA and AMD, the correctly rounded integer arithmetic on Apple; every product is
`dmul`, never fused. The caller's float64 arrays are read and written in place as words.

THE FORM (bounded variables; nothing is split and no row is added for a bound). Every row takes one logical column:
A x + s = b, with s >= 0 for an inequality row and s = 0 (a fixed column) for an equality row. A column j of the
n + m has the bounds [lo_j, hi_j], either side infinite. A nonbasic column sits at one of its finite bounds (a free
one at 0); the basis starts as the logical columns (B = I).

THE METHOD (revised, the explicit inverse B^-1 updated by the pivot's row operations: the primal body's `_pivot`,
`_load_column` and `_prices`, called, not copied; B^-1 is recomputed from the basis columns by the primal body's
`sx_refactor` after every m pivots of a run and on its residual test, D5):
  dual phase 1 (only when the logical basis is not dual feasible): the BOX SUBPROBLEM (Pan; Koberstein, "The dual
    simplex method", 2005, section 4.4): the same rows with right-hand side 0 and every column's bounds replaced by
    [-1, 1] (free), [0, 1] (only a lower bound), [-1, 0] (only an upper bound), [0, 0] (both). Every basis of a
    boxed problem is dual feasible once each nonbasic column stands at the bound its reduced cost wants, so the dual
    simplex below solves it; at its optimum the basis is dual feasible for the caller's bounds exactly when no
    dual infeasibility is left.
  dual phase 2: the caller's bounds; pivots until every basic value is within its bounds (optimal, status 0) or a
    leaving row has no entering column (the dual is unbounded: the problem is infeasible, status 2).
  a problem that is dual infeasible after phase 1 is infeasible or unbounded: the same dual simplex on the caller's
    rows and bounds with a ZERO cost (every basis is dual feasible for it) finds a feasible point (unbounded, status
    3) or shows there is none (status 2).

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  D1 leaving (DANTZIG'S RULE for the dual): the basic row with the LARGEST bound violation above tol_p (exact `>`);
     an equal violation goes to the smaller basic column index.
  D2 entering (the TEXTBOOK RATIO TEST, no bound flipping, no Harris pass): over the nonbasic columns in index
     order, with alpha_j = (row p of B^-1) a_j folded over the rows ascending: a column at its lower bound (or free)
     enters to raise the leaving value's side when the signed alpha is above tol, one at its upper bound (or free)
     when it is below -tol; the smallest |d_j| / |alpha_j| by an exact `<`, so an equal ratio keeps the smaller
     column index. A column with lo = hi never enters.
  D3 after more than n + 2 m consecutive pivots with a zero dual step (a degenerate stall) the leaving row is the
     infeasible one with the SMALLEST basic column index for the rest of the solve (Bland's rule for the dual, which
     with D2's index tie-break never cycles). A zero step is one not above tol, the reduced costs' own tolerance
     (lane w747a: was an exact 0, which a reduced cost recomputed to 1e-17 after a factorization is not; Bland's
     rule is a valid rule at any pivot, so taking it early costs pivots, never the answer).
  D4 the reduced costs d are kept by the pivot's update d_j <- d_j - (d_q / alpha_q) alpha_j and recomputed from
     the prices at each phase's start; the basic values by the primal body's pivot.
  D5 (lane w747a) THE BASIS IS FACTORED AGAIN after every m pivots of a run, and once between, after ceil(m / 2)
     pivots, when max_k |b_k - (A x + s)_k| (each row folded over the columns ascending) is above tol_p * max(1,
     max |b|): B^-1 by `sx_refactor` (optimize/simplex_body.mojo S5 / S6: the same body, the same rule), then x_B =
     B^-1 (b - N x_N) and the reduced costs from the prices, every nonbasic column where it stands.
  D6 WHY IT ENDS. Under D1 / D2 a pivot with a positive dual step raises the dual objective, so no basis returns
     between two such pivots; a run of zero steps (dual degenerate) is the only way to cycle, and after n + 2 m of
     them D3 switches to Bland's rule for the rest of the solve, under which the dual simplex method visits no
     basis twice. The fixture of it is the dual of Beale's cycling example (verify test
     identity.fn-optimize-lp-ds.beale-dual).
Iteration limit (status 1): maxiter pivots over all phases.

THE WORKSPACE. One problem's words: a UInt64 slice and an Int32 slice sized by `opt_dual_simplex_scratch` /
`opt_dual_simplex_iscratch`. On the device each thread's slices are its own part of one launch-sized workspace. No
allocation, no launch, no Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dlt, dgt, dge, deq, dneg, dabs,
    dmax, dcanon,
)
from optimize.simplex_body import PI
from optimize.simplex_body import PW, SxLayout, _layout, _prices, _load_column, _pivot, _finite, lp64_publish
from optimize.simplex_body import sx_refactor  # lane w747a: the one body of the basis's factorization
from optimize.words import LI_LEN, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED, LP_SOLVER_DUAL_SIMPLEX
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ
from optimize.words import SW_SL, SW_SU, SF_TOL, SF_PRIMAL


@always_inline
def opt_dual_simplex_scratch(n: Int, mub: Int, meq: Int) -> Int:
    """UInt64 words of one problem: the primal body's layout for m rows and n columns (the rows' block m x n, rhs,
    a temporary, B^-1 m x m, x_B, cost, pi, col, n spare words, the basis's factors m x m), then lo, hi, x, d and
    the pivot row (n + m each)."""
    var m = mub + meq
    return m * n + 5 * m + 2 * m * m + 2 * n + 5 * (n + m)


@always_inline
def opt_dual_simplex_iscratch(n: Int, mub: Int, meq: Int) -> Int:
    """Int32 words of one problem: the basis (m), each column's basic row, -1 when nonbasic (n + m), and the
    factorization's row order (m)."""
    return 3 * (mub + meq) + n


@fieldwise_init
struct DsLayout(ImplicitlyCopyable, Movable):
    """The sizes and the offsets of the words this body keeps beside the primal body's layout (Int words only)."""
    var n: Int
    var m: Int
    var cols: Int
    var tmp: Int
    var lo: Int
    var hi: Int
    var xv: Int
    var d: Int
    var arow: Int


@always_inline
def _ds_bounds(D: DsLayout, ws: PW, mub: Int, lbb: PW, ubb: PW, box: Bool):
    """Every column's working bounds: the caller's (an infinite side the infinity word; a logical column [0, inf) for
    an inequality row and [0, 0] for an equality row), or with `box` the phase 1 subproblem's."""
    for j in range(D.cols):  # native data loop (over the columns)
        var lo = D64_ZERO
        var hi = D64_ZERO
        if j < D.n:
            lo = lbb[unsafe_offset=j] if _finite(lbb[unsafe_offset=j]) else D64_NEG_INF
            hi = ubb[unsafe_offset=j] if _finite(ubb[unsafe_offset=j]) else D64_INF
        elif j - D.n < mub:
            hi = D64_INF
        if box:
            var lf = _finite(lo)
            var uf = _finite(hi)
            lo = D64_ZERO if lf else dneg(D64_ONE)
            hi = D64_ZERO if uf else D64_ONE
        ws[unsafe_offset=D.lo + j] = lo
        ws[unsafe_offset=D.hi + j] = hi


@always_inline
def _ds_row_times(L: SxLayout, D: DsLayout, ws: PW, voff: Int, dst: Int):
    """v'A over the n structural columns into the words at `dst`, v the m words at `voff`: each column's fold over the
    rows ascending, formed a row at a time (the rows' block is read in its own order; a row whose word is 0 adds only
    zeros and is passed over)."""
    for j in range(D.n):  # native data loop (over the structural columns)
        ws[unsafe_offset=dst + j] = D64_ZERO
    for k in range(D.m):  # native data loop (over the rows, ascending)
        var v = ws[unsafe_offset=voff + k]
        if deq(v, D64_ZERO):
            continue
        for j in range(D.n):  # native data loop (over row k)
            ws[unsafe_offset=dst + j] = dadd(ws[unsafe_offset=dst + j], dmul(v, ws[unsafe_offset=L.s + k * D.n + j]))


@always_inline
def _ds_reduced(L: SxLayout, D: DsLayout, ws: PW, basis: PI, pos: PI):
    """pi = c_B' B^-1 (the primal body's prices), then d_j = c_j - pi' a_j of every nonbasic column (each folded
    over the rows ascending), 0 for a basic one."""
    _prices(L, ws, basis, 2)
    _ds_row_times(L, D, ws, L.pi, D.d)
    for j in range(D.cols):  # native data loop (over the columns)
        if Int(pos[unsafe_offset=j]) >= 0:
            ws[unsafe_offset=D.d + j] = D64_ZERO
        elif j < D.n:
            ws[unsafe_offset=D.d + j] = dsub(ws[unsafe_offset=L.cost + j], ws[unsafe_offset=D.d + j])
        else:
            ws[unsafe_offset=D.d + j] = dneg(ws[unsafe_offset=L.pi + j - D.n])


@always_inline
def _ds_place(L: SxLayout, D: DsLayout, ws: PW, pos: PI, zero_rhs: Bool):
    """Every nonbasic column to the bound its reduced cost wants (the lower one for d >= 0 when both are finite, the
    finite one otherwise, 0 for a free column), then x_B = B^-1 (b - N x_N), each fold ascending."""
    for j in range(D.cols):  # native data loop (over the columns)
        if Int(pos[unsafe_offset=j]) >= 0:
            continue
        var lo = ws[unsafe_offset=D.lo + j]
        var hi = ws[unsafe_offset=D.hi + j]
        var lf = _finite(lo)
        var uf = _finite(hi)
        var x = D64_ZERO
        if lf and uf:
            x = lo if dge(ws[unsafe_offset=D.d + j], D64_ZERO) else hi
        elif lf:
            x = lo
        elif uf:
            x = hi
        ws[unsafe_offset=D.xv + j] = x
    _ds_basic_values(L, D, ws, pos, zero_rhs)


@always_inline
def _ds_basic_values(L: SxLayout, D: DsLayout, ws: PW, pos: PI, zero_rhs: Bool):
    """x_B = B^-1 (b - N x_N) with every nonbasic column where it stands, each fold ascending (`_ds_place`'s own
    lines; D5 calls them again after a factorization)."""
    for k in range(D.m):  # native data loop (over the rows)
        var acc = D64_ZERO if zero_rhs else ws[unsafe_offset=L.rhs + k]
        for j in range(D.n):  # native data loop (over the structural columns, ascending)
            if Int(pos[unsafe_offset=j]) < 0:
                acc = dsub(acc, dmul(ws[unsafe_offset=L.s + k * D.n + j], ws[unsafe_offset=D.xv + j]))
        if Int(pos[unsafe_offset=D.n + k]) < 0:
            acc = dsub(acc, ws[unsafe_offset=D.xv + D.n + k])
        ws[unsafe_offset=D.tmp + k] = acc
    for r in range(D.m):  # native data loop (over the basis rows)
        var acc = D64_ZERO
        for k in range(D.m):  # native data loop (over the rows, ascending)
            acc = dadd(acc, dmul(ws[unsafe_offset=L.binv + r * D.m + k], ws[unsafe_offset=D.tmp + k]))
        ws[unsafe_offset=L.xb + r] = acc


@always_inline
def _ds_dual_feasible(D: DsLayout, ws: PW, pos: PI, mub: Int, lbb: PW, ubb: PW, tol: D64) -> Bool:
    """Whether the reduced costs suit the CALLER'S bounds: d >= -tol for a column with only a lower bound, d <= tol
    with only an upper one, |d| <= tol for a free one (a column with both takes either sign)."""
    for j in range(D.cols):  # native data loop (over the columns)
        if Int(pos[unsafe_offset=j]) >= 0:
            continue
        var lf = True
        var uf = False
        if j < D.n:
            lf = _finite(lbb[unsafe_offset=j])
            uf = _finite(ubb[unsafe_offset=j])
        elif j - D.n >= mub:
            uf = True
        if lf and uf:
            continue
        var d = ws[unsafe_offset=D.d + j]
        if lf:
            if dlt(d, dneg(tol)):
                return False
        elif uf:
            if dgt(d, tol):
                return False
        elif dgt(dabs(d), tol):
            return False
    return True


@always_inline
def _ds_residual(L: SxLayout, D: DsLayout, ws: PW, pos: PI, zero_rhs: Bool) -> D64:
    """D5's test: max_k |b_k - (A x)_k - s_k| over the rows, x and s the current point (a basic column's value, a
    nonbasic one's bound), each row folded over the columns ascending."""
    var worst = D64_ZERO
    for k in range(D.m):  # native data loop (over the rows)
        var acc = D64_ZERO if zero_rhs else ws[unsafe_offset=L.rhs + k]
        for j in range(D.n):  # native data loop (over the structural columns, ascending)
            var r = Int(pos[unsafe_offset=j])
            var x = ws[unsafe_offset=D.xv + j]
            if r >= 0:
                x = ws[unsafe_offset=L.xb + r]
            acc = dsub(acc, dmul(ws[unsafe_offset=L.s + k * D.n + j], x))
        var rs = Int(pos[unsafe_offset=D.n + k])
        var s = ws[unsafe_offset=D.xv + D.n + k]
        if rs >= 0:
            s = ws[unsafe_offset=L.xb + rs]
        var size = dabs(dsub(acc, s))
        if dgt(size, worst):
            worst = size
    return worst


@always_inline
def ds_duals_suit(L: SxLayout, D: DsLayout, ws: PW, basis: PI, pos: PI, mub: Int, lbb: PW, ubb: PW,
                  tol: D64) -> Bool:
    """After a solve that ended 0 on bounds inside the caller's (`lbb`, `ubb`): the prices (left in the layout's
    `pi`) and the reduced costs again from the basis, and whether they suit the CALLER'S bounds where each nonbasic
    column stands: d >= -tol at its lower bound, d <= tol at its upper one, |d| <= tol for a free one at 0 (a
    column whose own bounds are equal takes either sign). True: the basis is optimal for the caller's problem, and
    its prices are that problem's marginals (the interior-point method's crossover, optimize/ipm_body.mojo I6)."""
    _ds_reduced(L, D, ws, basis, pos)
    for j in range(D.cols):  # native data loop (over the columns)
        if Int(pos[unsafe_offset=j]) >= 0:
            continue
        var lo = D64_ZERO
        var hi = D64_ZERO
        if j < D.n:
            lo = lbb[unsafe_offset=j] if _finite(lbb[unsafe_offset=j]) else D64_NEG_INF
            hi = ubb[unsafe_offset=j] if _finite(ubb[unsafe_offset=j]) else D64_INF
        elif j - D.n < mub:
            hi = D64_INF
        if deq(lo, hi):
            continue
        var d = ws[unsafe_offset=D.d + j]
        var x = ws[unsafe_offset=D.xv + j]
        if _finite(lo) and deq(x, lo):
            if dlt(d, dneg(tol)):
                return False
        elif _finite(hi) and deq(x, hi):
            if dgt(d, tol):
                return False
        elif dgt(dabs(d), tol):
            return False
    return True


@always_inline
def _ds_run(L: SxLayout, D: DsLayout, ws: PW, basis: PI, pos: PI, tol: D64, tolp: D64, zero_rhs: Bool,
            maxiter: Int, mut nit: Int) -> Int:
    """Dual simplex pivots on the working bounds until every basic value is within them (0), a leaving row has no
    entering column (LP_INFEASIBLE: the dual is unbounded) or the iteration limit (LP_ITERATION_LIMIT). `zero_rhs`:
    the rows' right-hand side is 0 (the box subproblem), for D5's residual and basic values."""
    var m = D.m
    var bland = False
    var stall = 0
    # D5: the residual's limit, once per run
    var since = 0
    var bmax = D64_ONE
    if not zero_rhs:
        for k in range(m):  # native data loop (over the rows, once per run)
            bmax = dmax(bmax, dabs(ws[unsafe_offset=L.rhs + k]))
    var rlimit = dmul(tolp, bmax)
    while True:  # native data loop (over the pivots, at most maxiter in all)
        # D1 (D3 once stalled): the leaving row
        var p = -1
        var worst = D64_ZERO
        var below = False
        for r in range(m):  # native data loop (over the basis rows)
            var jb = Int(basis[unsafe_offset=r])
            var x = ws[unsafe_offset=L.xb + r]
            var infeas = D64_ZERO
            var low = False
            if dlt(x, dsub(ws[unsafe_offset=D.lo + jb], tolp)):
                infeas = dsub(ws[unsafe_offset=D.lo + jb], x)
                low = True
            elif dgt(x, dadd(ws[unsafe_offset=D.hi + jb], tolp)):
                infeas = dsub(x, ws[unsafe_offset=D.hi + jb])
            else:
                continue
            var take = p < 0
            if not take:
                if bland:
                    take = jb < Int(basis[unsafe_offset=p])
                else:
                    take = dgt(infeas, worst) or (deq(infeas, worst) and jb < Int(basis[unsafe_offset=p]))
            if take:
                p = r
                worst = infeas
                below = low
        if p < 0:
            return 0
        if nit >= maxiter:
            return LP_ITERATION_LIMIT
        # D2: the pivot row and the ratio test
        var q = -1
        var best = D64_ZERO
        _ds_row_times(L, D, ws, L.binv + p * m, D.arow)
        for k in range(m):  # native data loop (over the logical columns): row p of B^-1 itself
            ws[unsafe_offset=D.arow + D.n + k] = ws[unsafe_offset=L.binv + p * m + k]
        for j in range(D.cols):  # native data loop (over the columns, in index order)
            if Int(pos[unsafe_offset=j]) >= 0:
                continue
            var a = ws[unsafe_offset=D.arow + j]
            var lo = ws[unsafe_offset=D.lo + j]
            var hi = ws[unsafe_offset=D.hi + j]
            if deq(lo, hi):
                continue
            var at = dneg(a) if below else a
            var lf = _finite(lo)
            var uf = _finite(hi)
            var x = ws[unsafe_offset=D.xv + j]
            var unbound = not lf and not uf
            var rises = (unbound or (lf and deq(x, lo))) and dgt(at, tol)
            var falls = (unbound or (uf and deq(x, hi))) and dlt(at, dneg(tol))
            if not (rises or falls):
                continue
            var ratio = ddiv(dabs(ws[unsafe_offset=D.d + j]), dabs(a))
            if q < 0 or dlt(ratio, best):
                q = j
                best = ratio
        if q < 0:
            return LP_INFEASIBLE
        if not dgt(best, tol):
            stall += 1
            if stall > D.cols + m:
                bland = True
        else:
            stall = 0
        _load_column(L, ws, q)
        var jp = Int(basis[unsafe_offset=p])
        var target = ws[unsafe_offset=D.lo + jp] if below else ws[unsafe_offset=D.hi + jp]
        # D4: the reduced costs' update (the leaving column's becomes -d_q / alpha_q)
        var theta_d = ddiv(ws[unsafe_offset=D.d + q], ws[unsafe_offset=D.arow + q])
        for j in range(D.cols):  # native data loop (over the columns)
            if Int(pos[unsafe_offset=j]) < 0:
                ws[unsafe_offset=D.d + j] = dsub(ws[unsafe_offset=D.d + j], dmul(theta_d, ws[unsafe_offset=D.arow + j]))
        ws[unsafe_offset=D.d + q] = D64_ZERO
        ws[unsafe_offset=D.d + jp] = dneg(theta_d)
        # the primal body's pivot on (x_p - its bound): row p becomes the entering column's step, every other basic
        # value moves by it, B^-1 takes the pivot's row operations and basis[p] = q
        var xq = ws[unsafe_offset=D.xv + q]
        ws[unsafe_offset=L.xb + p] = dsub(ws[unsafe_offset=L.xb + p], target)
        _pivot(L, ws, basis, p, q)
        ws[unsafe_offset=L.xb + p] = dadd(xq, ws[unsafe_offset=L.xb + p])
        ws[unsafe_offset=D.xv + jp] = target
        pos[unsafe_offset=jp] = Int32(-1)
        pos[unsafe_offset=q] = Int32(p)
        nit += 1
        # D5: the basis factored again (one integer compare a pivot otherwise)
        since += 1
        var again = since >= m
        if not again and 2 * since == m + (m & 1):
            again = dgt(_ds_residual(L, D, ws, pos, zero_rhs), rlimit)
        if again:
            since = 0
            if sx_refactor(L, ws, basis, pos.unsafe_offset(D.cols)):
                _ds_basic_values(L, D, ws, pos, zero_rhs)
                _ds_reduced(L, D, ws, basis, pos)


@always_inline
def ds_layout_extra(L: SxLayout, n: Int, m: Int) -> DsLayout:
    """This body's words after the primal body's layout `L` (= `_layout(m, n)`)."""
    var base = L.lu + m * m
    return DsLayout(n, m, n + m, L.sign, base, base + (n + m), base + 2 * (n + m), base + 3 * (n + m),
                    base + 4 * (n + m))


@always_inline
def ds_load(L: SxLayout, ws: PW, n: Int, mub: Int, m: Int, aubb: PW, bubb: PW, aeqb: PW, beqb: PW):
    """The rows' block and the right-hand sides of one problem, once per problem."""
    for i in range(m):  # native data loop (over the constraint rows)
        var src = aeqb.unsafe_offset((i - mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
        var r = D64_ZERO
        if i < mub:
            src = aubb.unsafe_offset(i * n)
            r = bubb[unsafe_offset=i]
        else:
            r = beqb[unsafe_offset=i - mub]
        for j in range(n):  # native data loop (over row i)
            ws[unsafe_offset=L.s + i * n + j] = src[unsafe_offset=j]
        ws[unsafe_offset=L.rhs + i] = r


@always_inline
def ds_solve(L: SxLayout, D: DsLayout, ws: PW, basis: PI, pos: PI, mub: Int, cb: PW, lbb: PW, ubb: PW, tol: D64,
             tolp: D64, maxiter: Int, mut nit: Int) -> Int:
    """One solve of the loaded rows with the costs `cb` and the bounds `lbb` / `ubb` (the caller's, or a branch and
    bound node's: optimize/milp_body.mojo), from the logical basis (B^-1 = I): the module note's phases. Returns 0
    (optimal: the basis, `pos`, x_B and the nonbasic values hold the answer), LP_INFEASIBLE, LP_UNBOUNDED or
    LP_ITERATION_LIMIT; `nit` counts the pivots."""
    var n = D.n
    var m = D.m
    for i in range(m):  # native data loop (over the rows): the logical basis
        for k in range(m):  # native data loop (over row i of B^-1)
            ws[unsafe_offset=L.binv + i * m + k] = D64_ZERO
        ws[unsafe_offset=L.binv + i * m + i] = D64_ONE
        basis[unsafe_offset=i] = Int32(n + i)
        pos[unsafe_offset=n + i] = Int32(i)
    for j in range(n):  # native data loop (over the variables)
        ws[unsafe_offset=L.cost + j] = cb[unsafe_offset=j]
        pos[unsafe_offset=j] = Int32(-1)
    var status = 0
    _ds_reduced(L, D, ws, basis, pos)
    if not _ds_dual_feasible(D, ws, pos, mub, lbb, ubb, tol):
        # dual phase 1: the box subproblem
        _ds_bounds(D, ws, mub, lbb, ubb, True)
        _ds_place(L, D, ws, pos, True)
        status = _ds_run(L, D, ws, basis, pos, tol, tolp, True, maxiter, nit)
        _ds_reduced(L, D, ws, basis, pos)
    var certain = True
    if status == 0 and not _ds_dual_feasible(D, ws, pos, mub, lbb, ubb, tol):
        # dual infeasible: infeasible or unbounded, decided by the zero-cost problem
        certain = False
        for j in range(n):  # native data loop (over the variables)
            ws[unsafe_offset=L.cost + j] = D64_ZERO
        for j in range(n + m):  # native data loop (over the columns)
            ws[unsafe_offset=D.d + j] = D64_ZERO
    if status == 0:
        _ds_bounds(D, ws, mub, lbb, ubb, False)
        _ds_place(L, D, ws, pos, False)
        status = _ds_run(L, D, ws, basis, pos, tol, tolp, False, maxiter, nit)
        if status == 0 and not certain:
            status = LP_UNBOUNDED
    else:
        # the limit fell in phase 1: the last point is the basis on the caller's rows and bounds
        _ds_bounds(D, ws, mub, lbb, ubb, False)
        _ds_place(L, D, ws, pos, False)
    return status


@always_inline
def ds_point(L: SxLayout, D: DsLayout, ws: PW, pos: PI, xob: PW):
    """x after a solve: a nonbasic column's bound, a basic one's value."""
    for j in range(D.n):  # native data loop (over the variables)
        var r = Int(pos[unsafe_offset=j])
        if r >= 0:
            xob[unsafe_offset=j] = dcanon(ws[unsafe_offset=L.xb + r])
        else:
            xob[unsafe_offset=j] = dcanon(ws[unsafe_offset=D.xv + j])


@always_inline
def opt_dual_simplex_problem(bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW,
                             dual: PW, info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """Problem `bidx` of the batch (the plan words `pw` and the two tolerance words `pf` of the simplex operation);
    writes x_out[bidx], dual_out[bidx] (marginals d fun / d b, scipy's sign, then the residuals and the bounds'
    blocks) and info[bidx]. `ws` / `wi` are this problem's own workspace slices."""
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var maxiter = Int(pw[unsafe_offset=SW_MAX_ITER])
    var tol = pf[unsafe_offset=SF_TOL]
    var tolp = pf[unsafe_offset=SF_PRIMAL]
    var cb = c_in.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SC]))
    var aubb = aub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAUB]))
    var bubb = bub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBUB]))
    var aeqb = aeq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAEQ]))
    var beqb = beq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBEQ]))
    var lbb = lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU]))
    var xob = xo.unsafe_offset(bidx * n)
    var m = mub + meq
    var db = dual.unsafe_offset(bidx * 2 * m)
    var ib = info.unsafe_offset(bidx * LI_LEN)
    var L = _layout(m, n)
    var D = ds_layout_extra(L, n, m)
    var basis = wi
    var pos = wi.unsafe_offset(m)
    ds_load(L, ws, n, mub, m, aubb, bubb, aeqb, beqb)
    var nit = 0
    var status = ds_solve(L, D, ws, basis, pos, mub, cb, lbb, ubb, tol, tolp, maxiter, nit)
    ds_point(L, D, ws, pos, xob)
    # the marginals: d fun / d b_i = pi_i (the prices of the optimal basis; NaN unless solved)
    if status == 0:
        _prices(L, ws, basis, 2)
    for i in range(m):  # native data loop (over the constraint rows)
        if status == 0:
            db[unsafe_offset=i] = dcanon(ws[unsafe_offset=L.pi + i])
        else:
            db[unsafe_offset=i] = D64_NAN
    lp64_publish(status, nit, D64_ZERO, D64_ZERO, D64_ZERO, LP_SOLVER_DUAL_SIMPLEX, n, mub, meq, cb, aubb, bubb,
                 aeqb, beqb, lbb, ubb, xob, db, dual.unsafe_offset(Int(pw[unsafe_offset=SW_BATCH]) * 2 * m).unsafe_offset(bidx * 4 * n), ib)
