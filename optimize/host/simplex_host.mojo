# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The revised simplex method of one linear program, two phases, with BLAND'S RULE (lane nf-lpqp, 2026-12-01).
HOST ONLY: a simplex method is a chain of pivots, each decided by the last (serial by nature); the batch is split
across the host pool (optimize/host/host.mojo, one task per chunk of problems). Float64: the CPU column has it on
every machine, and a pivot decision on a float32 reduced cost would turn on rounding far more often.

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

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
  S3 the phase 1 verdict: infeasible when the artificial sum > tol * max(1, sum |rhs|).
  S4 every product is `identical_mul64` (never fused into the following add); adds and divisions are IEEE binary64.
Bland's rule never cycles; it is not the fastest pricing (Dantzig's largest reduced cost or steepest edge usually
pivot fewer times), so this method is the exact-vertex reference of the family, and PDLP (optimize/lp_body.mojo)
the batched GPU method.
"""
from checks.numerics import identical_mul64
from optimize.words import LI_STATUS, LI_ITER, LI_FUN, LI_PRI, LI_DUA, LI_GAP, LI_RESTARTS, LI_LEN
from optimize.words import LP_SUCCESS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED

comptime PD = MutPointer[Float64, MutAnyOrigin]
comptime SX_INF = Float64(1.0e300)

# the column kinds of an original variable
comptime SX_LOWER = 0
comptime SX_UPPER = 1
comptime SX_FREE = 2


@always_inline
def _finite64(v: Float64) -> Bool:
    return v > -SX_INF and v < SX_INF


struct SimplexTableau(Movable):
    """The standard form and the revised-simplex state of one problem (host lists, owned)."""
    var rows: Int
    var cols: Int          # structural and slack columns; the artificials are cols .. cols + rows - 1
    var s: List[Float64]   # rows x cols, row-major
    var rhs: List[Float64]
    var sign: List[Float64]
    var binv: List[Float64]  # rows x rows
    var xb: List[Float64]
    var basis: List[Int]
    var cost: List[Float64]  # phase 2 costs of the cols columns
    var pi: List[Float64]
    var col: List[Float64]

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.s = List[Float64](length=rows * cols, fill=Float64(0))
        self.rhs = List[Float64](length=rows, fill=Float64(0))
        self.sign = List[Float64](length=rows, fill=Float64(1))
        self.binv = List[Float64](length=rows * rows, fill=Float64(0))
        self.xb = List[Float64](length=rows, fill=Float64(0))
        self.basis = List[Int](length=rows, fill=0)
        self.cost = List[Float64](length=cols, fill=Float64(0))
        self.pi = List[Float64](length=rows, fill=Float64(0))
        self.col = List[Float64](length=rows, fill=Float64(0))


@always_inline
def _phase_cost(t: SimplexTableau, j: Int, phase: Int) -> Float64:
    """The cost of column j (an artificial when j >= cols) in a phase."""
    if j >= t.cols:
        return Float64(1) if phase == 1 else Float64(0)
    return Float64(0) if phase == 1 else t.cost[j]


@always_inline
def _column_entry(t: SimplexTableau, k: Int, j: Int) -> Float64:
    """S[k][j], with the artificial columns the identity."""
    if j >= t.cols:
        return Float64(1) if j - t.cols == k else Float64(0)
    return t.s[k * t.cols + j]


def _prices(mut t: SimplexTableau, phase: Int):
    """pi_k = sum over basis rows r (ascending) of c_basis[r] B^-1[r][k]."""
    var m = t.rows
    for k in range(m):  # native data loop (over the rows of one problem)
        var acc = Float64(0)
        for r in range(m):  # native data loop (over the basis rows, ascending)
            acc = acc + identical_mul64(_phase_cost(t, t.basis[r], phase), t.binv[r * m + k])
        t.pi[k] = acc


def _is_basic(t: SimplexTableau, j: Int) -> Bool:
    for r in range(t.rows):  # native data loop (over the basis)
        if t.basis[r] == j:
            return True
    return False


def _entering(t: SimplexTableau, phase: Int, tol: Float64) -> Int:
    """S1: the smallest nonbasic nonartificial column with d_j < -tol, or -1."""
    var m = t.rows
    for j in range(t.cols):  # native data loop (over the columns, in index order: Bland)
        if _is_basic(t, j):
            continue
        var acc = Float64(0)
        for k in range(m):  # native data loop (over the rows, ascending)
            acc = acc + identical_mul64(t.pi[k], t.s[k * t.cols + j])
        var d = _phase_cost(t, j, phase) - acc
        if d < -tol:
            return j
    return -1


def _load_column(mut t: SimplexTableau, q: Int):
    """col = B^-1 S_q, each row folded over k ascending."""
    var m = t.rows
    for r in range(m):  # native data loop (over the rows)
        var acc = Float64(0)
        for k in range(m):  # native data loop (over the rows, ascending)
            acc = acc + identical_mul64(t.binv[r * m + k], _column_entry(t, k, q))
        t.col[r] = acc


def _leaving(t: SimplexTableau, tol: Float64) -> Int:
    """S2: the row of the smallest ratio x_B,r / a_r over a_r > tol (exact `<`); an equal ratio goes to the smaller
    basic column index. -1 when no entry is above tol."""
    var best = -1
    var best_ratio = Float64(0)
    for r in range(t.rows):  # native data loop (over the rows)
        var a = t.col[r]
        if not (a > tol):
            continue
        var ratio = t.xb[r] / a
        if best < 0 or ratio < best_ratio or (ratio == best_ratio and t.basis[r] < t.basis[best]):
            best = r
            best_ratio = ratio
    return best


def _pivot(mut t: SimplexTableau, p: Int, q: Int):
    """Row p leaves, column q enters: row p of B^-1 and x_B divided by the pivot, every other row less a_r times
    it (rows ascending)."""
    var m = t.rows
    var piv = t.col[p]
    for k in range(m):  # native data loop (over row p)
        t.binv[p * m + k] = t.binv[p * m + k] / piv
    t.xb[p] = t.xb[p] / piv
    for r in range(m):  # native data loop (over the other rows)
        if r == p:
            continue
        var a = t.col[r]
        if a == Float64(0):
            continue
        for k in range(m):  # native data loop (over row r)
            t.binv[r * m + k] = t.binv[r * m + k] - identical_mul64(a, t.binv[p * m + k])
        t.xb[r] = t.xb[r] - identical_mul64(a, t.xb[p])
    t.basis[p] = q


def _run_phase(mut t: SimplexTableau, phase: Int, tol: Float64, maxiter: Int, mut nit: Int) -> Int:
    """Pivots until optimal (0), unbounded (LP_UNBOUNDED) or the iteration limit (LP_ITERATION_LIMIT)."""
    while True:  # native data loop (over the pivots of one phase, at most maxiter in all)
        _prices(t, phase)
        var q = _entering(t, phase, tol)
        if q < 0:
            return 0
        if nit >= maxiter:
            return LP_ITERATION_LIMIT
        _load_column(t, q)
        var p = _leaving(t, tol)
        if p < 0:
            return LP_UNBOUNDED
        _pivot(t, p, q)
        nit += 1


def opt_simplex_problem(bidx: Int, c_in: PD, aub: PD, bub: PD, aeq: PD, beq: PD, lb: PD, ub: PD, xo: PD, dual: PD,
                        info: PD, n: Int, mub: Int, meq: Int, maxiter: Int, strides: List[Int], tol: Float64):
    """Problem `bidx` of the batch (strides: c, A_ub, b_ub, A_eq, b_eq, lb, ub in elements); writes x_out[bidx],
    dual_out[bidx] (marginals d fun / d b, scipy's sign) and info[bidx]."""
    var cb = c_in + bidx * strides[0]
    var aubb = aub + bidx * strides[1]
    var bubb = bub + bidx * strides[2]
    var aeqb = aeq + bidx * strides[3]
    var beqb = beq + bidx * strides[4]
    var lbb = lb + bidx * strides[5]
    var ubb = ub + bidx * strides[6]
    var xob = xo + bidx * n
    var db = dual + bidx * 2 * (mub + meq)
    var ib = info + bidx * LI_LEN
    # the column kinds and counts
    var kind = List[Int](length=n, fill=SX_LOWER)
    var first = List[Int](length=n, fill=0)
    var bound_row = List[Int](length=n, fill=-1)
    var ncol = 0
    var nb = 0
    for j in range(n):  # native data loop (over the variables)
        var lf = _finite64(lbb[j])
        var uf = _finite64(ubb[j])
        first[j] = ncol
        if lf:
            kind[j] = SX_LOWER
            ncol += 1
            if uf:
                bound_row[j] = nb
                nb += 1
        elif uf:
            kind[j] = SX_UPPER
            ncol += 1
        else:
            kind[j] = SX_FREE
            ncol += 2
    var rows = mub + nb + meq
    var cols = ncol + mub + nb
    var t = SimplexTableau(rows, cols)
    # the phase 2 costs
    for j in range(n):  # native data loop (over the variables)
        var cj = cb[j]
        if kind[j] == SX_LOWER:
            t.cost[first[j]] = cj
        elif kind[j] == SX_UPPER:
            t.cost[first[j]] = -cj
        else:
            t.cost[first[j]] = cj
            t.cost[first[j] + 1] = -cj
    # the rows: inequality, bound, equality
    for i in range(mub + meq):  # native data loop (over the constraint rows)
        var is_ub = i < mub
        var row = i if is_ub else mub + nb + (i - mub)
        var src = aubb  # no conditional expression between two pointers (nf-integrate-1 trap 1)
        if is_ub:
            src = aubb + i * n
        else:
            src = aeqb + (i - mub) * n
        var r = bubb[i] if is_ub else beqb[i - mub]
        for j in range(n):  # native data loop (over row i, ascending)
            var a = src[j]
            if kind[j] == SX_LOWER:
                t.s[row * cols + first[j]] = a
                r = r - identical_mul64(a, lbb[j])
            elif kind[j] == SX_UPPER:
                t.s[row * cols + first[j]] = -a
                r = r - identical_mul64(a, ubb[j])
            else:
                t.s[row * cols + first[j]] = a
                t.s[row * cols + first[j] + 1] = -a
        if is_ub:
            t.s[row * cols + ncol + i] = Float64(1)
        t.rhs[row] = r
    for j in range(n):  # native data loop (over the bounded variables)
        if bound_row[j] >= 0:
            var row = mub + bound_row[j]
            t.s[row * cols + first[j]] = Float64(1)
            t.s[row * cols + ncol + mub + bound_row[j]] = Float64(1)
            t.rhs[row] = ubb[j] - lbb[j]
    var rhs_sum = Float64(0)
    for r in range(rows):  # native data loop (over the rows): a negative right-hand side flips its row
        if t.rhs[r] < Float64(0):
            t.sign[r] = Float64(-1)
            t.rhs[r] = -t.rhs[r]
            for j in range(cols):  # native data loop (over row r)
                t.s[r * cols + j] = -t.s[r * cols + j]
        rhs_sum = rhs_sum + t.rhs[r]
        t.basis[r] = cols + r
        t.binv[r * rows + r] = Float64(1)
        t.xb[r] = t.rhs[r]
    var nit = 0
    var status = _run_phase(t, 1, tol, maxiter, nit)
    var w = Float64(0)
    for r in range(rows):  # native data loop (over the basis): the artificial sum
        if t.basis[r] >= cols:
            w = w + t.xb[r]
    var feas_tol = identical_mul64(tol, rhs_sum if rhs_sum > Float64(1) else Float64(1))
    if status == 0 and w > feas_tol:
        status = LP_INFEASIBLE
    if status == 0:
        # the artificials still basic (at zero) leave on the smallest nonartificial column with an entry above tol
        for r in range(rows):  # native data loop (over the basis rows)
            if t.basis[r] < cols:
                continue
            for j in range(cols):  # native data loop (over the columns, in index order)
                if _is_basic(t, j):
                    continue
                _load_column(t, j)
                var a = t.col[r]
                if a > tol or a < -tol:
                    _pivot(t, r, j)
                    break
        status = _run_phase(t, 2, tol, maxiter, nit)
    # the standard-form values, then x
    var vals = List[Float64](length=cols, fill=Float64(0))
    for r in range(rows):  # native data loop (over the basis)
        if t.basis[r] < cols:
            vals[t.basis[r]] = t.xb[r]
    for j in range(n):  # native data loop (over the variables)
        if kind[j] == SX_LOWER:
            xob[j] = lbb[j] + vals[first[j]]
        elif kind[j] == SX_UPPER:
            xob[j] = ubb[j] - vals[first[j]]
        else:
            xob[j] = vals[first[j]] - vals[first[j] + 1]
    # the marginals: d fun / d b_i = sign_i pi_i (phase 2 prices; NaN unless solved)
    if status == 0:
        _prices(t, 2)
    var nan = Float64(0) / Float64(0)
    for i in range(mub + meq):  # native data loop (over the constraint rows)
        var row = i if i < mub else mub + nb + (i - mub)
        db[i] = identical_mul64(t.sign[row], t.pi[row]) if status == 0 else nan
    # the residuals b - A x on the caller's data (scipy's slack and con), each row folded ascending
    var m = mub + meq
    for i in range(m):  # native data loop (over the constraint rows)
        var src = aubb  # no conditional expression between two pointers (nf-integrate-1 trap 1)
        if i < mub:
            src = aubb + i * n
        else:
            src = aeqb + (i - mub) * n
        var acc = Float64(0)
        for j in range(n):  # native data loop (over row i, ascending)
            acc = acc + identical_mul64(src[j], xob[j])
        db[m + i] = (bubb[i] if i < mub else beqb[i - mub]) - acc
    var fun = Float64(0)
    for j in range(n):  # native data loop (over the variables, ascending)
        fun = fun + identical_mul64(cb[j], xob[j])
    ib[LI_STATUS] = Float64(LP_SUCCESS if status == 0 else status)
    ib[LI_ITER] = Float64(nit)
    ib[LI_FUN] = fun
    ib[LI_PRI] = w
    ib[LI_DUA] = Float64(0)
    ib[LI_GAP] = Float64(0)
    ib[LI_RESTARTS] = Float64(0)
    _ = t^
    _ = vals^
