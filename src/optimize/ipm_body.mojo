# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the INTERIOR-POINT method of one linear program (lane w747, 2026-12-23: scipy.optimize.linprog's
method='highs-ipm' and the legacy word 'interior-point'). The device kernel (optimize/device.mojo `opt_ipm_kernel`,
one thread per problem of a batch) and the host column (optimize/host/host.mojo, one task per chunk of problems)
both call `opt_ipm_problem`, so the two columns compute the same words. An interior-point method is a chain of
Newton steps, each from the last iterate: the parallel unit is the PROBLEM.

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

NUMBERS. binary64 words (core/d64_words.mojo), as the simplex bodies: the native double operation on the host,
NVIDIA and AMD, the correctly rounded integer arithmetic on Apple; every product is `dmul`, never fused, every fold
ascending. HiGHS's tolerances (1e-7, 1e-7, 1e-8) are below what float32 can meet, so this method is float64.

THE FORM. A x = b over the n variables and one slack s >= 0 per inequality row; every column keeps its own bounds:
none (free), a lower one, an upper one, or both. NOTHING IS SPLIT AND NO ROW IS ADDED FOR A BOUND: a column with
lb = ub is a constant (its column goes to the right-hand side), a free column is kept as one column with the
proximal term below, a column with both bounds carries two complementarity pairs.

THE METHOD: MEHROTRA'S PREDICTOR-CORRECTOR ON THE HOMOGENEOUS SELF-DUAL EMBEDDING (Xu, Hung and Ye; Andersen and
Andersen, "The MOSEK interior point optimizer for linear programming", 2000, the method of scipy's legacy
'interior-point'), written here for bounded columns. With v = x - lb tau >= 0 and w = ub tau - x >= 0:
    A x - b tau = 0,    A'y + zl - zu - c tau = 0,    b'y + lb'zl - ub'zu - c'x - kappa = 0,
    v zl = mu,  w zu = mu,  tau kappa = mu.
One iteration: the residuals; Theta_j = 1 / (zl_j / v_j + zu_j / w_j); the NORMAL EQUATIONS M = A Theta A' (dense,
m x m: `_ipm_factor`) and their Cholesky factor, column by column with every inner fold ascending (the order of
pmx/words.mojo `pmx_cholesky`, over float64 words), the solves by the one substitution cell
(cholesky/trsm_cell.mojo); the predictor (gamma = 0), the largest step alpha to the boundary, gamma =
(1 - alpha)^2 min(0.1, 1 - alpha), the corrector with the second-order terms (Andersen 8.13); ONE step length for
the primal and the dual side, 0.99995 of the largest (their beta_3). Three solves an iteration with one factor.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  I1 the start (their "blind" start): tau = kappa = 1, y = 0; a column sits 1 inside its bound, or min(1, half its
     width) inside its lower one when it has both; zl = 1 / v, zu = 1 / w; a free column starts at 0.
  I2 a FREE column takes the proximal term rho |x - x_k|^2 / 2 about the current iterate, rho = 2^-27: Theta = 1 /
     rho. The term's gradient is zero at the iterate, so the residuals and the answer are the problem's own; what
     the term costs is in the STEP: the free column's dual residual is reduced by the Newton step only up to rho
     times that column's own step. WHY 2^-27 (lane w747a): a free column has no Theta of its own (its block of the
     reduced matrix is zero), so some rho must stand in. The step's error from rho grows like rho; the rounding
     error the solve adds for that column grows like u / rho (u = 2^-53, the unit roundoff of a float64 word:
     Theta = 1 / rho multiplies every rounding of the column's products). The two are equal at rho = sqrt(u) =
     2^-26.5, and 2^-27 is the power of two beside it, so 1 / rho is exact and scaling by it rounds nothing. This
     is the primal regularization of Altman and Gondzio ("Regularized symmetric indefinite systems in interior
     point methods", 1999) at its usual size, on the free columns only. A free column is NOT split into two
     nonnegative ones: the pair's Theta grows without bound along x+ = x- and the normal matrix loses its
     conditioning.
  I3 a DEPENDENT ROW is found by the factorization itself (the rank-revealing rule of PCx and LIPSOL): column j's
     pivot s = M_jj - sum_k L_jk^2 is taken as zero when it is not above (max(j, 126) + 2) u M_jj, and then its
     root is 2^200 and its column 0, which leaves that multiplier's step at zero. WHY THAT THRESHOLD (lane w747a):
     M is positive semidefinite, so the partial sums of s fall from M_jj and stay nonnegative; each of the j
     products and j subtractions is rounded within u of a number no larger than M_jj, so the computed s is within
     about (j + 2) u M_jj of the true one. A pivot inside that band cannot be told from zero in float64 words; one
     above it is a real pivot. The floor of 128 u = 2^-46 keeps the first rows' band wide enough for the rounding
     already in M's own entries (each a fold over the n columns). 2^200 squared is 2^400, far inside float64.
  I4 the stop (HiGHS's three tolerances, on x / tau, y / tau): |b tau - A x| / (tau (1 + |b|)) <=
     primal_feasibility_tolerance, |c tau - A'y - zl + zu| / (tau (1 + |c|)) <= dual_feasibility_tolerance and
     |c'x - dual objective| / (tau + |c'x + dual objective| / 2) <= ipm_optimality_tolerance (max norms).
  I5 infeasible or unbounded (the embedding's own certificate, Andersen 4.5): with t the optimality tolerance, the
     three residuals below t of their first values and tau < t max(1, kappa), or mu below t of its first value and
     tau < t min(1, kappa): status 2 when the dual objective b'y + lb'zl - ub'zu is above t, else status 3.
  I6 THE CROSSOVER (run_crossover, on by default as HiGHS's): the interior answer x / tau is moved to a VERTEX of
     the optimal face: the face is read from the last iterate (a variable stands at a bound when that bound's
     multiplier is larger than its distance to it), and the dual simplex body minimizes the same cost with those
     variables fixed: a face of the feasible set, so its vertex is feasible for the problem. That vertex's basis
     is the problem's OPTIMAL basis exactly when its reduced costs suit the caller's bounds (primal feasible, dual
     feasible and complementary: `ds_duals_suit`); when they do not (the face was read wrongly, or the vertex is
     degenerate and the face's basis is not dual feasible for the problem) the dual simplex method solves the
     problem itself and ends at an optimal basis. Either way the answer is a vertex (where the optimum is unique,
     the simplex methods' own answer) and the marginals are THAT BASIS'S prices, consistent with x (lane w747a:
     were the interior iterate's). With run_crossover False the answer is the interior iterate: where a whole face
     is optimal, a point inside it, and the marginals are y / tau, the interior dual iterate.
  I7 STAGNATION (lane w759): a tolerance below what float64 words resolve of the problem is met by no iterate. After
     IPM_STALLS iterations in a row in which neither residual, nor the gap's, nor mu fell below its least so far, the
     solve ends with status 4 (scipy's numerical difficulties), not at maxiter: a converging solve, and one going to
     I5's certificate, lowers mu at every step.
Iteration limit: status 1. A NaN iterate: status 4.

THE WORKSPACE. One problem's words: a UInt64 slice and an Int32 slice sized by `opt_ipm_scratch` /
`opt_ipm_iscratch`. On the device each thread's slices are its own part of one launch-sized workspace. No
allocation, no launch, no Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, dlt, dle, dgt, deq, dneg,
    dabs, dmin, dmax, dcanon, disnan, dfrom_int,
)
from cholesky.trsm_cell import trsm_pivot_d64
from cholesky.chol_cell import chol_rest_d64, chol_forward_d64, chol_backward_d64  # lane w886
from optimize.simplex_body import PI
from optimize.simplex_body import PW, _layout, _finite, _prices, lp64_publish
from optimize.dual_simplex_body import (
    opt_dual_simplex_scratch, opt_dual_simplex_iscratch, ds_layout_extra, ds_load, ds_solve, ds_point,
    ds_duals_suit,
)
from optimize.words import LI_LEN, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED, LP_NUMERICAL, LP_SOLVER_IPM
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ
from optimize.words import SW_SL, SW_SU, IF_PRIMAL, IF_DUAL, IF_GAP, IF_CROSSOVER

#: 0.99995, the part of the largest step taken (Andersen's beta_3; scipy's alpha0)
comptime IPM_ALPHA0 = UInt64(0x3FEFFF972474538F)
#: 0.1 (Andersen's beta_1)
comptime IPM_BETA1 = UInt64(0x3FB999999999999A)
#: 2^-27, a free column's proximal weight (I2). Reasoned, not measured (OPEN_WORK section G): it changes the iterates of
#: a problem with a free column, the same way on every column
comptime IPM_FREE_REG = UInt64(0x3E40000000000000)
#: 2^-53, the unit roundoff of a float64 word (the dependent row's pivot threshold is a count of these, I3: reasoned,
#: not measured, OPEN_WORK section G; it decides which rows count as dependent, the same way on every column), and 2^200,
#: a dependent row's root
comptime IPM_UNIT = UInt64(0x3CA0000000000000)
comptime IPM_BIG_ROOT = UInt64(0x4C70000000000000)
#: I7. An unmeasured count (docs/plans/OPEN_WORK_0.9.2.md section G): it changes where a solve that cannot meet its
#: tolerances stops, the same way on every column, and no answer of a solve that meets them
comptime IPM_STALLS = 10

# a column's bounds: bit 0 a lower one, bit 1 an upper one; IPM_FIXED a constant (lb = ub)
comptime IPM_LOWER = 1
comptime IPM_UPPER = 2
comptime IPM_FIXED = 4


@always_inline
def _ipm_words(n: Int, mub: Int, meq: Int) -> Int:
    """The iteration's own UInt64 words: the rows' block (m x n), the normal matrix (m x m), six row vectors and
    twenty column vectors (n + m_ub columns)."""
    var m = mub + meq
    return m * n + m * m + 6 * m + 20 * (n + mub)


@always_inline
def opt_ipm_scratch(n: Int, mub: Int, meq: Int) -> Int:
    """UInt64 words of one problem: the iteration's, then the crossover's (the dual simplex body's and the face's
    bounds, 2 n)."""
    return _ipm_words(n, mub, meq) + opt_dual_simplex_scratch(n, mub, meq) + 2 * n


@always_inline
def opt_ipm_iscratch(n: Int, mub: Int, meq: Int) -> Int:
    """Int32 words of one problem: each column's bounds, then the crossover's (the dual simplex body's)."""
    return n + mub + opt_dual_simplex_iscratch(n, mub, meq)


@fieldwise_init
struct IpLayout(ImplicitlyCopyable, Movable):
    """One problem's sizes and the offsets of its numbers in the UInt64 slice (Int words only: no pointer field)."""
    var n: Int
    var m: Int
    var mub: Int
    var cols: Int
    var a: Int
    var mm: Int
    var bt: Int
    var y: Int
    var dy: Int
    var q: Int
    var rp: Int
    var lo: Int
    var hi: Int
    var cc: Int
    var x: Int
    var zl: Int
    var zu: Int
    var v: Int
    var w: Int
    var th: Int
    var g: Int
    var g2: Int
    var h: Int
    var rcl: Int
    var rcu: Int
    var dx: Int
    var dzl: Int
    var dzu: Int
    var xq: Int
    var rd: Int
    var tn: Int


@always_inline
def _ipm_layout(n: Int, m: Int, mub: Int) -> IpLayout:
    var c = n + mub
    var a = 0
    var mm = a + m * n
    var bt = mm + m * m
    var y = bt + m
    var dy = y + m
    var q = dy + m
    var rp = q + m
    var lo = rp + 2 * m  # one spare row vector
    return IpLayout(n, m, mub, c, a, mm, bt, y, dy, q, rp, lo, lo + c, lo + 2 * c, lo + 3 * c, lo + 4 * c,
                    lo + 5 * c, lo + 6 * c, lo + 7 * c, lo + 8 * c, lo + 9 * c, lo + 10 * c, lo + 11 * c,
                    lo + 12 * c, lo + 13 * c, lo + 14 * c, lo + 15 * c, lo + 16 * c, lo + 17 * c, lo + 18 * c,
                    lo + 19 * c)


@always_inline
def _ipm_ax(P: IpLayout, ws: PW, xoff: Int, i: Int) -> D64:
    """Row i of A times the column vector at `xoff`: the n variables ascending, then the row's slack."""
    var acc = D64_ZERO
    for j in range(P.n):  # native data loop (over row i, ascending)
        acc = dadd(acc, dmul(ws[unsafe_offset=P.a + i * P.n + j], ws[unsafe_offset=xoff + j]))
    if i < P.mub:
        acc = dadd(acc, ws[unsafe_offset=xoff + P.n + i])
    return acc


@always_inline
def _ipm_aty(P: IpLayout, ws: PW, yoff: Int, dst: Int):
    """A' times the row vector at `yoff` into the column vector at `dst`: every column's fold over the rows ascending,
    formed a row at a time (the block is read in its own order; a row whose word is 0 adds only zeros and is passed
    over); a slack's column is its row's word."""
    for j in range(P.n):  # native data loop (over the variables)
        ws[unsafe_offset=dst + j] = D64_ZERO
    for i in range(P.m):  # native data loop (over the rows, ascending)
        var y = ws[unsafe_offset=yoff + i]
        if i < P.mub:
            ws[unsafe_offset=dst + P.n + i] = y
        if deq(y, D64_ZERO):
            continue
        for j in range(P.n):  # native data loop (over row i)
            ws[unsafe_offset=dst + j] = dadd(ws[unsafe_offset=dst + j], dmul(ws[unsafe_offset=P.a + i * P.n + j], y))


@always_inline
def _ipm_factor(P: IpLayout, ws: PW):
    """M = A Theta A' (the lower triangle: row i scaled once into `tn`, then folded against each row k <= i over the
    variables ascending; a slack adds its Theta to its row's diagonal), then its Cholesky factor in place, column by
    column, every inner fold ascending, with I3's rule for a dependent row."""
    var m = P.m
    for i in range(m):  # native data loop (over the rows)
        for j in range(P.n):  # native data loop (over row i)
            ws[unsafe_offset=P.tn + j] = dmul(ws[unsafe_offset=P.a + i * P.n + j], ws[unsafe_offset=P.th + j])
        for k in range(i + 1):  # native data loop (over the rows up to i)
            var acc = D64_ZERO
            for j in range(P.n):  # native data loop (over the variables, ascending)
                acc = dadd(acc, dmul(ws[unsafe_offset=P.tn + j], ws[unsafe_offset=P.a + k * P.n + j]))
            ws[unsafe_offset=P.mm + i * m + k] = acc
        if i < P.mub:
            ws[unsafe_offset=P.mm + i * m + i] = dadd(ws[unsafe_offset=P.mm + i * m + i], ws[unsafe_offset=P.th + P.n + i])
    for j in range(m):  # native data loop (over the columns of the factor)
        var first = ws[unsafe_offset=P.mm + j * m + j]
        var s = chol_rest_d64(ws, P.mm + j * m, P.mm + j * m, j, first)
        var band = j + 2  # I3: the rounding band of this pivot, in unit roundoffs, at least 128
        if band < 128:
            band = 128
        var sound = dgt(s, dmul(dmul(dfrom_int(band), IPM_UNIT), first))
        var root = IPM_BIG_ROOT
        if sound:
            root = dsqrt(s)
        ws[unsafe_offset=P.mm + j * m + j] = root
        for i in range(j + 1, m):  # native data loop (over the rows below the pivot)
            var t = D64_ZERO
            if sound:
                t = trsm_pivot_d64(chol_rest_d64(ws, P.mm + i * m, P.mm + j * m, j, ws[unsafe_offset=P.mm + i * m + j]), root)
            ws[unsafe_offset=P.mm + i * m + j] = t


@always_inline
def _ipm_solve(P: IpLayout, ws: PW, voff: Int):
    """In place: the row vector at `voff` becomes (L L')^-1 of it, L the factor `_ipm_factor` left; each step and
    pivot is the one substitution cell (cholesky/trsm_cell.mojo, its float64-word form)."""
    chol_forward_d64(ws, P.mm, P.m, ws, voff, 1, voff, 1)
    chol_backward_d64(ws, P.mm, P.m, ws, voff, 1, voff, 1)


@always_inline
def _ipm_direction(P: IpLayout, ws: PW, kind: PI, eta: D64, rg: D64, rct: D64, tau: D64, den: D64) -> D64:
    """The Newton direction for the complementarity targets in `rcl` / `rcu` and `rct` with the residuals scaled by
    `eta`: fills dx, dy, dzl, dzu and returns dtau (dkappa follows from it at the caller). Reads the iteration's
    Theta, g, g2, q, xq and factor; `den` is the tau equation's pivot."""
    var rr = dadd(dmul(eta, rg), ddiv(rct, tau))
    for j in range(P.cols):  # native data loop (over the columns)
        var kd = Int(kind[unsafe_offset=j])
        var h = dmul(eta, ws[unsafe_offset=P.rd + j])
        if (kd & IPM_LOWER) != 0:
            var t = ddiv(ws[unsafe_offset=P.rcl + j], ws[unsafe_offset=P.v + j])
            h = dsub(h, t)
            rr = dsub(rr, dmul(ws[unsafe_offset=P.lo + j], t))
        if (kd & IPM_UPPER) != 0:
            var t = ddiv(ws[unsafe_offset=P.rcu + j], ws[unsafe_offset=P.w + j])
            h = dadd(h, t)
            rr = dadd(rr, dmul(ws[unsafe_offset=P.hi + j], t))
        ws[unsafe_offset=P.h + j] = h
        ws[unsafe_offset=P.tn + j] = dmul(ws[unsafe_offset=P.th + j], h)
    for i in range(P.m):  # native data loop (over the rows): M p = eta r_p + A Theta h
        ws[unsafe_offset=P.dy + i] = dadd(dmul(eta, ws[unsafe_offset=P.rp + i]), _ipm_ax(P, ws, P.tn, i))
    _ipm_solve(P, ws, P.dy)
    var num = rr
    for i in range(P.m):  # native data loop (over the rows)
        num = dsub(num, dmul(ws[unsafe_offset=P.bt + i], ws[unsafe_offset=P.dy + i]))
    _ipm_aty(P, ws, P.dy, P.dx)
    for j in range(P.cols):  # native data loop (over the columns): x_p = Theta (A'p - h)
        var xp = dmul(ws[unsafe_offset=P.th + j], dsub(ws[unsafe_offset=P.dx + j], ws[unsafe_offset=P.h + j]))
        ws[unsafe_offset=P.dx + j] = xp
        num = dadd(num, dmul(ws[unsafe_offset=P.g2 + j], xp))
    var dtau = ddiv(num, den)
    for i in range(P.m):  # native data loop (over the rows)
        ws[unsafe_offset=P.dy + i] = dadd(ws[unsafe_offset=P.dy + i], dmul(ws[unsafe_offset=P.q + i], dtau))
    for j in range(P.cols):  # native data loop (over the columns)
        var kd = Int(kind[unsafe_offset=j])
        var dx = dadd(ws[unsafe_offset=P.dx + j], dmul(ws[unsafe_offset=P.xq + j], dtau))
        ws[unsafe_offset=P.dx + j] = dx
        if (kd & IPM_LOWER) != 0:
            var dv = dsub(dx, dmul(ws[unsafe_offset=P.lo + j], dtau))
            ws[unsafe_offset=P.dzl + j] = ddiv(dsub(ws[unsafe_offset=P.rcl + j], dmul(ws[unsafe_offset=P.zl + j], dv)), ws[unsafe_offset=P.v + j])
        if (kd & IPM_UPPER) != 0:
            var dwj = dsub(dmul(ws[unsafe_offset=P.hi + j], dtau), dx)
            ws[unsafe_offset=P.dzu + j] = ddiv(dsub(ws[unsafe_offset=P.rcu + j], dmul(ws[unsafe_offset=P.zu + j], dwj)), ws[unsafe_offset=P.w + j])
    return dtau


@always_inline
def _ipm_step(P: IpLayout, ws: PW, kind: PI, tau: D64, dtau: D64, kappa: D64, dkappa: D64, alpha0: D64) -> D64:
    """min(1, alpha0 times the largest step that keeps v, w, zl, zu, tau and kappa nonnegative)."""
    var a = D64_INF
    if dlt(dtau, D64_ZERO):
        a = dmin(a, ddiv(tau, dneg(dtau)))
    if dlt(dkappa, D64_ZERO):
        a = dmin(a, ddiv(kappa, dneg(dkappa)))
    for j in range(P.cols):  # native data loop (over the columns)
        var kd = Int(kind[unsafe_offset=j])
        if (kd & IPM_LOWER) != 0:
            var dv = dsub(ws[unsafe_offset=P.dx + j], dmul(ws[unsafe_offset=P.lo + j], dtau))
            if dlt(dv, D64_ZERO):
                a = dmin(a, ddiv(ws[unsafe_offset=P.v + j], dneg(dv)))
            var dz = ws[unsafe_offset=P.dzl + j]
            if dlt(dz, D64_ZERO):
                a = dmin(a, ddiv(ws[unsafe_offset=P.zl + j], dneg(dz)))
        if (kd & IPM_UPPER) != 0:
            var dwj = dsub(dmul(ws[unsafe_offset=P.hi + j], dtau), ws[unsafe_offset=P.dx + j])
            if dlt(dwj, D64_ZERO):
                a = dmin(a, ddiv(ws[unsafe_offset=P.w + j], dneg(dwj)))
            var dz = ws[unsafe_offset=P.dzu + j]
            if dlt(dz, D64_ZERO):
                a = dmin(a, ddiv(ws[unsafe_offset=P.zu + j], dneg(dz)))
    return dmin(D64_ONE, dmul(alpha0, a))


@always_inline
def _ipm_crossover(P: IpLayout, ws: PW, wi: PI, kind: PI, n: Int, mub: Int, meq: Int, cb: PW, aubb: PW, bubb: PW,
                   aeqb: PW, beqb: PW, lbb: PW, ubb: PW, xob: PW, db: PW, tol: D64, tolp: D64):
    """I6, the crossover: `xob` (the interior answer) becomes a vertex of the optimal face and `db` (the rows'
    marginals) that vertex's duals. The face is read from the last iterate (a variable whose bound's multiplier is
    larger than its distance to that bound stands at the bound); the dual simplex body
    (optimize/dual_simplex_body.mojo `ds_solve`, called, not copied) minimizes the same cost over the rows with
    those variables fixed, which is a face of the feasible set, so its optimal vertex is a vertex of the problem.
    Its basis is the problem's optimal basis when its reduced costs suit the caller's bounds (`ds_duals_suit`);
    when they do not (a face read wrongly, or a degenerate vertex whose face basis is not dual feasible), or the
    face has no point, the dual simplex method solves the problem with its own bounds, which ends at an optimal
    basis. `xob` and `db` are left as they are (the interior iterate) when neither ends."""
    var m = mub + meq
    var w2 = ws.unsafe_offset(_ipm_words(n, mub, meq))
    var wi2 = wi.unsafe_offset(n + mub)
    var L = _layout(m, n)
    var D = ds_layout_extra(L, n, m)
    var basis = wi2
    var pos = wi2.unsafe_offset(m)
    var flo = w2.unsafe_offset(opt_dual_simplex_scratch(n, mub, meq))
    var fhi = flo.unsafe_offset(n)
    ds_load(L, w2, n, mub, m, aubb, bubb, aeqb, beqb)
    for j in range(n):  # native data loop (over the variables)
        var lo = lbb[unsafe_offset=j]
        var hi = ubb[unsafe_offset=j]
        var kd = Int(kind[unsafe_offset=j])
        if kd != IPM_FIXED:
            if (kd & IPM_LOWER) != 0 and dgt(ws[unsafe_offset=P.zl + j], ws[unsafe_offset=P.v + j]):
                hi = lo
            elif (kd & IPM_UPPER) != 0 and dgt(ws[unsafe_offset=P.zu + j], ws[unsafe_offset=P.w + j]):
                lo = hi
        flo[unsafe_offset=j] = lo
        fhi[unsafe_offset=j] = hi
    var limit = 5000 + 50 * (n + m)
    var pivots = 0
    var st = ds_solve(L, D, w2, basis, pos, mub, cb, flo, fhi, tol, tolp, limit, pivots)
    # the face's vertex is feasible for the problem (the face is part of the feasible set); it is OPTIMAL for it, and
    # its basis the problem's optimal basis, exactly when that basis's reduced costs suit the caller's bounds
    var good = False
    if st == 0:
        good = ds_duals_suit(L, D, w2, basis, pos, mub, lbb, ubb, tol)
    if not good:
        st = ds_solve(L, D, w2, basis, pos, mub, cb, lbb, ubb, tol, tolp, limit, pivots)
        good = st == 0
        if good:
            _prices(L, w2, basis, 2)
    if good:
        ds_point(L, D, w2, pos, xob)
        # the marginals of the vertex: the optimal basis's prices (d fun / d b), consistent with x, as HiGHS reports
        # after its crossover (lane w747a: was the interior iterate y / tau beside a vertex x)
        for i in range(m):  # native data loop (over the constraint rows)
            db[unsafe_offset=i] = dcanon(w2[unsafe_offset=L.pi + i])


@always_inline
def opt_ipm_problem(bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW,
                    info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """Problem `bidx` of the batch (the plan words `pw` of the simplex operation; `pf` the three tolerance words,
    IF_*); writes x_out[bidx], dual_out[bidx] (marginals d fun / d b, scipy's sign, then the residuals and the
    bounds' blocks) and info[bidx]. `ws` / `wi` are this problem's own workspace slices."""
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var maxiter = Int(pw[unsafe_offset=SW_MAX_ITER])
    var tolp = pf[unsafe_offset=IF_PRIMAL]
    var told = pf[unsafe_offset=IF_DUAL]
    var tolg = pf[unsafe_offset=IF_GAP]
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
    var P = _ipm_layout(n, m, mub)
    var kind = wi
    # the columns: bounds, cost and I1's start
    var nc = 0
    var cnorm = D64_ZERO
    for j in range(P.cols):  # native data loop (over the columns)
        var lo = D64_ZERO
        var hi = D64_ZERO
        var cj = D64_ZERO
        var kd = IPM_LOWER
        if j < n:
            cj = cb[unsafe_offset=j]
            var lf = _finite(lbb[unsafe_offset=j])
            var uf = _finite(ubb[unsafe_offset=j])
            kd = 0
            if lf:
                kd = IPM_LOWER
                lo = lbb[unsafe_offset=j]
            if uf:
                kd = kd + IPM_UPPER
                hi = ubb[unsafe_offset=j]
            if lf and uf and not dlt(lo, hi):
                kd = IPM_FIXED
        var x = D64_ZERO
        var zl = D64_ZERO
        var zu = D64_ZERO
        if kd == IPM_LOWER:
            x = dadd(lo, D64_ONE)
            zl = D64_ONE
            nc += 1
        elif kd == IPM_UPPER:
            x = dsub(hi, D64_ONE)
            zu = D64_ONE
            nc += 1
        elif kd == IPM_LOWER + IPM_UPPER:
            var inside = dmin(D64_ONE, dmul(D64_HALF, dsub(hi, lo)))
            x = dadd(lo, inside)
            zl = ddiv(D64_ONE, inside)
            zu = ddiv(D64_ONE, dsub(hi, x))
            nc += 2
        if kd != IPM_FIXED:
            cnorm = dmax(cnorm, dabs(cj))
        ws[unsafe_offset=P.lo + j] = lo
        ws[unsafe_offset=P.hi + j] = hi
        ws[unsafe_offset=P.cc + j] = cj
        ws[unsafe_offset=P.x + j] = x
        ws[unsafe_offset=P.zl + j] = zl
        ws[unsafe_offset=P.zu + j] = zu
        ws[unsafe_offset=P.dzl + j] = D64_ZERO
        ws[unsafe_offset=P.dzu + j] = D64_ZERO
        kind[unsafe_offset=j] = Int32(kd)
    # the rows: the block, and b less the constant columns
    var bnorm = D64_ZERO
    for i in range(m):  # native data loop (over the constraint rows)
        var src = aeqb.unsafe_offset((i - mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
        var r = D64_ZERO
        if i < mub:
            src = aubb.unsafe_offset(i * n)
            r = bubb[unsafe_offset=i]
        else:
            r = beqb[unsafe_offset=i - mub]
        for j in range(n):  # native data loop (over row i, ascending)
            var a = src[unsafe_offset=j]
            ws[unsafe_offset=P.a + i * n + j] = a
            if Int(kind[unsafe_offset=j]) == IPM_FIXED:
                r = dsub(r, dmul(a, ws[unsafe_offset=P.lo + j]))
        ws[unsafe_offset=P.bt + i] = r
        ws[unsafe_offset=P.y + i] = D64_ZERO
        bnorm = dmax(bnorm, dabs(r))
    var tau = D64_ONE
    var kappa = D64_ONE
    var pairs = dfrom_int(nc + 1)
    var nit = 0
    var status = 0
    var rp0 = D64_ONE
    var rd0 = D64_ONE
    var rg0 = D64_ONE
    var mu0 = D64_ONE
    var pres = D64_ZERO
    var dres = D64_ZERO
    var gapn = D64_ZERO
    # I7: the least of each so far, and the iterations in a row that lowered none
    var least_p = D64_INF
    var least_d = D64_INF
    var least_g = D64_INF
    var least_mu = D64_INF
    var stalls = 0
    while True:  # native data loop (over the iterations, at most maxiter)
        # the residuals, the two objectives and mu
        var rpn = D64_ZERO
        var dobj = D64_ZERO
        for i in range(m):  # native data loop (over the rows)
            var r = dsub(dmul(ws[unsafe_offset=P.bt + i], tau), _ipm_ax(P, ws, P.x, i))
            ws[unsafe_offset=P.rp + i] = r
            rpn = dmax(rpn, dabs(r))
            dobj = dadd(dobj, dmul(ws[unsafe_offset=P.bt + i], ws[unsafe_offset=P.y + i]))
        var rdn = D64_ZERO
        var pobj = D64_ZERO
        var comp = dmul(tau, kappa)
        _ipm_aty(P, ws, P.y, P.rd)
        for j in range(P.cols):  # native data loop (over the columns)
            var kd = Int(kind[unsafe_offset=j])
            if kd == IPM_FIXED:
                ws[unsafe_offset=P.rd + j] = D64_ZERO
                continue
            var x = ws[unsafe_offset=P.x + j]
            var cj = ws[unsafe_offset=P.cc + j]
            var r = dsub(dmul(cj, tau), ws[unsafe_offset=P.rd + j])
            pobj = dadd(pobj, dmul(cj, x))
            if (kd & IPM_LOWER) != 0:
                var v = dsub(x, dmul(ws[unsafe_offset=P.lo + j], tau))
                ws[unsafe_offset=P.v + j] = v
                r = dsub(r, ws[unsafe_offset=P.zl + j])
                dobj = dadd(dobj, dmul(ws[unsafe_offset=P.lo + j], ws[unsafe_offset=P.zl + j]))
                comp = dadd(comp, dmul(v, ws[unsafe_offset=P.zl + j]))
            if (kd & IPM_UPPER) != 0:
                var w = dsub(dmul(ws[unsafe_offset=P.hi + j], tau), x)
                ws[unsafe_offset=P.w + j] = w
                r = dadd(r, ws[unsafe_offset=P.zu + j])
                dobj = dsub(dobj, dmul(ws[unsafe_offset=P.hi + j], ws[unsafe_offset=P.zu + j]))
                comp = dadd(comp, dmul(w, ws[unsafe_offset=P.zu + j]))
            ws[unsafe_offset=P.rd + j] = r
            rdn = dmax(rdn, dabs(r))
        var rg = dadd(kappa, dsub(pobj, dobj))
        var mu = ddiv(comp, pairs)
        if nit == 0:
            rp0 = dmax(D64_ONE, rpn)
            rd0 = dmax(D64_ONE, rdn)
            rg0 = dmax(D64_ONE, dabs(rg))
            mu0 = mu
        # I4, I5 and the limits
        pres = ddiv(rpn, dmul(tau, dadd(D64_ONE, bnorm)))
        dres = ddiv(rdn, dmul(tau, dadd(D64_ONE, cnorm)))
        gapn = ddiv(dabs(dsub(pobj, dobj)), dadd(tau, dmul(D64_HALF, dabs(dadd(pobj, dobj)))))
        if disnan(rg) or disnan(mu) or disnan(rpn) or disnan(rdn):
            status = LP_NUMERICAL
            break
        if dle(pres, tolp) and dle(dres, told) and dle(gapn, tolg):
            break
        var faded = (dlt(ddiv(rpn, rp0), tolg) and dlt(ddiv(rdn, rd0), tolg) and dlt(ddiv(dabs(rg), rg0), tolg)
                     and dlt(tau, dmul(tolg, dmax(D64_ONE, kappa))))
        if faded or (dlt(ddiv(mu, mu0), tolg) and dlt(tau, dmul(tolg, dmin(D64_ONE, kappa)))):
            status = LP_UNBOUNDED
            if dgt(dobj, tolg):
                status = LP_INFEASIBLE
            break
        if nit >= maxiter:
            status = LP_ITERATION_LIMIT
            break
        # I7: four compares an iteration
        var fell = dlt(rpn, least_p) or dlt(rdn, least_d) or dlt(dabs(rg), least_g) or dlt(mu, least_mu)
        stalls = 0 if fell else stalls + 1
        if stalls >= IPM_STALLS:
            status = LP_NUMERICAL
            break
        least_p = dmin(least_p, rpn)
        least_d = dmin(least_d, rdn)
        least_g = dmin(least_g, dabs(rg))
        least_mu = dmin(least_mu, mu)
        # Theta, the tau column (g, g2) and the tau equation's own term
        var den = ddiv(kappa, tau)
        for j in range(P.cols):  # native data loop (over the columns)
            var kd = Int(kind[unsafe_offset=j])
            var th = D64_ZERO
            var g = D64_ZERO
            var g2 = D64_ZERO
            if kd != IPM_FIXED:
                g = ws[unsafe_offset=P.cc + j]
                g2 = g
                var dd = D64_ZERO
                if (kd & IPM_LOWER) != 0:
                    var ratio = ddiv(ws[unsafe_offset=P.zl + j], ws[unsafe_offset=P.v + j])
                    var part = dmul(ratio, ws[unsafe_offset=P.lo + j])
                    dd = dadd(dd, ratio)
                    g = dsub(g, part)
                    g2 = dadd(g2, part)
                    den = dadd(den, dmul(part, ws[unsafe_offset=P.lo + j]))
                if (kd & IPM_UPPER) != 0:
                    var ratio = ddiv(ws[unsafe_offset=P.zu + j], ws[unsafe_offset=P.w + j])
                    var part = dmul(ratio, ws[unsafe_offset=P.hi + j])
                    dd = dadd(dd, ratio)
                    g = dsub(g, part)
                    g2 = dadd(g2, part)
                    den = dadd(den, dmul(part, ws[unsafe_offset=P.hi + j]))
                if kd == 0:
                    dd = IPM_FREE_REG
                th = ddiv(D64_ONE, dd)
            ws[unsafe_offset=P.th + j] = th
            ws[unsafe_offset=P.g + j] = g
            ws[unsafe_offset=P.g2 + j] = g2
            ws[unsafe_offset=P.tn + j] = dmul(th, g)
        # M q = b + A Theta g;  x_q = Theta (A'q - g);  the pivot b'q - g2'x_q + (the tau terms)
        for i in range(m):  # native data loop (over the rows)
            ws[unsafe_offset=P.q + i] = dadd(ws[unsafe_offset=P.bt + i], _ipm_ax(P, ws, P.tn, i))
        _ipm_factor(P, ws)
        _ipm_solve(P, ws, P.q)
        for i in range(m):  # native data loop (over the rows)
            den = dadd(den, dmul(ws[unsafe_offset=P.bt + i], ws[unsafe_offset=P.q + i]))
        _ipm_aty(P, ws, P.q, P.xq)
        for j in range(P.cols):  # native data loop (over the columns)
            var xq = dmul(ws[unsafe_offset=P.th + j], dsub(ws[unsafe_offset=P.xq + j], ws[unsafe_offset=P.g + j]))
            ws[unsafe_offset=P.xq + j] = xq
            den = dsub(den, dmul(ws[unsafe_offset=P.g2 + j], xq))
        # the predictor: the targets -v zl, -w zu, -tau kappa
        for j in range(P.cols):  # native data loop (over the columns)
            var kd = Int(kind[unsafe_offset=j])
            if (kd & IPM_LOWER) != 0:
                ws[unsafe_offset=P.rcl + j] = dneg(dmul(ws[unsafe_offset=P.v + j], ws[unsafe_offset=P.zl + j]))
            if (kd & IPM_UPPER) != 0:
                ws[unsafe_offset=P.rcu + j] = dneg(dmul(ws[unsafe_offset=P.w + j], ws[unsafe_offset=P.zu + j]))
        var rct = dneg(dmul(tau, kappa))
        var dtau = _ipm_direction(P, ws, kind, D64_ONE, rg, rct, tau, den)
        var dkappa = ddiv(dsub(rct, dmul(kappa, dtau)), tau)
        var alpha = _ipm_step(P, ws, kind, tau, dtau, kappa, dkappa, D64_ONE)
        # the corrector: gamma from the predictor's step, the targets less the predictor's products
        var rest = dsub(D64_ONE, alpha)
        var gamma = dmul(dmul(rest, rest), dmin(IPM_BETA1, rest))
        var eta = dsub(D64_ONE, gamma)
        var gmu = dmul(gamma, mu)
        for j in range(P.cols):  # native data loop (over the columns)
            var kd = Int(kind[unsafe_offset=j])
            if (kd & IPM_LOWER) != 0:
                var dv = dsub(ws[unsafe_offset=P.dx + j], dmul(ws[unsafe_offset=P.lo + j], dtau))
                ws[unsafe_offset=P.rcl + j] = dsub(dsub(gmu, dmul(ws[unsafe_offset=P.v + j], ws[unsafe_offset=P.zl + j])), dmul(dv, ws[unsafe_offset=P.dzl + j]))
            if (kd & IPM_UPPER) != 0:
                var dwj = dsub(dmul(ws[unsafe_offset=P.hi + j], dtau), ws[unsafe_offset=P.dx + j])
                ws[unsafe_offset=P.rcu + j] = dsub(dsub(gmu, dmul(ws[unsafe_offset=P.w + j], ws[unsafe_offset=P.zu + j])), dmul(dwj, ws[unsafe_offset=P.dzu + j]))
        rct = dsub(dsub(gmu, dmul(tau, kappa)), dmul(dtau, dkappa))
        dtau = _ipm_direction(P, ws, kind, eta, rg, rct, tau, den)
        dkappa = ddiv(dsub(rct, dmul(kappa, dtau)), tau)
        alpha = _ipm_step(P, ws, kind, tau, dtau, kappa, dkappa, IPM_ALPHA0)
        # the step
        for j in range(P.cols):  # native data loop (over the columns)
            ws[unsafe_offset=P.x + j] = dadd(ws[unsafe_offset=P.x + j], dmul(alpha, ws[unsafe_offset=P.dx + j]))
            ws[unsafe_offset=P.zl + j] = dadd(ws[unsafe_offset=P.zl + j], dmul(alpha, ws[unsafe_offset=P.dzl + j]))
            ws[unsafe_offset=P.zu + j] = dadd(ws[unsafe_offset=P.zu + j], dmul(alpha, ws[unsafe_offset=P.dzu + j]))
        for i in range(m):  # native data loop (over the rows)
            ws[unsafe_offset=P.y + i] = dadd(ws[unsafe_offset=P.y + i], dmul(alpha, ws[unsafe_offset=P.dy + i]))
        tau = dadd(tau, dmul(alpha, dtau))
        kappa = dadd(kappa, dmul(alpha, dkappa))
        nit += 1
    # x / tau (a constant column its value); the marginals y / tau (NaN unless solved)
    for j in range(n):  # native data loop (over the variables)
        if Int(kind[unsafe_offset=j]) == IPM_FIXED:
            xob[unsafe_offset=j] = dcanon(ws[unsafe_offset=P.lo + j])
        else:
            xob[unsafe_offset=j] = dcanon(ddiv(ws[unsafe_offset=P.x + j], tau))
    for i in range(m):  # native data loop (over the constraint rows)
        if status == 0:
            db[unsafe_offset=i] = dcanon(ddiv(ws[unsafe_offset=P.y + i], tau))
        else:
            db[unsafe_offset=i] = D64_NAN
    if status == 0 and not deq(pf[unsafe_offset=IF_CROSSOVER], D64_ZERO):
        _ipm_crossover(P, ws, wi, kind, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db, told, tolp)
    lp64_publish(status, nit, pres, dres, gapn, LP_SOLVER_IPM, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb,
                 xob, db, dual.unsafe_offset(Int(pw[unsafe_offset=SW_BATCH]) * 2 * m).unsafe_offset(bidx * 4 * n), ib)
