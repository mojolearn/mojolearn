# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the INTERIOR-POINT method of one linear program (lane w747, 2026-12-23: scipy.optimize.linprog's
method='highs-ipm' and the legacy word 'interior-point'; lane w996, 2026-12-28: written again IN STAGES, with the
normal equations formed from the rows' nonzeros, docs/plans/OPEN_WORK_0.9.2.md E3).

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

STAGES, as the dual simplex body's (optimize/dual_simplex_body.mojo's note): the method is a fixed sequence of
stages, a stage is `ip_count` independent cells (`ip_cell[S]`), and every decision (the stop, the step length) is
made by a cell and kept in the problem's state words. One thread looping over a stage's cells (a problem of a batch
in one device thread or one host task: `opt_ipm_problem`), the host's workers (`ip_go[S, True]`) and one device
launch a stage (optimize/lp_drive.mojo `drive_ipm_iterate`, one LARGE problem on many device threads) run the same statements
in the same fold order, so the words are the same.

NUMBERS. binary64 words (core/d64_words.mojo): the native double operation on the host, NVIDIA and AMD, the
correctly rounded integer arithmetic on Apple. A product of a fold is `dmul`, never fused; a step t - l x of the factor
or of a substitution is the one cell of cholesky/trsm_cell.mojo, in one rounding. HiGHS's tolerances (1e-7, 1e-7,
1e-8) are below what float32 can meet, so this method is float64.

FOLDS. A sum over the columns or the rows that many threads share (the objectives, the complementarity, the tau
equation's terms) is THE BLOCKED FOLD (optimize/simplex_body.mojo `lp_width`): a thread a chunk folds its terms
ascending from +0, then one thread folds the chunks' partial sums ascending. A sum one thread owns whole (a row of
A against a vector, a column of A against a vector, an entry of the normal matrix) is folded ascending. A greatest
or least element is exact.

THE FORM. A x = b over the n variables and one slack s >= 0 per inequality row; every column keeps its own bounds:
none (free), a lower one, an upper one, or both. NOTHING IS SPLIT AND NO ROW IS ADDED FOR A BOUND: a column with
lb = ub is a constant (its column goes to the right-hand side), a free column is kept as one column with the
proximal term below, a column with both bounds carries two complementarity pairs.

THE METHOD: MEHROTRA'S PREDICTOR-CORRECTOR ON THE HOMOGENEOUS SELF-DUAL EMBEDDING (Xu, Hung and Ye; Andersen and
Andersen, "The MOSEK interior point optimizer for linear programming", 2000, the method of scipy's legacy
'interior-point'), written here for bounded columns. With v = x - lb tau >= 0 and w = ub tau - x >= 0:
    A x - b tau = 0,    A'y + zl - zu - c tau = 0,    b'y + lb'zl - ub'zu - c'x - kappa = 0,
    v zl = mu,  w zu = mu,  tau kappa = mu.
One iteration: the residuals; Theta_j = 1 / (zl_j / v_j + zu_j / w_j); THE NORMAL EQUATIONS M = A Theta A' and
their Cholesky factor; the predictor (gamma = 0), the largest step alpha to the boundary, gamma =
(1 - alpha)^2 min(0.1, 1 - alpha), the corrector with the second-order terms (Andersen 8.13); ONE step length for
the primal and the dual side, 0.99995 of the largest (their beta_3). Three solves an iteration with one factor.

THE SPARSE NORMAL EQUATIONS (lane w996). Each row's NONZERO columns are listed once a problem, ascending (`nz`). A
row against a vector, and entry (i, k) of M = sum_j a_ij Theta_j a_kj, are folded over row i's nonzeros alone, in
their order (the row times Theta formed once an iteration, `ath`: every k reads it): a column where a_ij is 0 adds a
zero to a fold that began at +0, which changes no word, so the words are a dense fold's and the work is the row's
nonzeros (QuantileRegressor's program has 2 p + 2 of 2 p + 2 n). The factor is RIGHT-LOOKING, a column a step: the pivot's root, the column over it (a row a cell), then what the
column takes from every entry behind it (a row a cell, which a zero in the column passes over): each entry sees its
terms in ascending column order on the one substitution cell (cholesky/trsm_cell.mojo), the order of the
left-looking form (cholesky/chol_cell.mojo `chol_rest_d64`), so the factor's words are that form's. The two
substitutions are column by column too: forward the same terms in the same order as a row at a time; BACKWARD the
unknowns' terms are taken last column first (a row at a time took them ascending: bits change, on every column).

NO ORDERING AND NO RULE FOR A DENSE COLUMN. The rows are eliminated in the caller's order and M is kept whole (m x m):
a fill-reducing order, or a dense column of A taken out of M by a low-rank correction, saves words only where M is
stored by its pattern, which this body does not do. A dense column makes M dense and costs what the dense M costs; it
changes no word and no pivot rule. M is positive semidefinite by its form (Theta > 0); what rounding or dependent rows
do to that is I3.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  I1 the start (their "blind" start): tau = kappa = 1, y = 0; a column sits 1 inside its bound, or min(1, half its
     width) inside its lower one when it has both; zl = 1 / v, zu = 1 / w; a free column starts at 0.
  I2 a FREE column takes the proximal term rho |x - x_k|^2 / 2 about the current iterate, rho = 2^-27: Theta = 1 /
     rho. WHY 2^-27 (lane w747a): the step's error from rho grows like rho; the rounding error the solve adds for
     that column grows like u / rho (u = 2^-53); the two are equal at rho = sqrt(u) = 2^-26.5, and 2^-27 is the
     power of two beside it, so 1 / rho is exact. This is the primal regularization of Altman and Gondzio (1999) at
     its usual size, on the free columns only. A free column is NOT split into two nonnegative ones.
  I3 a DEPENDENT ROW is found by the factorization itself (the rank-revealing rule of PCx and LIPSOL): column j's
     pivot s = M_jj - sum_k L_jk^2 is taken as zero when it is not above (max(j, 126) + 2) u M_jj, and then its
     root is 2^200 and its column 0, which leaves that multiplier's step at zero. WHY THAT THRESHOLD (lane w747a):
     each of the j products and j subtractions is rounded within u of a number no larger than M_jj, so the computed
     s is within about (j + 2) u M_jj of the true one; the floor of 128 u keeps the first rows' band wide enough
     for the rounding already in M's own entries.
  I4 the stop (HiGHS's three tolerances, on x / tau, y / tau): |b tau - A x| / (tau (1 + |b|)) <=
     primal_feasibility_tolerance, |c tau - A'y - zl + zu| / (tau (1 + |c|)) <= dual_feasibility_tolerance and
     |c'x - dual objective| / (tau + |c'x + dual objective| / 2) <= ipm_optimality_tolerance (max norms).
  I5 infeasible or unbounded (the embedding's own certificate, Andersen 4.5): with t the optimality tolerance, the
     three residuals below t of their first values and tau < t max(1, kappa), or mu below t of its first value and
     tau < t min(1, kappa): status 2 when the dual objective b'y + lb'zl - ub'zu is above t, else status 3.
  I6 THE CROSSOVER (run_crossover, on by default as HiGHS's): the interior answer x / tau is moved to a VERTEX of
     the optimal face: the face is read from the last iterate (a variable stands at a bound when that bound's
     multiplier is larger than its distance to it), and the dual simplex body minimizes the same cost with those
     variables fixed. That vertex's basis is the problem's OPTIMAL basis exactly when its reduced costs suit the
     caller's bounds (`ds_duals_suit`); when they do not, the dual simplex method solves the problem itself. Either
     way the answer is a vertex and the marginals are THAT BASIS'S prices. With run_crossover False the answer is
     the interior iterate and the marginals are y / tau.
  I7 STAGNATION (lane w759): after IPM_STALLS iterations in a row in which neither residual, nor the gap's, nor mu
     fell below its least so far, the solve ends with status 4 (scipy's numerical difficulties), not at maxiter.
Iteration limit: status 1. A NaN iterate: status 4.
BITS: every answer of this method changes against lane w747a's (the blocked folds, the backward substitution's
order, the dual simplex body's pricing in the crossover), on every column together.

THE WORKSPACE. One problem's words: a UInt64 slice and an Int32 slice sized by `opt_ipm_scratch` /
`opt_ipm_iscratch`. No allocation, no launch, no Python.

SOURCES (public descriptions only; PROVENANCE.md): E. D. Andersen and K. D. Andersen, "The MOSEK interior point
optimizer for linear programming", in High Performance Optimization (2000); S. Mehrotra, "On the implementation of a
primal-dual interior point method", SIAM Journal on Optimization 2 (1992); A. Altman and J. Gondzio, "Regularized
symmetric indefinite systems in interior point methods", Optimization Methods and Software 11 (1999); G. H. Golub
and C. F. Van Loan, Matrix Computations (the right-looking Cholesky factorization).
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, dlt, dle, dgt, deq, dneg,
    dabs, dmin, dmax, dcanon, disnan, dfrom_int,
)
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from optimize.simplex_body import VI, VW, SxLayout, _layout_at, _finite, lp64_publish, lp_chunks, lp_slice, lp_width
from optimize.dual_simplex_body import (
    DsLayout, opt_dual_simplex_scratch, opt_dual_simplex_iscratch, ds_layout, ds_solve, ds_point_cell,
    ds_add_row, ds_duals_suit, ds_prices, ds_tolerances,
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

# ---- the state's Int32 words (P.ist + these)
comptime II_RUN = 0        # 1 while the iterations act
comptime II_STATUS = 1
comptime II_NIT = 2
comptime II_STALLS = 3
comptime II_MAXITER = 4
comptime II_SOUND = 5      # I3: the factor's current pivot is a real one
comptime II_LEN = 8
# ---- the state's float64 words (P.sc + these)
comptime IC_TAU = 0
comptime IC_KAPPA = 1
comptime IC_PAIRS = 2
comptime IC_RP0 = 3
comptime IC_RD0 = 4
comptime IC_RG0 = 5
comptime IC_MU0 = 6
comptime IC_PRES = 7
comptime IC_DRES = 8
comptime IC_GAPN = 9
comptime IC_LEAST_P = 10
comptime IC_LEAST_D = 11
comptime IC_LEAST_G = 12
comptime IC_LEAST_MU = 13
comptime IC_RG = 14
comptime IC_MU = 15
comptime IC_DEN = 16
comptime IC_RCT = 17
comptime IC_DTAU = 18
comptime IC_DKAPPA = 19
comptime IC_ALPHA = 20
comptime IC_ETA = 21
comptime IC_GMU = 22
comptime IC_CNORM = 23
comptime IC_BNORM = 24
comptime IC_TOLP = 25
comptime IC_TOLD = 26
comptime IC_TOLG = 27
comptime IC_ROOT = 28
comptime IC_LEN = 32
# ---- the partial sums' slots (each max(chunks of the columns, chunks of the rows) words)
comptime IR_ROW_SUM = 0    # the rows' terms `tr`
comptime IR_ROW_MAX = 1    # |rp|
comptime IR_A = 2          # the columns' terms ta, tb, tc
comptime IR_B = 3
comptime IR_C = 4
comptime IR_D = 5          # the columns' td: its greatest (the residual), or its least (the step)
comptime IR_SLOTS = 6

# ---- THE STAGES (`ip_cell[S]`); (count) and what `arg` is
comptime IP_BEGIN = 0       # (1) arg: maxiter. The start's scalars, from the setup's partial sums
comptime IP_SETUP_RED = 1   # (ch) the pairs' count, max |c|, max |b|
comptime IP_RES_ROW = 2     # (m) b tau - A x; the row's term of the dual objective
comptime IP_ATY = 3         # (cols) A' of a row vector; arg 0: y into rd, 1: q into xq, 2: dy into dx
comptime IP_RES_COL = 4     # (cols) v, w, the dual residual, the column's terms
comptime IP_RED = 5         # (ch) the chunks' partial sums; arg 0: the residuals', all of them; 1: IR_D alone, the least; 2: IR_A, IR_B, IR_ROW_SUM
comptime IP_TEST = 6        # (1) the residuals' norms, mu, I4, I5, I7, the limits
comptime IP_THETA = 7       # (cols) Theta, g, g2, the tau equation's term, the predictor's targets
comptime IP_DEN_T = 8       # (1) the tau equation's pivot takes the columns' terms
comptime IP_AX = 9          # (m) A against Theta times a column vector; arg 0: q = b + .., 1: dy = eta rp + ..
comptime IP_M = 10          # (m m) entry (i, k <= i) of A Theta A'
comptime IP_CH_PIVOT = 11   # (1) column arg's root (I3)
comptime IP_CH_COL = 12     # (m) the column over its root
comptime IP_CH_TRAIL = 13   # (m) what the column takes from row i behind it
comptime IP_FWD_PIV = 14    # (1) arg = which m + k: unknown k of L z = v (which 0: q, 1: dy)
comptime IP_FWD_UPD = 15    # (m) it leaves the rows below
comptime IP_BACK_PIV = 16   # (1) unknown k of L' x = z
comptime IP_BACK_UPD = 17   # (m) it leaves the rows above
comptime IP_ROW_TERM = 18   # (m) b_i times a row vector; arg 0: q, 1: dy
comptime IP_XQ = 19         # (cols) x_q = Theta (A'q - g); its term of the pivot
comptime IP_DEN_Q = 20      # (1) the pivot takes b'q and g2'x_q; the predictor's eta and tau target
comptime IP_DIR_H = 21      # (cols) h, Theta h, the column's term of the tau equation's right-hand side
comptime IP_DIR_X = 22      # (cols) x_p = Theta (A'p - h); its term
comptime IP_DIR_TAU = 23    # (1) dtau, dkappa
comptime IP_DIR_FIN = 24    # (cols + m) dx, dzl, dzu and the column's step ratio; a row's dy
comptime IP_STEP = 25       # (1) arg 0: the predictor's step, gamma, the corrector's eta and tau target; 1: the step
comptime IP_CORR = 26       # (cols) the corrector's targets
comptime IP_UPDATE = 27     # (cols + m) x, zl, zu; y
comptime IP_DIAG = 28       # (m) the diagonal of A Theta A' kept for I3 (before the factor writes over it)
comptime IP_FACE = 29       # (n) I6: the face's bounds and the cost into the crossover's solve words
comptime IP_OWN = 30        # (n) I6: the caller's own bounds there
comptime IP_CROSS_ROW = 31  # (m) I6: row i and its right-hand side into the crossover's rows
comptime IP_SCALE = 32      # (m) row i's nonzeros times Theta, side by side: every entry of A Theta A' in row i reads them

#: the columns a host worker takes of `ip_aty_block`: whole cache lines of float64 words. It decides which worker forms a
#: column, never what it computes
comptime IPM_BLOCK = 64


@always_inline
def _ipm_chunks(n: Int, mub: Int, m: Int) -> Int:
    return max(lp_chunks(n + mub), lp_chunks(m))


@always_inline
def _ipm_words(n: Int, mub: Int, meq: Int) -> Int:
    """The iteration's own UInt64 words: the rows' block and its nonzeros times Theta (m x n each), the normal matrix
    (m x m), eight row vectors, twenty-four column vectors (n + m_ub columns), the caller's bounds (2 n), the state's
    words and the partial sums."""
    var m = mub + meq
    return 2 * m * n + m * m + 8 * m + 24 * (n + mub) + 2 * n + IC_LEN + IR_SLOTS * _ipm_chunks(n, mub, m)


@always_inline
def _ipm_iwords(n: Int, mub: Int, meq: Int) -> Int:
    """The iteration's own Int32 words: each column's bounds, each row's nonzero columns (n a row) and their count,
    the state's words, a chunk's count."""
    var m = mub + meq
    return n + mub + m * n + m + II_LEN + _ipm_chunks(n, mub, m)


@always_inline
def opt_ipm_scratch(n: Int, mub: Int, meq: Int) -> Int:
    """UInt64 words of one problem: the iteration's, then the crossover's (the dual simplex body's)."""
    return _ipm_words(n, mub, meq) + opt_dual_simplex_scratch(n, mub, meq)


@always_inline
def opt_ipm_iscratch(n: Int, mub: Int, meq: Int) -> Int:
    """Int32 words of one problem: the iteration's, then the crossover's (the dual simplex body's)."""
    return _ipm_iwords(n, mub, meq) + opt_dual_simplex_iscratch(n, mub, meq)


@fieldwise_init
struct IpLayout(ImplicitlyCopyable, Movable):
    """One problem's sizes, the chunks of its folds and the offsets of its numbers (Int words only): float64 words in
    the UInt64 slice, then Int32 words in the Int32 slice."""
    var n: Int
    var m: Int
    var mub: Int
    var cols: Int
    var wc: Int    # the chunk of a fold over the columns, and its chunks
    var cc: Int
    var wr: Int    # over the rows
    var cr: Int
    var ch: Int    # the words of one slot of partial sums
    var a: Int
    var ath: Int   # row i's nonzeros times Theta: ath + i n + e (IP_SCALE)
    var mm: Int    # below the diagonal M, then its factor; above it the factor's columns again, each as a row (IP_CH_COL)
    var bt: Int
    var y: Int
    var dy: Int
    var q: Int
    var rp: Int
    var tr: Int    # a row's term of a shared sum
    var dg: Int    # the normal matrix's own diagonal (I3 reads it after the factor wrote over it)
    var b0: Int    # the caller's right-hand side (the crossover's)
    var lo: Int
    var hi: Int
    var cc0: Int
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
    var ta: Int    # a column's terms of shared sums
    var tb: Int
    var tc: Int
    var td: Int
    var ulo: Int   # the caller's bounds (n, n)
    var sc: Int
    var part: Int
    var ikind: Int
    var inz: Int   # row i's nonzero columns, ascending: inz + i n + e
    var inzc: Int
    var ist: Int
    var ipart: Int


@always_inline
def _ipm_layout(n: Int, m: Int, mub: Int) -> IpLayout:
    var c = n + mub
    var mm = 2 * m * n
    var bt = mm + m * m
    var lo = bt + 8 * m
    var ulo = lo + 24 * c
    var sc = ulo + 2 * n
    var inz = c
    var ist = inz + m * n + m
    return IpLayout(n, m, mub, c, lp_width(c), lp_chunks(c), lp_width(m), lp_chunks(m), _ipm_chunks(n, mub, m), 0, m * n,
                    mm, bt, bt + m, bt + 2 * m, bt + 3 * m, bt + 4 * m, bt + 5 * m, bt + 6 * m, bt + 7 * m, lo, lo + c,
                    lo + 2 * c, lo + 3 * c, lo + 4 * c, lo + 5 * c, lo + 6 * c, lo + 7 * c, lo + 8 * c, lo + 9 * c,
                    lo + 10 * c, lo + 11 * c, lo + 12 * c, lo + 13 * c, lo + 14 * c, lo + 15 * c, lo + 16 * c,
                    lo + 17 * c, lo + 18 * c, lo + 19 * c, lo + 20 * c, lo + 21 * c, lo + 22 * c, lo + 23 * c, ulo, sc,
                    sc + IC_LEN, 0, inz, inz + m * n, ist, ist + II_LEN)


@always_inline
def ip_count[S: Int](P: IpLayout) -> Int:
    """The cells of stage S."""
    comptime if (S == IP_BEGIN or S == IP_TEST or S == IP_DEN_T or S == IP_CH_PIVOT or S == IP_FWD_PIV
                 or S == IP_BACK_PIV or S == IP_DEN_Q or S == IP_DIR_TAU or S == IP_STEP):
        return 1
    elif S == IP_SETUP_RED or S == IP_RED:
        return P.ch
    elif S == IP_ATY or S == IP_RES_COL or S == IP_THETA or S == IP_XQ or S == IP_DIR_H or S == IP_DIR_X or S == IP_CORR:
        return P.cols
    elif S == IP_DIR_FIN or S == IP_UPDATE:
        return P.cols + P.m
    elif S == IP_M:
        return P.m * P.m
    elif S == IP_FACE or S == IP_OWN:
        return P.n
    else:
        return P.m


@always_inline
def ip_first[S: Int](P: IpLayout, arg: Int) -> Int:
    """The first cell of stage S that has work: the rows behind the factor's column, or behind the unknown just solved."""
    comptime if S == IP_CH_COL or S == IP_CH_TRAIL:
        return arg + 1
    elif S == IP_FWD_UPD:
        return _ip_unknown(P, arg) + 1
    else:
        return 0


@always_inline
def ip_end[S: Int](P: IpLayout, arg: Int) -> Int:
    """One past the last cell of stage S that has work: the back substitution's are the rows above its unknown."""
    comptime if S == IP_BACK_UPD:
        return _ip_unknown(P, arg)
    else:
        return ip_count[S](P)


@always_inline
def _ip_unknown(P: IpLayout, arg: Int) -> Int:
    """The unknown k of a substitution's arg = which m + k."""
    return arg if arg < P.m else arg - P.m


@always_inline
def ip_span[S: Int](P: IpLayout) -> Int:
    """About the words one cell of stage S reads (what a driver cuts a launch by, and the host's split)."""
    comptime if S == IP_ATY or S == IP_CH_TRAIL or S == IP_CROSS_ROW:
        return P.m + P.n
    elif S == IP_RES_ROW or S == IP_AX or S == IP_M or S == IP_SCALE:
        return P.n
    elif S == IP_SETUP_RED or S == IP_RED:
        return P.wc + P.wr
    elif S == IP_TEST or S == IP_DEN_T or S == IP_DEN_Q or S == IP_DIR_TAU or S == IP_STEP or S == IP_BEGIN:
        return P.ch
    else:
        return 8


@always_inline
def _ist(P: IpLayout, wi: VI, k: Int) -> Int:
    return Int(wi[P.ist + k])


@always_inline
def _iput(P: IpLayout, wi: VI, k: Int, v: Int):
    wi[P.ist + k] = Int32(v)


@always_inline
def _isc(P: IpLayout, ws: VW, k: Int) -> D64:
    return ws[P.sc + k]


@always_inline
def _iset(P: IpLayout, ws: VW, k: Int, v: D64):
    ws[P.sc + k] = v


@always_inline
def _ip_sum(P: IpLayout, ws: VW, slot: Int, count: Int) -> D64:
    """The partial sums of slot `slot`, ascending from +0 (the second level of THE BLOCKED FOLD)."""
    var acc = D64_ZERO
    for c in range(count):  # native data loop (over the chunks, ascending)
        acc = dadd(acc, ws[P.part + slot * P.ch + c])
    return acc


@always_inline
def _ip_row_times(P: IpLayout, ws: VW, wi: VI, xoff: Int, i: Int) -> D64:
    """Row i of A times the column vector at `xoff`: its nonzero columns ascending, then the row's slack."""
    var acc = D64_ZERO
    for e in range(Int(wi[P.inzc + i])):  # native data loop (over row i's nonzeros, ascending)
        var j = Int(wi[P.inz + i * P.n + e])
        acc = dadd(acc, dmul(ws[P.a + i * P.n + j], ws[xoff + j]))
    if i < P.mub:
        acc = dadd(acc, ws[xoff + P.n + i])
    return acc


@always_inline
def ip_load_column(P: IpLayout, ws: VW, wi: VI, j: Int, cb: VW, lbb: VW, ubb: VW):
    """Column j (a variable, or the slack of an inequality row): its bounds, its cost and I1's start."""
    var n = P.n
    var lo = D64_ZERO
    var hi = D64_ZERO
    var cj = D64_ZERO
    var kd = IPM_LOWER
    if j < n:
        cj = cb[j]
        var lf = _finite(lbb[j])
        var uf = _finite(ubb[j])
        kd = 0
        if lf:
            kd = IPM_LOWER
            lo = lbb[j]
        if uf:
            kd = kd + IPM_UPPER
            hi = ubb[j]
        if lf and uf and not dlt(lo, hi):
            kd = IPM_FIXED
        ws[P.ulo + j] = lbb[j]
        ws[P.ulo + n + j] = ubb[j]
    var x = D64_ZERO
    var zl = D64_ZERO
    var zu = D64_ZERO
    if kd == IPM_LOWER:
        x = dadd(lo, D64_ONE)
        zl = D64_ONE
    elif kd == IPM_UPPER:
        x = dsub(hi, D64_ONE)
        zu = D64_ONE
    elif kd == IPM_LOWER + IPM_UPPER:
        var inside = dmin(D64_ONE, dmul(D64_HALF, dsub(hi, lo)))
        x = dadd(lo, inside)
        zl = ddiv(D64_ONE, inside)
        zu = ddiv(D64_ONE, dsub(hi, x))
    ws[P.lo + j] = lo
    ws[P.hi + j] = hi
    ws[P.cc0 + j] = cj
    ws[P.x + j] = x
    ws[P.zl + j] = zl
    ws[P.zu + j] = zu
    ws[P.dzl + j] = D64_ZERO
    ws[P.dzu + j] = D64_ZERO
    wi[P.ikind + j] = Int32(kd)


@always_inline
def ip_load_row(P: IpLayout, ws: VW, wi: VI, i: Int, aubb: VW, bubb: VW, aeqb: VW, beqb: VW):
    """Row i (after every column's `ip_load_column`): the block's row, its nonzero columns, b less the constant
    columns, y = 0."""
    var n = P.n
    var src = aeqb.words_from((i - P.mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
    var r = D64_ZERO
    if i < P.mub:
        src = aubb.words_from(i * n)
        r = bubb[i]
    else:
        r = beqb[i - P.mub]
    ws[P.b0 + i] = r
    var count = 0
    for j in range(n):  # native data loop (over row i, ascending)
        var a = src[j]
        ws[P.a + i * n + j] = a
        if not deq(a, D64_ZERO):
            wi[P.inz + i * n + count] = Int32(j)
            count += 1
        if Int(wi[P.ikind + j]) == IPM_FIXED:
            r = dsub(r, dmul(a, ws[P.lo + j]))
    wi[P.inzc + i] = Int32(count)
    ws[P.bt + i] = r
    ws[P.y + i] = D64_ZERO


@always_inline
def ip_tolerances(P: IpLayout, ws: VW, tolp: D64, told: D64, tolg: D64):
    """The solve's three tolerances into the state's words (once per problem)."""
    _iset(P, ws, IC_TOLP, tolp)
    _iset(P, ws, IC_TOLD, told)
    _iset(P, ws, IC_TOLG, tolg)


@always_inline
def _ip_step_ratio(P: IpLayout, ws: VW, kd: Int, j: Int, dtau: D64) -> D64:
    """The largest step that keeps column j's v, w, zl and zu nonnegative (infinity: none bounds it)."""
    var a = D64_INF
    if (kd & IPM_LOWER) != 0:
        var dv = dsub(ws[P.dx + j], dmul(ws[P.lo + j], dtau))
        if dlt(dv, D64_ZERO):
            a = dmin(a, ddiv(ws[P.v + j], dneg(dv)))
        var dz = ws[P.dzl + j]
        if dlt(dz, D64_ZERO):
            a = dmin(a, ddiv(ws[P.zl + j], dneg(dz)))
    if (kd & IPM_UPPER) != 0:
        var dwj = dsub(dmul(ws[P.hi + j], dtau), ws[P.dx + j])
        if dlt(dwj, D64_ZERO):
            a = dmin(a, ddiv(ws[P.w + j], dneg(dwj)))
        var dz = ws[P.dzu + j]
        if dlt(dz, D64_ZERO):
            a = dmin(a, ddiv(ws[P.zu + j], dneg(dz)))
    return a


@always_inline
def _ip_idle[QUEUED: Bool](P: IpLayout, wi: VI) -> Bool:
    """Whether the run is over, for a cell of a launch the host queued before it could know (`QUEUED`). `ip_iterate`
    returns at the test that ends the run, so no cell it calls asks."""
    comptime if QUEUED:
        return _ist(P, wi, II_RUN) == 0
    else:
        return False


@always_inline
def _ip_aty_from(P: IpLayout, arg: Int) -> Int:
    """The row vector IP_ATY's `arg` names."""
    return P.y if arg == 0 else (P.q if arg == 1 else P.dy)


@always_inline
def _ip_aty_into(P: IpLayout, arg: Int) -> Int:
    """The column vector IP_ATY's `arg` names."""
    return P.rd if arg == 0 else (P.xq if arg == 1 else P.dx)


@always_inline
def ip_aty_block(P: IpLayout, ws: VW, arg: Int, lo: Int, hi: Int):
    """Columns lo to hi of IP_ATY, for a thread that owns them all: the words its cells write, each column's terms in the
    same ascending order from the same +0, but A is read a row at a time, in its own order (a cell reads one word of
    every row)."""
    var yoff = _ip_aty_from(P, arg)
    var dst = _ip_aty_into(P, arg)
    var top = min(hi, P.n)
    for j in range(lo, top):  # native data loop (over the variables)
        ws[dst + j] = D64_ZERO
    for i in range(P.m):  # native data loop (over the rows, ascending)
        var y = ws[yoff + i]
        if not deq(y, D64_ZERO):  # (a row whose word is 0 adds only zeros)
            ds_add_row(ws, dst, P.a + i * P.n, y, lo, top)
    for j in range(max(lo, P.n), hi):  # native data loop (over the slacks: a slack's column is its row's word)
        ws[dst + j] = ws[yoff + j - P.n]


@always_inline
def ip_cell[S: Int, QUEUED: Bool](P: IpLayout, L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int, t: Int):
    """Cell t of stage S (module note; the stages' list says what `arg` is). `QUEUED`: a device launch, which may have
    been queued behind the run's end (`_ip_idle`). `L`, `D`: the crossover's layouts, which the three stages of I6
    write."""
    var n = P.n
    var m = P.m
    comptime if S == IP_SETUP_RED:
        # the complementarity pairs, max |c| over the columns that are not constants, max |b|
        var pairs = 0
        var cmax = D64_ZERO
        for j in range(t * P.wc, min(P.cols, (t + 1) * P.wc)):  # native data loop (over one chunk of the columns)
            var kd = Int(wi[P.ikind + j])
            if kd == IPM_LOWER or kd == IPM_UPPER:
                pairs += 1
            elif kd == IPM_LOWER + IPM_UPPER:
                pairs += 2
            if kd != IPM_FIXED:
                cmax = dmax(cmax, dabs(ws[P.cc0 + j]))
        var bmax = D64_ZERO
        for i in range(t * P.wr, min(m, (t + 1) * P.wr)):  # native data loop (over one chunk of the rows)
            bmax = dmax(bmax, dabs(ws[P.bt + i]))
        wi[P.ipart + t] = Int32(pairs)
        ws[P.part + IR_A * P.ch + t] = cmax
        ws[P.part + IR_ROW_MAX * P.ch + t] = bmax
    elif S == IP_BEGIN:
        var pairs = 1
        var cmax = D64_ZERO
        var bmax = D64_ZERO
        for c in range(P.ch):  # native data loop (over the chunks)
            pairs += Int(wi[P.ipart + c])
            cmax = dmax(cmax, ws[P.part + IR_A * P.ch + c])
            bmax = dmax(bmax, ws[P.part + IR_ROW_MAX * P.ch + c])
        _iset(P, ws, IC_PAIRS, dfrom_int(pairs))
        _iset(P, ws, IC_CNORM, cmax)
        _iset(P, ws, IC_BNORM, bmax)
        _iset(P, ws, IC_TAU, D64_ONE)
        _iset(P, ws, IC_KAPPA, D64_ONE)
        _iset(P, ws, IC_RP0, D64_ONE)
        _iset(P, ws, IC_RD0, D64_ONE)
        _iset(P, ws, IC_RG0, D64_ONE)
        _iset(P, ws, IC_MU0, D64_ONE)
        _iset(P, ws, IC_PRES, D64_ZERO)
        _iset(P, ws, IC_DRES, D64_ZERO)
        _iset(P, ws, IC_GAPN, D64_ZERO)
        _iset(P, ws, IC_LEAST_P, D64_INF)
        _iset(P, ws, IC_LEAST_D, D64_INF)
        _iset(P, ws, IC_LEAST_G, D64_INF)
        _iset(P, ws, IC_LEAST_MU, D64_INF)
        _iput(P, wi, II_RUN, 1)
        _iput(P, wi, II_STATUS, 0)
        _iput(P, wi, II_NIT, 0)
        _iput(P, wi, II_STALLS, 0)
        _iput(P, wi, II_MAXITER, arg)
    elif S == IP_RES_ROW:
        if _ip_idle[QUEUED](P, wi):
            return
        ws[P.rp + t] = dsub(dmul(ws[P.bt + t], _isc(P, ws, IC_TAU)), _ip_row_times(P, ws, wi, P.x, t))
        ws[P.tr + t] = dmul(ws[P.bt + t], ws[P.y + t])
    elif S == IP_ATY:
        if _ip_idle[QUEUED](P, wi):
            return
        var yoff = _ip_aty_from(P, arg)
        var dst = _ip_aty_into(P, arg)
        if t >= n:
            ws[dst + t] = ws[yoff + t - n]  # a slack's column is its row's word
        else:
            var acc = D64_ZERO
            for i in range(m):  # native data loop (over the rows, ascending; one thread owns the sum)
                var y = ws[yoff + i]
                if not deq(y, D64_ZERO):  # (a row whose word is 0 adds only zeros)
                    acc = dadd(acc, dmul(ws[P.a + i * n + t], y))
            ws[dst + t] = acc
    elif S == IP_RES_COL:
        if _ip_idle[QUEUED](P, wi):
            return
        var kd = Int(wi[P.ikind + t])
        var pobj = D64_ZERO
        var dobj = D64_ZERO
        var comp = D64_ZERO
        var r = D64_ZERO
        if kd != IPM_FIXED:
            var tau = _isc(P, ws, IC_TAU)
            var x = ws[P.x + t]
            var cj = ws[P.cc0 + t]
            r = dsub(dmul(cj, tau), ws[P.rd + t])
            pobj = dmul(cj, x)
            if (kd & IPM_LOWER) != 0:
                var v = dsub(x, dmul(ws[P.lo + t], tau))
                ws[P.v + t] = v
                r = dsub(r, ws[P.zl + t])
                dobj = dmul(ws[P.lo + t], ws[P.zl + t])
                comp = dmul(v, ws[P.zl + t])
            if (kd & IPM_UPPER) != 0:
                var w = dsub(dmul(ws[P.hi + t], tau), x)
                ws[P.w + t] = w
                r = dadd(r, ws[P.zu + t])
                dobj = dsub(dobj, dmul(ws[P.hi + t], ws[P.zu + t]))
                comp = dadd(comp, dmul(w, ws[P.zu + t]))
        ws[P.rd + t] = r
        ws[P.ta + t] = pobj
        ws[P.tb + t] = dobj
        ws[P.tc + t] = comp
        ws[P.td + t] = dabs(r)
    elif S == IP_RED:
        if _ip_idle[QUEUED](P, wi):
            return
        # (`arg` read once a chunk, and each place folds the slots its next stage reads and no other)
        var c0 = t * P.wc
        var c1 = min(P.cols, (t + 1) * P.wc)
        if arg == 1:
            var least = D64_INF
            for j in range(c0, c1):  # native data loop (over one chunk of the columns)
                least = dmin(least, ws[P.td + j])
            ws[P.part + IR_D * P.ch + t] = least
            return
        var sa = D64_ZERO
        var sb = D64_ZERO
        for j in range(c0, c1):  # native data loop (over one chunk of the columns, ascending)
            sa = dadd(sa, ws[P.ta + j])
            sb = dadd(sb, ws[P.tb + j])
        var sr = D64_ZERO
        for i in range(t * P.wr, min(m, (t + 1) * P.wr)):  # native data loop (over one chunk of the rows, ascending)
            sr = dadd(sr, ws[P.tr + i])
        ws[P.part + IR_A * P.ch + t] = sa
        ws[P.part + IR_B * P.ch + t] = sb
        ws[P.part + IR_ROW_SUM * P.ch + t] = sr
        if arg != 0:
            return
        var sc = D64_ZERO
        var most = D64_ZERO
        for j in range(c0, c1):  # native data loop (over one chunk of the columns, ascending)
            sc = dadd(sc, ws[P.tc + j])
            most = dmax(most, ws[P.td + j])
        var rmax = D64_ZERO
        for i in range(t * P.wr, min(m, (t + 1) * P.wr)):  # native data loop (over one chunk of the rows)
            rmax = dmax(rmax, dabs(ws[P.rp + i]))
        ws[P.part + IR_C * P.ch + t] = sc
        ws[P.part + IR_D * P.ch + t] = most
        ws[P.part + IR_ROW_MAX * P.ch + t] = rmax
    elif S == IP_TEST:
        if _ip_idle[QUEUED](P, wi):
            return
        var tau = _isc(P, ws, IC_TAU)
        var kappa = _isc(P, ws, IC_KAPPA)
        var tolg = _isc(P, ws, IC_TOLG)
        var rpn = D64_ZERO
        var rdn = D64_ZERO
        for c in range(P.ch):  # native data loop (over the chunks: a greatest element is exact)
            rpn = dmax(rpn, ws[P.part + IR_ROW_MAX * P.ch + c])
            rdn = dmax(rdn, ws[P.part + IR_D * P.ch + c])
        var pobj = _ip_sum(P, ws, IR_A, P.cc)
        var dobj = dadd(_ip_sum(P, ws, IR_ROW_SUM, P.cr), _ip_sum(P, ws, IR_B, P.cc))
        var comp = dadd(dmul(tau, kappa), _ip_sum(P, ws, IR_C, P.cc))
        var rg = dadd(kappa, dsub(pobj, dobj))
        var mu = ddiv(comp, _isc(P, ws, IC_PAIRS))
        var nit = _ist(P, wi, II_NIT)
        if nit == 0:
            _iset(P, ws, IC_RP0, dmax(D64_ONE, rpn))
            _iset(P, ws, IC_RD0, dmax(D64_ONE, rdn))
            _iset(P, ws, IC_RG0, dmax(D64_ONE, dabs(rg)))
            _iset(P, ws, IC_MU0, mu)
        # I4, I5 and the limits
        var pres = ddiv(rpn, dmul(tau, dadd(D64_ONE, _isc(P, ws, IC_BNORM))))
        var dres = ddiv(rdn, dmul(tau, dadd(D64_ONE, _isc(P, ws, IC_CNORM))))
        var gapn = ddiv(dabs(dsub(pobj, dobj)), dadd(tau, dmul(D64_HALF, dabs(dadd(pobj, dobj)))))
        _iset(P, ws, IC_PRES, pres)
        _iset(P, ws, IC_DRES, dres)
        _iset(P, ws, IC_GAPN, gapn)
        _iset(P, ws, IC_RG, rg)
        _iset(P, ws, IC_MU, mu)
        var ended = -1
        if disnan(rg) or disnan(mu) or disnan(rpn) or disnan(rdn):
            ended = LP_NUMERICAL
        elif dle(pres, _isc(P, ws, IC_TOLP)) and dle(dres, _isc(P, ws, IC_TOLD)) and dle(gapn, tolg):
            ended = 0
        else:
            var faded = (dlt(ddiv(rpn, _isc(P, ws, IC_RP0)), tolg) and dlt(ddiv(rdn, _isc(P, ws, IC_RD0)), tolg)
                         and dlt(ddiv(dabs(rg), _isc(P, ws, IC_RG0)), tolg)
                         and dlt(tau, dmul(tolg, dmax(D64_ONE, kappa))))
            if faded or (dlt(ddiv(mu, _isc(P, ws, IC_MU0)), tolg) and dlt(tau, dmul(tolg, dmin(D64_ONE, kappa)))):
                ended = LP_UNBOUNDED
                if dgt(dobj, tolg):
                    ended = LP_INFEASIBLE
            elif nit >= _ist(P, wi, II_MAXITER):
                ended = LP_ITERATION_LIMIT
            else:
                # I7: four compares an iteration
                var fell = (dlt(rpn, _isc(P, ws, IC_LEAST_P)) or dlt(rdn, _isc(P, ws, IC_LEAST_D))
                            or dlt(dabs(rg), _isc(P, ws, IC_LEAST_G)) or dlt(mu, _isc(P, ws, IC_LEAST_MU)))
                var stalls = 0 if fell else _ist(P, wi, II_STALLS) + 1
                _iput(P, wi, II_STALLS, stalls)
                if stalls >= IPM_STALLS:
                    ended = LP_NUMERICAL
        if ended >= 0:
            _iput(P, wi, II_STATUS, ended)
            _iput(P, wi, II_RUN, 0)
            return
        _iset(P, ws, IC_LEAST_P, dmin(_isc(P, ws, IC_LEAST_P), rpn))
        _iset(P, ws, IC_LEAST_D, dmin(_isc(P, ws, IC_LEAST_D), rdn))
        _iset(P, ws, IC_LEAST_G, dmin(_isc(P, ws, IC_LEAST_G), dabs(rg)))
        _iset(P, ws, IC_LEAST_MU, dmin(_isc(P, ws, IC_LEAST_MU), mu))
        _iset(P, ws, IC_DEN, ddiv(kappa, tau))  # the tau equation's own term
    elif S == IP_THETA:
        if _ip_idle[QUEUED](P, wi):
            return
        # Theta, the tau column (g, g2), the column's term of the tau equation's pivot, the predictor's targets
        var kd = Int(wi[P.ikind + t])
        var th = D64_ZERO
        var g = D64_ZERO
        var g2 = D64_ZERO
        var term = D64_ZERO
        if kd != IPM_FIXED:
            g = ws[P.cc0 + t]
            g2 = g
            var dd = D64_ZERO
            if (kd & IPM_LOWER) != 0:
                var ratio = ddiv(ws[P.zl + t], ws[P.v + t])
                var part = dmul(ratio, ws[P.lo + t])
                dd = dadd(dd, ratio)
                g = dsub(g, part)
                g2 = dadd(g2, part)
                term = dmul(part, ws[P.lo + t])
                ws[P.rcl + t] = dneg(dmul(ws[P.v + t], ws[P.zl + t]))
            if (kd & IPM_UPPER) != 0:
                var ratio = ddiv(ws[P.zu + t], ws[P.w + t])
                var part = dmul(ratio, ws[P.hi + t])
                dd = dadd(dd, ratio)
                g = dsub(g, part)
                g2 = dadd(g2, part)
                term = dadd(term, dmul(part, ws[P.hi + t]))
                ws[P.rcu + t] = dneg(dmul(ws[P.w + t], ws[P.zu + t]))
            if kd == 0:
                dd = IPM_FREE_REG
            th = ddiv(D64_ONE, dd)
        ws[P.th + t] = th
        ws[P.g + t] = g
        ws[P.g2 + t] = g2
        ws[P.tn + t] = dmul(th, g)
        ws[P.ta + t] = term
    elif S == IP_DEN_T:
        if _ip_idle[QUEUED](P, wi):
            return
        _iset(P, ws, IC_DEN, dadd(_isc(P, ws, IC_DEN), _ip_sum(P, ws, IR_A, P.cc)))
    elif S == IP_AX:
        if _ip_idle[QUEUED](P, wi):
            return
        var along = _ip_row_times(P, ws, wi, P.tn, t)
        if arg == 0:
            ws[P.q + t] = dadd(ws[P.bt + t], along)  # M q = b + A Theta g
        else:
            ws[P.dy + t] = dadd(dmul(_isc(P, ws, IC_ETA), ws[P.rp + t]), along)  # M p = eta r_p + A Theta h
    elif S == IP_M:
        if _ip_idle[QUEUED](P, wi):
            return
        var i = t // m
        var k = t - i * m
        if k > i:
            return
        var acc = D64_ZERO
        for e in range(Int(wi[P.inzc + i])):  # native data loop (over row i's nonzeros, ascending)
            var j = Int(wi[P.inz + i * n + e])
            acc = dadd(acc, dmul(ws[P.ath + i * n + e], ws[P.a + k * n + j]))
        if i == k and i < P.mub:
            acc = dadd(acc, ws[P.th + n + i])  # a slack adds its Theta to its row's diagonal
        ws[P.mm + t] = acc
    elif S == IP_SCALE:
        if _ip_idle[QUEUED](P, wi):
            return
        for e in range(Int(wi[P.inzc + t])):  # native data loop (over row t's nonzeros)
            var j = Int(wi[P.inz + t * n + e])
            ws[P.ath + t * n + e] = dmul(ws[P.a + t * n + j], ws[P.th + j])
    elif S == IP_DIAG:
        if _ip_idle[QUEUED](P, wi):
            return
        ws[P.dg + t] = ws[P.mm + t * m + t]
    elif S == IP_CH_PIVOT:
        if _ip_idle[QUEUED](P, wi):
            return
        var s = ws[P.mm + arg * m + arg]
        var band = arg + 2  # I3: the rounding band of this pivot, in unit roundoffs, at least 128
        if band < 128:
            band = 128
        var sound = dgt(s, dmul(dmul(dfrom_int(band), IPM_UNIT), ws[P.dg + arg]))
        var root = IPM_BIG_ROOT
        if sound:
            root = dsqrt(s)
        ws[P.mm + arg * m + arg] = root
        _iput(P, wi, II_SOUND, 1 if sound else 0)
    elif S == IP_CH_COL:
        if _ip_idle[QUEUED](P, wi):
            return
        var l = D64_ZERO
        if _ist(P, wi, II_SOUND) != 0:
            l = trsm_pivot_d64(ws[P.mm + t * m + arg], ws[P.mm + arg * m + arg])
        ws[P.mm + t * m + arg] = l
        ws[P.mm + arg * m + t] = l  # the column again as row `arg` above the diagonal: its readers take it in memory's order
    elif S == IP_CH_TRAIL:
        if _ip_idle[QUEUED](P, wi):
            return
        var l = ws[P.mm + t * m + arg]
        if deq(l, D64_ZERO):
            return  # (a zero in the column takes nothing from the row)
        for k in range(arg + 1, t + 1):  # native data loop (over row t's entries behind the column)
            ws[P.mm + t * m + k] = trsm_term_d64(l, ws[P.mm + arg * m + k], ws[P.mm + t * m + k])
    elif S == IP_FWD_PIV or S == IP_BACK_PIV:
        if _ip_idle[QUEUED](P, wi):
            return
        var k = _ip_unknown(P, arg)
        var voff = P.q if arg < m else P.dy
        ws[voff + k] = trsm_pivot_d64(ws[voff + k], ws[P.mm + k * m + k])
    elif S == IP_FWD_UPD or S == IP_BACK_UPD:
        if _ip_idle[QUEUED](P, wi):
            return
        # row k of the block: below the diagonal the factor's row k (backward), above it its column k (forward)
        var k = _ip_unknown(P, arg)
        var voff = P.q if arg < m else P.dy
        ws[voff + t] = trsm_term_d64(ws[P.mm + k * m + t], ws[voff + k], ws[voff + t])
    elif S == IP_ROW_TERM:
        if _ip_idle[QUEUED](P, wi):
            return
        var voff = P.q if arg == 0 else P.dy
        ws[P.tr + t] = dmul(ws[P.bt + t], ws[voff + t])
    elif S == IP_XQ:
        if _ip_idle[QUEUED](P, wi):
            return
        var xq = dmul(ws[P.th + t], dsub(ws[P.xq + t], ws[P.g + t]))
        ws[P.xq + t] = xq
        ws[P.ta + t] = dmul(ws[P.g2 + t], xq)
    elif S == IP_DEN_Q:
        if _ip_idle[QUEUED](P, wi):
            return
        # the pivot b'q - g2'x_q + (the tau terms); then the predictor: the residuals whole, the target -tau kappa
        _iset(P, ws, IC_DEN, dsub(dadd(_isc(P, ws, IC_DEN), _ip_sum(P, ws, IR_ROW_SUM, P.cr)), _ip_sum(P, ws, IR_A, P.cc)))
        _iset(P, ws, IC_ETA, D64_ONE)
        _iset(P, ws, IC_RCT, dneg(dmul(_isc(P, ws, IC_TAU), _isc(P, ws, IC_KAPPA))))
    elif S == IP_DIR_H:
        if _ip_idle[QUEUED](P, wi):
            return
        var kd = Int(wi[P.ikind + t])
        var h = dmul(_isc(P, ws, IC_ETA), ws[P.rd + t])
        var term = D64_ZERO
        if (kd & IPM_LOWER) != 0:
            var u = ddiv(ws[P.rcl + t], ws[P.v + t])
            h = dsub(h, u)
            term = dneg(dmul(ws[P.lo + t], u))
        if (kd & IPM_UPPER) != 0:
            var u = ddiv(ws[P.rcu + t], ws[P.w + t])
            h = dadd(h, u)
            term = dadd(term, dmul(ws[P.hi + t], u))
        ws[P.h + t] = h
        ws[P.tn + t] = dmul(ws[P.th + t], h)
        ws[P.ta + t] = term
    elif S == IP_DIR_X:
        if _ip_idle[QUEUED](P, wi):
            return
        var xp = dmul(ws[P.th + t], dsub(ws[P.dx + t], ws[P.h + t]))  # x_p = Theta (A'p - h)
        ws[P.dx + t] = xp
        ws[P.tb + t] = dmul(ws[P.g2 + t], xp)
    elif S == IP_DIR_TAU:
        if _ip_idle[QUEUED](P, wi):
            return
        var tau = _isc(P, ws, IC_TAU)
        var rct = _isc(P, ws, IC_RCT)
        var rr = dadd(dadd(dmul(_isc(P, ws, IC_ETA), _isc(P, ws, IC_RG)), ddiv(rct, tau)), _ip_sum(P, ws, IR_A, P.cc))
        var num = dadd(dsub(rr, _ip_sum(P, ws, IR_ROW_SUM, P.cr)), _ip_sum(P, ws, IR_B, P.cc))
        var dtau = ddiv(num, _isc(P, ws, IC_DEN))
        _iset(P, ws, IC_DTAU, dtau)
        _iset(P, ws, IC_DKAPPA, ddiv(dsub(rct, dmul(_isc(P, ws, IC_KAPPA), dtau)), tau))
    elif S == IP_DIR_FIN:
        if _ip_idle[QUEUED](P, wi):
            return
        var dtau = _isc(P, ws, IC_DTAU)
        if t >= P.cols:
            var i = t - P.cols
            ws[P.dy + i] = dadd(ws[P.dy + i], dmul(ws[P.q + i], dtau))
        else:
            var kd = Int(wi[P.ikind + t])
            var dx = dadd(ws[P.dx + t], dmul(ws[P.xq + t], dtau))
            ws[P.dx + t] = dx
            if (kd & IPM_LOWER) != 0:
                var dv = dsub(dx, dmul(ws[P.lo + t], dtau))
                ws[P.dzl + t] = ddiv(dsub(ws[P.rcl + t], dmul(ws[P.zl + t], dv)), ws[P.v + t])
            if (kd & IPM_UPPER) != 0:
                var dwj = dsub(dmul(ws[P.hi + t], dtau), dx)
                ws[P.dzu + t] = ddiv(dsub(ws[P.rcu + t], dmul(ws[P.zu + t], dwj)), ws[P.w + t])
            ws[P.td + t] = _ip_step_ratio(P, ws, kd, t, dtau)
    elif S == IP_STEP:
        if _ip_idle[QUEUED](P, wi):
            return
        # min(1, alpha0 times the largest step that keeps v, w, zl, zu, tau and kappa nonnegative)
        var tau = _isc(P, ws, IC_TAU)
        var kappa = _isc(P, ws, IC_KAPPA)
        var dtau = _isc(P, ws, IC_DTAU)
        var dkappa = _isc(P, ws, IC_DKAPPA)
        var a = D64_INF
        if dlt(dtau, D64_ZERO):
            a = dmin(a, ddiv(tau, dneg(dtau)))
        if dlt(dkappa, D64_ZERO):
            a = dmin(a, ddiv(kappa, dneg(dkappa)))
        for c in range(P.cc):  # native data loop (over the chunks: a least element is exact)
            a = dmin(a, ws[P.part + IR_D * P.ch + c])
        if arg == 0:
            var alpha = dmin(D64_ONE, dmul(D64_ONE, a))
            # the corrector: gamma from the predictor's step, the targets less the predictor's products
            var rest = dsub(D64_ONE, alpha)
            var gamma = dmul(dmul(rest, rest), dmin(IPM_BETA1, rest))
            var eta = dsub(D64_ONE, gamma)
            var gmu = dmul(gamma, _isc(P, ws, IC_MU))
            _iset(P, ws, IC_ETA, eta)
            _iset(P, ws, IC_GMU, gmu)
            _iset(P, ws, IC_RCT, dsub(dsub(gmu, dmul(tau, kappa)), dmul(dtau, dkappa)))
        else:
            var alpha = dmin(D64_ONE, dmul(IPM_ALPHA0, a))
            _iset(P, ws, IC_ALPHA, alpha)
            _iset(P, ws, IC_TAU, dadd(tau, dmul(alpha, dtau)))
            _iset(P, ws, IC_KAPPA, dadd(kappa, dmul(alpha, dkappa)))
            _iput(P, wi, II_NIT, _ist(P, wi, II_NIT) + 1)
    elif S == IP_CORR:
        if _ip_idle[QUEUED](P, wi):
            return
        var kd = Int(wi[P.ikind + t])
        var dtau = _isc(P, ws, IC_DTAU)
        var gmu = _isc(P, ws, IC_GMU)
        if (kd & IPM_LOWER) != 0:
            var dv = dsub(ws[P.dx + t], dmul(ws[P.lo + t], dtau))
            ws[P.rcl + t] = dsub(dsub(gmu, dmul(ws[P.v + t], ws[P.zl + t])), dmul(dv, ws[P.dzl + t]))
        if (kd & IPM_UPPER) != 0:
            var dwj = dsub(dmul(ws[P.hi + t], dtau), ws[P.dx + t])
            ws[P.rcu + t] = dsub(dsub(gmu, dmul(ws[P.w + t], ws[P.zu + t])), dmul(dwj, ws[P.dzu + t]))
    elif S == IP_UPDATE:
        if _ip_idle[QUEUED](P, wi):
            return
        var alpha = _isc(P, ws, IC_ALPHA)
        if t >= P.cols:
            var i = t - P.cols
            ws[P.y + i] = dadd(ws[P.y + i], dmul(alpha, ws[P.dy + i]))
        else:
            ws[P.x + t] = dadd(ws[P.x + t], dmul(alpha, ws[P.dx + t]))
            ws[P.zl + t] = dadd(ws[P.zl + t], dmul(alpha, ws[P.dzl + t]))
            ws[P.zu + t] = dadd(ws[P.zu + t], dmul(alpha, ws[P.dzu + t]))
    elif S == IP_FACE or S == IP_OWN:
        # I6: variable t's bounds for the crossover's solve: the caller's, or (the face) a variable whose bound's
        # multiplier is larger than its distance to that bound stands at the bound
        var lo = ws[P.ulo + t]
        var hi = ws[P.ulo + n + t]
        comptime if S == IP_FACE:
            var kd = Int(wi[P.ikind + t])
            if kd != IPM_FIXED:
                if (kd & IPM_LOWER) != 0 and dgt(ws[P.zl + t], ws[P.v + t]):
                    hi = lo
                elif (kd & IPM_UPPER) != 0 and dgt(ws[P.zu + t], ws[P.w + t]):
                    lo = hi
            ws[D.cc0 + t] = ws[P.cc0 + t]
        ws[D.clo + t] = lo
        ws[D.chi + t] = hi
    else:
        # IP_CROSS_ROW: row t of the block and the caller's right-hand side into the crossover's rows
        for j in range(n):  # native data loop (over row t)
            ws[L.s + t * n + j] = ws[P.a + t * n + j]
        ws[L.rhs + t] = ws[P.b0 + t]


@always_inline
def ip_go[S: Int, PAR: Bool](P: IpLayout, L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int):
    """Stage S: its cells that have work, one after another, or (`PAR`: on the host, one large problem) across the host's
    workers. A' of a row vector runs by blocks of columns (`ip_aty_block`: the cells' words)."""
    var first = ip_first[S](P, arg)
    var count = ip_end[S](P, arg) - first
    comptime if PAR:
        from core.host_parallel import host_parallelize

        comptime if S == IP_ATY:
            def block(t: Int) {imm P, imm ws, imm arg}:
                ip_aty_block(P, ws, arg, t * IPM_BLOCK, min(P.cols, (t + 1) * IPM_BLOCK))

            host_parallelize(block, (count + IPM_BLOCK - 1) // IPM_BLOCK, count * ip_span[S](P))
        else:
            def unit(t: Int) {imm P, imm L, imm D, imm ws, imm wi, imm arg, imm first}:
                ip_cell[S, False](P, L, D, ws, wi, arg, first + t)

            host_parallelize(unit, count, count * ip_span[S](P))
    elif S == IP_ATY:
        ip_aty_block(P, ws, arg, 0, count)
    else:
        for t in range(first, first + count):  # native data loop (over the cells of one stage)
            ip_cell[S, False](P, L, D, ws, wi, arg, t)


@always_inline
def _ip_solve[PAR: Bool](P: IpLayout, L: SxLayout, D: DsLayout, ws: VW, wi: VI, which: Int):
    """In place: the row vector `which` (0: q, 1: dy) becomes (L L')^-1 of it, L the factor: column by column, each
    step and pivot the one substitution cell (cholesky/trsm_cell.mojo)."""
    var m = P.m
    for k in range(m):  # native data loop (forward, a column at a time)
        ip_go[IP_FWD_PIV, PAR](P, L, D, ws, wi, which * m + k)
        ip_go[IP_FWD_UPD, PAR](P, L, D, ws, wi, which * m + k)
    for back in range(m):  # native data loop (backward, the last column first)
        ip_go[IP_BACK_PIV, PAR](P, L, D, ws, wi, which * m + m - 1 - back)
        ip_go[IP_BACK_UPD, PAR](P, L, D, ws, wi, which * m + m - 1 - back)


@always_inline
def _ip_direction[PAR: Bool](P: IpLayout, L: SxLayout, D: DsLayout, ws: VW, wi: VI):
    """The Newton direction for the complementarity targets in `rcl` / `rcu` and the state's tau target, with the
    residuals scaled by the state's eta: dx, dy, dzl, dzu, dtau and dkappa, and each column's step ratio."""
    ip_go[IP_DIR_H, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_AX, PAR](P, L, D, ws, wi, 1)
    _ip_solve[PAR](P, L, D, ws, wi, 1)
    ip_go[IP_ROW_TERM, PAR](P, L, D, ws, wi, 1)
    ip_go[IP_ATY, PAR](P, L, D, ws, wi, 2)
    ip_go[IP_DIR_X, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_RED, PAR](P, L, D, ws, wi, 2)
    ip_go[IP_DIR_TAU, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_DIR_FIN, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_RED, PAR](P, L, D, ws, wi, 1)


@always_inline
def ip_iterate[PAR: Bool](P: IpLayout, L: SxLayout, D: DsLayout, ws: VW, wi: VI):
    """One iteration: the residuals and the test (which may end the run), then the step. optimize/lp_drive.mojo
    `drive_ipm_iterate` queues these stages in this order."""
    var m = P.m
    ip_go[IP_RES_ROW, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_ATY, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_RES_COL, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_RED, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_TEST, PAR](P, L, D, ws, wi, 0)
    if _ist(P, wi, II_RUN) == 0:
        return
    ip_go[IP_THETA, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_RED, PAR](P, L, D, ws, wi, 2)
    ip_go[IP_DEN_T, PAR](P, L, D, ws, wi, 0)
    # M q = b + A Theta g;  x_q = Theta (A'q - g)
    ip_go[IP_AX, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_SCALE, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_M, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_DIAG, PAR](P, L, D, ws, wi, 0)
    for j in range(m):  # native data loop (over the columns of the factor)
        ip_go[IP_CH_PIVOT, PAR](P, L, D, ws, wi, j)
        ip_go[IP_CH_COL, PAR](P, L, D, ws, wi, j)
        ip_go[IP_CH_TRAIL, PAR](P, L, D, ws, wi, j)
    _ip_solve[PAR](P, L, D, ws, wi, 0)
    ip_go[IP_ROW_TERM, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_ATY, PAR](P, L, D, ws, wi, 1)
    ip_go[IP_XQ, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_RED, PAR](P, L, D, ws, wi, 2)
    ip_go[IP_DEN_Q, PAR](P, L, D, ws, wi, 0)
    # the predictor, then the corrector (one loop holds the one direction: a kernel holds it once)
    for part in range(2):  # small-loop(the predictor and the corrector)
        _ip_direction[PAR](P, L, D, ws, wi)
        ip_go[IP_STEP, PAR](P, L, D, ws, wi, part)
        if part == 0:
            ip_go[IP_CORR, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_UPDATE, PAR](P, L, D, ws, wi, 0)


@always_inline
def ip_cross_layout(n: Int, mub: Int, meq: Int) -> SxLayout:
    """The crossover's rows behind the iteration's words."""
    return _layout_at(_ipm_words(n, mub, meq), mub + meq, n)


@always_inline
def ip_crossover[PAR: Bool](P: IpLayout, L: SxLayout, D: DsLayout, ws: VW, wi: VI) -> Bool:
    """I6, the crossover: True when the crossover's words hold an optimal basis of the problem (its point is
    `ds_point_cell`'s, its prices stand in `L.pi`). The face is read from the last iterate; the dual simplex body
    (optimize/dual_simplex_body.mojo `ds_solve`, called, not copied) minimizes the same cost over the rows with
    those variables fixed. Its basis is the problem's optimal basis when its reduced costs suit the caller's bounds
    (`ds_duals_suit`); when they do not, or the face has no point, the dual simplex method solves the problem with
    its own bounds. (One loop holds the one solve.) optimize/lp_drive.mojo `drive_ipm_crossover` mirrors it."""
    ip_go[IP_CROSS_ROW, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_FACE, PAR](P, L, D, ws, wi, 0)
    ds_tolerances(D, ws, _isc(P, ws, IC_TOLD), _isc(P, ws, IC_TOLP))
    var limit = 5000 + 50 * (P.n + P.m)
    var good = False
    var attempt = 0
    while attempt < 2 and not good:  # small-loop(the face, then the problem itself)
        var pivots = 0
        var st = ds_solve[PAR](L, D, ws, wi, limit, pivots)
        if st == 0:
            if attempt == 0:
                # the face's vertex is feasible for the problem; it is OPTIMAL for it exactly when its basis's
                # reduced costs suit the caller's bounds
                good = ds_duals_suit[PAR](L, D, ws, wi, P.ulo)
            else:
                ds_prices[PAR](L, D, ws, wi)
                good = True
        if not good and attempt == 0:
            ip_go[IP_OWN, PAR](P, L, D, ws, wi, 0)
        attempt += 1
    return good


@always_inline
def ip_x_cell(P: IpLayout, ws: VW, wi: VI, j: Int) -> D64:
    """x_j of the interior answer: x / tau (a constant column its value)."""
    if Int(wi[P.ikind + j]) == IPM_FIXED:
        return dcanon(ws[P.lo + j])
    return dcanon(ddiv(ws[P.x + j], _isc(P, ws, IC_TAU)))


@always_inline
def ip_y_cell(P: IpLayout, ws: VW, wi: VI, i: Int) -> D64:
    """Row i's marginal of the interior answer: y / tau (NaN unless solved)."""
    if _ist(P, wi, II_STATUS) == 0:
        return dcanon(ddiv(ws[P.y + i], _isc(P, ws, IC_TAU)))
    return D64_NAN


@always_inline
def opt_ipm_one[PAR: Bool](bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, xo: VW, dual: VW,
                           info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """Problem `bidx` of the batch (the plan words `pw` of the simplex operation; `pf` the three tolerance words,
    IF_*); writes x_out[bidx], dual_out[bidx] (marginals d fun / d b, scipy's sign, then the residuals and the
    bounds' blocks) and info[bidx]. `ws` / `wi` are this problem's own workspace slices. `PAR`: the stages across
    the host's workers (one large problem on the host)."""
    var n = Int(pw[SW_N])
    var mub = Int(pw[SW_MUB])
    var meq = Int(pw[SW_MEQ])
    var maxiter = Int(pw[SW_MAX_ITER])
    var cb = lp_slice(c_in, pw, bidx, SW_SC)
    var aubb = lp_slice(aub, pw, bidx, SW_SAUB)
    var bubb = lp_slice(bub, pw, bidx, SW_SBUB)
    var aeqb = lp_slice(aeq, pw, bidx, SW_SAEQ)
    var beqb = lp_slice(beq, pw, bidx, SW_SBEQ)
    var lbb = lp_slice(lb, pw, bidx, SW_SL)
    var ubb = lp_slice(ub, pw, bidx, SW_SU)
    var xob = xo.words_from(bidx * n)
    var m = mub + meq
    var db = dual.words_from(bidx * 2 * m)
    var ib = info.words_from(bidx * LI_LEN)
    var P = _ipm_layout(n, m, mub)
    var L = ip_cross_layout(n, mub, meq)
    var D = ds_layout(L, _ipm_iwords(n, mub, meq), n, mub, m)
    # the columns (bounds, cost and I1's start), then the rows (the block, and b less the constant columns)
    for j in range(P.cols):  # native data loop (over the columns)
        ip_load_column(P, ws, wi, j, cb, lbb, ubb)
    for i in range(m):  # native data loop (over the constraint rows)
        ip_load_row(P, ws, wi, i, aubb, bubb, aeqb, beqb)
    ip_tolerances(P, ws, pf[IF_PRIMAL], pf[IF_DUAL], pf[IF_GAP])
    ip_go[IP_SETUP_RED, PAR](P, L, D, ws, wi, 0)
    ip_go[IP_BEGIN, PAR](P, L, D, ws, wi, maxiter)
    while _ist(P, wi, II_RUN) != 0:  # native data loop (over the iterations, at most maxiter)
        ip_iterate[PAR](P, L, D, ws, wi)
    var status = _ist(P, wi, II_STATUS)
    # x / tau (a constant column its value); the marginals y / tau (NaN unless solved)
    for j in range(n):  # native data loop (over the variables)
        xob[j] = ip_x_cell(P, ws, wi, j)
    for i in range(m):  # native data loop (over the constraint rows)
        db[i] = ip_y_cell(P, ws, wi, i)
    if status == 0 and not deq(pf[IF_CROSSOVER], D64_ZERO):
        if ip_crossover[PAR](P, L, D, ws, wi):
            for j in range(n):  # native data loop (over the variables): the vertex
                xob[j] = ds_point_cell(L, D, ws, wi, j)
            # the marginals of the vertex: the optimal basis's prices (d fun / d b), consistent with x, as HiGHS reports
            # after its crossover (lane w747a: was the interior iterate y / tau beside a vertex x)
            for i in range(m):  # native data loop (over the constraint rows)
                db[i] = dcanon(ws[L.pi + i])
    lp64_publish(status, _ist(P, wi, II_NIT), _isc(P, ws, IC_PRES), _isc(P, ws, IC_DRES), _isc(P, ws, IC_GAPN),
                 LP_SOLVER_IPM, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db,
                 dual.words_from(Int(pw[SW_BATCH]) * 2 * m).words_from(bidx * 4 * n), ib)


@always_inline
def opt_ipm_problem(bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, xo: VW, dual: VW,
                    info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """`opt_ipm_one`, every stage in the calling thread: what a device thread and a host task of a batch run."""
    opt_ipm_one[False](bidx, c_in, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws, wi)
