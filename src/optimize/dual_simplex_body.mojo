# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the DUAL simplex method of one linear program (lane w747, 2026-12-23: scipy.optimize.linprog's
method='highs-ds', and what method='highs' chooses; lane w996, 2026-12-28: written again IN STAGES, with dual
steepest-edge pricing and the bound-flipping ratio test, docs/plans/OPEN_WORK_0.9.2.md E3).

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

STAGES. The method is a fixed sequence of STAGES. A stage is `ds_count` independent CELLS (`ds_cell[S]`): cell t
reads what earlier stages wrote and writes words no other cell of its stage writes. So a stage is run by one
thread looping over its cells, by the host's workers, or by one device launch with a thread a cell, and the words
are the same: THE SAME STATEMENTS IN THE SAME FOLD ORDER ON EVERY COLUMN.
    one problem in one device thread (a batch of small problems)   optimize/lp_spread.mojo `opt_dual_simplex_kernel`
    one problem on the host, a task a problem of a batch           optimize/host/host.mojo
    one LARGE problem on many device threads, a launch a stage     optimize/lp_drive.mojo `LpDrive` (the cost rule:
                                                                   optimize/words.mojo `opt_lp_spread`)
    one LARGE problem across the host's workers                    `ds_go[S, True]`
all run `ds_cell` (or, where one thread owns many columns of a stage, `ds_block`: the same words, the matrix read a
row at a time), and the first, second and fourth run this file's `ds_solve`; the third queues the same stages in
the same order (optimize/lp_drive.mojo `drive_ds_solve`, which names each line of `ds_solve` it mirrors). The PRIMAL
simplex method (optimize/primal_simplex_body.mojo) runs on this layout too and takes the stages the two methods
share from here: the blocked products, the pivot's row operations, the factorization.
Every decision of the method (the leaving row, the entering column, when a run ends, when the basis is factored
again) is made BY A CELL and kept in the problem's own state words (DS_ST_*), never by the code that runs the
stages: a stage queued after its run ended does nothing, so a driver may queue stages ahead of the stop word.

NUMBERS. binary64 words (core/d64_words.mojo): the native double operation on the host, NVIDIA and AMD, the
correctly rounded integer arithmetic on Apple. A product of a fold is `dmul`, never fused; a step t - l x of the
factorization or of a substitution is the one cell of cholesky/trsm_cell.mojo, in one rounding.

FOLDS. A sum that many threads share is THE BLOCKED FOLD (optimize/simplex_body.mojo `lp_width`): one stage folds
each chunk's terms ascending from +0 (a thread a chunk), the next folds the chunks' partial sums ascending (a
thread a sum). A sum one thread owns whole (a row of B^-1 against itself) is folded ascending. A least or greatest
element is exact, and its ties go to the smaller index: a thread a chunk keeps the first of its own, one thread
keeps the first among the chunks.

THE FORM (bounded variables; nothing is split and no row is added for a bound). Every row takes one logical column:
A x + s = b, with s >= 0 for an inequality row and s = 0 for an equality row. A column j of the n + m has the
bounds [lo_j, hi_j], either side infinite. A nonbasic column sits at one of its finite bounds (a free one at 0);
the basis starts as the logical columns (B = I). B^-1 is kept explicitly (m x m).

THE METHOD:
  dual phase 1 (only when the logical basis is not dual feasible): the BOX SUBPROBLEM (Pan; Koberstein 2005,
    section 4.4): right-hand side 0 and every column's bounds replaced by [-1, 1] (free), [0, 1] (only a lower
    bound), [-1, 0] (only an upper bound), [0, 0] (both); at its optimum the basis is dual feasible for the
    caller's bounds exactly when no dual infeasibility is left.
  dual phase 2: the caller's bounds; pivots until every basic value is within its bounds (optimal, status 0) or a
    leaving row has no entering column (the dual is unbounded: the problem is infeasible, status 2).
  a problem that is dual infeasible after phase 1 is infeasible or unbounded: the same method with a ZERO cost
    finds a feasible point (unbounded, status 3) or shows there is none (status 2).

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  D1 leaving: DUAL STEEPEST-EDGE PRICING (Forrest and Goldfarb 1992): the basic row with the greatest
     infeasibility^2 / w_r among those whose value is outside its bounds by more than tol_p, w_r = |row r of
     B^-1|^2, the squared norm of the dual edge the row moves along; an equal quotient goes to the smaller basic
     column index. THE WEIGHTS ARE EXACT: B^-1 is explicit here, so w_r is folded from the row itself in the stage
     that updates the row (m products a row, the cost of the update it shares a loop with), where a factored basis
     must carry w by Forrest and Goldfarb's recurrence, which needs one more solve a pivot and drifts.
     The caller may ask for two other weights (linprog's simplex_dual_edge_weight_strategy; words.mojo LP_EDGE_*):
       'dantzig'  w_r = 1: the greatest infeasibility leaves.
       'devex'    Harris's reference weights (1973), for the dual method as Forrest and Goldfarb state them (1992): 1 at
                  the solve's start and after each factorization (D5: the reference framework is that basis); a pivot on
                  row p with the entering column a = B^-1 a_q makes w_r = max(w_r, (a_r / a_p)^2 w_p) for r != p, and
                  w_p = max(w_p / a_p^2, 1).
     HiGHS's 'steepest-devex' starts with the exact weights and changes to devex when they become too costly or inexact; its
     documentation does not say at what cost or error, so the word is refused (functions/optimize.json), not run as another.
  D2 entering: THE BOUND-FLIPPING RATIO TEST (the "long step" rule: Kostina 2002; Maros 2003; Koberstein 2005,
     section 6.2). A nonbasic column is a CANDIDATE when its entry alpha_j of the pivot row has the sign that
     moves the leaving value toward its bound (|alpha_j| > tol); its breakpoint is t_j = |d_j| / |alpha_j|. Passing
     the breakpoint of a BOXED candidate (both bounds finite) does not end the dual step: the column FLIPS to its
     other bound, which takes |alpha_j| (hi_j - lo_j) from the leaving row's infeasibility. With F(t) the blocked
     fold, over the candidates with t_j <= t in index order, of those amounts (infinite for a candidate that is
     not boxed), the step is t* = the least breakpoint with F(t*) >= the infeasibility less tol_p (within tol_p of
     its bound the row is feasible, D1: flips that leave it short by a rounding do not make the dual unbounded): the
     candidates before t* flip, and the one at t* with the largest |alpha_j| enters (an equal one: the smaller index). F never falls as
     t grows (adding a term that is not negative to a fold never lowers it), so t* is found by BISECTION ON THE
     WORD of t (the word of a float64 that is not negative orders as the number): F at the least breakpoint; if
     that is short, F at the greatest (short again: every candidate flips and the row stays infeasible, the dual is
     unbounded, status 2); then at most 63 halvings of the words between, each end drawn in to the breakpoint beside
     it (F changes at breakpoints alone), so the search ends when no breakpoint is left between the ends and not when
     no word is: the same t*. A problem with no boxed column ends at
     the first evaluation, which is the textbook ratio test. (Was the textbook test with ties to the smaller
     index: lane w747.)
  D3 after more than n + 2 m consecutive pivots whose step t* is not above tol (a degenerate stall) the method
     takes BLAND'S RULE for the rest of the run: the leaving row is the infeasible one with the smallest basic
     column index, the entering column the candidate of the least breakpoint with the smallest index, and nothing
     flips; under it the dual simplex method visits no basis twice.
  D4 the reduced costs d are kept by the pivot's update d_j <- d_j - (d_q / alpha_q) alpha_j and recomputed from
     the prices at each phase's start.
  D5 THE BASIS IS FACTORED AGAIN after every m pivots of a run, and once between, after ceil(m / 2) pivots, when
     max_k |b_k - (A x + s)_k| is above tol_p max(1, max |b|): a right-looking LU with partial pivoting (column
     j's pivot the largest |entry| at or below the diagonal, the first of equal ones; the eliminations a row a
     cell), then B^-1 row by row by the two substitutions on the one cell (cholesky/trsm_cell.mojo), every
     right-hand side a cell; then x_B, the weights and the reduced costs again. A basis with a zero or NaN pivot
     keeps the B^-1 it had.
  D6 WHY IT ENDS: a pivot with a positive dual step raises the dual objective; a run of zero steps is the only way
     to cycle, and after n + 2 m of them D3 ends it.
Iteration limit (status 1): maxiter pivots over all phases.
BITS: every answer of this method changes against lane w747a's (D1, D2 and the blocked folds), on every column.

THE WORKSPACE. One problem's words: a UInt64 slice and an Int32 slice sized by `opt_dual_simplex_scratch` /
`opt_dual_simplex_iscratch`, addressed from one pointer each (`ds_layout`). No allocation, no launch, no Python.

SOURCES (public descriptions only; PROVENANCE.md): J. J. Forrest and D. Goldfarb, "Steepest-edge simplex
algorithms for linear programming", Mathematical Programming 57 (1992); A. Koberstein, "The dual simplex method,
techniques for a fast and stable implementation", dissertation, Paderborn (2005); I. Maros, "A generalized dual
phase-2 simplex algorithm", European Journal of Operational Research 149 (2003); E. Kostina, "The long step rule in
the bounded-variable dual simplex method", Optimization 51 (2002); P. M. J. Harris, "Pivot selection methods of the
Devex LP code", Mathematical Programming 5 (1973).
"""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dlt, dgt, dge, deq, dneg, dabs,
    dmax, dcanon,
)
from optimize.simplex_body import VI, VW, SxLayout, _layout_at, _finite, lp64_publish, lp_chunks, lp_slice, lp_width
from optimize.words import LI_LEN, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_NUMERICAL, LP_UNBOUNDED, LP_SOLVER_DUAL_SIMPLEX
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ
from optimize.words import SW_SL, SW_SU, SF_TOL, SF_PRIMAL, LP_EDGE_DEVEX, LP_EDGE_STEEPEST, LP_EDGE_STEP

# ---- the state's Int32 words (D.ist + these)
comptime DS_RUN = 0        # 1 while a run's pivots act
comptime DS_STATUS = 1     # how the run ended: 0, LP_INFEASIBLE, LP_ITERATION_LIMIT or LP_NUMERICAL (the primal's: LP_UNBOUNDED)
comptime DS_P = 2          # the leaving row
comptime DS_BELOW = 3      # 1: its value is below its lower bound
comptime DS_Q = 4          # the entering column
comptime DS_NIT = 5        # the pivots of the solve
comptime DS_STALL = 6
comptime DS_BLAND = 7
comptime DS_SINCE = 8      # the pivots since the last factorization
comptime DS_ZERO = 9       # 1: the run's right-hand side is 0 (the box subproblem)
comptime DS_BF = 10        # D2's search: 0 done, 1 at the least breakpoint, 2 at the greatest, 3 halving
comptime DS_NFLIP = 11     # the columns this pivot flips
comptime DS_REFAC = 12     # D5: 0 no, 1 factor again, 2 test the residual first
comptime DS_LU_OK = 13
comptime DS_LU_P = 14
comptime DS_MAXITER = 15
comptime DS_BOXED = 16     # 1: some column of the run's bounds is boxed (a driver queues D2's halvings only then)
comptime DS_MARK = 17      # 1: a test over the columns failed somewhere (`DS_FEAS`, `DS_SUIT`)
comptime DS_EDGE = 19      # D1's weights (LP_EDGE_*); word 18 is the primal method's own
comptime DS_ST_LEN = 20
# ---- the state's float64 words (D.sc + these)
comptime DC_TOL = 0
comptime DC_TOLP = 1
comptime DC_DELTA = 2      # the leaving row's infeasibility
comptime DC_TARGET = 3     # the bound it leaves at
comptime DC_T0 = 4         # the least breakpoint, the greatest
comptime DC_TMAX = 5
comptime DC_TLO = 6        # D2's search: F(TLO) is short, F(THI) is not
comptime DC_THI = 7
comptime DC_TAU = 8        # where F is evaluated next
comptime DC_TSTAR = 9
comptime DC_THETA = 10     # d_q / alpha_q
comptime DC_XBP = 11       # the pivot row's new basic value, less the entering column's
comptime DC_RLIMIT = 12    # D5's residual limit
comptime DC_XQ = 13
comptime DC_WP = 14        # the leaving row's weight, before the pivot changes it (devex; the primal method's words 14, 15)
comptime DC_LEN = 16
# ---- a candidate's mark (D.icand)
comptime DK_NONE = 0
comptime DK_BOXED = 1
comptime DK_OPEN = 2       # not boxed: passing its breakpoint ends the step
comptime DK_FLIP = 3
# ---- the gate of a stage that several places run (its `arg`)
comptime DG_ALWAYS = 0
comptime DG_FLIP = 1       # this pivot flips a column
comptime DG_REFAC = 2      # the basis was factored again just now
comptime DG_TEST = 3       # D5's residual test is due

# ---- THE STAGES (`ds_cell[S]`); (count) and what `arg` is
comptime DS_INIT = 0          # (cols) the logical basis, the costs; arg DS_KEPT: the costs alone, the basis stays the last solve's
comptime DS_CLEAR = 1         # (1) the marks; arg: SW_MAX_ITER's word when it starts a solve (-1: keep the solve's)
comptime DS_BOUNDS = 2        # (cols) the working bounds; arg 1: the box subproblem's
comptime DS_PLACE = 3         # (cols) a nonbasic column to the bound its reduced cost wants
comptime DS_BV_PART = 4       # (m cn) row k of N x_N, a chunk of columns; arg: gate
comptime DS_BV_FIN = 5        # (m) b - N x_N; arg: gate
comptime DS_XB_PART = 6       # (m cr) row r of B^-1 against that; arg: gate
comptime DS_XB_FIN = 7        # (m) x_B; arg: gate
comptime DS_PI_PART = 8       # (cr m) the prices' chunks, chunk c of price u at c m + u; arg: gate
comptime DS_PI_FIN = 9        # (m)
comptime DS_D_PART = 10       # (cr n) pi'a_j's chunks, chunk c of column j at c n + j; arg: gate
comptime DS_D_FIN = 11        # (cols) the reduced costs; arg: gate
comptime DS_FEAS = 12         # (cols) marks a reduced cost that does not suit the solve's bounds
comptime DS_ZERO_COST = 13    # (cols)
comptime DS_RUN_BEGIN = 14    # (1) arg 1: the right-hand side is 0; DS_KEPT added: D5's count goes on from the last run's
comptime DS_LEAVE_PART = 15   # (cr) D1, a chunk of rows
comptime DS_LEAVE_FIN = 16    # (1)
comptime DS_ROW_PART = 17     # (cr n) the pivot row's chunks, placed as DS_D_PART's
comptime DS_ROW_FIN = 18      # (cols) alpha_j, the candidates, their breakpoints and amounts
comptime DS_RATIO_PART = 19   # (cc) the least and the greatest breakpoint of a chunk
comptime DS_RATIO_FIN = 20    # (1)
comptime DS_BF_PART = 21      # (cc) F's chunks at DC_TAU
comptime DS_BF_FIN = 22       # (1) one step of D2's search
comptime DS_ENTER_PART = 23   # (cc) the candidate at t*, the flips
comptime DS_ENTER_FIN = 24    # (1)
comptime DS_FLIP_PART = 25    # (m cn) row k of the flipped columns' change
comptime DS_FLIP_FIN = 26     # (m)
comptime DS_FLIP_XB = 27      # (m) x_B less B^-1 of it (after DS_XB_PART with DG_FLIP)
comptime DS_FLIP_SET = 28     # (cols)
comptime DS_COL_PART = 29     # (m cr) B^-1 a_q's chunks
comptime DS_COL_FIN = 30      # (m)
comptime DS_D_UPDATE = 31     # (cols) D4
comptime DS_PIVOT_ROW = 32    # (m) the pivot row of B^-1 over the pivot, entry k
comptime DS_PIVOT_REST = 33   # (m) every row's update, basic value and weight
comptime DS_PIVOT_FIN = 34    # (1) the basis, the counts, D5's rule
comptime DS_RES_PART = 35     # (m cn) D5's residual, row k's chunks
comptime DS_RES_FIN = 36      # (m)
comptime DS_RES_MAX = 37      # (1)
comptime DS_LU_LOAD = 38      # (m) row k of B
comptime DS_LU_PIV_PART = 39  # (cr) column arg's pivot, a chunk of rows
comptime DS_LU_PIV_FIN = 40   # (1)
comptime DS_LU_SWAP = 41      # (m) entry k of the two rows
comptime DS_LU_ELIM = 42      # (m) row i below the pivot
comptime DS_INV_INIT = 43     # (m) row i of P
comptime DS_INV_FWD = 44      # (m) row arg of L^-1 P, right-hand side kc
comptime DS_INV_BACK = 45     # (m) row arg of B^-1
comptime DS_DSE = 46          # (m) D1's weights from B^-1; arg: gate
comptime DS_REFAC_END = 47    # (1)
comptime DS_SUIT = 48         # (cols) marks a reduced cost that does not suit the bounds at ws[arg] (n lower, n upper)
comptime DS_STAGES = 49
#: a solve that begins with the basis the last one of the same rows ended with (optimize/milp_body.mojo B2's arm)
comptime DS_KEPT = 2

#: the columns a host worker takes of a stage that `ds_block` runs: whole cache lines of float64 words. It decides which
#: worker forms a column, never what it computes
comptime DS_BLOCK = 64


@always_inline
def _ds_part_words(n: Int, m: Int) -> Int:
    """The words of the folds' partial sums: the widest of the stages' (n or m sums of chunks over the rows, m sums of
    chunks over the structural columns), and the two words a chunk of a least-and-greatest search keeps. The bound-flipping
    search keeps three words a chunk of the n + m columns: max(n, m) is at least that many chunks (a chunk of two columns or more
    holds them), so the first term has room for the third."""
    var cr = lp_chunks(m)
    var cn = lp_chunks(n)
    return max(max(n * cr, m * cr), m * cn) + 2 * max(lp_chunks(n + m), cr)


@always_inline
def opt_dual_simplex_scratch(n: Int, mub: Int, meq: Int) -> Int:
    """UInt64 words of one problem: the primal body's layout for m rows and n columns (the rows' block m x n, rhs, a
    temporary, B^-1 m x m, x_B, cost, pi, col, n spare words, the basis's factors m x m); lo, hi, x, d, the pivot
    row, the breakpoints and the flips' amounts (n + m each); D1's weights and the scaled pivot row (m each); the
    solve's bounds and cost (n each); the state's words; the folds' partial sums."""
    var m = mub + meq
    return m * n + 7 * m + 2 * m * m + 5 * n + 7 * (n + m) + DC_LEN + _ds_part_words(n, m)


@always_inline
def opt_dual_simplex_iscratch(n: Int, mub: Int, meq: Int) -> Int:
    """Int32 words of one problem: the basis (m), each column's basic row, -1 when nonbasic (n + m), the
    factorization's row order (m), the candidates' marks (n + m), the chunks' indices and counts (2 (n + m)) and the
    state's words."""
    return 2 * (mub + meq) + 4 * (n + mub + meq) + DS_ST_LEN


@fieldwise_init
struct DsLayout(ImplicitlyCopyable, Movable):
    """The sizes, the chunks of the folds and the offsets of this body's words (Int words only): float64 words in the
    UInt64 slice, then Int32 words in the Int32 slice."""
    var n: Int
    var m: Int
    var cols: Int
    var mub: Int
    var wr: Int    # the chunk of a fold over the rows, and its chunks
    var cr: Int
    var wn: Int    # over the structural columns
    var cn: Int
    var wc: Int    # over every column
    var cc: Int
    var tmp: Int
    var lo: Int
    var hi: Int
    var xv: Int
    var d: Int
    var arow: Int
    var tj: Int
    var wj: Int
    var dse: Int
    var prow: Int
    var clo: Int   # the solve's lower bounds (n), upper bounds (n) and cost (n): the caller's, a node's, a face's
    var chi: Int
    var cc0: Int
    var sc: Int
    var part: Int
    var ib: Int    # the basis
    var ipos: Int
    var iperm: Int
    var icand: Int
    var ipart: Int
    var ist: Int


@always_inline
def ds_layout(L: SxLayout, ibase: Int, n: Int, mub: Int, m: Int) -> DsLayout:
    """This body's words behind the primal body's layout `L` (= `_layout_at(base, m, n)`), its Int32 words from word
    `ibase` of the Int32 slice."""
    var cols = n + m
    var base = L.lu + m * m
    var dse = base + 7 * cols
    var clo = dse + 2 * m
    var sc = clo + 3 * n
    var ipos = ibase + m
    var icand = ipos + cols + m
    return DsLayout(n, m, cols, mub, lp_width(m), lp_chunks(m), lp_width(n), lp_chunks(n), lp_width(cols),
                    lp_chunks(cols), L.sign, base, base + cols, base + 2 * cols, base + 3 * cols, base + 4 * cols,
                    base + 5 * cols, base + 6 * cols, dse, dse + m, clo, clo + n, clo + 2 * n, sc, sc + DC_LEN,
                    ibase, ipos, ipos + cols, icand, icand + cols, icand + 3 * cols)


@always_inline
def ds_count[S: Int](D: DsLayout) -> Int:
    """The cells of stage S (module note)."""
    comptime if (S == DS_CLEAR or S == DS_RUN_BEGIN or S == DS_LEAVE_FIN or S == DS_RATIO_FIN or S == DS_BF_FIN
                 or S == DS_ENTER_FIN or S == DS_PIVOT_FIN or S == DS_RES_MAX or S == DS_LU_PIV_FIN
                 or S == DS_REFAC_END):
        return 1
    elif (S == DS_INIT or S == DS_BOUNDS or S == DS_PLACE or S == DS_D_FIN or S == DS_FEAS or S == DS_ZERO_COST
          or S == DS_ROW_FIN or S == DS_FLIP_SET or S == DS_D_UPDATE or S == DS_SUIT):
        return D.cols
    elif S == DS_BV_PART or S == DS_FLIP_PART or S == DS_RES_PART:
        return D.m * D.cn
    elif S == DS_XB_PART or S == DS_PI_PART or S == DS_COL_PART:
        return D.m * D.cr
    elif S == DS_D_PART or S == DS_ROW_PART:
        return D.n * D.cr
    elif S == DS_LEAVE_PART or S == DS_LU_PIV_PART:
        return D.cr
    elif S == DS_RATIO_PART or S == DS_BF_PART or S == DS_ENTER_PART:
        return D.cc
    else:
        return D.m


@always_inline
def ds_first[S: Int](arg: Int) -> Int:
    """The first cell of stage S that has work: the elimination's cells are the rows below its pivot, row `arg`."""
    comptime if S == DS_LU_ELIM:
        return arg + 1
    else:
        return 0


@always_inline
def ds_span[S: Int](D: DsLayout) -> Int:
    """About the words one cell of stage S reads (what a driver cuts a launch by, and the host's split)."""
    comptime if S == DS_BV_PART or S == DS_FLIP_PART or S == DS_RES_PART:
        return D.wn
    elif (S == DS_XB_PART or S == DS_PI_PART or S == DS_COL_PART or S == DS_D_PART or S == DS_ROW_PART
          or S == DS_LEAVE_PART or S == DS_LU_PIV_PART):
        return D.wr
    elif S == DS_RATIO_PART or S == DS_BF_PART or S == DS_ENTER_PART:
        return D.wc
    elif (S == DS_PIVOT_REST or S == DS_LU_LOAD or S == DS_LU_ELIM or S == DS_INV_INIT or S == DS_INV_FWD
          or S == DS_INV_BACK or S == DS_DSE or S == DS_RUN_BEGIN or S == DS_RES_MAX or S == DS_INIT):
        return D.m
    else:
        return max(D.cr, D.cn)


@always_inline
def _dst(D: DsLayout, wi: VI, k: Int) -> Int:
    return Int(wi[D.ist + k])


@always_inline
def _dput(D: DsLayout, wi: VI, k: Int, v: Int):
    wi[D.ist + k] = Int32(v)


@always_inline
def _ds_gate(D: DsLayout, wi: VI, gate: Int) -> Bool:
    """Whether a stage that several places run acts now (DG_*)."""
    if gate == DG_FLIP:
        return _dst(D, wi, DS_RUN) != 0 and _dst(D, wi, DS_NFLIP) > 0
    if gate == DG_REFAC:
        return _dst(D, wi, DS_REFAC) == 1 and _dst(D, wi, DS_LU_OK) != 0
    if gate == DG_TEST:
        return _dst(D, wi, DS_RUN) != 0 and _dst(D, wi, DS_REFAC) == 2
    return True


@always_inline
def _ds_infeasible(L: SxLayout, D: DsLayout, ws: VW, wi: VI, r: Int, tolp: D64, mut low: Bool) -> D64:
    """How far basic row r's value is outside its bounds by more than tol_p (`low`: below the lower one); NaN's own
    word when it is inside."""
    var jb = Int(wi[D.ib + r])
    var x = ws[L.xb + r]
    low = False
    if dlt(x, dsub(ws[D.lo + jb], tolp)):
        low = True
        return dsub(ws[D.lo + jb], x)
    if dgt(x, dadd(ws[D.hi + jb], tolp)):
        return dsub(x, ws[D.hi + jb])
    return D64_NAN


@always_inline
def _ds_fold(ws: VW, at: Int, count: Int, by: Int = 1) -> D64:
    """The chunks' partial sums at ws[at], ws[at + by], .., ascending from +0 (the second level of THE BLOCKED FOLD).
    `by`: the columns of a stage whose sums stand a chunk of rows after another (`DS_PI_PART`, `DS_D_PART`,
    `DS_ROW_PART`)."""
    var acc = D64_ZERO
    for c in range(count):  # native data loop (over the chunks, ascending)
        acc = dadd(acc, ws[at + c * by])
    return acc


@always_inline
def _ds_solve_bounds(D: DsLayout, ws: VW, at: Int, j: Int, mut lo: D64, mut hi: D64):
    """Column j's bounds by the n lower and n upper words at ws[at]: an infinite side the infinity word; a logical
    column [0, inf) for an inequality row and [0, 0] for an equality row."""
    lo = D64_ZERO
    hi = D64_ZERO
    if j < D.n:
        lo = ws[at + j] if _finite(ws[at + j]) else D64_NEG_INF
        hi = ws[at + D.n + j] if _finite(ws[at + D.n + j]) else D64_INF
    elif j - D.n < D.mub:
        hi = D64_INF


@always_inline
def ds_cell[S: Int](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int, t: Int):
    """Cell t of stage S (module note; the stages' list says what `arg` is)."""
    var n = D.n
    var m = D.m
    comptime if S == DS_INIT:
        if t < n:
            ws[L.cost + t] = ws[D.cc0 + t]
            if arg == 0:
                wi[D.ipos + t] = Int32(-1)
        elif arg == 0:
            var i = t - n
            for k in range(m):  # native data loop (over row i of B^-1)
                ws[L.binv + i * m + k] = D64_ZERO
            ws[L.binv + i * m + i] = D64_ONE
            ws[D.dse + i] = D64_ONE
            wi[D.ib + i] = Int32(t)
            wi[D.ipos + t] = Int32(i)
    elif S == DS_CLEAR:
        _dput(D, wi, DS_BOXED, 0)
        _dput(D, wi, DS_MARK, 0)
        if arg >= 0:
            _dput(D, wi, DS_MAXITER, arg & (LP_EDGE_STEP - 1))
            _dput(D, wi, DS_EDGE, arg // LP_EDGE_STEP)
            _dput(D, wi, DS_NIT, 0)
            _dput(D, wi, DS_RUN, 0)
            _dput(D, wi, DS_STATUS, 0)
            _dput(D, wi, DS_REFAC, 0)
            _dput(D, wi, DS_NFLIP, 0)
            _dput(D, wi, DS_BF, 0)
    elif S == DS_BOUNDS:
        var lo = D64_ZERO
        var hi = D64_ZERO
        _ds_solve_bounds(D, ws, D.clo, t, lo, hi)
        if arg != 0:
            var lf = _finite(lo)
            var uf = _finite(hi)
            lo = D64_ZERO if lf else dneg(D64_ONE)
            hi = D64_ZERO if uf else D64_ONE
        ws[D.lo + t] = lo
        ws[D.hi + t] = hi
        if t == 0:
            _dput(D, wi, DS_ZERO, arg)  # the box subproblem's right-hand side is 0 (the stages after this one read it)
        if _finite(lo) and _finite(hi) and not deq(lo, hi):
            _dput(D, wi, DS_BOXED, 1)  # (only 1 is ever stored: the cells' order does not matter)
    elif S == DS_PLACE:
        if Int(wi[D.ipos + t]) < 0:
            var lo = ws[D.lo + t]
            var hi = ws[D.hi + t]
            var lf = _finite(lo)
            var uf = _finite(hi)
            var x = D64_ZERO
            if lf and uf:
                x = lo if dge(ws[D.d + t], D64_ZERO) else hi
            elif lf:
                x = lo
            elif uf:
                x = hi
            ws[D.xv + t] = x
    elif S == DS_BV_PART or S == DS_RES_PART or S == DS_FLIP_PART:
        comptime gate = DG_TEST if S == DS_RES_PART else DG_FLIP
        comptime if S == DS_BV_PART:
            if not _ds_gate(D, wi, arg):
                return
        else:
            if not _ds_gate(D, wi, gate):
                return
        var k = t // D.cn
        var c = t - k * D.cn
        var acc = D64_ZERO
        for j in range(c * D.wn, min(n, (c + 1) * D.wn)):  # native data loop (over one chunk of row k, ascending)
            comptime if S == DS_BV_PART:
                if Int(wi[D.ipos + j]) < 0:
                    acc = dadd(acc, dmul(ws[L.s + k * n + j], ws[D.xv + j]))
            elif S == DS_RES_PART:
                var r = Int(wi[D.ipos + j])
                var x = ws[D.xv + j]
                if r >= 0:
                    x = ws[L.xb + r]
                acc = dadd(acc, dmul(ws[L.s + k * n + j], x))
            else:
                if Int(wi[D.icand + j]) == DK_FLIP:
                    acc = dadd(acc, dmul(ws[L.s + k * n + j], _ds_flip_change(D, ws, j)))
        ws[D.part + t] = acc
    elif S == DS_BV_FIN:
        if not _ds_gate(D, wi, arg):
            return
        var acc = D64_ZERO if _dst(D, wi, DS_ZERO) != 0 else ws[L.rhs + t]
        for c in range(D.cn):  # native data loop (over the chunks, ascending)
            acc = dsub(acc, ws[D.part + t * D.cn + c])
        if Int(wi[D.ipos + n + t]) < 0:
            acc = dsub(acc, ws[D.xv + n + t])
        ws[D.tmp + t] = acc
    elif S == DS_XB_PART or S == DS_COL_PART:
        comptime if S == DS_COL_PART:
            if _dst(D, wi, DS_RUN) == 0:
                return
        else:
            if not _ds_gate(D, wi, arg):
                return
        var u = t // D.cr
        var c = t - u * D.cr
        var acc = D64_ZERO
        comptime if S == DS_COL_PART:
            var q = _dst(D, wi, DS_Q)
            if q < n:
                for k in range(c * D.wr, min(m, (c + 1) * D.wr)):  # native data loop (over one chunk of row u of B^-1)
                    acc = dadd(acc, dmul(ws[L.binv + u * m + k], ws[L.s + k * n + q]))
        else:
            for k in range(c * D.wr, min(m, (c + 1) * D.wr)):  # native data loop (over one chunk of row u of B^-1)
                acc = dadd(acc, dmul(ws[L.binv + u * m + k], ws[D.tmp + k]))
        ws[D.part + t] = acc
    elif S == DS_PI_PART:
        if not _ds_gate(D, wi, arg):
            return
        var c = t // m  # (a chunk's sums of every entry side by side: `ds_block` forms them a row of B^-1 at a time)
        var u = t - c * m
        var acc = D64_ZERO
        for r in range(c * D.wr, min(m, (c + 1) * D.wr)):  # native data loop (over one chunk of the basis rows)
            var jb = Int(wi[D.ib + r])
            if jb < n and not deq(ws[L.cost + jb], D64_ZERO):
                acc = dadd(acc, dmul(ws[L.cost + jb], ws[L.binv + r * m + u]))
        ws[D.part + t] = acc
    elif S == DS_XB_FIN:
        if not _ds_gate(D, wi, arg):
            return
        ws[L.xb + t] = _ds_fold(ws, D.part + t * D.cr, D.cr)
    elif S == DS_PI_FIN:
        if not _ds_gate(D, wi, arg):
            return
        ws[L.pi + t] = _ds_fold(ws, D.part + t, D.cr, m)
    elif S == DS_D_PART or S == DS_ROW_PART:
        comptime if S == DS_ROW_PART:
            if _dst(D, wi, DS_RUN) == 0:
                return
        else:
            if not _ds_gate(D, wi, arg):
                return
        var c = t // n  # (a chunk's sums of every column side by side: `ds_block` forms them a row at a time)
        var j = t - c * n
        var acc = D64_ZERO
        if Int(wi[D.ipos + j]) < 0:
            var v_at = L.pi
            comptime if S == DS_ROW_PART:
                v_at = L.binv + _dst(D, wi, DS_P) * m  # row p of B^-1
            for k in range(c * D.wr, min(m, (c + 1) * D.wr)):  # native data loop (over one chunk of the rows, ascending)
                var v = ws[v_at + k]
                if not deq(v, D64_ZERO):  # (a zero adds only zeros to a fold that began at +0)
                    acc = dadd(acc, dmul(v, ws[L.s + k * n + j]))
        ws[D.part + t] = acc
    elif S == DS_D_FIN:
        if not _ds_gate(D, wi, arg):
            return
        if Int(wi[D.ipos + t]) >= 0:
            ws[D.d + t] = D64_ZERO
        elif t < n:
            ws[D.d + t] = dsub(ws[L.cost + t], _ds_fold(ws, D.part + t, D.cr, n))
        else:
            ws[D.d + t] = dneg(ws[L.pi + t - n])
    elif S == DS_FEAS or S == DS_SUIT:
        if Int(wi[D.ipos + t]) >= 0:
            return
        var lo = D64_ZERO
        var hi = D64_ZERO
        comptime if S == DS_FEAS:
            _ds_solve_bounds(D, ws, D.clo, t, lo, hi)
        else:
            _ds_solve_bounds(D, ws, arg, t, lo, hi)
        var lf = _finite(lo)
        var uf = _finite(hi)
        var d = ws[D.d + t]
        var tol = ws[D.sc + DC_TOL]
        var bad = False
        comptime if S == DS_FEAS:
            # the reduced costs suit the bounds: d >= -tol with only a lower bound, d <= tol with only an upper one,
            # |d| <= tol for a free column (a column with both takes either sign)
            if lf and uf:
                bad = False
            elif lf:
                bad = dlt(d, dneg(tol))
            elif uf:
                bad = dgt(d, tol)
            else:
                bad = dgt(dabs(d), tol)
        else:
            # where the column STANDS: d >= -tol at its lower bound, d <= tol at its upper one, |d| <= tol for one at
            # neither (a column whose own bounds are equal takes either sign)
            var x = ws[D.xv + t]
            if deq(lo, hi):
                bad = False
            elif lf and deq(x, lo):
                bad = dlt(d, dneg(tol))
            elif uf and deq(x, hi):
                bad = dgt(d, tol)
            else:
                bad = dgt(dabs(d), tol)
        if bad:
            _dput(D, wi, DS_MARK, 1)  # (only 1 is ever stored)
    elif S == DS_ZERO_COST:
        if t < n:
            ws[L.cost + t] = D64_ZERO
        ws[D.d + t] = D64_ZERO
    elif S == DS_RUN_BEGIN:
        _dput(D, wi, DS_RUN, 1)
        _dput(D, wi, DS_STATUS, 0)
        _dput(D, wi, DS_STALL, 0)
        _dput(D, wi, DS_BLAND, 0)
        if arg < DS_KEPT:
            _dput(D, wi, DS_SINCE, 0)
        _dput(D, wi, DS_REFAC, 0)
        _dput(D, wi, DS_ZERO, arg & 1)
        var bmax = D64_ONE
        if (arg & 1) == 0:
            for k in range(m):  # native data loop (over the rows, once per run: a greatest element is exact)
                bmax = dmax(bmax, dabs(ws[L.rhs + k]))
        ws[D.sc + DC_RLIMIT] = dmul(ws[D.sc + DC_TOLP], bmax)
    elif S == DS_LEAVE_PART:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var bland = _dst(D, wi, DS_BLAND) != 0
        var tolp = ws[D.sc + DC_TOLP]
        var p = -1
        var best = D64_ZERO
        for r in range(t * D.wr, min(m, (t + 1) * D.wr)):  # native data loop (over one chunk of the basis rows)
            var low = False
            var infeas = _ds_infeasible(L, D, ws, wi, r, tolp, low)
            if not deq(infeas, infeas):
                continue
            var key = ddiv(dmul(infeas, infeas), ws[D.dse + r])
            if _ds_leaves(D, wi, bland, p, best, r, key):
                p = r
                best = key
        ws[D.part + t] = best
        wi[D.ipart + t] = Int32(p)
    elif S == DS_LEAVE_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var bland = _dst(D, wi, DS_BLAND) != 0
        var p = -1
        var best = D64_ZERO
        for c in range(D.cr):  # native data loop (over the chunks, ascending)
            var r = Int(wi[D.ipart + c])
            if r >= 0 and _ds_leaves(D, wi, bland, p, best, r, ws[D.part + c]):
                p = r
                best = ws[D.part + c]
        if p < 0:
            _dput(D, wi, DS_RUN, 0)
            _dput(D, wi, DS_STATUS, 0)
            return
        if _dst(D, wi, DS_NIT) >= _dst(D, wi, DS_MAXITER):
            _dput(D, wi, DS_RUN, 0)
            _dput(D, wi, DS_STATUS, LP_ITERATION_LIMIT)
            return
        var low = False
        ws[D.sc + DC_WP] = ws[D.dse + p]
        ws[D.sc + DC_DELTA] = _ds_infeasible(L, D, ws, wi, p, ws[D.sc + DC_TOLP], low)
        var jp = Int(wi[D.ib + p])
        ws[D.sc + DC_TARGET] = ws[D.lo + jp] if low else ws[D.hi + jp]
        _dput(D, wi, DS_P, p)
        _dput(D, wi, DS_BELOW, 1 if low else 0)
    elif S == DS_ROW_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        _ds_candidate(L, D, ws, wi, t, _dst(D, wi, DS_P), _dst(D, wi, DS_BELOW) != 0, ws[D.sc + DC_TOL])
    elif S == DS_RATIO_PART:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var found = False
        var least = D64_ZERO
        var most = D64_ZERO
        for j in range(t * D.wc, min(D.cols, (t + 1) * D.wc)):  # native data loop (over one chunk of the columns)
            if Int(wi[D.icand + j]) == DK_NONE:
                continue
            var tj = ws[D.tj + j]
            if not found or dlt(tj, least):
                least = tj
            if not found or dgt(tj, most):
                most = tj
            found = True
        ws[D.part + t] = least
        ws[D.part + D.cc + t] = most
        wi[D.ipart + t] = Int32(1 if found else 0)
    elif S == DS_RATIO_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var found = False
        var least = D64_ZERO
        var most = D64_ZERO
        for c in range(D.cc):  # native data loop (over the chunks)
            if wi[D.ipart + c] == Int32(0):
                continue
            if not found or dlt(ws[D.part + c], least):
                least = ws[D.part + c]
            if not found or dgt(ws[D.part + D.cc + c], most):
                most = ws[D.part + D.cc + c]
            found = True
        if not found:
            _dput(D, wi, DS_RUN, 0)
            _dput(D, wi, DS_STATUS, LP_INFEASIBLE)
            return
        ws[D.sc + DC_T0] = least
        ws[D.sc + DC_TMAX] = most
        ws[D.sc + DC_TAU] = least
        _dput(D, wi, DS_BF, 1)
    elif S == DS_BF_PART:
        if _dst(D, wi, DS_RUN) == 0 or _dst(D, wi, DS_BF) == 0:
            return
        var tau = ws[D.sc + DC_TAU]
        var halving = _dst(D, wi, DS_BF) == 3  # (only then are the breakpoints beside tau asked for)
        var acc = D64_ZERO
        var last = D64_ZERO  # the greatest breakpoint not above tau
        var after = D64_INF  # the least one above it
        for j in range(t * D.wc, min(D.cols, (t + 1) * D.wc)):  # native data loop (over one chunk of the columns, ascending)
            var kind = Int(wi[D.icand + j])
            if kind == DK_NONE:
                continue
            var tj = ws[D.tj + j]
            if dgt(tj, tau):
                if halving and dlt(tj, after):
                    after = tj
                continue
            if halving and dgt(tj, last):
                last = tj
            acc = dadd(acc, D64_INF if kind == DK_OPEN else ws[D.wj + j])
        ws[D.part + t] = acc
        if halving:
            ws[D.part + D.cc + t] = last
            ws[D.part + 2 * D.cc + t] = after
    elif S == DS_BF_FIN:
        var step = _dst(D, wi, DS_BF)
        if _dst(D, wi, DS_RUN) == 0 or step == 0:
            return
        # ENOUGH: the amounts passed bring the row within tol_p of its bound (the test that calls a row feasible, D1):
        # flips that leave it short by a rounding do not make the dual unbounded
        var enough = dge(_ds_fold(ws, D.part, D.cc), dsub(ws[D.sc + DC_DELTA], ws[D.sc + DC_TOLP]))
        var tau = ws[D.sc + DC_TAU]
        if step == 1:
            # (with no boxed column every candidate's amount is infinite: the first evaluation ends the search, which
            # is what a driver that queued no further one relies on)
            if enough or _dst(D, wi, DS_BLAND) != 0 or _dst(D, wi, DS_BOXED) == 0:
                ws[D.sc + DC_TSTAR] = tau
                _dput(D, wi, DS_BF, 0)
                return
            ws[D.sc + DC_TLO] = tau
            ws[D.sc + DC_TAU] = ws[D.sc + DC_TMAX]
            _dput(D, wi, DS_BF, 2)
            return
        if step == 2:
            if not enough:
                # every candidate flips and the row is still infeasible: the dual is unbounded
                _dput(D, wi, DS_BF, 0)
                _dput(D, wi, DS_RUN, 0)
                _dput(D, wi, DS_STATUS, LP_INFEASIBLE)
                return
            ws[D.sc + DC_THI] = tau
            _dput(D, wi, DS_BF, 3)
        elif enough:
            # F is the same from the greatest breakpoint not above tau on: that one is enough too
            var last = D64_ZERO
            for c in range(D.cc):  # native data loop (over the chunks: a greatest element is exact)
                last = dmax(last, ws[D.part + D.cc + c])
            ws[D.sc + DC_THI] = last
        else:
            # F is as short up to the word before the least breakpoint above tau
            var after = ws[D.sc + DC_THI]
            for c in range(D.cc):  # native data loop (over the chunks: a least element is exact)
                if dlt(ws[D.part + 2 * D.cc + c], after):
                    after = ws[D.part + 2 * D.cc + c]
            ws[D.sc + DC_TLO] = after - UInt64(1)
        # the words of two float64 numbers that are not negative order as the numbers: halve the words between
        var low = ws[D.sc + DC_TLO]
        var high = ws[D.sc + DC_THI]
        if high - low <= UInt64(1):
            ws[D.sc + DC_TSTAR] = high
            _dput(D, wi, DS_BF, 0)
        else:
            ws[D.sc + DC_TAU] = low + (high - low) // UInt64(2)
    elif S == DS_ENTER_PART:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var bland = _dst(D, wi, DS_BLAND) != 0
        var tstar = ws[D.sc + DC_TSTAR]
        var q = -1
        var best = D64_ZERO
        var flips = 0
        for j in range(t * D.wc, min(D.cols, (t + 1) * D.wc)):  # native data loop (over one chunk of the columns)
            var kind = Int(wi[D.icand + j])
            if kind == DK_NONE:
                continue
            var tj = ws[D.tj + j]
            if deq(tj, tstar):
                var size = dabs(ws[D.arow + j])
                if q < 0 or (not bland and dgt(size, best)):
                    q = j
                    best = size
            elif kind == DK_BOXED and not bland and dlt(tj, tstar):
                wi[D.icand + j] = Int32(DK_FLIP)
                flips += 1
        ws[D.part + t] = best
        wi[D.ipart + t] = Int32(q)
        wi[D.ipart + D.cc + t] = Int32(flips)
    elif S == DS_ENTER_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var bland = _dst(D, wi, DS_BLAND) != 0
        var q = -1
        var best = D64_ZERO
        var flips = 0
        for c in range(D.cc):  # native data loop (over the chunks, ascending)
            flips += Int(wi[D.ipart + D.cc + c])
            var j = Int(wi[D.ipart + c])
            if j >= 0 and (q < 0 or (not bland and dgt(ws[D.part + c], best))):
                q = j
                best = ws[D.part + c]
        if q < 0:
            # (t* is a candidate's own breakpoint, so one stands there: a NaN breakpoint alone reaches this, and it
            # says nothing of the problem: numerical difficulties, not "infeasible")
            _dput(D, wi, DS_RUN, 0)
            _dput(D, wi, DS_STATUS, LP_NUMERICAL)
            return
        _dput(D, wi, DS_Q, q)
        _dput(D, wi, DS_NFLIP, flips)
        # D3: a step that is not above tol
        if not dgt(ws[D.sc + DC_TSTAR], ws[D.sc + DC_TOL]):
            var stall = _dst(D, wi, DS_STALL) + 1
            _dput(D, wi, DS_STALL, stall)
            if stall > D.cols + m:
                _dput(D, wi, DS_BLAND, 1)
        else:
            _dput(D, wi, DS_STALL, 0)
        ws[D.sc + DC_THETA] = ddiv(ws[D.d + q], ws[D.arow + q])
        ws[D.sc + DC_XQ] = ws[D.xv + q]
    elif S == DS_FLIP_FIN:
        if not _ds_gate(D, wi, DG_FLIP):
            return
        var acc = _ds_fold(ws, D.part + t * D.cn, D.cn)
        if Int(wi[D.icand + n + t]) == DK_FLIP:
            acc = dadd(acc, _ds_flip_change(D, ws, n + t))
        ws[D.tmp + t] = acc
    elif S == DS_FLIP_XB:
        if not _ds_gate(D, wi, DG_FLIP):
            return
        ws[L.xb + t] = dsub(ws[L.xb + t], _ds_fold(ws, D.part + t * D.cr, D.cr))
    elif S == DS_FLIP_SET:
        if not _ds_gate(D, wi, DG_FLIP):
            return
        if Int(wi[D.icand + t]) == DK_FLIP:
            # the other bound ITSELF, never x + (hi - lo): that sum is rounded, and a column a rounding beside its
            # bound is at neither one for DS_ROW_FIN, so it could not enter again (audit w996a)
            if deq(ws[D.xv + t], ws[D.lo + t]):
                ws[D.xv + t] = ws[D.hi + t]
            else:
                ws[D.xv + t] = ws[D.lo + t]
    elif S == DS_COL_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var q = _dst(D, wi, DS_Q)
        if q < n:
            ws[L.col + t] = _ds_fold(ws, D.part + t * D.cr, D.cr)
        else:
            ws[L.col + t] = dadd(D64_ZERO, ws[L.binv + t * m + q - n])  # + 0: the fold's word of a -0
    elif S == DS_D_UPDATE:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var theta = ws[D.sc + DC_THETA]
        if t == _dst(D, wi, DS_Q):
            ws[D.d + t] = D64_ZERO
        elif t == Int(wi[D.ib + _dst(D, wi, DS_P)]):
            ws[D.d + t] = dneg(theta)  # the leaving column's
        elif Int(wi[D.ipos + t]) < 0:
            ws[D.d + t] = dsub(ws[D.d + t], dmul(theta, ws[D.arow + t]))
    elif S == DS_PIVOT_ROW:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var p = _dst(D, wi, DS_P)
        var piv = ws[L.col + p]
        var v = ddiv(ws[L.binv + p * m + t], piv)
        ws[L.binv + p * m + t] = v
        ws[D.prow + t] = v
        if t == 0:
            # the pivot on (x_p - its bound): the entering column's step
            ws[D.sc + DC_XBP] = ddiv(dsub(ws[L.xb + p], ws[D.sc + DC_TARGET]), piv)
    elif S == DS_PIVOT_REST:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var p = _dst(D, wi, DS_P)
        var step = ws[D.sc + DC_XBP]
        if t == p:
            ws[L.xb + p] = dadd(ws[D.sc + DC_XQ], step)
        else:
            if not ds_row_operation(L, D, ws, t, step):
                return  # (the row, its value and its weight are as they were)
        var edge = _dst(D, wi, DS_EDGE)
        if edge == LP_EDGE_STEEPEST:
            ws[D.dse + t] = _ds_weight(L, ws, m, t)
        elif edge == LP_EDGE_DEVEX:
            ws[D.dse + t] = _ds_devex(L, D, ws, t, p)
    elif S == DS_PIVOT_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var p = _dst(D, wi, DS_P)
        var q = _dst(D, wi, DS_Q)
        var jp = Int(wi[D.ib + p])
        wi[D.ib + p] = Int32(q)
        ws[D.xv + jp] = ws[D.sc + DC_TARGET]
        wi[D.ipos + jp] = Int32(-1)
        wi[D.ipos + q] = Int32(p)
        _dput(D, wi, DS_NFLIP, 0)
        ds_count_pivot(D, wi)
    elif S == DS_RES_FIN:
        if not _ds_gate(D, wi, DG_TEST):
            return
        var acc = D64_ZERO if _dst(D, wi, DS_ZERO) != 0 else ws[L.rhs + t]
        for c in range(D.cn):  # native data loop (over the chunks, ascending)
            acc = dsub(acc, ws[D.part + t * D.cn + c])
        var rs = Int(wi[D.ipos + n + t])
        var s = ws[D.xv + n + t]
        if rs >= 0:
            s = ws[L.xb + rs]
        ws[D.tmp + t] = dabs(dsub(acc, s))
    elif S == DS_RES_MAX:
        if not _ds_gate(D, wi, DG_TEST):
            return
        var worst = D64_ZERO
        for k in range(m):  # native data loop (over the rows: a greatest element is exact)
            if dgt(ws[D.tmp + k], worst):
                worst = ws[D.tmp + k]
        _dput(D, wi, DS_REFAC, 1 if dgt(worst, ws[D.sc + DC_RLIMIT]) else 0)
    elif S == DS_LU_LOAD:
        if _dst(D, wi, DS_REFAC) != 1:
            return
        for r in range(m):  # native data loop (over row t of B: its column r the basis column of row r)
            var j = Int(wi[D.ib + r])
            if j < n:
                ws[L.lu + t * m + r] = ws[L.s + t * n + j]
            else:
                ws[L.lu + t * m + r] = D64_ONE if j - n == t else D64_ZERO
        wi[D.iperm + t] = Int32(t)
        if t == 0:
            _dput(D, wi, DS_LU_OK, 1)
            _dput(D, wi, DS_SINCE, 0)
    elif S == DS_LU_PIV_PART:
        if _dst(D, wi, DS_REFAC) != 1 or _dst(D, wi, DS_LU_OK) == 0:
            return
        var p = -1
        var big = D64_ZERO
        for i in range(max(arg, t * D.wr), min(m, (t + 1) * D.wr)):  # native data loop (over one chunk of the rows from the diagonal)
            var v = dabs(ws[L.lu + i * m + arg])
            if p < 0 or dgt(v, big):
                p = i
                big = v
        ws[D.part + t] = big
        wi[D.ipart + t] = Int32(p)
    elif S == DS_LU_PIV_FIN:
        if _dst(D, wi, DS_REFAC) != 1 or _dst(D, wi, DS_LU_OK) == 0:
            return
        var p = -1
        var big = D64_ZERO
        for c in range(D.cr):  # native data loop (over the chunks, ascending: the first of equal ones)
            var i = Int(wi[D.ipart + c])
            if i >= 0 and (p < 0 or dgt(ws[D.part + c], big)):
                p = i
                big = ws[D.part + c]
        if p < 0 or not dgt(big, D64_ZERO):
            _dput(D, wi, DS_LU_OK, 0)  # a zero or NaN pivot: B^-1 stays as it was
            return
        _dput(D, wi, DS_LU_P, p)
        var held = wi[D.iperm + arg]
        wi[D.iperm + arg] = wi[D.iperm + p]
        wi[D.iperm + p] = held
    elif S == DS_LU_SWAP:
        if _dst(D, wi, DS_REFAC) != 1 or _dst(D, wi, DS_LU_OK) == 0:
            return
        var p = _dst(D, wi, DS_LU_P)
        if p != arg:
            var held = ws[L.lu + arg * m + t]
            ws[L.lu + arg * m + t] = ws[L.lu + p * m + t]
            ws[L.lu + p * m + t] = held
    elif S == DS_LU_ELIM:
        if _dst(D, wi, DS_REFAC) != 1 or _dst(D, wi, DS_LU_OK) == 0 or t <= arg:
            return
        var mult = ddiv(ws[L.lu + t * m + arg], ws[L.lu + arg * m + arg])
        ws[L.lu + t * m + arg] = mult
        if deq(mult, D64_ZERO):
            return
        for k in range(arg + 1, m):  # native data loop (over row t, ascending)
            ws[L.lu + t * m + k] = trsm_term_d64(mult, ws[L.lu + arg * m + k], ws[L.lu + t * m + k])
    elif S == DS_INV_INIT:
        if not _ds_gate(D, wi, DG_REFAC):
            return
        var one = Int(wi[D.iperm + t])
        for kc in range(m):  # native data loop (over row t of P)
            ws[L.binv + t * m + kc] = D64_ONE if kc == one else D64_ZERO
    elif S == DS_INV_FWD:
        if not _ds_gate(D, wi, DG_REFAC):
            return
        var v = ws[L.binv + arg * m + t]
        for k in range(arg):  # native data loop (over the solved rows, ascending)
            var l = ws[L.lu + arg * m + k]
            if not deq(l, D64_ZERO):  # (a row the factor does not name takes nothing: a basis is mostly logical columns)
                v = trsm_term_d64(l, ws[L.binv + k * m + t], v)
        ws[L.binv + arg * m + t] = v
    elif S == DS_INV_BACK:
        if not _ds_gate(D, wi, DG_REFAC):
            return
        var v = ws[L.binv + arg * m + t]
        for k in range(arg + 1, m):  # native data loop (over the solved rows, ascending)
            var l = ws[L.lu + arg * m + k]
            if not deq(l, D64_ZERO):  # (as DS_INV_FWD)
                v = trsm_term_d64(l, ws[L.binv + k * m + t], v)
        ws[L.binv + arg * m + t] = ddiv(v, ws[L.lu + arg * m + arg])
    elif S == DS_DSE:
        if not _ds_gate(D, wi, arg):
            return
        ws[D.dse + t] = _ds_weight(L, ws, m, t) if _dst(D, wi, DS_EDGE) == LP_EDGE_STEEPEST else D64_ONE
    else:
        # DS_REFAC_END
        _dput(D, wi, DS_REFAC, 0)


@always_inline
def _ds_candidate(L: SxLayout, D: DsLayout, ws: VW, wi: VI, t: Int, p: Int, below: Bool, tol: D64):
    """D2: column t of the pivot row p, whether it is a candidate, its breakpoint and its amount. `below`: the leaving
    row is under its lower bound."""
    var kind = DK_NONE
    if Int(wi[D.ipos + t]) < 0:
        var a = D64_ZERO
        if t < D.n:
            a = _ds_fold(ws, D.part + t, D.cr, D.n)
        else:
            a = ws[L.binv + p * D.m + t - D.n]  # row p of B^-1 itself
        ws[D.arow + t] = a
        var lo = ws[D.lo + t]
        var hi = ws[D.hi + t]
        if not deq(lo, hi):
            var at = dneg(a) if below else a
            var lf = _finite(lo)
            var uf = _finite(hi)
            var x = ws[D.xv + t]
            var unbound = not lf and not uf
            var rises = (unbound or (lf and deq(x, lo))) and dgt(at, tol)
            var falls = (unbound or (uf and deq(x, hi))) and dlt(at, dneg(tol))
            if rises or falls:
                ws[D.tj + t] = ddiv(dabs(ws[D.d + t]), dabs(a))
                kind = DK_OPEN
                if lf and uf:
                    kind = DK_BOXED
                    ws[D.wj + t] = dmul(dabs(a), dsub(hi, lo))
    wi[D.icand + t] = Int32(kind)


@always_inline
def _ds_leaves(D: DsLayout, wi: VI, bland: Bool, p: Int, best: D64, r: Int, key: D64) -> Bool:
    """D1 (D3 once stalled): whether row r, of quotient `key`, leaves before row p, of quotient `best` (p < 0: none
    yet)."""
    if p < 0:
        return True
    var jb = Int(wi[D.ib + r])
    var jp = Int(wi[D.ib + p])
    if bland:
        return jb < jp
    return dgt(key, best) or (deq(key, best) and jb < jp)


@always_inline
def _ds_flip_change(D: DsLayout, ws: VW, j: Int) -> D64:
    """What a flipping column's value changes by: to its other bound."""
    var lo = ws[D.lo + j]
    var hi = ws[D.hi + j]
    if deq(ws[D.xv + j], lo):
        return dsub(hi, lo)
    return dsub(lo, hi)


@always_inline
def ds_count_pivot(D: DsLayout, wi: VI):
    """A pivot of a run counted, and D5's rule: what the basis is owed now (one integer compare a pivot otherwise)."""
    _dput(D, wi, DS_NIT, _dst(D, wi, DS_NIT) + 1)
    var since = _dst(D, wi, DS_SINCE) + 1
    _dput(D, wi, DS_SINCE, since)
    var again = 0
    if since >= D.m:
        again = 1
    elif 2 * since == D.m + (D.m & 1):
        again = 2
    _dput(D, wi, DS_REFAC, again)


@always_inline
def ds_row_operation(L: SxLayout, D: DsLayout, ws: VW, t: Int, step: D64) -> Bool:
    """A pivot's row operation on row t (not the pivot's own) of B^-1 and of x_B: each less a_t times the scaled pivot
    row, `step` the entering column's step. False, and nothing written, for a row whose entry a_t is 0."""
    var a = ws[L.col + t]
    if deq(a, D64_ZERO):
        return False
    var m = D.m
    for k in range(m):  # native data loop (over row t)
        ws[L.binv + t * m + k] = dsub(ws[L.binv + t * m + k], dmul(a, ws[D.prow + k]))
    ws[L.xb + t] = dsub(ws[L.xb + t], dmul(a, step))
    return True


@always_inline
def _ds_weight(L: SxLayout, ws: VW, m: Int, r: Int) -> D64:
    """D1's weight of row r: |row r of B^-1|^2, folded ascending (one thread owns the whole sum)."""
    var acc = D64_ZERO
    for k in range(m):  # native data loop (over row r, ascending)
        var v = ws[L.binv + r * m + k]
        acc = dadd(acc, dmul(v, v))
    return acc


@always_inline
def _ds_devex(L: SxLayout, D: DsLayout, ws: VW, t: Int, p: Int) -> D64:
    """D1's devex weight of row t after a pivot on row p: from words the earlier stages wrote, and row t's own weight."""
    var piv = ws[L.col + p]
    var wp = ws[D.sc + DC_WP]
    if t == p:
        return dmax(ddiv(wp, dmul(piv, piv)), D64_ONE)
    var ratio = ddiv(ws[L.col + t], piv)
    return dmax(ws[D.dse + t], dmul(dmul(ratio, ratio), wp))


@always_inline
def ds_add_row(ws: VW, dst: Int, row: Int, scale: D64, lo: Int, hi: Int):
    """Words lo to hi of the row at ws[row ..], times `scale`, onto the sums at ws[dst ..]: one term of each column's fold,
    the row read in its own order."""
    for u in range(lo, hi):  # native data loop (over the columns of one row)
        ws[dst + u] = dadd(ws[dst + u], dmul(scale, ws[row + u]))


@always_inline
def ds_block[S: Int](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int, c: Int, lo: Int, hi: Int):
    """Columns lo to hi of stage S (its chunk c of the rows, where it has chunks), for a thread that owns them all: the
    words `ds_cell[S]` writes a column at a time, each column's terms in the same ascending order from the same +0, but
    the matrix is read A ROW AT A TIME, in its own order (a cell reads one word of every row), and the state's words
    are read once. The stage's gate is the caller's (`ds_go`)."""
    var n = D.n
    var m = D.m
    comptime if S == DS_PI_PART or S == DS_D_PART or S == DS_ROW_PART:
        var dst = D.part + c * (m if S == DS_PI_PART else n)
        for u in range(lo, hi):  # native data loop (over the columns)
            ws[dst + u] = D64_ZERO
        var v_at = L.pi
        comptime if S == DS_ROW_PART:
            v_at = L.binv + _dst(D, wi, DS_P) * m  # row p of B^-1
        for k in range(c * D.wr, min(m, (c + 1) * D.wr)):  # native data loop (over one chunk of the rows, ascending)
            comptime if S == DS_PI_PART:
                var jb = Int(wi[D.ib + k])
                if jb < n and not deq(ws[L.cost + jb], D64_ZERO):
                    ds_add_row(ws, dst, L.binv + k * m, ws[L.cost + jb], lo, hi)
            else:
                var v = ws[v_at + k]
                if not deq(v, D64_ZERO):  # (a zero adds only zeros to a fold that began at +0)
                    ds_add_row(ws, dst, L.s + k * n, v, lo, hi)
    elif S == DS_INV_FWD or S == DS_INV_BACK:
        var row = L.binv + arg * m
        var first = 0 if S == DS_INV_FWD else arg + 1
        var end = arg if S == DS_INV_FWD else m
        for k in range(first, end):  # native data loop (over the solved rows, ascending)
            var l = ws[L.lu + arg * m + k]
            if deq(l, D64_ZERO):  # (the cells' own rule)
                continue
            for u in range(lo, hi):  # native data loop (over the right-hand sides)
                ws[row + u] = trsm_term_d64(l, ws[L.binv + k * m + u], ws[row + u])
        comptime if S == DS_INV_BACK:
            var piv = ws[L.lu + arg * m + arg]
            for u in range(lo, hi):  # native data loop (over the right-hand sides)
                ws[row + u] = ddiv(ws[row + u], piv)
    elif S == DS_ROW_FIN:
        var p = _dst(D, wi, DS_P)
        var below = _dst(D, wi, DS_BELOW) != 0
        var tol = ws[D.sc + DC_TOL]
        for u in range(lo, hi):  # native data loop (over the columns)
            _ds_candidate(L, D, ws, wi, u, p, below, tol)
    elif S == DS_D_UPDATE:
        # (the entering and the leaving column's own words are `ds_go`'s, after every block)
        var theta = ws[D.sc + DC_THETA]
        for u in range(lo, hi):  # native data loop (over the columns)
            if Int(wi[D.ipos + u]) < 0:
                ws[D.d + u] = dsub(ws[D.d + u], dmul(theta, ws[D.arow + u]))
    else:
        # DS_PIVOT_ROW (the entering column's step is `ds_go`'s)
        var p = _dst(D, wi, DS_P)
        var piv = ws[L.col + p]
        for u in range(lo, hi):  # native data loop (over row p of B^-1)
            var v = ddiv(ws[L.binv + p * m + u], piv)
            ws[L.binv + p * m + u] = v
            ws[D.prow + u] = v


@always_inline
def _ds_cells[S: Int, PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int):
    """Stage S by its cells, from the first that has work."""
    var first = ds_first[S](arg)
    var count = ds_count[S](D) - first
    comptime if PAR:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm L, imm D, imm ws, imm wi, imm arg, imm first}:
            ds_cell[S](L, D, ws, wi, arg, first + t)

        host_parallelize(unit, count, count * ds_span[S](D))
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            ds_cell[S](L, D, ws, wi, arg, first + t)


@always_inline
def _ds_blocks[S: Int, PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int):
    """Stage S by its blocks (`ds_block`): the calling thread takes every column at once, a host worker DS_BLOCK."""
    var width = D.m
    var chunks = 1
    comptime if S == DS_D_PART or S == DS_ROW_PART:
        width = D.n
    elif S == DS_ROW_FIN or S == DS_D_UPDATE:
        width = D.cols
    comptime if S == DS_PI_PART or S == DS_D_PART or S == DS_ROW_PART:
        chunks = D.cr
    comptime if PAR:
        from core.host_parallel import host_parallelize

        var across = (width + DS_BLOCK - 1) // DS_BLOCK

        def unit(t: Int) {imm L, imm D, imm ws, imm wi, imm arg, imm across, imm width}:
            var c = t // across
            var lo = (t - c * across) * DS_BLOCK
            ds_block[S](L, D, ws, wi, arg, c, lo, min(width, lo + DS_BLOCK))

        host_parallelize(unit, chunks * across, ds_count[S](D) * ds_span[S](D))
    else:
        for c in range(chunks):  # native data loop (over the chunks of the rows)
            ds_block[S](L, D, ws, wi, arg, c, 0, width)


@always_inline
def ds_go[S: Int, PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int):
    """Stage S in the calling thread, or (`PAR`: on the host, one large problem) across the host's workers. The cells of
    a stage are independent, so which thread runs a cell moves no word. A stage whose cells each walk down a COLUMN of a
    block kept by rows runs by blocks instead, a row at a time (`ds_block`: the same words); the column B^-1 is taken
    against is gathered once a pivot, where each device thread of a launch reads it in place."""
    comptime if (S == DS_PI_PART or S == DS_D_PART or S == DS_ROW_PART or S == DS_ROW_FIN or S == DS_INV_FWD
                 or S == DS_INV_BACK or S == DS_D_UPDATE or S == DS_PIVOT_ROW):
        comptime if S == DS_PI_PART or S == DS_D_PART:
            if not _ds_gate(D, wi, arg):
                return
        elif S == DS_INV_FWD or S == DS_INV_BACK:
            if not _ds_gate(D, wi, DG_REFAC):
                return
        else:
            if _dst(D, wi, DS_RUN) == 0:
                return
        _ds_blocks[S, PAR](L, D, ws, wi, arg)
        comptime if S == DS_D_UPDATE:
            ws[D.d + _dst(D, wi, DS_Q)] = D64_ZERO
            ws[D.d + Int(wi[D.ib + _dst(D, wi, DS_P)])] = dneg(ws[D.sc + DC_THETA])  # the leaving column's
        elif S == DS_PIVOT_ROW:
            # the pivot on (x_p - its bound): the entering column's step
            var p = _dst(D, wi, DS_P)
            ws[D.sc + DC_XBP] = ddiv(dsub(ws[L.xb + p], ws[D.sc + DC_TARGET]), ws[L.col + p])
    elif S == DS_COL_PART:
        var q = _dst(D, wi, DS_Q)
        if _dst(D, wi, DS_RUN) == 0 or q >= D.n:
            return  # (a logical column takes its column of B^-1: DS_COL_FIN)
        for k in range(D.m):  # native data loop (over the rows, once a pivot)
            ws[D.tmp + k] = ws[L.s + k * D.n + q]
        _ds_cells[DS_XB_PART, PAR](L, D, ws, wi, DG_ALWAYS)  # B^-1 against `tmp`: the same chunks, the same terms
    else:
        _ds_cells[S, PAR](L, D, ws, wi, arg)


@always_inline
def _ds_reduced[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, gate: Int):
    """The prices pi = c_B' B^-1, then the reduced costs d_j = c_j - pi'a_j of every nonbasic column (0 for a basic
    one), by the blocked folds."""
    ds_go[DS_PI_PART, PAR](L, D, ws, wi, gate)
    ds_go[DS_PI_FIN, PAR](L, D, ws, wi, gate)
    ds_go[DS_D_PART, PAR](L, D, ws, wi, gate)
    ds_go[DS_D_FIN, PAR](L, D, ws, wi, gate)


@always_inline
def _ds_basic_values[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, gate: Int):
    """x_B = B^-1 (b - N x_N) with every nonbasic column where it stands."""
    ds_go[DS_BV_PART, PAR](L, D, ws, wi, gate)
    ds_go[DS_BV_FIN, PAR](L, D, ws, wi, gate)
    ds_go[DS_XB_PART, PAR](L, D, ws, wi, gate)
    ds_go[DS_XB_FIN, PAR](L, D, ws, wi, gate)


@always_inline
def ds_factor[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI):
    """D5's factorization: the basis factored again, B^-1 and x_B from it (each stage tests for itself whether the
    factorization is due and stands; `DS_REFAC_END` closes it). The primal simplex method's too."""
    var m = D.m
    ds_go[DS_LU_LOAD, PAR](L, D, ws, wi, 0)
    for j in range(m):  # native data loop (over the columns of the factors)
        ds_go[DS_LU_PIV_PART, PAR](L, D, ws, wi, j)
        ds_go[DS_LU_PIV_FIN, PAR](L, D, ws, wi, j)
        ds_go[DS_LU_SWAP, PAR](L, D, ws, wi, j)
        ds_go[DS_LU_ELIM, PAR](L, D, ws, wi, j)
    ds_go[DS_INV_INIT, PAR](L, D, ws, wi, 0)
    for i in range(1, m):  # native data loop (forward substitution, a row of every right-hand side at a time)
        ds_go[DS_INV_FWD, PAR](L, D, ws, wi, i)
    for back in range(m):  # native data loop (back substitution, the last row first)
        ds_go[DS_INV_BACK, PAR](L, D, ws, wi, m - 1 - back)
    _ds_basic_values[PAR](L, D, ws, wi, DG_REFAC)


@always_inline
def _ds_refactor[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI):
    """D5: `ds_factor`, then the weights and the reduced costs from the new B^-1."""
    ds_factor[PAR](L, D, ws, wi)
    ds_go[DS_DSE, PAR](L, D, ws, wi, DG_REFAC)
    _ds_reduced[PAR](L, D, ws, wi, DG_REFAC)
    ds_go[DS_REFAC_END, PAR](L, D, ws, wi, 0)


@always_inline
def _ds_run[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, zero_rhs: Bool, kept: Int) -> Int:
    """Dual simplex pivots on the working bounds until every basic value is within them (0), a leaving row has no
    entering column (LP_INFEASIBLE: the dual is unbounded) or the iteration limit (LP_ITERATION_LIMIT). `zero_rhs`:
    the rows' right-hand side is 0 (the box subproblem). `kept`: `ds_solve`'s. optimize/lp_drive.mojo `drive_ds_run` queues these
    stages in this order."""
    ds_go[DS_RUN_BEGIN, PAR](L, D, ws, wi, kept + (1 if zero_rhs else 0))
    while True:  # native data loop (over the pivots, at most maxiter in all)
        # D1
        ds_go[DS_LEAVE_PART, PAR](L, D, ws, wi, 0)
        ds_go[DS_LEAVE_FIN, PAR](L, D, ws, wi, 0)
        if _dst(D, wi, DS_RUN) == 0:
            break
        # D2: the pivot row, the candidates, t*
        ds_go[DS_ROW_PART, PAR](L, D, ws, wi, 0)
        ds_go[DS_ROW_FIN, PAR](L, D, ws, wi, 0)
        ds_go[DS_RATIO_PART, PAR](L, D, ws, wi, 0)
        ds_go[DS_RATIO_FIN, PAR](L, D, ws, wi, 0)
        while _dst(D, wi, DS_RUN) != 0 and _dst(D, wi, DS_BF) != 0:  # small-loop(at most 65 evaluations of F)
            ds_go[DS_BF_PART, PAR](L, D, ws, wi, 0)
            ds_go[DS_BF_FIN, PAR](L, D, ws, wi, 0)
        ds_go[DS_ENTER_PART, PAR](L, D, ws, wi, 0)
        ds_go[DS_ENTER_FIN, PAR](L, D, ws, wi, 0)
        if _dst(D, wi, DS_RUN) == 0:
            break
        # the flips, then the pivot
        if _dst(D, wi, DS_NFLIP) > 0:
            ds_go[DS_FLIP_PART, PAR](L, D, ws, wi, 0)
            ds_go[DS_FLIP_FIN, PAR](L, D, ws, wi, 0)
            ds_go[DS_XB_PART, PAR](L, D, ws, wi, DG_FLIP)
            ds_go[DS_FLIP_XB, PAR](L, D, ws, wi, 0)
            ds_go[DS_FLIP_SET, PAR](L, D, ws, wi, 0)
        ds_go[DS_COL_PART, PAR](L, D, ws, wi, 0)
        ds_go[DS_COL_FIN, PAR](L, D, ws, wi, 0)
        ds_go[DS_D_UPDATE, PAR](L, D, ws, wi, 0)
        ds_go[DS_PIVOT_ROW, PAR](L, D, ws, wi, 0)
        ds_go[DS_PIVOT_REST, PAR](L, D, ws, wi, 0)
        ds_go[DS_PIVOT_FIN, PAR](L, D, ws, wi, 0)
        # D5
        if _dst(D, wi, DS_REFAC) == 2:
            ds_go[DS_RES_PART, PAR](L, D, ws, wi, 0)
            ds_go[DS_RES_FIN, PAR](L, D, ws, wi, 0)
            ds_go[DS_RES_MAX, PAR](L, D, ws, wi, 0)
        if _dst(D, wi, DS_REFAC) == 1:
            _ds_refactor[PAR](L, D, ws, wi)
    return _dst(D, wi, DS_STATUS)


@always_inline
def _ds_start[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, box: Bool):
    """A phase's start: the working bounds (`box`: the subproblem's), every nonbasic column at the bound its reduced
    cost wants, x_B from them."""
    ds_go[DS_CLEAR, PAR](L, D, ws, wi, -1)
    ds_go[DS_BOUNDS, PAR](L, D, ws, wi, 1 if box else 0)
    ds_go[DS_PLACE, PAR](L, D, ws, wi, 0)
    _ds_basic_values[PAR](L, D, ws, wi, DG_ALWAYS)


@always_inline
def _ds_dual_feasible[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI) -> Bool:
    """Whether the reduced costs suit the solve's bounds (`DS_FEAS`)."""
    ds_go[DS_CLEAR, PAR](L, D, ws, wi, -1)
    ds_go[DS_FEAS, PAR](L, D, ws, wi, 0)
    return _dst(D, wi, DS_MARK) == 0


@always_inline
def ds_duals_suit[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, bounds_at: Int) -> Bool:
    """After a solve that ended 0 on bounds inside the ones at ws[bounds_at] (n lower words, then n upper): the
    prices and the reduced costs again from the basis, and whether they suit THOSE bounds where each nonbasic column
    stands. True: the basis is optimal for that problem, and its prices are that problem's marginals (the
    interior-point method's crossover, optimize/ipm_body.mojo I6)."""
    _ds_reduced[PAR](L, D, ws, wi, DG_ALWAYS)
    ds_go[DS_CLEAR, PAR](L, D, ws, wi, -1)
    ds_go[DS_SUIT, PAR](L, D, ws, wi, bounds_at)
    return _dst(D, wi, DS_MARK) == 0


@always_inline
def ds_load_row(L: SxLayout, ws: VW, n: Int, mub: Int, i: Int, aubb: VW, bubb: VW, aeqb: VW, beqb: VW):
    """Row i of the rows' block and its right-hand side, from the caller's arrays."""
    var src = aeqb.words_from((i - mub) * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
    var r = D64_ZERO
    if i < mub:
        src = aubb.words_from(i * n)
        r = bubb[i]
    else:
        r = beqb[i - mub]
    for j in range(n):  # native data loop (over row i)
        ws[L.s + i * n + j] = src[j]
    ws[L.rhs + i] = r


@always_inline
def ds_load(L: SxLayout, ws: VW, n: Int, mub: Int, m: Int, aubb: VW, bubb: VW, aeqb: VW, beqb: VW):
    """The rows' block and the right-hand sides of one problem, once per problem."""
    for i in range(m):  # native data loop (over the constraint rows)
        ds_load_row(L, ws, n, mub, i, aubb, bubb, aeqb, beqb)


@always_inline
def ds_load_column(D: DsLayout, ws: VW, j: Int, cb: VW, lbb: VW, ubb: VW):
    """Variable j's cost and bounds into the solve's words."""
    ws[D.cc0 + j] = cb[j]
    ws[D.clo + j] = lbb[j]
    ws[D.chi + j] = ubb[j]


@always_inline
def ds_tolerances(D: DsLayout, ws: VW, tol: D64, tolp: D64):
    """The solve's two tolerances into the state's words (once per problem)."""
    ws[D.sc + DC_TOL] = tol
    ws[D.sc + DC_TOLP] = tolp


@always_inline
def ds_solve[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, maxiter: Int, mut nit: Int, kept: Int = 0) -> Int:
    """One solve of the loaded rows with the cost and the bounds in the solve's words (`ds_load_column`; a branch and
    bound node writes its own bounds there: optimize/milp_body.mojo), from the logical basis (B^-1 = I): the module
    note's phases. Returns 0 (optimal: the basis, x_B and the nonbasic values hold the answer), LP_INFEASIBLE,
    LP_UNBOUNDED, LP_ITERATION_LIMIT or LP_NUMERICAL; the solve's pivots are added to `nit`. `kept`, DS_KEPT: it begins with the basis, B^-1 and
    the weights the last solve of these rows left, not with the logical basis. optimize/lp_drive.mojo `drive_ds_solve` queues
    these stages in this order."""
    ds_go[DS_CLEAR, PAR](L, D, ws, wi, maxiter)
    ds_go[DS_INIT, PAR](L, D, ws, wi, kept)
    _ds_reduced[PAR](L, D, ws, wi, DG_ALWAYS)
    var status = 0
    var certain = True
    # the phases, one after another: 1 the box subproblem (only when the logical basis is not dual feasible), 2 the
    # caller's bounds. (One loop holds the one run: a kernel that held a run a phase would hold the method twice)
    var phase = 2 if _ds_dual_feasible[PAR](L, D, ws, wi) else 1
    while phase <= 2:  # small-loop(the two phases)
        _ds_start[PAR](L, D, ws, wi, phase == 1)
        if phase == 2 and status != 0:
            break  # the limit fell in phase 1: the last point is the basis on the caller's rows and bounds
        var ended = _ds_run[PAR](L, D, ws, wi, phase == 1, kept)
        if phase == 1:
            # (the box subproblem holds x = 0, so "infeasible" there is rounding, not an answer about the problem)
            status = LP_NUMERICAL if ended == LP_INFEASIBLE else ended
            if status == 0:
                _ds_reduced[PAR](L, D, ws, wi, DG_ALWAYS)
                if not _ds_dual_feasible[PAR](L, D, ws, wi):
                    # dual infeasible: infeasible or unbounded, decided by the zero-cost problem
                    certain = False
                    ds_go[DS_ZERO_COST, PAR](L, D, ws, wi, 0)
        else:
            status = ended
            if status == 0 and not certain:
                status = LP_UNBOUNDED
        phase += 1
    nit += _dst(D, wi, DS_NIT)
    return status


@always_inline
def ds_point_cell(L: SxLayout, D: DsLayout, ws: VW, wi: VI, j: Int) -> D64:
    """x_j after a solve: a nonbasic column's bound, a basic one's value."""
    var r = Int(wi[D.ipos + j])
    if r >= 0:
        return dcanon(ws[L.xb + r])
    return dcanon(ws[D.xv + j])


@always_inline
def ds_point(L: SxLayout, D: DsLayout, ws: VW, wi: VI, xob: VW):
    """x after a solve."""
    for j in range(D.n):  # native data loop (over the variables)
        xob[j] = ds_point_cell(L, D, ws, wi, j)


@always_inline
def ds_prices[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI):
    """The optimal basis's prices into the layout's `pi` (the marginals d fun / d b)."""
    ds_go[DS_PI_PART, PAR](L, D, ws, wi, DG_ALWAYS)
    ds_go[DS_PI_FIN, PAR](L, D, ws, wi, DG_ALWAYS)


@always_inline
def opt_dual_simplex_one[PAR: Bool](bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, xo: VW,
                                    dual: VW, info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """Problem `bidx` of the batch (the plan words `pw` and the two tolerance words `pf` of the simplex operation);
    writes x_out[bidx], dual_out[bidx] (marginals d fun / d b, scipy's sign, then the residuals and the bounds'
    blocks) and info[bidx]. `ws` / `wi` are this problem's own workspace slices. `PAR`: the stages across the
    host's workers (one large problem on the host)."""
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
    var L = _layout_at(0, m, n)
    var D = ds_layout(L, 0, n, mub, m)
    ds_load(L, ws, n, mub, m, aubb, bubb, aeqb, beqb)
    for j in range(n):  # native data loop (over the variables)
        ds_load_column(D, ws, j, cb, lbb, ubb)
    ds_tolerances(D, ws, pf[SF_TOL], pf[SF_PRIMAL])
    var nit = 0
    var status = ds_solve[PAR](L, D, ws, wi, maxiter, nit)
    ds_point(L, D, ws, wi, xob)
    # the marginals: d fun / d b_i = pi_i (the prices of the optimal basis; NaN unless solved)
    if status == 0:
        ds_prices[PAR](L, D, ws, wi)
    for i in range(m):  # native data loop (over the constraint rows)
        if status == 0:
            db[i] = dcanon(ws[L.pi + i])
        else:
            db[i] = D64_NAN
    lp64_publish(status, nit, D64_ZERO, D64_ZERO, D64_ZERO, LP_SOLVER_DUAL_SIMPLEX, n, mub, meq, cb, aubb, bubb,
                 aeqb, beqb, lbb, ubb, xob, db, dual.words_from(Int(pw[SW_BATCH]) * 2 * m).words_from(bidx * 4 * n), ib)


@always_inline
def opt_dual_simplex_problem(bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, xo: VW,
                             dual: VW, info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """`opt_dual_simplex_one`, every stage in the calling thread: what a device thread and a host task of a batch
    run."""
    opt_dual_simplex_one[False](bidx, c_in, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws, wi)
