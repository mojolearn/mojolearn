# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the primal-dual hybrid gradient method for one linear program (scipy.optimize.linprog's
method='pdlp'; the solve inside portfolio.min_cvar and its kin), as PDLP runs it: Chambolle and Pock's iteration with
PDLP's preconditioning, primal weight and restarts to the average (sources: PROVENANCE.md). Lane w1006, 2026-12-28:
written again IN STAGES, so that one large program uses every device thread (docs/plans/OPEN_WORK_0.9.2.md E3).

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

THE ALGORITHM (float32, the restarted average PDHG with PDLP's adaptive step and checks at a fixed frequency):
  * Ruiz equilibration of K = [A_ub; A_eq] (`scaling` passes of the row and column max-norms, simultaneous), the
    costs, right-hand sides and bounds scaled with it (an infinite bound, |v| >= 1e30, keeps its word).
  * tau = eta / omega, sigma = eta * omega, omega the primal weight (||c|| / ||b|| at the start, 1 when either is
    below 1e-10), smoothed at each restart: omega <- exp(theta log(dy / dx) + (1 - theta) log omega), dx and dy how
    far the restart's point is from the last restart's.
  * One PDHG step TRIED from the point (x, y): x+ = proj_[lb,ub](x - tau (c + K'y)); y+ = y + sigma (K (2 x+ - x) - b),
    the inequality rows' multipliers projected on y >= 0.
  * THE ADAPTIVE STEP (the paper's Algorithm 2, AdaptiveStepOfPDHG; R1 to R6 below say line by line where these
    statements are the paper's and where they are ours). With Dx = x+ - x, Dy = y+ - y:
        limit = (omega |Dx|^2 / 2 + |Dy|^2 / (2 omega)) / |Dy' K Dx|        no limit where the product is 0
        next  = min((1 - (t + 1)^-0.3) limit, (1 + (t + 1)^-0.6) eta)       t: the number of this step tried, from 1
    The step is ACCEPTED when eta <= limit (always, with no limit): (x+, y+) is the point. Otherwise it is REJECTED:
    the point stays (x, y) and the step is tried again from the same point; t counts it too. Either way the next
    step tried is `next`. The first eta is 1 / max |K_ij| of the scaled matrix (times the setting `step`, 1 unless the
    caller gives it). The rule reads the iterates and nothing else: no clock, no drawn value.
  * The average of the accepted points since the last restart, each weighted by the step that reached it.
  * Every `check` steps tried and at the last one: the termination test on the current iterate, then on the average;
    else the restart test on the candidate (the one of the two with the smaller KKT error).

STAGES, as the simplex and the interior-point bodies' (optimize/dual_simplex_body.mojo's note, which says why the words
are the same however a stage's cells are run): a stage is `pd_count` independent cells, and cell t of stage S
(`pd_cell[S]`) reads what earlier stages wrote and writes words no other cell of its stage writes. The iterations are a
chain; WITHIN one, the two matrix-vector products, the two projections, the averages, the residuals and the restart's
distances are folds and cells over the rows and the columns.
    one problem in one device thread (a batch of small ones)       optimize/pdlp_device.mojo `opt_pdlp_advance_kernel`
    one problem on the host, a task a problem of a batch           `opt_pdlp_problem`
    one LARGE problem on many device threads, a launch a stage     optimize/pdlp_drive.mojo (the cost rule:
                                                                   optimize/words.mojo `opt_lp_spread`)
    one LARGE problem across the host's workers                    `opt_pdlp_spread_problem`
`SPREAD` says which: True, a long fold's chunks are cells of a stage of their own (PD_*_PART) and the next stage folds
the chunks' partial sums; False, the one thread folds each chunk and adds it to the sum where it needs it, so the
partial sums are never stored. The same terms in the same order either way.

FOLDS. Every sum over the rows or the columns is THE BLOCKED FOLD (optimize/simplex_body.mojo `lp_width`: each chunk's
terms ascending from +0, then the chunks' partial sums ascending; the chunk from the count alone). A sum over a sum's
results (the residuals' squares) takes one cell a chunk. A greatest element is exact in any order. Every product is
`_nd_mul`, every 2-norm the pinned square root of a blocked sum of pinned squares.
BITS: every answer changes against the constant step this method had (lane w1038: another sequence of iterates), on
every column together (linprog's 'pdlp' and the portfolios' minimum CVaR).

THE STATE (PS_*) is the problem's own words: the iterations its cells counted, whether it runs, the step, the weight,
the restart's marks. Every decision is made by a cell and kept there, never by the code that runs the stages: a solve
is cut between any two iterations and goes on where it stood (`pd_advance`), so no launch is longer than its caller's
budget. The counts are float32 words, exact to 2^24, the most iterations a call may ask for.

TWO BUFFERS (lane w1038). x, y and their weighted sums are held twice. PS_CUR names the buffer of the point; a step is
tried FROM it INTO the other one (PD_X, PD_Y), and accepting the step is PS_CUR taking the other buffer's number
(`_pd_step`): nothing is copied, and a rejected step leaves the point's words as they were, so the step tried again
reads the kept iterates. What a step tried writes: xb, dx, x and xs of the OTHER buffer (PD_X); the partial sums `pr`
(PD_Y_PART); y and ys of the other buffer and the movement's words (PD_Y); K'y of the other buffer (`pc`'s other half,
the next PD_X_PART); the count of steps tried and the rule's two factors for it (PD_Y's last cell). What a rejection
keeps: x, y, xs, ys and `pc` of the point's buffer, PS_WSUM, PS_ACCEPTED; the average (PD_AVERAGE) reads the point's
buffer and PS_WSUM only.

THE MOVEMENT'S THREE SUMS (|Dx|^2; |Dy|^2 and Dy' K Dx) are THE BLOCKED FOLD over the columns and over the rows: a
chunk's terms ascending from +0 (`mc`, `mr`), then the chunks' sums ascending (`_pd_judge`). The chunks are
`lp_width` of n and of m: a rule of the counts alone, never of a device's threads or of a launch's blocks, so every
column and the host fold the same terms in the same order. K Dx is a second sum of the pass over K's rows that forms
K (2 x+ - x) (`_pd_row_pair`). Who folds a chunk:
    one thread   PD_Y's cells are a chunk of the rows each (y+ of its rows and its two sums) and a chunk of the
                 columns each (|Dx|^2); stage PD_STEP judges at the end of the iteration.
    SPREAD       PD_Y's cells stay A ROW EACH, as wide as the constant step's were (m threads): a row writes its two
                 terms (`mv`), and the chunks are folded by cells added to the launch that is there anyway, the next
                 PD_X_PART (cm + cn cells of at most `lp_width` terms, the length of that stage's own cells). A
                 stage's cells cannot read what the same stage folds, so the chunks' sums are judged in the NEXT
                 stage, PD_X: every cell of it runs `_pd_judge` on the same words (2 cm + cn adds and a dozen
                 operations: no exponential, the rule's two factors are state words) and so takes the same decision,
                 and the last cell of the launch after it (PD_Y_PART, whose cells read no state) writes that decision
                 into the state (`_pd_step`) before PD_Y reads it. A check judges first: stages PD_MOVE and PD_STEP.
WHAT THE OTHER FORM COST (the lane's first: SPREAD's PD_Y a chunk of the rows a cell): no added launch either, but
cm + cn + 1 cells of 2 wm cn words each where there were m of 2 cn: at m = n = 10^4 (chunks of 128, 79 of them), 159
cells of 20,224 words for 10,000 of 158; at m = 10^6, n = 10^3 (chunks of 1,024 and 32), 1,010 cells of 65,536 words
for 10^6 of 64: the longest cell of the iteration by a factor of 64 to 158 (every other cell reads at most
`lp_width` words), and above the 4,096 words the cost rule prices a whole launch at (optimize/words.mojo
OPT_LP_LAUNCH_WORDS) wherever wm cn > 2,048. This form adds n (2 cm + cn) words an iteration to PD_X, one part in
about sqrt(m) of the products' 3 m n, and 2 m words of `mv`; a third form, a stage of its own for the chunks, would
be a fifth launch an iteration (4,096 words by the same price).

THE RULE, LINE BY LINE. The method is the paper's (Applegate et al., arXiv 2106.04756 v2, Section 2, Algorithm 1,
Algorithm 2 of Section 3.1 and Algorithm 3 of Section 3.3). On two points the paper's text is silent or its
pseudocode cannot be run as printed; there the method the word names is its authors' reference implementation
(google-research/FirstOrderLp.jl, src/primal_dual_hybrid_gradient.jl, Apache-2.0: the lines quoted in PROVENANCE.md,
read for what they do):
  R1 THE BOUND (Algorithm 2 step 6 prints eta_bar = ||Dz||_omega^2 / (2 (y' - y)' K (x' - x)) and says nothing of a
     zero or negative denominator). The implementation: interaction = |Dx' K' Dy|, the MAGNITUDE; movement =
     0.5 omega |Dx|^2 + (0.5 / omega) |Dy|^2; the limit is movement / interaction where the interaction is positive
     and infinite where it is 0. So here: with a positive magnitude the step is accepted when eta <= limit and the
     next is the least of the two terms; with 0 the step is accepted and the next is the growth term alone,
     (1 + (t + 1)^-0.6) eta (no infinite word is formed). A magnitude has no sign, so it does not matter that the
     matrix stored here is minus the paper's K (its rows are G x >= h, ours A x <= b).
  R2 THE COUNT (step 7 prints k, which Algorithm 1 starts at 0 and advances once an accepted call: the first factor,
     1 - 1^-0.3, would be 0 and the step after the first one 0). The implementation counts EVERY step tried, the
     count raised before the step is tried, and its factors use the count + 1: step tried number t = 1, 2, ... uses
     (t + 1)^-0.3 and (t + 1)^-0.6, the first one base 2, and a rejected step advances it. Here t is PS_ITERS as
     the last cell of PD_Y leaves it; that cell forms the two factors of its step (`_pd_factors`: one exponential and
     one logarithm a step tried; (t + 1)^-0.6 is the square of the word (t + 1)^-0.3) into PS_SHRINK and PS_GROW,
     which the judgement reads.
  R3 WHAT ELSE IS COUNTED. PS_ITERS, the steps tried, is also what the iteration limit (it bounds the work), the
     checks' schedule (L1: the host queues steps, it does not see a rejection) and the answer's `nit` go by.
     The restart test (L4) goes by the accepted steps (PS_ACCEPTED), as Algorithm 1's t and k do (its line 9), and
     the average by the accepted steps' lengths; nothing else reads PS_ACCEPTED.
  R4 THE FIRST STEP (Algorithm 1 line 2): 1 / ||K||_inf, the paper's notation for the largest |K_ij|, of the scaled
     matrix. The setting `step` (LF_STEP) multiplies this first step and nothing else; its default is 1.
  R5 THE AVERAGE (Algorithm 1 line 7) weighs each accepted point by its accepted step (PS_WSUM their sum); tau =
     eta / omega and sigma = omega eta (Section 2, (4)); the first weight is ||c||_2 / ||b||_2 where both exceed
     1e-10, else 1 (InitializePrimalWeight; PD_BEGIN), and it changes at a restart only (Algorithm 3; PD_WEIGHT).
  R6 OURS. A step that moves nothing (the movement is 0) or whose movement is not a number: the reference
     implementation stops there with a numerical error; here the step is accepted and its length kept. It cannot go
     on for ever: every step tried is counted, so the iteration limit ends the run, and a point the iteration does
     not move is a fixed point of it, which the next check's termination test (L2) answers. A next step that is not
     positive and below 1e30 is not taken (the step is kept). With no accepted step since the last restart no
     restart is asked for (the paper tests after an accepted iteration).
  The decision is `eta <= limit` on float32 words formed by the same statements in the same fold order on every
  column.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  L1 the schedule is fixed: checks at multiples of `check` (steps tried, R3) and at the last one, never on a
     clock. A solve stops and
     restarts at a check only, so `check` is part of the method: another interval is another sequence of iterates, the
     same on every column. Its default is 64 whatever the problem: a check costs about four iterations' products, one
     part in sixteen of the work between two of them. How often the HOST reads the state (pdlp_drive.mojo PD_POLL) and
     where a launch is cut move no word.
  L2 the termination test (cuPDLP's relative test, `<=` each): ||r_p||_2 <= eps_abs + eps_rel ||b||_2,
     ||r_d||_2 <= eps_abs + eps_rel ||c||_2 and |c'x - dual objective| <= eps_abs + eps_rel (|c'x| + |dual obj|),
     on UNSCALED residuals; the current iterate is tested first, then the average.
  L3 the candidate: the average when its KKT error is strictly smaller, else the current iterate (a tie keeps the
     current one).
  L4 the restart (PDLP's three conditions, in this order): KKT(cand) <= beta_sufficient KKT(last restart), or
     KKT(cand) <= beta_necessary KKT(last restart) and KKT(cand) > KKT(previous candidate), or the accepted steps
     since the last restart are at least beta_artificial times the accepted steps so far (R3; none since the last
     restart: no restart, R6). Every KKT error of a run is measured
     with that run's weight omega, the last restart's point too: PD_WEIGHT measures it again when it changes omega.
  L5 the projections: lb / ub as linalg_body.mojo `opt_clamp`, y >= 0 on the inequality rows (`opt_max` with 0).

A DIAGONAL TAIL (`DIAG`, chosen at compile time; linprog's K is dense and never asks for it). The first `tail` rows of K
may hold, in the last `tail` columns, a diagonal alone: row i's only entry there is column n - tail + i's (the minimum
CVaR's scenario rows and their slacks, portfolio/cvar_body.mojo). K is then kept as those rows' other n - tail columns,
the diagonal, and the rows behind them whole, and every pass over K skips the words that are zero by the program's form.
A zero word adds a zero to a fold that began at +0, or stands in a greatest element: the sums and the scaling are the
dense program's own.

THE WORKSPACE. One problem's float32 words (`opt_pdlp_scratch`; `opt_pdlp_spread_scratch` with the partial sums),
addressed from one block. No allocation, no launch, no Python.
"""
from std.sys import is_defined
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, identical_exp, identical_log, ftz
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import opt_abs, opt_sqrt, opt_max, opt_min, opt_clamp
from optimize.simplex_body import VF, VI, lp_chunks, lp_width
from optimize.words import (
    LW_N, LW_MUB, LW_MEQ, LW_MAX_ITER, LW_CHECK, LW_SCALING, LW_SC, LW_SAUB, LW_SBUB, LW_SAEQ, LW_SBEQ, LW_SL, LW_SU,
    LF_EPS_ABS, LF_EPS_REL, LF_LEN, LF_STEP, LF_RESTART_SUFFICIENT, LF_RESTART_NECESSARY, LF_RESTART_ARTIFICIAL,
    LF_WEIGHT_SMOOTHING, LI_STATUS, LI_ITER, LI_FUN, LI_PRI, LI_DUA, LI_GAP, LI_RESTARTS, LI_LEN,
    LP_SUCCESS, LP_ITERATION_LIMIT, OPT_OP_PDLP, opt_lp_spread, opt_range,
)
from optimize.words import LI_SOLVER, LP_SOLVER_PDLP  # lane w747: the info row names the solver that ran

comptime LP_INF = Float32(1.0e30)
comptime LP_TINY = Float32(1.0e-10)

#: OWED A/B (lane w1441; w1356 15): -D MOJOLEARN_OPTIMIZE_FAST_PDLP_TURNED_ROWS, default off, the CPU library's one-thread form
#: alone. K'y is formed a ROW of K at a time (`_pd_turned`) where the default walks down each column of a matrix kept by rows:
#: every column's terms in the same order, so the same words. Nothing was run
comptime PD_TURNED_ROWS = is_defined["MOJOLEARN_OPTIMIZE_FAST_PDLP_TURNED_ROWS"]() and MEMBER_ROUTE_COLUMN_HOST

# ---- the state's words (L.st + these); the first PS_READ are what a driver reads home
comptime PS_ITERS = 0        # the steps tried (the last cell of each, PD_Y's), accepted or not (R3)
comptime PS_RUN = 1          # 1 while the iterations go on; PD_UNSTARTED before the first test; 0: ended
comptime PS_RESTART = 2      # 1: the last check asked for a restart
comptime PS_READ = 3
comptime PS_PASSES = 3       # the scaling passes not yet made
comptime PS_AVERAGE = 4      # 1: the candidate of the restart, or the answer, is the average
comptime PS_RESTARTED = 5    # the accepted steps at the last restart
comptime PS_RESTARTS = 6
comptime PS_STATUS = 7
comptime PS_ETA = 8
comptime PS_OMEGA = 9
comptime PS_TAU = 10
comptime PS_SIGMA = 11
comptime PS_BNORM = 12       # ||b|| and ||c|| of the unscaled problem (L2)
comptime PS_CNORM = 13
comptime PS_KKT_LAST = 14    # KKT(last restart), KKT(previous candidate), both by this run's weight
comptime PS_KKT_PREV = 15
comptime PS_PRI = 16         # the answer's residuals
comptime PS_DUA = 17
comptime PS_GAP = 18
comptime PS_LIMIT = 19       # the most steps tried
comptime PS_CHECK = 20       # the steps tried between two checks
comptime PS_CUR = 21         # the buffer (0 or 1) of the point: x, y and their sums (TWO BUFFERS)
comptime PS_SPEC = 22        # the buffer the last step tried wrote (the point's own after a restart)
comptime PS_PENDING = 23     # 1: the last step tried is not judged yet
comptime PS_WSUM = 24        # the sum of the accepted steps since the last restart (the average's weights)
comptime PS_ACCEPTED = 25    # the accepted steps (L4's counts, R3)
comptime PS_SHRINK = 26      # 1 - (t + 1)^-0.3 and 1 + (t + 1)^-0.6 of the step tried last, number t (`_pd_factors`)
comptime PS_GROW = 27
comptime PS_SET = 28         # the call's settings, LF_LEN words
comptime PS_LEN = PS_SET + LF_LEN
comptime PD_UNSTARTED = Float32(2)

# ---- THE STAGES (`pd_cell[S]`); (count) and what `arg` is. The *_PART stages are SPREAD's only
comptime PD_RUIZ_PART = 0    # (m cn + n cm) a chunk's largest |K|, of a row or of a column
comptime PD_RUIZ_FACTOR = 1  # (m + n) a row's or a column's factor of this pass
comptime PD_RUIZ_APPLY = 2   # (m cn + m + n) a chunk of a row of K scaled; the factors gathered
comptime PD_START = 3        # (m + n) the costs, sides and bounds scaled; the first point
comptime PD_NORM_PART = 4    # (n cm) a chunk of a column's largest |K|
comptime PD_NORM_SUM = 5     # (cm + cn) a chunk of the rows' sides; of the columns' costs and largest |K|
comptime PD_BEGIN = 6        # (1) the first step, the weight, the state
comptime PD_X_PART = 7       # (n cm + cm + cn) a chunk of (K'y)_j of the buffer last written; then the chunks of the
                             # movement of the step that wrote it (`_pd_move`)
comptime PD_X = 8            # (n) the primal step tried, its extrapolation, its weighted sum (SPREAD: each cell
                             # judges the step before, `_pd_judge`)
comptime PD_Y_PART = 9       # (m cn + 1) a chunk of (K xbar)_i and of (K Dx)_i; the last cell writes the judgement
comptime PD_Y = 10           # the dual step tried, its sum, the movement; the last cell counts the step. SPREAD
                             # (m + 1): a row a cell. One thread (cm + cn + 1): a chunk of the rows, of the columns
comptime PD_AVERAGE = 11     # (m + n) the average since the last restart
comptime PD_KKT_PART = 12    # (arg (m cn + n cm)) the products of the residuals; arg: 1 the current point, 2 the average too
comptime PD_KKT_SUM = 13     # (arg (cm + cn)) the residuals' sums, a chunk of the rows, of the columns
comptime PD_FIRST = 14       # (1) the first point's KKT error
comptime PD_DECIDE = 15      # (1) L2, L3, L4
comptime PD_DISTANCE = 16    # (cm + cn) how far the candidate is from the last restart's point
comptime PD_WEIGHT = 17      # (1) the primal weight and the two steps after a restart
comptime PD_RESTART = 18     # (m + n) the candidate is the point, the averages begin again
comptime PD_STEP = 19        # (1) the last step tried is judged, if it is not yet (`_pd_step`)
comptime PD_MOVE = 20        # (cm + cn) SPREAD, before a check's PD_STEP: the chunks of the movement (`_pd_move`)
# the answer's, which read the caller's arrays (`pd_answer_cell[S]`)
comptime PA_X = 0            # (n + m) x, and the rows' marginals
comptime PA_PART = 1         # (m cn + cn) a chunk of a row of A x, of c'x
comptime PA_ROW = 2          # (m + 1) the rows' residuals; the info row

#: the partial sums of one chunk of rows or of columns (the residuals have at most four)
comptime PD_SUMS = 4


struct LpLayout(ImplicitlyCopyable, Movable):
    """One problem's sizes, the chunks of its folds and the offsets of its words (Int words only)."""
    var n: Int
    var m: Int
    var mub: Int
    var wn: Int   # the chunk of a fold over the columns, and its chunks
    var cn: Int
    var wm: Int   # over the rows
    var cm: Int
    var tail: Int # A DIAGONAL TAIL's rows (0: K is dense)
    var k: Int    # K, m x n row major; with a tail its first rows' n - tail columns
    var kd: Int   # the diagonal
    var kr: Int   # the rows behind the tail's, n columns each (without a tail: K)
    var c: Int
    var lo: Int
    var hi: Int
    var d: Int    # the columns' scaling, and one pass's factors
    var dt: Int
    var x: Int    # TWO BUFFERS (2 n): buffer b's x at x + b n
    var xs: Int   # (2 n) the weighted sum since the last restart, a buffer each; then the point there, the average
    var x0: Int
    var xa: Int
    var xb: Int   # the step tried: 2 x+ - x, and x+ - x
    var dx: Int
    var b: Int
    var e: Int    # the rows'
    var et: Int
    var y: Int    # (2 m)
    var ys: Int   # (2 m)
    var y0: Int
    var ya: Int
    var st: Int
    var sr: Int   # the sums of the chunks of rows and of columns, two points' (PD_SUMS words each)
    var sc: Int
    var mr: Int   # the movement of the step tried: a chunk of rows' |Dy|^2 and Dy' K Dx (2 cm), of columns' |Dx|^2 (cn)
    var mc: Int
    var pr: Int   # SPREAD: the partial sums of the rows' folds (2 m cn) and of the columns' (2 n cm: K'y, a buffer each)
    var pc: Int
    var pk: Int   # SPREAD: the partial sums of the checks' K'y (2 n cm: the point's, the average's)
    var mv: Int   # SPREAD: each row's Dy^2, then each row's Dy (K Dx), of the step tried (2 m)
    var end: Int

    @always_inline
    def __init__(out self, n: Int, m: Int, mub: Int, tail: Int = 0):
        self.n = n
        self.m = m
        self.mub = mub
        self.wn = lp_width(n)
        self.cn = lp_chunks(n)
        self.wm = lp_width(m)
        self.cm = lp_chunks(m)
        self.tail = tail
        self.k = 0
        self.kd = tail * (n - tail)
        self.kr = self.kd + tail
        self.c = self.kr + (m - tail) * n
        self.lo = self.c + n
        self.hi = self.lo + n
        self.d = self.hi + n
        self.dt = self.d + n
        self.x = self.dt + n
        self.xs = self.x + 2 * n
        self.x0 = self.xs + 2 * n
        self.xa = self.x0 + n
        self.xb = self.xa + n
        self.dx = self.xb + n
        self.b = self.dx + n
        self.e = self.b + m
        self.et = self.e + m
        self.y = self.et + m
        self.ys = self.y + 2 * m
        self.y0 = self.ys + 2 * m
        self.ya = self.y0 + m
        self.st = self.ya + m
        self.sr = self.st + PS_LEN
        self.sc = self.sr + 2 * PD_SUMS * self.cm
        self.mr = self.sc + 2 * PD_SUMS * self.cn
        self.mc = self.mr + 2 * self.cm
        self.pr = self.mc + self.cn
        self.pc = self.pr + 2 * m * self.cn
        self.pk = self.pc + 2 * n * self.cm
        self.mv = self.pk + 2 * n * self.cm
        self.end = self.mv + 2 * m


@always_inline
def opt_pdlp_scratch(n: Int, m: Int, tail: Int = 0) -> Int:
    """Float32 words of one problem solved in one thread."""
    return LpLayout(n, m, m, tail).pr


@always_inline
def opt_pdlp_spread_scratch(n: Int, m: Int, tail: Int = 0) -> Int:
    """And of one whose stages run on many: the partial sums behind them."""
    return LpLayout(n, m, m, tail).end


def opt_pdlp_spreads(n: Int, mub: Int, meq: Int, batch: Int) -> Bool:
    """THE COST RULE for a batch of these problems (optimize/words.mojo `opt_lp_spread`), its batch the problems that
    really run side by side: as many as one launch's workspace holds."""
    return opt_lp_spread(OPT_OP_PDLP, n, mub, meq, opt_range(opt_pdlp_scratch(n, mub + meq), batch))


#: the words one device thread works in one launch of a solve that is cut (`pd_steps_a_launch`): at the 10^8 words a
#: second of optimize/words.mojo's cost rule about a sixth of a second, well inside what macOS lets a launch of a shared
#: GPU take, and long beside the launch and the one word read that end it
comptime PD_LAUNCH_WORDS = 1 << 24


def pd_steps_a_launch(n: Int, m: Int, tail: Int = 0) -> Int:
    """THE LONGEST LAUNCH of the one-thread form: the steps (`pd_advance`: an iteration's work, about twice K's words and
    n + m) one launch carries a problem on, from the problem's size alone. It moves no word of an answer (THE STATE)."""
    return max(1, min(PD_LAUNCH_WORDS // (2 * LpLayout(n, m, m, tail).c + n + m), 1 << 30))


@always_inline
def _finite(v: Float32) -> Bool:
    return opt_abs(v) < LP_INF


@always_inline
def _inv_sqrt_norm(v: Float32) -> Float32:
    """Ruiz's factor 1 / sqrt(norm); a zero row or column keeps factor 1."""
    if not (v > Float32(0)):
        return Float32(1)
    return _nd_div(Float32(1), opt_sqrt(v))


# ---------------------------------------------------------------- the folds


@always_inline
def _pd_fold(ws: VF, at: Int, count: Int) -> Float32:
    """The chunks' partial sums at ws[at ..], ascending from +0 (the second level of THE BLOCKED FOLD)."""
    var acc = Float32(0)
    for c in range(count):  # native data loop (over the chunks, ascending)
        acc = _nd_add(acc, ws[at + c])
    return acc


@always_inline
def _pd_slot(ws: VF, at: Int, slot: Int, count: Int) -> Float32:
    """Sum `slot` of the chunks at ws[at ..], PD_SUMS words a chunk, ascending from +0."""
    var acc = Float32(0)
    for c in range(count):  # native data loop (over the chunks, ascending)
        acc = _nd_add(acc, ws[at + c * PD_SUMS + slot])
    return acc


@always_inline
def _pd_row_part(ws: VF, n: Int, wn: Int, row: Int, v: Int, c: Int) -> Float32:
    """Chunk c of the row at ws[row ..] against the column vector at ws[v ..]."""
    var acc = Float32(0)
    for j in range(c * wn, min(n, (c + 1) * wn)):  # native data loop (over one chunk of the columns, ascending)
        acc = _nd_add(acc, _nd_mul(ws[row + j], ws[v + j]))
    return acc


@always_inline
def _pd_row_chunk[DIAG: Bool](L: LpLayout, ws: VF, i: Int, v: Int, c: Int) -> Float32:
    """Chunk c of row i of K against the column vector at ws[v ..]."""
    comptime if DIAG:
        if i < L.tail:
            var head = L.n - L.tail
            var acc = _pd_row_part(ws, head, L.wn, L.k + i * head, v, c)
            var own = head + i
            if own >= c * L.wn and own < (c + 1) * L.wn:
                acc = _nd_add(acc, _nd_mul(ws[L.kd + i], ws[v + own]))
            return acc
        return _pd_row_part(ws, L.n, L.wn, L.kr + (i - L.tail) * L.n, v, c)
    else:
        return _pd_row_part(ws, L.n, L.wn, L.k + i * L.n, v, c)


@always_inline
def _pd_entry[DIAG: Bool](L: LpLayout, ws: VF, i: Int, j: Int) -> Float32:
    """K's entry (i, j)."""
    comptime if DIAG:
        if i < L.tail:
            var head = L.n - L.tail
            if j < head:
                return ws[L.k + i * head + j]
            return ws[L.kd + i] if j - head == i else Float32(0)
        return ws[L.kr + (i - L.tail) * L.n + j]
    else:
        return ws[L.k + i * L.n + j]


@always_inline
def _pd_col_part[DIAG: Bool](L: LpLayout, ws: VF, j: Int, v: Int, c: Int) -> Float32:
    """Chunk c of column j of K against the row vector at ws[v ..]."""
    var acc = Float32(0)
    comptime if DIAG:
        var lo = c * L.wm
        var hi = min(L.m, lo + L.wm)
        var head = L.n - L.tail
        if j < head:
            for i in range(lo, min(hi, L.tail)):  # native data loop (over the chunk's rows of the tail, ascending)
                acc = _nd_add(acc, _nd_mul(ws[L.k + i * head + j], ws[v + i]))
        elif j - head >= lo and j - head < hi:
            acc = _nd_add(acc, _nd_mul(ws[L.kd + j - head], ws[v + j - head]))
        for i in range(max(lo, L.tail), hi):  # native data loop (over the chunk's other rows, ascending)
            acc = _nd_add(acc, _nd_mul(ws[L.kr + (i - L.tail) * L.n + j], ws[v + i]))
        return acc
    for i in range(c * L.wm, min(L.m, (c + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
        acc = _nd_add(acc, _nd_mul(ws[L.k + i * L.n + j], ws[v + i]))
    return acc


struct LpPair(ImplicitlyCopyable, Movable):
    """Two sums of one pass over a chunk."""
    var a: Float32
    var b: Float32

    @always_inline
    def __init__(out self, a: Float32, b: Float32):
        self.a = a
        self.b = b


@always_inline
def _pd_row_pair(ws: VF, n: Int, wn: Int, row: Int, v: Int, w: Int, c: Int) -> LpPair:
    """Chunk c of the row at ws[row ..] against the column vectors at ws[v ..] and at ws[w ..]: `_pd_row_part` of each
    (each sum its own terms, ascending from +0), the row's words read once."""
    var first = Float32(0)
    var second = Float32(0)
    for j in range(c * wn, min(n, (c + 1) * wn)):  # native data loop (over one chunk of the columns, ascending)
        var entry = ws[row + j]
        first = _nd_add(first, _nd_mul(entry, ws[v + j]))
        second = _nd_add(second, _nd_mul(entry, ws[w + j]))
    return LpPair(first, second)


@always_inline
def _pd_row_chunks[DIAG: Bool](L: LpLayout, ws: VF, i: Int, c: Int) -> LpPair:
    """Chunk c of row i of K against xb and against dx (`_pd_row_chunk` of each)."""
    comptime if DIAG:
        if i < L.tail:
            var head = L.n - L.tail
            var pair = _pd_row_pair(ws, head, L.wn, L.k + i * head, L.xb, L.dx, c)
            var own = head + i
            if own >= c * L.wn and own < (c + 1) * L.wn:
                pair.a = _nd_add(pair.a, _nd_mul(ws[L.kd + i], ws[L.xb + own]))
                pair.b = _nd_add(pair.b, _nd_mul(ws[L.kd + i], ws[L.dx + own]))
            return pair
        return _pd_row_pair(ws, L.n, L.wn, L.kr + (i - L.tail) * L.n, L.xb, L.dx, c)
    else:
        return _pd_row_pair(ws, L.n, L.wn, L.k + i * L.n, L.xb, L.dx, c)


@always_inline
def _pd_row_reach[DIAG: Bool](L: LpLayout, i: Int) -> Int:
    """The chunks of row i from the first that one thread's fold walks: all of them, or a tail row's up to its last column
    before the tail; the chunk of its own column, where that is further on, is folded after them (`_pd_row_own`)."""
    comptime if DIAG:
        if i < L.tail:
            return (L.n - L.tail + L.wn - 1) // L.wn
    return L.cn


@always_inline
def _pd_row_own[DIAG: Bool](L: LpLayout, i: Int) -> Int:
    """The chunk a tail row's own column stands in, where `_pd_row_reach` stops before it; else -1."""
    comptime if DIAG:
        if i < L.tail:
            var c = (L.n - L.tail + i) // L.wn
            if c >= _pd_row_reach[DIAG](L, i):
                return c
    return -1


@always_inline
def _pd_row[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF, i: Int, v: Int, part: Int) -> Float32:
    """(K times the column vector at ws[v ..])_i; SPREAD: from its partial sums at ws[part ..]."""
    comptime if SPREAD:
        return _pd_fold(ws, part + i * L.cn, L.cn)
    else:
        var acc = Float32(0)
        for c in range(_pd_row_reach[DIAG](L, i)):  # native data loop (over the chunks, ascending)
            acc = _nd_add(acc, _pd_row_chunk[DIAG](L, ws, i, v, c))
        comptime if DIAG:
            var own = _pd_row_own[DIAG](L, i)
            if own >= 0:
                acc = _nd_add(acc, _pd_row_chunk[DIAG](L, ws, i, v, own))
        return acc


@always_inline
def _pd_col[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF, j: Int, v: Int, part: Int) -> Float32:
    """(K' times the row vector at ws[v ..])_j."""
    comptime if SPREAD:
        return _pd_fold(ws, part + j * L.cm, L.cm)
    elif PD_TURNED_ROWS and not DIAG:
        return ws[L.dx + j]  # (`_pd_turned` of the same v, just before this stage)
    else:
        var acc = Float32(0)
        var first = 0
        comptime if DIAG:
            if j >= L.n - L.tail:
                # a tail column: the chunk of its own row, then the chunks of the rows behind the tail
                first = L.tail // L.wm
                var own = (j - (L.n - L.tail)) // L.wm
                if own < first:
                    acc = _nd_add(acc, _pd_col_part[DIAG](L, ws, j, v, own))
        for c in range(first, L.cm):  # native data loop (over the chunks, ascending)
            acc = _nd_add(acc, _pd_col_part[DIAG](L, ws, j, v, c))
        return acc


@always_inline
def _pd_turned(L: LpLayout, ws: VF, v: Int):
    """K' times the row vector at ws[v ..] into the words at L.dx, one chunk's sums at a time at L.xb: the words of `_pd_col`,
    K read a row at a time. Both are a tried step's words, which PD_X writes again before anything reads them."""
    for j in range(L.n):  # native data loop (over the columns)
        ws[L.dx + j] = Float32(0)
    for c in range(L.cm):  # native data loop (over the chunks of the rows, ascending)
        for j in range(L.n):  # native data loop (over the columns)
            ws[L.xb + j] = Float32(0)
        for i in range(c * L.wm, min(L.m, (c + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
            var w = ws[v + i]
            for j in range(L.n):  # native data loop (over the columns of one row)
                ws[L.xb + j] = _nd_add(ws[L.xb + j], _nd_mul(ws[L.k + i * L.n + j], w))
        for j in range(L.n):  # native data loop (over the columns)
            ws[L.dx + j] = _nd_add(ws[L.dx + j], ws[L.xb + j])


@always_inline
def _pd_row_most[DIAG: Bool](L: LpLayout, ws: VF, i: Int, c: Int) -> Float32:
    """The largest |K| of chunk c of row i."""
    var most = Float32(0)
    comptime if DIAG:
        if i < L.tail:
            var head = L.n - L.tail
            for j in range(c * L.wn, min(head, (c + 1) * L.wn)):  # native data loop (over the chunk's columns before the tail)
                most = opt_max(most, opt_abs(ws[L.k + i * head + j]))
            if head + i >= c * L.wn and head + i < (c + 1) * L.wn:
                most = opt_max(most, opt_abs(ws[L.kd + i]))
            return most
    for j in range(c * L.wn, min(L.n, (c + 1) * L.wn)):  # native data loop (over one chunk of the columns)
        most = opt_max(most, opt_abs(_pd_entry[DIAG](L, ws, i, j)))
    return most


@always_inline
def _pd_col_most[DIAG: Bool](L: LpLayout, ws: VF, j: Int, c: Int) -> Float32:
    """The largest |K| of chunk c of column j."""
    var most = Float32(0)
    var first = c * L.wm
    var last = min(L.m, (c + 1) * L.wm)
    comptime if DIAG:
        if j >= L.n - L.tail:
            var own = j - (L.n - L.tail)
            if own >= first and own < last:
                most = opt_abs(ws[L.kd + own])
            first = max(first, L.tail)
    for i in range(first, last):  # native data loop (over one chunk of the rows)
        most = opt_max(most, opt_abs(_pd_entry[DIAG](L, ws, i, j)))
    return most


@always_inline
def _pd_scale_chunk[DIAG: Bool](L: LpLayout, ws: VF, i: Int, c: Int):
    """Chunk c of row i of K times this pass's factors."""
    var row = L.k + i * L.n
    var end = min(L.n, (c + 1) * L.wn)
    comptime if DIAG:
        row = L.kr + (i - L.tail) * L.n
        if i < L.tail:
            var own = L.n - L.tail + i
            if own >= c * L.wn and own < end:
                ws[L.kd + i] = _nd_mul(_nd_mul(ws[L.et + i], ws[L.kd + i]), ws[L.dt + own])
            end = min(end, L.n - L.tail)
            row = L.k + i * (L.n - L.tail)
    for j in range(c * L.wn, end):  # native data loop (over one chunk of row i)
        ws[row + j] = _nd_mul(_nd_mul(ws[L.et + i], ws[row + j]), ws[L.dt + j])


# ---------------------------------------------------------------- the decisions


struct LpKkt(ImplicitlyCopyable, Movable):
    """One iterate's residuals: the unscaled 2-norms of the termination test and the scaled KKT error."""
    var pri: Float32
    var dua: Float32
    var pobj: Float32
    var dobj: Float32
    var gap: Float32
    var kkt: Float32

    @always_inline
    def __init__(out self):
        self.pri = Float32(0)
        self.dua = Float32(0)
        self.pobj = Float32(0)
        self.dobj = Float32(0)
        self.gap = Float32(0)
        self.kkt = Float32(0)


@always_inline
def _lp_kkt(L: LpLayout, ws: VF, which: Int) -> LpKkt:
    """The residuals of a point (`which`: 0 the current one, 1 the average) from its chunks' sums (PD_KKT_SUM)."""
    var rows = L.sr + which * PD_SUMS * L.cm
    var cols = L.sc + which * PD_SUMS * L.cn
    var pri_s = _pd_slot(ws, rows, 1, L.cm)
    var by = _pd_slot(ws, rows, 2, L.cm)
    var dua_s = _pd_slot(ws, cols, 1, L.cn)
    var bnd = _pd_slot(ws, cols, 2, L.cn)
    var r = LpKkt()
    r.pobj = _pd_slot(ws, cols, 3, L.cn)
    r.dobj = _nd_sub(bnd, by)
    r.gap = opt_abs(_nd_sub(r.pobj, r.dobj))
    r.pri = opt_sqrt(_pd_slot(ws, rows, 0, L.cm))
    r.dua = opt_sqrt(_pd_slot(ws, cols, 0, L.cn))
    # the scaled KKT error of the restart test: sqrt(omega^2 |r_p|^2 + |r_d|^2 / omega^2 + gap^2)
    var omega = ws[L.st + PS_OMEGA]
    var w2 = _nd_mul(omega, omega)
    var kk = _nd_add(_nd_add(_nd_mul(w2, pri_s), _nd_div(dua_s, w2)), _nd_mul(r.gap, r.gap))
    r.kkt = opt_sqrt(kk)
    return r


@always_inline
def _lp_done(L: LpLayout, ws: VF, r: LpKkt) -> Bool:
    """L2: the three relative tests, `<=` each (a NaN is never <=)."""
    var eps_abs = ws[L.st + PS_SET + LF_EPS_ABS]
    var eps_rel = ws[L.st + PS_SET + LF_EPS_REL]
    if not (r.pri <= _nd_add(eps_abs, _nd_mul(eps_rel, ws[L.st + PS_BNORM]))):
        return False
    if not (r.dua <= _nd_add(eps_abs, _nd_mul(eps_rel, ws[L.st + PS_CNORM]))):
        return False
    var scale = _nd_add(opt_abs(r.pobj), opt_abs(r.dobj))
    return r.gap <= _nd_add(eps_abs, _nd_mul(eps_rel, scale))


@always_inline
def _pd_steps(L: LpLayout, ws: VF, omega: Float32):
    """The weight and the two steps it gives."""
    var eta = ws[L.st + PS_ETA]
    ws[L.st + PS_OMEGA] = omega
    ws[L.st + PS_TAU] = _nd_div(eta, omega)
    ws[L.st + PS_SIGMA] = _nd_mul(eta, omega)


@always_inline
def _pd_end(L: LpLayout, ws: VF, r: LpKkt, status: Int, average: Bool):
    """The run is over: the answer is the current point, or the average."""
    ws[L.st + PS_RUN] = Float32(0)
    ws[L.st + PS_STATUS] = Float32(status)
    ws[L.st + PS_AVERAGE] = Float32(1) if average else Float32(0)
    ws[L.st + PS_PRI] = r.pri
    ws[L.st + PS_DUA] = r.dua
    ws[L.st + PS_GAP] = r.gap


#: the exponent of the rule's reduction, (k + 1)^-0.3; its growth's, -0.6, is the square of that word
comptime PD_STEP_REDUCTION = Float32(-0.3)


@always_inline
def _pd_factors(L: LpLayout, ws: VF):
    """R2: the rule's two factors for the step just tried, number t = PS_ITERS (counted already): 1 - (t + 1)^-0.3
    and 1 + (t + 1)^-0.6, the second from the square of the first's power. Called once a step tried, by the cell
    that counts it, accepted or not."""
    var count = _nd_add(ws[L.st + PS_ITERS], Float32(1))
    var power = ftz(identical_exp(_nd_mul(PD_STEP_REDUCTION, identical_log(count))))
    ws[L.st + PS_SHRINK] = _nd_sub(Float32(1), power)
    ws[L.st + PS_GROW] = _nd_add(Float32(1), _nd_mul(power, power))


struct LpStep(ImplicitlyCopyable, Movable):
    """The judgement of the step tried (state words): the buffer of the point after it, the next step and the primal
    step it gives, and 1 where the step tried was accepted."""
    var cur: Float32
    var eta: Float32
    var tau: Float32
    var taken: Float32

    @always_inline
    def __init__(out self, cur: Float32, eta: Float32, tau: Float32, taken: Float32):
        self.cur = cur
        self.eta = eta
        self.tau = tau
        self.taken = taken


@always_inline
def _pd_judge(L: LpLayout, ws: VF) -> LpStep:
    """THE ADAPTIVE STEP's decision (module note, R1 to R6), which writes nothing: from the chunks' sums of the
    movement of the last step tried (`mr`, `mc`: THE BLOCKED FOLD's second level here), the step tried and the weight.
    With no step waiting for its judgement the state is answered as it stands. It reads at most 2 cm + cn words; no
    exponential (the two factors are state words)."""
    var cur = ws[L.st + PS_CUR]
    var eta = ws[L.st + PS_ETA]
    if ws[L.st + PS_PENDING] == Float32(0):
        return LpStep(cur, eta, ws[L.st + PS_TAU], Float32(0))
    var dx2 = _pd_fold(ws, L.mc, L.cn)
    var dy2 = Float32(0)
    var inter = Float32(0)
    for c in range(L.cm):  # native data loop (over the chunks, ascending)
        dy2 = _nd_add(dy2, ws[L.mr + 2 * c])
        inter = _nd_add(inter, ws[L.mr + 2 * c + 1])
    var omega = ws[L.st + PS_OMEGA]
    # R1: the movement 0.5 omega |Dx|^2 + (0.5 / omega) |Dy|^2 and the interaction's magnitude |Dy' K Dx|
    var half = Float32(0.5)
    var move = _nd_add(_nd_mul(_nd_mul(half, omega), dx2), _nd_mul(_nd_div(half, omega), dy2))
    inter = opt_abs(inter)
    var taken = Float32(1)
    var after = eta
    if move > Float32(0):  # (R6: a step that moves nothing, or a NaN, is accepted and keeps the step)
        after = _nd_mul(ws[L.st + PS_GROW], eta)
        if inter > Float32(0):  # (R1: no interaction, no limit: the growth term alone)
            var most = _nd_div(move, inter)
            if not (eta <= most):
                taken = Float32(0)
            after = opt_min(after, _nd_mul(ws[L.st + PS_SHRINK], most))
        if not (after > Float32(0) and after < LP_INF):
            after = eta
    if taken != Float32(0):
        cur = ws[L.st + PS_SPEC]
    return LpStep(cur, after, _nd_div(after, omega), taken)


@always_inline
def _pd_step(L: LpLayout, ws: VF):
    """THE ADAPTIVE STEP: the last step tried is judged (`_pd_judge`) and the judgement written, once. Accepted: the
    buffer it wrote is the point's (PS_CUR), its step joins the average's weights and the accepted steps are one
    more. Rejected: nothing of the point moves. Either way the next step is set. One cell."""
    if ws[L.st + PS_PENDING] == Float32(0):
        return
    var eta = ws[L.st + PS_ETA]
    var d = _pd_judge(L, ws)
    ws[L.st + PS_PENDING] = Float32(0)
    if d.taken != Float32(0):
        ws[L.st + PS_CUR] = d.cur
        ws[L.st + PS_WSUM] = _nd_add(ws[L.st + PS_WSUM], eta)
        ws[L.st + PS_ACCEPTED] = _nd_add(ws[L.st + PS_ACCEPTED], Float32(1))
    ws[L.st + PS_ETA] = d.eta
    _pd_steps(L, ws, ws[L.st + PS_OMEGA])


@always_inline
def _pd_move(L: LpLayout, ws: VF, u: Int):
    """SPREAD: chunk u of the movement of the step that waits for its judgement (none waits: nothing): for u < cm a
    chunk of the rows' two terms (`mv`, written a row a cell by PD_Y), ascending from +0, then a chunk of the columns'
    Dx^2. The sums one thread's PD_Y folds as it goes: the same terms in the same order."""
    if ws[L.st + PS_PENDING] == Float32(0):
        return
    if u < L.cm:
        var moved = Float32(0)
        var inter = Float32(0)
        for i in range(u * L.wm, min(L.m, (u + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
            moved = _nd_add(moved, ws[L.mv + i])
            inter = _nd_add(inter, ws[L.mv + L.m + i])
        ws[L.mr + 2 * u] = moved
        ws[L.mr + 2 * u + 1] = inter
    else:
        ws[L.mc + u - L.cm] = _pd_moved_columns(L, ws, u - L.cm)


@always_inline
def _pd_moved_columns(L: LpLayout, ws: VF, u: Int) -> Float32:
    """Chunk u of |Dx|^2 of the step tried (PD_X's cells are a column each: their sum is folded a chunk a cell)."""
    var acc = Float32(0)
    for j in range(u * L.wn, min(L.n, (u + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
        acc = _nd_add(acc, _nd_mul(ws[L.dx + j], ws[L.dx + j]))
    return acc


@always_inline
def _pd_dual_row[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF, i: Int, cur: Int, sigma: Float32, eta: Float32) -> LpPair:
    """Row i of the dual step tried, from the point's buffer `cur` into the other: y+ = y + sigma (K xbar - b), y >= 0
    on an inequality row (L5), and the weighted sum with y+ in it. Answers the row's two terms of the movement:
    Dy^2 and Dy (K Dx)_i, Dy = y+ - y."""
    var m = L.m
    var kxb = Float32(0)
    var kdx = Float32(0)
    comptime if SPREAD:
        kxb = _pd_fold(ws, L.pr + i * L.cn, L.cn)
        kdx = _pd_fold(ws, L.pr + (m + i) * L.cn, L.cn)
    else:
        for c in range(_pd_row_reach[DIAG](L, i)):  # native data loop (over the chunks, ascending)
            var pair = _pd_row_chunks[DIAG](L, ws, i, c)
            kxb = _nd_add(kxb, pair.a)
            kdx = _nd_add(kdx, pair.b)
        comptime if DIAG:
            var own = _pd_row_own[DIAG](L, i)
            if own >= 0:
                var pair = _pd_row_chunks[DIAG](L, ws, i, own)
                kxb = _nd_add(kxb, pair.a)
                kdx = _nd_add(kdx, pair.b)
    var old = ws[L.y + cur * m + i]
    var v = _nd_add(old, _nd_mul(sigma, _nd_sub(kxb, ws[L.b + i])))
    if i < L.mub:
        v = opt_max(v, Float32(0))
    var gone = _nd_sub(v, old)
    ws[L.y + (1 - cur) * m + i] = v
    ws[L.ys + (1 - cur) * m + i] = _nd_add(ws[L.ys + cur * m + i], _nd_mul(eta, v))
    return LpPair(_nd_mul(gone, gone), _nd_mul(gone, kdx))


# ---------------------------------------------------------------- loading


@always_inline
def pd_load_row(L: LpLayout, ws: VF, i: Int, aubb: VF, bubb: VF, aeqb: VF, beqb: VF):
    """Row i of K and its side; nothing scaled yet."""
    var src = aeqb.words_from((i - L.mub) * L.n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
    var side = Float32(0)
    if i < L.mub:
        src = aubb.words_from(i * L.n)
        side = bubb[i]
    else:
        side = beqb[i - L.mub]
    for j in range(L.n):  # native data loop (over row i)
        ws[L.k + i * L.n + j] = src[j]
    pd_set_side(L, ws, i, side)


@always_inline
def pd_set_side(L: LpLayout, ws: VF, i: Int, side: Float32):
    """Row i's side and its scaling, 1 before the first pass."""
    ws[L.b + i] = side
    ws[L.e + i] = Float32(1)


@always_inline
def pd_set_column(L: LpLayout, ws: VF, j: Int, cost: Float32, low: Float32, high: Float32):
    """Variable j's cost and bounds: an infinite bound is the word +-1e30."""
    ws[L.c + j] = cost
    ws[L.lo + j] = opt_max(low, -LP_INF)
    ws[L.hi + j] = opt_min(high, LP_INF)
    ws[L.d + j] = Float32(1)


@always_inline
def pd_load_column(L: LpLayout, ws: VF, j: Int, cb: VF, lbb: VF, ubb: VF):
    """Variable j's cost and bounds from the call's arrays."""
    pd_set_column(L, ws, j, cb[j], lbb[j], ubb[j])


@always_inline
def pd_open_state(L: LpLayout, ws: VF, pw: VI, pf: VF):
    """The state before the first scaling pass: the call's settings, nothing counted."""
    ws[L.st + PS_ITERS] = Float32(0)
    ws[L.st + PS_RUN] = PD_UNSTARTED
    ws[L.st + PS_RESTART] = Float32(0)
    ws[L.st + PS_PASSES] = Float32(pw[LW_SCALING])
    ws[L.st + PS_LIMIT] = Float32(pw[LW_MAX_ITER])
    ws[L.st + PS_CHECK] = Float32(min(pw[LW_CHECK], pw[LW_MAX_ITER]))  # (a check past the last iteration is that one's)
    for k in range(LF_LEN):  # small-loop(the settings)
        ws[L.st + PS_SET + k] = pf[k]


# ---------------------------------------------------------------- the stages


@always_inline
def pd_count[S: Int, SPREAD: Bool](L: LpLayout, arg: Int) -> Int:
    """The cells of stage S (PD_Y's are a row each where SPREAD, a chunk each in one thread: module note)."""
    comptime if S == PD_RUIZ_PART:
        return L.m * L.cn + L.n * L.cm
    elif S == PD_RUIZ_APPLY:
        return L.m * L.cn + L.m + L.n
    elif S == PD_NORM_PART:
        return L.n * L.cm
    elif S == PD_NORM_SUM or S == PD_DISTANCE or S == PD_MOVE:
        return L.cm + L.cn
    elif S == PD_X_PART:
        return L.n * L.cm + L.cm + L.cn
    elif S == PD_X:
        return L.n
    elif S == PD_Y_PART:
        return L.m * L.cn + 1
    elif S == PD_Y:
        comptime if SPREAD:
            return L.m + 1
        else:
            return L.cm + L.cn + 1
    elif S == PD_KKT_PART:
        return arg * (L.m * L.cn + L.n * L.cm)
    elif S == PD_KKT_SUM:
        return arg * (L.cm + L.cn)
    elif S == PD_RUIZ_FACTOR or S == PD_START or S == PD_AVERAGE or S == PD_RESTART:
        return L.m + L.n
    else:
        return 1


@always_inline
def pd_span[S: Int](L: LpLayout) -> Int:
    """About the words one cell of stage S reads (what a driver cuts a launch by, and the host's split), its long folds
    in their partial sums."""
    comptime if S == PD_NORM_SUM or S == PD_KKT_SUM:
        return max(L.wm * L.cn, L.wn * L.cm)
    elif S == PD_START or S == PD_AVERAGE or S == PD_RESTART:
        return 4
    else:
        return max(L.wm, L.wn)


@always_inline
def pd_cell[S: Int, SPREAD: Bool, DIAG: Bool = False](L: LpLayout, ws: VF, arg: Int, t: Int):
    """Cell t of stage S (module note; the stages' list says what `arg` is)."""
    var n = L.n
    var m = L.m
    comptime if S == PD_RUIZ_PART:
        if t < m * L.cn:
            ws[L.pr + t] = _pd_row_most[DIAG](L, ws, t // L.cn, t % L.cn)
        else:
            var u = t - m * L.cn
            ws[L.pc + u] = _pd_col_most[DIAG](L, ws, u // L.cm, u % L.cm)
    elif S == PD_RUIZ_FACTOR:
        var most = Float32(0)
        if t < m:
            for c in range(L.cn):  # native data loop (over the chunks)
                comptime if SPREAD:
                    most = opt_max(most, ws[L.pr + t * L.cn + c])
                else:
                    most = opt_max(most, _pd_row_most[DIAG](L, ws, t, c))
            ws[L.et + t] = _inv_sqrt_norm(most)
        else:
            for c in range(L.cm):  # native data loop (over the chunks)
                comptime if SPREAD:
                    most = opt_max(most, ws[L.pc + (t - m) * L.cm + c])
                else:
                    most = opt_max(most, _pd_col_most[DIAG](L, ws, t - m, c))
            ws[L.dt + t - m] = _inv_sqrt_norm(most)
    elif S == PD_RUIZ_APPLY:
        if t < m * L.cn:
            var i = t // L.cn
            _pd_scale_chunk[DIAG](L, ws, i, t - i * L.cn)
        elif t < m * L.cn + m:
            var i = t - m * L.cn
            ws[L.e + i] = _nd_mul(ws[L.e + i], ws[L.et + i])
        else:
            var j = t - m * L.cn - m
            ws[L.d + j] = _nd_mul(ws[L.d + j], ws[L.dt + j])
    elif S == PD_START:
        if t < m:
            ws[L.b + t] = _nd_mul(ws[L.e + t], ws[L.b + t])
            ws[L.y + t] = Float32(0)
            ws[L.ys + t] = Float32(0)
            ws[L.y0 + t] = Float32(0)
        else:
            var j = t - m
            var scale = ws[L.d + j]
            ws[L.c + j] = _nd_mul(scale, ws[L.c + j])
            if _finite(ws[L.lo + j]):
                ws[L.lo + j] = _nd_div(ws[L.lo + j], scale)
            if _finite(ws[L.hi + j]):
                ws[L.hi + j] = _nd_div(ws[L.hi + j], scale)
            var x = opt_clamp(Float32(0), ws[L.lo + j], ws[L.hi + j])
            ws[L.x + j] = x
            ws[L.x0 + j] = x
            ws[L.xs + j] = Float32(0)
    elif S == PD_NORM_PART:
        ws[L.pc + t] = _pd_col_most[DIAG](L, ws, t // L.cm, t % L.cm)
    elif S == PD_NORM_SUM:
        # slots 2 and 3 of a chunk: the unscaled and the scaled squares (of the sides, of the costs); slot 0 of a chunk
        # of the columns: the largest |K| in it (a greatest element: exact in any order)
        var most = Float32(0)
        var third = Float32(0)
        var fourth = Float32(0)
        if t < L.cm:
            for i in range(t * L.wm, min(m, (t + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var side = ws[L.b + i]
                var own = _nd_div(side, ws[L.e + i])
                third = _nd_add(third, _nd_mul(own, own))
                fourth = _nd_add(fourth, _nd_mul(side, side))
            var at = L.sr + t * PD_SUMS
            ws[at + 2] = third
            ws[at + 3] = fourth
        else:
            var u = t - L.cm
            for j in range(u * L.wn, min(n, (u + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
                for c in range(L.cm):  # native data loop (over the chunks)
                    comptime if SPREAD:
                        most = opt_max(most, ws[L.pc + j * L.cm + c])
                    else:
                        most = opt_max(most, _pd_col_most[DIAG](L, ws, j, c))
                var cost = ws[L.c + j]
                var own = _nd_div(cost, ws[L.d + j])
                third = _nd_add(third, _nd_mul(own, own))
                fourth = _nd_add(fourth, _nd_mul(cost, cost))
            var at = L.sc + u * PD_SUMS
            ws[at] = most
            ws[at + 2] = third
            ws[at + 3] = fourth
    elif S == PD_BEGIN:
        # R4: the first step tried, 1 over the largest |K_ij| of the scaled matrix, times the setting `step` (1 unless
        # the caller gives it); the rule sets every later one
        var most = Float32(0)
        for c in range(L.cn):  # native data loop (over the chunks)
            most = opt_max(most, ws[L.sc + c * PD_SUMS])
        var step = ws[L.st + PS_SET + LF_STEP]
        ws[L.st + PS_ETA] = _nd_div(step, most) if most > Float32(0) else step
        ws[L.st + PS_CUR] = Float32(0)
        ws[L.st + PS_SPEC] = Float32(0)
        ws[L.st + PS_PENDING] = Float32(0)
        ws[L.st + PS_WSUM] = Float32(0)
        ws[L.st + PS_ACCEPTED] = Float32(0)
        ws[L.st + PS_BNORM] = opt_sqrt(_pd_slot(ws, L.sr, 2, L.cm))
        ws[L.st + PS_CNORM] = opt_sqrt(_pd_slot(ws, L.sc, 2, L.cn))
        # the primal weight: ||c|| / ||b|| of the scaled problem, 1 when either is below 1e-10
        var sb = opt_sqrt(_pd_slot(ws, L.sr, 3, L.cm))
        var sc = opt_sqrt(_pd_slot(ws, L.sc, 3, L.cn))
        var omega = Float32(1)
        if sb > LP_TINY and sc > LP_TINY:
            omega = _nd_div(sc, sb)
        _pd_steps(L, ws, omega)
        ws[L.st + PS_RESTARTED] = Float32(0)
        ws[L.st + PS_RESTARTS] = Float32(0)
        ws[L.st + PS_AVERAGE] = Float32(0)
    elif S == PD_X_PART:
        if t >= n * L.cm:
            # the chunks of the movement of the step that waits (this stage's other cells read PS_SPEC and y only)
            _pd_move(L, ws, t - n * L.cm)
            return
        var spec = Int(ws[L.st + PS_SPEC])
        ws[L.pc + spec * n * L.cm + t] = _pd_col_part[DIAG](L, ws, t // L.cm, L.y + spec * m, t % L.cm)
    elif S == PD_X:
        # the step tried, from the point's buffer into the other: x+ = proj(x - tau (c + K'y)); xbar = 2 x+ - x;
        # Dx = x+ - x; the weighted sum with x+ in it
        var cur = 0
        var tau = Float32(0)
        var eta = Float32(0)
        comptime if SPREAD:
            # the step before this one is judged by every cell alike, from words no cell of this stage writes; the
            # last cell of PD_Y_PART writes the same judgement into the state (module note: Who folds a chunk)
            var d = _pd_judge(L, ws)
            cur = Int(d.cur)
            tau = d.tau
            eta = d.eta
        else:
            cur = Int(ws[L.st + PS_CUR])
            tau = ws[L.st + PS_TAU]
            eta = ws[L.st + PS_ETA]
        var other = 1 - cur
        var part = L.pc + cur * n * L.cm
        var gj = _nd_add(ws[L.c + t], _pd_col[SPREAD, DIAG](L, ws, t, L.y + cur * m, part))
        var old = ws[L.x + cur * n + t]
        var xn = opt_clamp(_nd_sub(old, _nd_mul(tau, gj)), ws[L.lo + t], ws[L.hi + t])
        ws[L.xb + t] = _nd_sub(_nd_add(xn, xn), old)
        ws[L.dx + t] = _nd_sub(xn, old)
        ws[L.x + other * n + t] = xn
        ws[L.xs + other * n + t] = _nd_add(ws[L.xs + cur * n + t], _nd_mul(eta, xn))
    elif S == PD_Y_PART:
        if t == m * L.cn:
            # the judgement PD_X's cells took is written (this stage's other cells read K, xb and dx: no state word)
            _pd_step(L, ws)
            return
        var pair = _pd_row_chunks[DIAG](L, ws, t // L.cn, t % L.cn)
        ws[L.pr + t] = pair.a
        ws[L.pr + m * L.cn + t] = pair.b
    elif S == PD_Y:
        # the dual step tried, from the point's buffer into the other (`_pd_dual_row`), and its movement's terms
        var cur = Int(ws[L.st + PS_CUR])
        var last = L.cm + L.cn
        comptime if SPREAD:
            last = m
        if t == last:
            # the step tried is counted and the rule's factors for its number formed (R2); it waits for its
            # judgement in the other buffer
            ws[L.st + PS_ITERS] = _nd_add(ws[L.st + PS_ITERS], Float32(1))
            _pd_factors(L, ws)
            ws[L.st + PS_SPEC] = Float32(1 - cur)
            ws[L.st + PS_PENDING] = Float32(1)
            return
        comptime if SPREAD:
            # a row a cell: its two terms wait in `mv` for the chunks' cells of the next launch (`_pd_move`)
            var term = _pd_dual_row[True, DIAG](L, ws, t, cur, ws[L.st + PS_SIGMA], ws[L.st + PS_ETA])
            ws[L.mv + t] = term.a
            ws[L.mv + m + t] = term.b
        else:
            if t >= L.cm:
                ws[L.mc + t - L.cm] = _pd_moved_columns(L, ws, t - L.cm)
                return
            # a chunk of the rows a cell: this chunk of |Dy|^2 and of Dy' K Dx, folded as its rows are formed
            var sigma = ws[L.st + PS_SIGMA]
            var eta = ws[L.st + PS_ETA]
            var moved = Float32(0)
            var inter = Float32(0)
            for i in range(t * L.wm, min(m, (t + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var term = _pd_dual_row[False, DIAG](L, ws, i, cur, sigma, eta)
                moved = _nd_add(moved, term.a)
                inter = _nd_add(inter, term.b)
            ws[L.mr + 2 * t] = moved
            ws[L.mr + 2 * t + 1] = inter
    elif S == PD_AVERAGE:
        # the accepted points since the last restart, each weighted by its step; with none, the point itself
        var cur = Int(ws[L.st + PS_CUR])
        var weight = ws[L.st + PS_WSUM]
        if t < m:
            if weight > Float32(0):
                ws[L.ya + t] = _nd_div(ws[L.ys + cur * m + t], weight)
            else:
                ws[L.ya + t] = ws[L.y + cur * m + t]
        else:
            if weight > Float32(0):
                ws[L.xa + t - m] = _nd_div(ws[L.xs + cur * n + t - m], weight)
            else:
                ws[L.xa + t - m] = ws[L.x + cur * n + t - m]
    elif S == PD_KKT_PART:
        var cur = Int(ws[L.st + PS_CUR])
        var one = m * L.cn + n * L.cm
        var which = t // one
        var u = t - which * one
        if u < m * L.cn:
            ws[L.pr + which * m * L.cn + u] = _pd_row_chunk[DIAG](L, ws, u // L.cn, L.x + cur * n if which == 0 else L.xa,
                                                                  u % L.cn)
        else:
            u -= m * L.cn
            ws[L.pk + which * n * L.cm + u] = _pd_col_part[DIAG](L, ws, u // L.cm, L.y + cur * m if which == 0 else L.ya,
                                                                 u % L.cm)
    elif S == PD_KKT_SUM:
        # primal K x - b (the violation max(0, .) on the inequality rows), dual g = c + K'y less its part the bounds
        # explain, the objectives
        var cur = Int(ws[L.st + PS_CUR])
        var which = t // (L.cm + L.cn)
        var u = t - which * (L.cm + L.cn)
        var x = L.x + cur * n if which == 0 else L.xa
        var y = L.y + cur * m if which == 0 else L.ya
        if u < L.cm:
            var pri_u = Float32(0)
            var pri_s = Float32(0)
            var by = Float32(0)
            for i in range(u * L.wm, min(m, (u + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var v = _nd_sub(_pd_row[SPREAD, DIAG](L, ws, i, x, L.pr + which * m * L.cn), ws[L.b + i])
                if i < L.mub:
                    v = opt_max(v, Float32(0))
                pri_s = _nd_add(pri_s, _nd_mul(v, v))
                var vu = _nd_div(v, ws[L.e + i])
                pri_u = _nd_add(pri_u, _nd_mul(vu, vu))
                by = _nd_add(by, _nd_mul(ws[L.b + i], ws[y + i]))
            var at = L.sr + (which * L.cm + u) * PD_SUMS
            ws[at] = pri_u
            ws[at + 1] = pri_s
            ws[at + 2] = by
        else:
            u -= L.cm
            var dua_u = Float32(0)
            var dua_s = Float32(0)
            var bnd = Float32(0)
            var value = Float32(0)
            for j in range(u * L.wn, min(n, (u + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
                var gj = _nd_add(ws[L.c + j], _pd_col[SPREAD, DIAG](L, ws, j, y, L.pk + which * n * L.cm))
                var lf = _finite(ws[L.lo + j])
                var hf = _finite(ws[L.hi + j])
                var res = Float32(0)
                if lf and hf:
                    res = Float32(0)
                elif lf:
                    res = opt_min(gj, Float32(0))
                elif hf:
                    res = opt_max(gj, Float32(0))
                else:
                    res = gj
                if lf and gj > Float32(0):
                    bnd = _nd_add(bnd, _nd_mul(ws[L.lo + j], gj))
                if hf and gj < Float32(0):
                    bnd = _nd_add(bnd, _nd_mul(ws[L.hi + j], gj))
                dua_s = _nd_add(dua_s, _nd_mul(res, res))
                var ru = _nd_div(res, ws[L.d + j])
                dua_u = _nd_add(dua_u, _nd_mul(ru, ru))
                value = _nd_add(value, _nd_mul(ws[L.c + j], ws[x + j]))
            var at = L.sc + (which * L.cn + u) * PD_SUMS
            ws[at] = dua_u
            ws[at + 1] = dua_s
            ws[at + 2] = bnd
            ws[at + 3] = value
    elif S == PD_FIRST:
        var r = _lp_kkt(L, ws, 0)
        ws[L.st + PS_KKT_LAST] = r.kkt
        ws[L.st + PS_KKT_PREV] = r.kkt
        _pd_end(L, ws, r, LP_ITERATION_LIMIT, False)  # (the answer when no iteration is asked for)
        if ws[L.st + PS_LIMIT] > Float32(0):
            ws[L.st + PS_RUN] = Float32(1)
    elif S == PD_DECIDE:
        ws[L.st + PS_RESTART] = Float32(0)
        # R3: the limit goes by the steps tried, the restart test by the accepted ones
        var tried = ws[L.st + PS_ITERS]
        var k = ws[L.st + PS_ACCEPTED]
        var cur = _lp_kkt(L, ws, 0)
        var avg = _lp_kkt(L, ws, 1)
        # L2: the current iterate first, then the average
        if _lp_done(L, ws, cur):
            _pd_end(L, ws, cur, LP_SUCCESS, False)
        elif _lp_done(L, ws, avg):
            _pd_end(L, ws, avg, LP_SUCCESS, True)
        elif tried >= ws[L.st + PS_LIMIT]:
            _pd_end(L, ws, cur, LP_ITERATION_LIMIT, False)
        else:
            # L3: the candidate
            var use_avg = avg.kkt < cur.kkt
            var kc = avg.kkt if use_avg else cur.kkt
            # L4: the restart conditions, in order
            var last = ws[L.st + PS_KKT_LAST]
            var since = _nd_sub(k, ws[L.st + PS_RESTARTED])
            var restart = kc <= _nd_mul(ws[L.st + PS_SET + LF_RESTART_SUFFICIENT], last)
            if not restart and kc <= _nd_mul(ws[L.st + PS_SET + LF_RESTART_NECESSARY], last) and kc > ws[L.st + PS_KKT_PREV]:
                restart = True
            if not restart and since >= _nd_mul(ws[L.st + PS_SET + LF_RESTART_ARTIFICIAL], k):
                restart = True
            if not (since > Float32(0)):  # (R6: no accepted step since the last restart, nothing to restart to)
                restart = False
            ws[L.st + PS_KKT_PREV] = kc
            ws[L.st + PS_AVERAGE] = Float32(1) if use_avg else Float32(0)
            ws[L.st + PS_RESTART] = Float32(1) if restart else Float32(0)
    elif S == PD_DISTANCE:
        var average = ws[L.st + PS_AVERAGE] != Float32(0)
        var cur = Int(ws[L.st + PS_CUR])
        var acc = Float32(0)
        if t < L.cm:
            var y = L.ya if average else L.y + cur * m
            for i in range(t * L.wm, min(m, (t + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var gone = _nd_sub(ws[y + i], ws[L.y0 + i])
                acc = _nd_add(acc, _nd_mul(gone, gone))
            ws[L.sr + t * PD_SUMS] = acc
        else:
            var x = L.xa if average else L.x + cur * n
            var u = t - L.cm
            for j in range(u * L.wn, min(n, (u + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
                var gone = _nd_sub(ws[x + j], ws[L.x0 + j])
                acc = _nd_add(acc, _nd_mul(gone, gone))
            ws[L.sc + u * PD_SUMS] = acc
    elif S == PD_WEIGHT:
        var dyn = opt_sqrt(_pd_slot(ws, L.sr, 0, L.cm))
        var dxn = opt_sqrt(_pd_slot(ws, L.sc, 0, L.cn))
        if dxn > LP_TINY and dyn > LP_TINY:
            # omega <- exp(theta log(dy / dx) + (1 - theta) log omega)
            var theta = ws[L.st + PS_SET + LF_WEIGHT_SMOOTHING]
            var lr = identical_log(_nd_div(dyn, dxn))
            var lw = identical_log(ws[L.st + PS_OMEGA])
            _pd_steps(L, ws, ftz(identical_exp(_nd_add(_nd_mul(theta, lr), _nd_mul(_nd_sub(Float32(1), theta), lw)))))
        ws[L.st + PS_RESTARTED] = ws[L.st + PS_ACCEPTED]
        ws[L.st + PS_RESTARTS] = _nd_add(ws[L.st + PS_RESTARTS], Float32(1))
        # the average begins again, and the next step is tried from the restart's point: SPREAD forms its K'y anew
        ws[L.st + PS_WSUM] = Float32(0)
        ws[L.st + PS_SPEC] = ws[L.st + PS_CUR]
        # L4 measures the new run by its own weight: the point it starts from is measured again with it, from the check's
        # sums (PD_DISTANCE wrote only the first of each chunk's, which the KKT error does not read)
        var start = _lp_kkt(L, ws, 1 if ws[L.st + PS_AVERAGE] != Float32(0) else 0).kkt
        ws[L.st + PS_KKT_LAST] = start
        ws[L.st + PS_KKT_PREV] = start
    elif S == PD_RESTART:
        var average = ws[L.st + PS_AVERAGE] != Float32(0)
        var cur = Int(ws[L.st + PS_CUR])
        if t < m:
            var y = L.y + cur * m
            var v = ws[(L.ya if average else y) + t]
            ws[y + t] = v
            ws[L.y0 + t] = v
            ws[L.ys + cur * m + t] = Float32(0)
        else:
            var x = L.x + cur * n
            var v = ws[(L.xa if average else x) + t - m]
            ws[x + t - m] = v
            ws[L.x0 + t - m] = v
            ws[L.xs + cur * n + t - m] = Float32(0)
    elif S == PD_MOVE:
        _pd_move(L, ws, t)
    else:
        # PD_STEP
        _pd_step(L, ws)


@always_inline
def pd_go[S: Int, SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF, arg: Int = 0):
    """Stage S: its cells one after another in the calling thread, or (`SPREAD`: on the host, one large problem) across
    the host's workers."""
    var count = pd_count[S, SPREAD](L, arg)
    comptime if SPREAD:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm L, imm ws, imm arg}:
            pd_cell[S, True, DIAG](L, ws, arg, t)

        host_parallelize(unit, count, count * pd_span[S](L))
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            pd_cell[S, False, DIAG](L, ws, arg, t)


@always_inline
def _pd_tested[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF, points: Int):
    """PD_KKT_SUM of `points` points (1: the current one; 2: and the average); by PD_TURNED_ROWS each point's K'y first."""
    comptime if PD_TURNED_ROWS and not SPREAD and not DIAG:
        var one = L.cm + L.cn
        for which in range(points):  # native data loop (over the two points)
            _pd_turned(L, ws, L.y + Int(ws[L.st + PS_CUR]) * L.m if which == 0 else L.ya)
            for u in range(one):  # native data loop (over the point's cells)
                pd_cell[PD_KKT_SUM, False, DIAG](L, ws, points, which * one + u)
    else:
        pd_go[PD_KKT_SUM, SPREAD, DIAG](L, ws, points)


# ---------------------------------------------------------------- the solve


@always_inline
def _pd_pass[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF):
    """One Ruiz pass over K. optimize/pdlp_drive.mojo `PdDrive.scale` queues these stages in this order."""
    comptime if SPREAD:
        pd_go[PD_RUIZ_PART, True, DIAG](L, ws)
    pd_go[PD_RUIZ_FACTOR, SPREAD, DIAG](L, ws)
    pd_go[PD_RUIZ_APPLY, SPREAD, DIAG](L, ws)


@always_inline
def _pd_begin[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF):
    """After the last pass: the first point, the step, the weight and the first KKT error (`PdDrive.begin`)."""
    pd_go[PD_START, SPREAD, DIAG](L, ws)
    comptime if SPREAD:
        pd_go[PD_NORM_PART, True, DIAG](L, ws)
    pd_go[PD_NORM_SUM, SPREAD, DIAG](L, ws)
    pd_go[PD_BEGIN, SPREAD, DIAG](L, ws)
    comptime if SPREAD:
        pd_go[PD_KKT_PART, True, DIAG](L, ws, 1)
    _pd_tested[SPREAD, DIAG](L, ws, 1)
    pd_go[PD_FIRST, SPREAD, DIAG](L, ws)


@always_inline
def _pd_iterate[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF):
    """One PDHG step tried (`PdDrive.iterate`). One thread: it is judged at once (stage PD_STEP). SPREAD: the step
    BEFORE it is judged inside these four stages (its chunks folded by PD_X_PART's added cells, the decision taken by
    PD_X's cells and written by PD_Y_PART's last one), and the step tried here by the next call or by the check that
    comes first (module note: Who folds a chunk). The same step is judged from the same sums either way, before
    anything reads the point again."""
    comptime if SPREAD:
        pd_go[PD_X_PART, True, DIAG](L, ws)
    elif PD_TURNED_ROWS and not DIAG:
        _pd_turned(L, ws, L.y + Int(ws[L.st + PS_CUR]) * L.m)
    pd_go[PD_X, SPREAD, DIAG](L, ws)
    comptime if SPREAD:
        pd_go[PD_Y_PART, True, DIAG](L, ws)
    pd_go[PD_Y, SPREAD, DIAG](L, ws)
    comptime if not SPREAD:
        pd_go[PD_STEP, False, DIAG](L, ws)


@always_inline
def _pd_check[SPREAD: Bool, DIAG: Bool](L: LpLayout, ws: VF):
    """The tests of L2 to L4 and the restart they ask for, SPREAD's last step judged first (`PdDrive.check`)."""
    comptime if SPREAD:
        pd_go[PD_MOVE, True, DIAG](L, ws)
        pd_go[PD_STEP, True, DIAG](L, ws)
    pd_go[PD_AVERAGE, SPREAD, DIAG](L, ws)
    comptime if SPREAD:
        pd_go[PD_KKT_PART, True, DIAG](L, ws, 2)
    _pd_tested[SPREAD, DIAG](L, ws, 2)
    pd_go[PD_DECIDE, SPREAD, DIAG](L, ws)
    if ws[L.st + PS_RESTART] != Float32(0):
        pd_go[PD_DISTANCE, SPREAD, DIAG](L, ws)
        pd_go[PD_WEIGHT, SPREAD, DIAG](L, ws)
        pd_go[PD_RESTART, SPREAD, DIAG](L, ws)


@always_inline
def pd_checks_at(k: Int, check: Int, limit: Int) -> Bool:
    """L1: whether iteration k ends with a check."""
    return (check > 0 and k % check == 0) or k == limit


@always_inline
def pd_advance[SPREAD: Bool, DIAG: Bool = False](L: LpLayout, ws: VF, steps: Int) -> Bool:
    """The loaded problem carried on by at most `steps` steps from where it stands; whether it is still under way. A step
    is an iteration's work, about 2 m n words: a scaling pass counts as two, the first tests as four and a check as four
    more, so `steps` bounds what one call does (it ends at most three steps past them)."""
    var left = steps
    while left > 0 and ws[L.st + PS_PASSES] > Float32(0):  # native data loop (over the scaling passes, a setting)
        _pd_pass[SPREAD, DIAG](L, ws)
        ws[L.st + PS_PASSES] = _nd_sub(ws[L.st + PS_PASSES], Float32(1))
        left -= 2
    if left > 0 and ws[L.st + PS_RUN] == PD_UNSTARTED:
        _pd_begin[SPREAD, DIAG](L, ws)
        left -= 4
    var check = Int(ws[L.st + PS_CHECK])
    var limit = Int(ws[L.st + PS_LIMIT])
    var k = Int(ws[L.st + PS_ITERS])
    while left > 0 and ws[L.st + PS_RUN] == Float32(1):  # native data loop (over the PDHG iterations, at most the limit)
        _pd_iterate[SPREAD, DIAG](L, ws)
        k += 1
        left -= 1
        if pd_checks_at(k, check, limit):
            _pd_check[SPREAD, DIAG](L, ws)
            left -= 4
    return ws[L.st + PS_RUN] != Float32(0)


# ---------------------------------------------------------------- the answer


@always_inline
def pd_answer_count[S: Int](L: LpLayout) -> Int:
    comptime if S == PA_X:
        return L.n + L.m
    elif S == PA_PART:
        return L.m * L.cn + L.cn
    else:
        return L.m + 1


@always_inline
def pd_answer_cell[S: Int, SPREAD: Bool](L: LpLayout, ws: VF, t: Int, cb: VF, aubb: VF, bubb: VF, aeqb: VF, beqb: VF,
                                         xob: VF, db: VF, ib: VF):
    """Cell t of the answer's stage S (PA_*) after the solve: x, the marginals d fun / d b of the rows (scipy's sign:
    minus the multiplier), the residuals b - A x on the caller's data (scipy's slack and con), the info row."""
    var n = L.n
    var m = L.m
    comptime if S == PA_X:
        var average = ws[L.st + PS_AVERAGE] != Float32(0)
        var cur = Int(ws[L.st + PS_CUR])
        if t < n:  # x = D x~
            xob[t] = _nd_mul(ws[L.d + t], ws[(L.xa if average else L.x + cur * n) + t])
        else:  # -(E y~)
            var i = t - n
            db[i] = -_nd_mul(ws[L.e + i], ws[(L.ya if average else L.y + cur * m) + i])
    elif S == PA_PART:
        if t < m * L.cn:
            ws[L.pr + t] = _pd_answer_part(L, t // L.cn, t % L.cn, aubb, aeqb, xob)
        else:
            ws[L.pc + t - m * L.cn] = _pd_value_part(L, t - m * L.cn, cb, xob)
    else:
        var acc = Float32(0)
        if t < m:
            comptime if SPREAD:
                acc = _pd_fold(ws, L.pr + t * L.cn, L.cn)
            else:
                for c in range(L.cn):  # native data loop (over the chunks, ascending)
                    acc = _nd_add(acc, _pd_answer_part(L, t, c, aubb, aeqb, xob))
            var side = Float32(0)
            if t < L.mub:
                side = bubb[t]
            else:
                side = beqb[t - L.mub]
            db[m + t] = _nd_sub(side, acc)
            return
        comptime if SPREAD:
            acc = _pd_fold(ws, L.pc, L.cn)
        else:
            for c in range(L.cn):  # native data loop (over the chunks, ascending)
                acc = _nd_add(acc, _pd_value_part(L, c, cb, xob))
        ib[LI_STATUS] = ws[L.st + PS_STATUS]
        ib[LI_ITER] = ws[L.st + PS_ITERS]
        ib[LI_FUN] = acc
        ib[LI_PRI] = ws[L.st + PS_PRI]
        ib[LI_DUA] = ws[L.st + PS_DUA]
        ib[LI_GAP] = ws[L.st + PS_GAP]
        ib[LI_RESTARTS] = ws[L.st + PS_RESTARTS]
        ib[LI_SOLVER] = Float32(LP_SOLVER_PDLP)


@always_inline
def _pd_answer_part(L: LpLayout, i: Int, c: Int, aubb: VF, aeqb: VF, xob: VF) -> Float32:
    """Chunk c of the caller's row i against the answer."""
    var src = aeqb.words_from((i - L.mub) * L.n)
    if i < L.mub:
        src = aubb.words_from(i * L.n)
    var acc = Float32(0)
    for j in range(c * L.wn, min(L.n, (c + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
        acc = _nd_add(acc, _nd_mul(src[j], xob[j]))
    return acc


@always_inline
def _pd_value_part(L: LpLayout, c: Int, cb: VF, xob: VF) -> Float32:
    """Chunk c of c'x on the caller's costs."""
    var acc = Float32(0)
    for j in range(c * L.wn, min(L.n, (c + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
        acc = _nd_add(acc, _nd_mul(cb[j], xob[j]))
    return acc


@always_inline
def _pd_answer_go[S: Int, SPREAD: Bool](L: LpLayout, ws: VF, cb: VF, aubb: VF, bubb: VF, aeqb: VF, beqb: VF, xob: VF,
                                        db: VF, ib: VF):
    var count = pd_answer_count[S](L)
    comptime if SPREAD:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm L, imm ws, imm cb, imm aubb, imm bubb, imm aeqb, imm beqb, imm xob, imm db, imm ib}:
            pd_answer_cell[S, True](L, ws, t, cb, aubb, bubb, aeqb, beqb, xob, db, ib)

        host_parallelize(unit, count, count * max(L.wn, L.cn))
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            pd_answer_cell[S, False](L, ws, t, cb, aubb, bubb, aeqb, beqb, xob, db, ib)


# ---------------------------------------------------------------- one problem of a call


@always_inline
def pd_slice(block: VF, pw: VI, bidx: Int, stride: Int) -> VF:
    """Problem bidx's part of one of the call's arrays; `stride` the plan word (LW_S*) of its elements between problems."""
    return block.words_from(bidx * Int(pw[stride]))


@always_inline
def pd_layout_of(pw: VI) -> LpLayout:
    """The layout the plan words' sizes give."""
    var mub = Int(pw[LW_MUB])
    return LpLayout(Int(pw[LW_N]), mub + Int(pw[LW_MEQ]), mub)


@always_inline
def opt_pdlp_open(bidx: Int, c_in: VF, aub: VF, bub: VF, aeq: VF, beq: VF, lb: VF, ub: VF, pw: VI, pf: VF, ws: VF):
    """Problem `bidx` of the batch (its inputs at bidx times each stride) loaded into its scratch `ws`."""
    var L = pd_layout_of(pw)
    var aubb = pd_slice(aub, pw, bidx, LW_SAUB)
    var bubb = pd_slice(bub, pw, bidx, LW_SBUB)
    var aeqb = pd_slice(aeq, pw, bidx, LW_SAEQ)
    var beqb = pd_slice(beq, pw, bidx, LW_SBEQ)
    var cb = pd_slice(c_in, pw, bidx, LW_SC)
    var lbb = pd_slice(lb, pw, bidx, LW_SL)
    var ubb = pd_slice(ub, pw, bidx, LW_SU)
    for i in range(L.m):  # native data loop (over the constraint rows)
        pd_load_row(L, ws, i, aubb, bubb, aeqb, beqb)
    for j in range(L.n):  # native data loop (over the variables)
        pd_load_column(L, ws, j, cb, lbb, ubb)
    pd_open_state(L, ws, pw, pf)


@always_inline
def opt_pdlp_close[SPREAD: Bool](bidx: Int, c_in: VF, aub: VF, bub: VF, aeq: VF, beq: VF, xo: VF, dual: VF, info: VF,
                                 pw: VI, ws: VF):
    """After the solve: x_out[bidx] (n), dual_out[bidx] (the marginals of the m_ub + m_eq rows, then their residuals)
    and info[bidx]."""
    var L = pd_layout_of(pw)
    var cb = pd_slice(c_in, pw, bidx, LW_SC)
    var aubb = pd_slice(aub, pw, bidx, LW_SAUB)
    var bubb = pd_slice(bub, pw, bidx, LW_SBUB)
    var aeqb = pd_slice(aeq, pw, bidx, LW_SAEQ)
    var beqb = pd_slice(beq, pw, bidx, LW_SBEQ)
    var xob = xo.words_from(bidx * L.n)
    var db = dual.words_from(bidx * 2 * L.m)
    var ib = info.words_from(bidx * LI_LEN)
    _pd_answer_go[PA_X, SPREAD](L, ws, cb, aubb, bubb, aeqb, beqb, xob, db, ib)
    comptime if SPREAD:
        _pd_answer_go[PA_PART, True](L, ws, cb, aubb, bubb, aeqb, beqb, xob, db, ib)
    _pd_answer_go[PA_ROW, SPREAD](L, ws, cb, aubb, bubb, aeqb, beqb, xob, db, ib)


@always_inline
def opt_pdlp_one[SPREAD: Bool](bidx: Int, c_in: VF, aub: VF, bub: VF, aeq: VF, beq: VF, lb: VF, ub: VF, xo: VF,
                               dual: VF, info: VF, pw: VI, pf: VF, ws: VF):
    """Problem `bidx` of the batch, whole."""
    opt_pdlp_open(bidx, c_in, aub, bub, aeq, beq, lb, ub, pw, pf, ws)
    var L = pd_layout_of(pw)
    while pd_advance[SPREAD](L, ws, 1 << 30):  # native data loop (one pass: the steps are above any limit)
        pass
    opt_pdlp_close[SPREAD](bidx, c_in, aub, bub, aeq, beq, xo, dual, info, pw, ws)


def opt_pdlp_problem(bidx: Int, c_in: VF, aub: VF, bub: VF, aeq: VF, beq: VF, lb: VF, ub: VF, xo: VF, dual: VF,
                     info: VF, pw: VI, pf: VF, ws: VF):
    """`opt_pdlp_one` in the calling thread (a host task of a batch); scratch `opt_pdlp_scratch` words."""
    opt_pdlp_one[False](bidx, c_in, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws)


def opt_pdlp_spread_problem(bidx: Int, c_in: VF, aub: VF, bub: VF, aeq: VF, beq: VF, lb: VF, ub: VF, xo: VF, dual: VF,
                            info: VF, pw: VI, pf: VF, ws: VF):
    """`opt_pdlp_one` across the host's workers, a large problem's; scratch `opt_pdlp_spread_scratch` words."""
    opt_pdlp_one[True](bidx, c_in, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws)
