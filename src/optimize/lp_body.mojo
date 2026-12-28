# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the primal-dual hybrid gradient method for one linear program (scipy.optimize.linprog's
method='pdlp'; the solve inside portfolio.min_cvar and its kin), as PDLP runs it: Chambolle and Pock's iteration with
PDLP's preconditioning, primal weight and restarts to the average (sources: PROVENANCE.md). Lane w1006, 2026-12-28:
written again IN STAGES, so that one large program uses every device thread (docs/plans/OPEN_WORK_0.9.2.md E3).

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

THE ALGORITHM (float32, the restarted average PDHG with checks at a fixed frequency):
  * Ruiz equilibration of K = [A_ub; A_eq] (`scaling` passes of the row and column max-norms, simultaneous), the
    costs, right-hand sides and bounds scaled with it (an infinite bound, |v| >= 1e30, keeps its word).
  * A CONSTANT step eta = step / ||K||_2-bound, the bound min(sqrt(||K||_1 ||K||_inf), ||K||_F), which is never
    below ||K||_2: tau sigma ||K||^2 < 1 holds for step < 1 with no power iteration and no line search, so the step
    is a pure function of the data (PDLP's adaptive step size reads the iterates: not used).
  * tau = eta / omega, sigma = eta * omega, omega the primal weight (||c|| / ||b|| at the start, 1 when either is
    below 1e-10), smoothed at each restart: omega <- exp(theta log(dy / dx) + (1 - theta) log omega).
  * One PDHG step: x+ = proj_[lb,ub](x - tau (c + K'y)); y+ = y + sigma (K (2 x+ - x) - b), the inequality rows'
    multipliers projected on y >= 0. The running average of the iterates since the last restart.
  * Every `check` iterations and at the last one: the termination test on the current iterate, then on the average;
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
BITS: every answer changes in its last bits against the ascending folds this method had, on every column together
(linprog's 'pdlp' and the portfolios' minimum CVaR).

THE STATE (PS_*) is the problem's own words: the iterations its cells counted, whether it runs, the weight, the restart's
marks. Every decision is made by a cell and kept there, never by the code that runs the stages: a solve is cut between
any two iterations and goes on where it stood (`pd_advance`), so no launch is longer than its caller's budget.
The counts are float32 words, exact to 2^24, the most iterations a call may ask for.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  L1 the schedule is fixed: checks at multiples of `check` and at the last iteration, never on a clock. A solve stops and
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
     KKT(cand) <= beta_necessary KKT(last restart) and KKT(cand) > KKT(previous candidate), or the iterations since
     the last restart are at least beta_artificial times the iterations so far. Every KKT error of a run is measured
     with that run's weight omega, the last restart's point too: PD_WEIGHT measures it again when it changes omega.
  L5 the projections: lb / ub as linalg_body.mojo `opt_clamp`, y >= 0 on the inequality rows (`opt_max` with 0).

THE WORKSPACE. One problem's float32 words (`opt_pdlp_scratch`; `opt_pdlp_spread_scratch` with the partial sums),
addressed from one block. No allocation, no launch, no Python.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, identical_exp, identical_log, ftz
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

# ---- the state's words (L.st + these); the first PS_READ are what a driver reads home
comptime PS_ITERS = 0        # the iterations counted (the last cell of each, PD_Y's)
comptime PS_RUN = 1          # 1 while the iterations go on; PD_UNSTARTED before the first test; 0: ended
comptime PS_RESTART = 2      # 1: the last check asked for a restart
comptime PS_READ = 3
comptime PS_PASSES = 3       # the scaling passes not yet made
comptime PS_AVERAGE = 4      # 1: the candidate of the restart, or the answer, is the average
comptime PS_RESTARTED = 5    # the iterations at the last restart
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
comptime PS_LIMIT = 19       # the most iterations
comptime PS_CHECK = 20       # the iterations between two checks
comptime PS_SET = 21         # the call's settings, LF_LEN words
comptime PS_LEN = PS_SET + LF_LEN
comptime PD_UNSTARTED = Float32(2)

# ---- THE STAGES (`pd_cell[S]`); (count) and what `arg` is. The *_PART stages are SPREAD's only
comptime PD_RUIZ_PART = 0    # (m cn + n cm) a chunk's largest |K|, of a row or of a column
comptime PD_RUIZ_FACTOR = 1  # (m + n) a row's or a column's factor of this pass
comptime PD_RUIZ_APPLY = 2   # (m cn + m + n) a chunk of a row of K scaled; the factors gathered
comptime PD_START = 3        # (m + n) the costs, sides and bounds scaled; the first point
comptime PD_NORM_PART = 4    # (n cm + 2 m cn) a chunk of a column's or a row's sum of |K|, of a row's sum of K^2
comptime PD_NORM_SUM = 5     # (cm + cn) a chunk of the rows, of the columns
comptime PD_BEGIN = 6        # (1) the step, the weight, the state
comptime PD_X_PART = 7       # (n cm) a chunk of (K'y)_j
comptime PD_X = 8            # (n) the primal step, its extrapolation, the running sum
comptime PD_Y_PART = 9       # (m cn) a chunk of (K xbar)_i
comptime PD_Y = 10           # (m + 1) the dual step and its running sum; the last cell counts the iteration
comptime PD_AVERAGE = 11     # (m + n) the average since the last restart
comptime PD_KKT_PART = 12    # (arg (m cn + n cm)) the products of the residuals; arg: 1 the current point, 2 the average too
comptime PD_KKT_SUM = 13     # (arg (cm + cn)) the residuals' sums, a chunk of the rows, of the columns
comptime PD_FIRST = 14       # (1) the first point's KKT error
comptime PD_DECIDE = 15      # (1) L2, L3, L4
comptime PD_DISTANCE = 16    # (cm + cn) how far the candidate is from the last restart's point
comptime PD_WEIGHT = 17      # (1) the primal weight and the two steps after a restart
comptime PD_RESTART = 18     # (m + n) the candidate is the point, the averages begin again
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
    var k: Int    # K, m x n row major
    var c: Int
    var lo: Int
    var hi: Int
    var d: Int    # the columns' scaling, and one pass's factors
    var dt: Int
    var x: Int
    var xs: Int   # the running sum since the last restart, the point there, the average
    var x0: Int
    var xa: Int
    var xb: Int
    var b: Int
    var e: Int    # the rows'
    var et: Int
    var y: Int
    var ys: Int
    var y0: Int
    var ya: Int
    var st: Int
    var sr: Int   # the sums of the chunks of rows and of columns, two points' (PD_SUMS words each)
    var sc: Int
    var pr: Int   # SPREAD: the partial sums of the rows' folds (2 m cn) and of the columns' (2 n cm)
    var pc: Int
    var end: Int

    @always_inline
    def __init__(out self, n: Int, m: Int, mub: Int):
        self.n = n
        self.m = m
        self.mub = mub
        self.wn = lp_width(n)
        self.cn = lp_chunks(n)
        self.wm = lp_width(m)
        self.cm = lp_chunks(m)
        self.k = 0
        self.c = m * n
        self.lo = self.c + n
        self.hi = self.lo + n
        self.d = self.hi + n
        self.dt = self.d + n
        self.x = self.dt + n
        self.xs = self.x + n
        self.x0 = self.xs + n
        self.xa = self.x0 + n
        self.xb = self.xa + n
        self.b = self.xb + n
        self.e = self.b + m
        self.et = self.e + m
        self.y = self.et + m
        self.ys = self.y + m
        self.y0 = self.ys + m
        self.ya = self.y0 + m
        self.st = self.ya + m
        self.sr = self.st + PS_LEN
        self.sc = self.sr + 2 * PD_SUMS * self.cm
        self.pr = self.sc + 2 * PD_SUMS * self.cn
        self.pc = self.pr + 2 * m * self.cn
        self.end = self.pc + 2 * n * self.cm


@always_inline
def opt_pdlp_scratch(n: Int, m: Int) -> Int:
    """Float32 words of one problem solved in one thread."""
    return LpLayout(n, m, m).pr


@always_inline
def opt_pdlp_spread_scratch(n: Int, m: Int) -> Int:
    """And of one whose stages run on many: the partial sums behind them."""
    return LpLayout(n, m, m).end


def opt_pdlp_spreads(n: Int, mub: Int, meq: Int, batch: Int) -> Bool:
    """THE COST RULE for a batch of these problems (optimize/words.mojo `opt_lp_spread`), its batch the problems that
    really run side by side: as many as one launch's workspace holds."""
    return opt_lp_spread(OPT_OP_PDLP, n, mub, meq, opt_range(opt_pdlp_scratch(n, mub + meq), batch))


#: the words one device thread works in one launch of a solve that is cut (`pd_steps_a_launch`): at the 10^8 words a
#: second of optimize/words.mojo's cost rule about a sixth of a second, well inside what macOS lets a launch of a shared
#: GPU take, and long beside the launch and the one word read that end it
comptime PD_LAUNCH_WORDS = 1 << 24


def pd_steps_a_launch(n: Int, m: Int) -> Int:
    """THE LONGEST LAUNCH of the one-thread form: the steps (`pd_advance`: an iteration's work, about 2 m n + n + m words)
    one launch carries a problem on, from the problem's size alone. It moves no word of an answer (THE STATE)."""
    return max(1, min(PD_LAUNCH_WORDS // (2 * m * n + n + m), 1 << 30))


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
def _pd_col_part(L: LpLayout, ws: VF, j: Int, v: Int, c: Int) -> Float32:
    """Chunk c of column j of K against the row vector at ws[v ..]."""
    var acc = Float32(0)
    for i in range(c * L.wm, min(L.m, (c + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
        acc = _nd_add(acc, _nd_mul(ws[L.k + i * L.n + j], ws[v + i]))
    return acc


@always_inline
def _pd_row[SPREAD: Bool](L: LpLayout, ws: VF, i: Int, v: Int, part: Int) -> Float32:
    """(K times the column vector at ws[v ..])_i; SPREAD: from its partial sums at ws[part ..]."""
    comptime if SPREAD:
        return _pd_fold(ws, part + i * L.cn, L.cn)
    else:
        var acc = Float32(0)
        for c in range(L.cn):  # native data loop (over the chunks, ascending)
            acc = _nd_add(acc, _pd_row_part(ws, L.n, L.wn, L.k + i * L.n, v, c))
        return acc


@always_inline
def _pd_col[SPREAD: Bool](L: LpLayout, ws: VF, j: Int, v: Int, part: Int) -> Float32:
    """(K' times the row vector at ws[v ..])_j."""
    comptime if SPREAD:
        return _pd_fold(ws, part + j * L.cm, L.cm)
    else:
        var acc = Float32(0)
        for c in range(L.cm):  # native data loop (over the chunks, ascending)
            acc = _nd_add(acc, _pd_col_part(L, ws, j, v, c))
        return acc


@always_inline
def _pd_row_most(L: LpLayout, ws: VF, i: Int, c: Int) -> Float32:
    """The largest |K| of chunk c of row i."""
    var most = Float32(0)
    for j in range(c * L.wn, min(L.n, (c + 1) * L.wn)):  # native data loop (over one chunk of the columns)
        most = opt_max(most, opt_abs(ws[L.k + i * L.n + j]))
    return most


@always_inline
def _pd_col_most(L: LpLayout, ws: VF, j: Int, c: Int) -> Float32:
    """The largest |K| of chunk c of column j."""
    var most = Float32(0)
    for i in range(c * L.wm, min(L.m, (c + 1) * L.wm)):  # native data loop (over one chunk of the rows)
        most = opt_max(most, opt_abs(ws[L.k + i * L.n + j]))
    return most


@always_inline
def _pd_row_size[SQUARED: Bool](L: LpLayout, ws: VF, i: Int, c: Int) -> Float32:
    """Chunk c of row i's sum of |K|, or of K^2."""
    var acc = Float32(0)
    for j in range(c * L.wn, min(L.n, (c + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
        var v = ws[L.k + i * L.n + j]
        comptime if SQUARED:
            acc = _nd_add(acc, _nd_mul(v, v))
        else:
            acc = _nd_add(acc, opt_abs(v))
    return acc


@always_inline
def _pd_col_size(L: LpLayout, ws: VF, j: Int, c: Int) -> Float32:
    """Chunk c of column j's sum of |K|."""
    var acc = Float32(0)
    for i in range(c * L.wm, min(L.m, (c + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
        acc = _nd_add(acc, opt_abs(ws[L.k + i * L.n + j]))
    return acc


# ---------------------------------------------------------------- the decisions


@always_inline
def _lp_norm_bound(n1: Float32, ninf: Float32, fro: Float32) -> Float32:
    """min(sqrt(||K||_1 ||K||_inf), ||K||_F): an upper bound of ||K||_2 (both are); `fro` is ||K||_F^2."""
    return opt_min(opt_sqrt(_nd_mul(n1, ninf)), opt_sqrt(fro))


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
    ws[L.b + i] = side
    ws[L.e + i] = Float32(1)


@always_inline
def pd_load_column(L: LpLayout, ws: VF, j: Int, cb: VF, lbb: VF, ubb: VF):
    """Variable j's cost and bounds: an infinite bound is the word +-1e30."""
    ws[L.c + j] = cb[j]
    ws[L.lo + j] = opt_max(lbb[j], -LP_INF)
    ws[L.hi + j] = opt_min(ubb[j], LP_INF)
    ws[L.d + j] = Float32(1)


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
def pd_count[S: Int](L: LpLayout, arg: Int) -> Int:
    """The cells of stage S."""
    comptime if S == PD_RUIZ_PART:
        return L.m * L.cn + L.n * L.cm
    elif S == PD_RUIZ_APPLY:
        return L.m * L.cn + L.m + L.n
    elif S == PD_NORM_PART:
        return L.n * L.cm + 2 * L.m * L.cn
    elif S == PD_NORM_SUM or S == PD_DISTANCE:
        return L.cm + L.cn
    elif S == PD_X_PART:
        return L.n * L.cm
    elif S == PD_X:
        return L.n
    elif S == PD_Y_PART:
        return L.m * L.cn
    elif S == PD_Y:
        return L.m + 1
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
def pd_cell[S: Int, SPREAD: Bool](L: LpLayout, ws: VF, arg: Int, t: Int):
    """Cell t of stage S (module note; the stages' list says what `arg` is)."""
    var n = L.n
    var m = L.m
    comptime if S == PD_RUIZ_PART:
        if t < m * L.cn:
            ws[L.pr + t] = _pd_row_most(L, ws, t // L.cn, t % L.cn)
        else:
            var u = t - m * L.cn
            ws[L.pc + u] = _pd_col_most(L, ws, u // L.cm, u % L.cm)
    elif S == PD_RUIZ_FACTOR:
        var most = Float32(0)
        if t < m:
            for c in range(L.cn):  # native data loop (over the chunks)
                comptime if SPREAD:
                    most = opt_max(most, ws[L.pr + t * L.cn + c])
                else:
                    most = opt_max(most, _pd_row_most(L, ws, t, c))
            ws[L.et + t] = _inv_sqrt_norm(most)
        else:
            for c in range(L.cm):  # native data loop (over the chunks)
                comptime if SPREAD:
                    most = opt_max(most, ws[L.pc + (t - m) * L.cm + c])
                else:
                    most = opt_max(most, _pd_col_most(L, ws, t - m, c))
            ws[L.dt + t - m] = _inv_sqrt_norm(most)
    elif S == PD_RUIZ_APPLY:
        if t < m * L.cn:
            var i = t // L.cn
            var c = t - i * L.cn
            for j in range(c * L.wn, min(n, (c + 1) * L.wn)):  # native data loop (over one chunk of row i)
                var at = L.k + i * n + j
                ws[at] = _nd_mul(_nd_mul(ws[L.et + i], ws[at]), ws[L.dt + j])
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
        if t < n * L.cm:
            ws[L.pc + t] = _pd_col_size(L, ws, t // L.cm, t % L.cm)
        else:
            var u = t - n * L.cm
            if u < m * L.cn:
                ws[L.pr + u] = _pd_row_size[False](L, ws, u // L.cn, u % L.cn)
            else:
                var w = u - m * L.cn
                ws[L.pr + u] = _pd_row_size[True](L, ws, w // L.cn, w % L.cn)
    elif S == PD_NORM_SUM:
        var most = Float32(0)
        var second = Float32(0)
        var third = Float32(0)
        var fourth = Float32(0)
        if t < L.cm:
            for i in range(t * L.wm, min(m, (t + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var size = Float32(0)
                var square = Float32(0)
                comptime if SPREAD:
                    size = _pd_fold(ws, L.pr + i * L.cn, L.cn)
                    square = _pd_fold(ws, L.pr + (m + i) * L.cn, L.cn)
                else:
                    for c in range(L.cn):  # native data loop (over the chunks, ascending)
                        size = _nd_add(size, _pd_row_size[False](L, ws, i, c))
                        square = _nd_add(square, _pd_row_size[True](L, ws, i, c))
                most = opt_max(most, size)
                second = _nd_add(second, square)
                var side = ws[L.b + i]
                var own = _nd_div(side, ws[L.e + i])
                third = _nd_add(third, _nd_mul(own, own))
                fourth = _nd_add(fourth, _nd_mul(side, side))
            var at = L.sr + t * PD_SUMS
            ws[at] = most
            ws[at + 1] = second
            ws[at + 2] = third
            ws[at + 3] = fourth
        else:
            var u = t - L.cm
            for j in range(u * L.wn, min(n, (u + 1) * L.wn)):  # native data loop (over one chunk of the columns, ascending)
                var size = Float32(0)
                comptime if SPREAD:
                    size = _pd_fold(ws, L.pc + j * L.cm, L.cm)
                else:
                    for c in range(L.cm):  # native data loop (over the chunks, ascending)
                        size = _nd_add(size, _pd_col_size(L, ws, j, c))
                most = opt_max(most, size)
                var cost = ws[L.c + j]
                var own = _nd_div(cost, ws[L.d + j])
                third = _nd_add(third, _nd_mul(own, own))
                fourth = _nd_add(fourth, _nd_mul(cost, cost))
            var at = L.sc + u * PD_SUMS
            ws[at] = most
            ws[at + 1] = second
            ws[at + 2] = third
            ws[at + 3] = fourth
    elif S == PD_BEGIN:
        var ninf = Float32(0)
        for c in range(L.cm):  # native data loop (over the chunks)
            ninf = opt_max(ninf, ws[L.sr + c * PD_SUMS])
        var n1 = Float32(0)
        for c in range(L.cn):  # native data loop (over the chunks)
            n1 = opt_max(n1, ws[L.sc + c * PD_SUMS])
        var bound = _lp_norm_bound(n1, ninf, _pd_slot(ws, L.sr, 1, L.cm))
        var step = ws[L.st + PS_SET + LF_STEP]
        ws[L.st + PS_ETA] = _nd_div(step, bound) if bound > Float32(0) else step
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
        ws[L.pc + t] = _pd_col_part(L, ws, t // L.cm, L.y, t % L.cm)
    elif S == PD_X:
        # x+ = proj(x - tau (c + K'y)); xbar = 2 x+ - x
        var gj = _nd_add(ws[L.c + t], _pd_col[SPREAD](L, ws, t, L.y, L.pc))
        var old = ws[L.x + t]
        var xn = opt_clamp(_nd_sub(old, _nd_mul(ws[L.st + PS_TAU], gj)), ws[L.lo + t], ws[L.hi + t])
        ws[L.xb + t] = _nd_sub(_nd_add(xn, xn), old)
        ws[L.x + t] = xn
        ws[L.xs + t] = _nd_add(ws[L.xs + t], xn)
    elif S == PD_Y_PART:
        ws[L.pr + t] = _pd_row_part(ws, n, L.wn, L.k + (t // L.cn) * n, L.xb, t % L.cn)
    elif S == PD_Y:
        if t == m:
            ws[L.st + PS_ITERS] = _nd_add(ws[L.st + PS_ITERS], Float32(1))
            return
        # y+ = y + sigma (K xbar - b), y >= 0 on the inequality rows (L5)
        var over = _nd_sub(_pd_row[SPREAD](L, ws, t, L.xb, L.pr), ws[L.b + t])
        var v = _nd_add(ws[L.y + t], _nd_mul(ws[L.st + PS_SIGMA], over))
        if t < L.mub:
            v = opt_max(v, Float32(0))
        ws[L.y + t] = v
        ws[L.ys + t] = _nd_add(ws[L.ys + t], v)
    elif S == PD_AVERAGE:
        var count = _nd_sub(ws[L.st + PS_ITERS], ws[L.st + PS_RESTARTED])
        if t < m:
            ws[L.ya + t] = _nd_div(ws[L.ys + t], count)
        else:
            ws[L.xa + t - m] = _nd_div(ws[L.xs + t - m], count)
    elif S == PD_KKT_PART:
        var one = m * L.cn + n * L.cm
        var which = t // one
        var u = t - which * one
        if u < m * L.cn:
            ws[L.pr + which * m * L.cn + u] = _pd_row_part(ws, n, L.wn, L.k + (u // L.cn) * n, L.x if which == 0 else L.xa,
                                                           u % L.cn)
        else:
            u -= m * L.cn
            ws[L.pc + which * n * L.cm + u] = _pd_col_part(L, ws, u // L.cm, L.y if which == 0 else L.ya, u % L.cm)
    elif S == PD_KKT_SUM:
        # primal K x - b (the violation max(0, .) on the inequality rows), dual g = c + K'y less its part the bounds
        # explain, the objectives
        var which = t // (L.cm + L.cn)
        var u = t - which * (L.cm + L.cn)
        var x = L.x if which == 0 else L.xa
        var y = L.y if which == 0 else L.ya
        if u < L.cm:
            var pri_u = Float32(0)
            var pri_s = Float32(0)
            var by = Float32(0)
            for i in range(u * L.wm, min(m, (u + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var v = _nd_sub(_pd_row[SPREAD](L, ws, i, x, L.pr + which * m * L.cn), ws[L.b + i])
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
                var gj = _nd_add(ws[L.c + j], _pd_col[SPREAD](L, ws, j, y, L.pc + which * n * L.cm))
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
        var k = ws[L.st + PS_ITERS]
        var cur = _lp_kkt(L, ws, 0)
        var avg = _lp_kkt(L, ws, 1)
        # L2: the current iterate first, then the average
        if _lp_done(L, ws, cur):
            _pd_end(L, ws, cur, LP_SUCCESS, False)
        elif _lp_done(L, ws, avg):
            _pd_end(L, ws, avg, LP_SUCCESS, True)
        elif k >= ws[L.st + PS_LIMIT]:
            _pd_end(L, ws, cur, LP_ITERATION_LIMIT, False)
        else:
            # L3: the candidate
            var use_avg = avg.kkt < cur.kkt
            var kc = avg.kkt if use_avg else cur.kkt
            # L4: the restart conditions, in order
            var last = ws[L.st + PS_KKT_LAST]
            var restart = kc <= _nd_mul(ws[L.st + PS_SET + LF_RESTART_SUFFICIENT], last)
            if not restart and kc <= _nd_mul(ws[L.st + PS_SET + LF_RESTART_NECESSARY], last) and kc > ws[L.st + PS_KKT_PREV]:
                restart = True
            if (not restart
                    and _nd_sub(k, ws[L.st + PS_RESTARTED]) >= _nd_mul(ws[L.st + PS_SET + LF_RESTART_ARTIFICIAL], k)):
                restart = True
            ws[L.st + PS_KKT_PREV] = kc
            ws[L.st + PS_AVERAGE] = Float32(1) if use_avg else Float32(0)
            ws[L.st + PS_RESTART] = Float32(1) if restart else Float32(0)
    elif S == PD_DISTANCE:
        var average = ws[L.st + PS_AVERAGE] != Float32(0)
        var acc = Float32(0)
        if t < L.cm:
            var y = L.ya if average else L.y
            for i in range(t * L.wm, min(m, (t + 1) * L.wm)):  # native data loop (over one chunk of the rows, ascending)
                var gone = _nd_sub(ws[y + i], ws[L.y0 + i])
                acc = _nd_add(acc, _nd_mul(gone, gone))
            ws[L.sr + t * PD_SUMS] = acc
        else:
            var x = L.xa if average else L.x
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
        ws[L.st + PS_RESTARTED] = ws[L.st + PS_ITERS]
        ws[L.st + PS_RESTARTS] = _nd_add(ws[L.st + PS_RESTARTS], Float32(1))
        # L4 measures the new run by its own weight: the point it starts from is measured again with it, from the check's
        # sums (PD_DISTANCE wrote only the first of each chunk's, which the KKT error does not read)
        var start = _lp_kkt(L, ws, 1 if ws[L.st + PS_AVERAGE] != Float32(0) else 0).kkt
        ws[L.st + PS_KKT_LAST] = start
        ws[L.st + PS_KKT_PREV] = start
    else:
        # PD_RESTART
        var average = ws[L.st + PS_AVERAGE] != Float32(0)
        if t < m:
            var v = ws[(L.ya if average else L.y) + t]
            ws[L.y + t] = v
            ws[L.y0 + t] = v
            ws[L.ys + t] = Float32(0)
        else:
            var v = ws[(L.xa if average else L.x) + t - m]
            ws[L.x + t - m] = v
            ws[L.x0 + t - m] = v
            ws[L.xs + t - m] = Float32(0)


@always_inline
def pd_go[S: Int, SPREAD: Bool](L: LpLayout, ws: VF, arg: Int = 0):
    """Stage S: its cells one after another in the calling thread, or (`SPREAD`: on the host, one large problem) across
    the host's workers."""
    var count = pd_count[S](L, arg)
    comptime if SPREAD:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm L, imm ws, imm arg}:
            pd_cell[S, True](L, ws, arg, t)

        host_parallelize(unit, count, count * pd_span[S](L))
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            pd_cell[S, False](L, ws, arg, t)


# ---------------------------------------------------------------- the solve


@always_inline
def _pd_pass[SPREAD: Bool](L: LpLayout, ws: VF):
    """One Ruiz pass over K. optimize/pdlp_drive.mojo `PdDrive.scale` queues these stages in this order."""
    comptime if SPREAD:
        pd_go[PD_RUIZ_PART, True](L, ws)
    pd_go[PD_RUIZ_FACTOR, SPREAD](L, ws)
    pd_go[PD_RUIZ_APPLY, SPREAD](L, ws)


@always_inline
def _pd_begin[SPREAD: Bool](L: LpLayout, ws: VF):
    """After the last pass: the first point, the step, the weight and the first KKT error (`PdDrive.begin`)."""
    pd_go[PD_START, SPREAD](L, ws)
    comptime if SPREAD:
        pd_go[PD_NORM_PART, True](L, ws)
    pd_go[PD_NORM_SUM, SPREAD](L, ws)
    pd_go[PD_BEGIN, SPREAD](L, ws)
    comptime if SPREAD:
        pd_go[PD_KKT_PART, True](L, ws, 1)
    pd_go[PD_KKT_SUM, SPREAD](L, ws, 1)
    pd_go[PD_FIRST, SPREAD](L, ws)


@always_inline
def _pd_iterate[SPREAD: Bool](L: LpLayout, ws: VF):
    """One PDHG step (`PdDrive.iterate`)."""
    comptime if SPREAD:
        pd_go[PD_X_PART, True](L, ws)
    pd_go[PD_X, SPREAD](L, ws)
    comptime if SPREAD:
        pd_go[PD_Y_PART, True](L, ws)
    pd_go[PD_Y, SPREAD](L, ws)


@always_inline
def _pd_check[SPREAD: Bool](L: LpLayout, ws: VF):
    """The tests of L2 to L4 and the restart they ask for (`PdDrive.check`)."""
    pd_go[PD_AVERAGE, SPREAD](L, ws)
    comptime if SPREAD:
        pd_go[PD_KKT_PART, True](L, ws, 2)
    pd_go[PD_KKT_SUM, SPREAD](L, ws, 2)
    pd_go[PD_DECIDE, SPREAD](L, ws)
    if ws[L.st + PS_RESTART] != Float32(0):
        pd_go[PD_DISTANCE, SPREAD](L, ws)
        pd_go[PD_WEIGHT, SPREAD](L, ws)
        pd_go[PD_RESTART, SPREAD](L, ws)


@always_inline
def pd_checks_at(k: Int, check: Int, limit: Int) -> Bool:
    """L1: whether iteration k ends with a check."""
    return (check > 0 and k % check == 0) or k == limit


@always_inline
def pd_advance[SPREAD: Bool](L: LpLayout, ws: VF, steps: Int) -> Bool:
    """The loaded problem carried on by at most `steps` steps from where it stands; whether it is still under way. A step
    is an iteration's work, about 2 m n words: a scaling pass counts as two, the first tests as four and a check as four
    more, so `steps` bounds what one call does (it ends at most three steps past them)."""
    var left = steps
    while left > 0 and ws[L.st + PS_PASSES] > Float32(0):  # native data loop (over the scaling passes, a setting)
        _pd_pass[SPREAD](L, ws)
        ws[L.st + PS_PASSES] = _nd_sub(ws[L.st + PS_PASSES], Float32(1))
        left -= 2
    if left > 0 and ws[L.st + PS_RUN] == PD_UNSTARTED:
        _pd_begin[SPREAD](L, ws)
        left -= 4
    var check = Int(ws[L.st + PS_CHECK])
    var limit = Int(ws[L.st + PS_LIMIT])
    var k = Int(ws[L.st + PS_ITERS])
    while left > 0 and ws[L.st + PS_RUN] == Float32(1):  # native data loop (over the PDHG iterations, at most the limit)
        _pd_iterate[SPREAD](L, ws)
        k += 1
        left -= 1
        if pd_checks_at(k, check, limit):
            _pd_check[SPREAD](L, ws)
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
        if t < n:  # x = D x~
            xob[t] = _nd_mul(ws[L.d + t], ws[(L.xa if average else L.x) + t])
        else:  # -(E y~)
            var i = t - n
            db[i] = -_nd_mul(ws[L.e + i], ws[(L.ya if average else L.y) + i])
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
