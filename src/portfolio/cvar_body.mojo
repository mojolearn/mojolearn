# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The minimum-CVaR portfolio of ONE problem (lane new-finance, 2026-12-06), written once: the device kernels
(portfolio/device.mojo: one thread per portfolio of a batch, or a large program on every device thread) and the host
(portfolio/host/host.mojo `portfolio_cvar_host`) run the same cells, so the host column and every vendor write the same
words.

THE PROGRAM (Rockafellar and Uryasev, "Optimization of conditional value-at-risk", 2000; PyPortfolioOpt's
`EfficientCVaR`, its names and conventions): with T return scenarios r_t (rows of `returns`), the loss of weights w
in scenario t is L_t = -r_t . w, and for beta in (0, 1)

    CVaR_beta(w) = min over alpha of  alpha + 1 / ((1 - beta) T) sum_t max(0, L_t - alpha)

(the minimizing alpha is the value-at-risk). Over z = (w, alpha, u) with n + 1 + T variables this is the linear
program

    min_cvar          minimize  alpha + kappa sum_t u_t                            kappa = 1 / ((1 - beta) T)
                      s.t.      -r_t . w - alpha - u_t <= 0   (t = 1 .. T),   u >= 0
                                sum(w) = budget,  lo <= w <= hi,  A w <= b
                      (efficient_return: also -mu . w <= -target_return)
    max_return        minimize  -mu . w      s.t. the rows above and  alpha + kappa sum_t u_t <= target_cvar
                      (PyPortfolioOpt's efficient_risk)

solved by the optimize family's PDLP body (optimize/lp_body.mojo: restarted average PDHG, float32, Ruiz scaling, the
pinned termination test) on the program written straight into its words. NO NEW SOLVER.

THE STRUCTURE. A scenario's row holds -r_t, -1 and one unit, its own u_t's: over the slacks the T scenario rows are a
diagonal (optimize/lp_body.mojo A DIAGONAL TAIL, `DIAG`). So the program is kept as T x (n + 1) words, the T units and
the few rows behind them whole (a target's, the caller's k, the budget's), and a product with it reads those alone. The
words left out are zeros, which add nothing to a fold and scale to zeros.

THE OUTPUTS (the info row CI_*): the status (PS_SOLVED when PDLP's test holds, PS_MAX_ITER at its iteration limit,
PS_INVALID for a bound pair lo > hi or a NaN input: weights NaN), the iterations, mu . w (NaN without mu), the CVaR
and the VaR of the returned weights BY THE DEFINITION (`pf_cvar_by_definition`: the sorted scenario losses, VaR the
ceil(beta T)-th, CVaR = VaR + kappa sum max(0, L_t - VaR); audit-new-finance: never the program's alpha, which is
one minimiser among several and only to the solver's tolerance),
and the constraint residuals: |sum(w) - budget|, the largest bound violation, the target's violation (return below
target, or CVaR above the ceiling) and the largest violation of A w <= b. Every fold ascending from +0.

COST (one portfolio): the program is T (n + 2) + (k + 1 or 2) (n + 1 + T) words, once; each PDHG iteration is two
products over it. The iterations are a chain; the portfolios of a batch (an efficient frontier's targets, resampled
scenario sets) are independent, and within one iteration the rows and the variables are: above the optimize family's
cost rule (`pf_cvar_spreads`, on the words a product reads) a portfolio's program runs on every device thread.
"""
from std.memory import bitcast
from core.d64_words import dfrom_f32, dfrom_int, dmul, dsub, dceil_int
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from core.canonical_nan import canonicalize_nan
from optimize.linalg_body import PF, opt_abs, opt_max, opt_dot
from optimize.lp_body import (
    LP_INF, LpLayout, PS_AVERAGE, PS_CUR, PS_ITERS, PS_LIMIT, PS_STATUS, opt_pdlp_scratch, opt_pdlp_spread_scratch,
    pd_advance, pd_open_state, pd_set_column, pd_set_side,
)
from optimize.simplex_body import VF, VI
from optimize.words import (
    LW_N, LW_MUB, LW_MEQ, LW_BATCH, LW_MAX_ITER, LW_CHECK, LW_SCALING, LW_LEN, LF_EPS_ABS, LF_EPS_REL, LF_STEP,
    LF_RESTART_SUFFICIENT, LF_RESTART_NECESSARY, LF_RESTART_ARTIFICIAL, LF_WEIGHT_SMOOTHING, LF_LEN,
    LP_SUCCESS, LP_ITERATION_LIMIT, opt_lp_gradient_spread, opt_range,
)
from portfolio.words import (
    CW_N, CW_METHOD, CW_T, CW_HAS_MU, CW_HAS_TARGET, CW_K, CW_SR, CW_SMU, CW_SLO, CW_SHI, CW_STARGET, CW_SA, CW_SB,
    CF_BETA, CF_BUDGET, CM_MIN_CVAR, CM_MAX_RETURN,
    CI_STATUS, CI_ITER, CI_RETURN, CI_CVAR, CI_VAR, CI_BUDGET_RES, CI_BOUND_RES, CI_TARGET_RES, CI_LINEAR_RES, CI_LEN,
    PS_SOLVED, PS_MAX_ITER, PS_INVALID,
)

#: PDLP's schedule and defaults for the program (Google PDLP's names; bindings/mojolearn/optimize.py
#: linprog(method='pdlp') documents the same defaults): termination and restart checks every 64 iterations, 10 Ruiz
#: passes, first-step factor 1 (PDLP's first step, 1 over the largest entry: optimize/lp_body.mojo R4; audit w1038a,
#: it was 0.9 with the constant step), restart thresholds 0.2 / 0.8 / 0.36, primal weight smoothing 0.5.
comptime PF_VAR_RANK_TOL_BITS = bitcast[DType.uint64](Float64(1e-6))
comptime PF_PDLP_CHECK = 64
comptime PF_PDLP_SCALING = 10
comptime PF_PDLP_STEP = 1.0
comptime PF_PDLP_SUFFICIENT = 0.2
comptime PF_PDLP_NECESSARY = 0.8
comptime PF_PDLP_ARTIFICIAL = 0.36
comptime PF_PDLP_SMOOTHING = 0.5


@always_inline
def pf_cvar_vars(n: Int, T: Int) -> Int:
    """The program's variables: w (n), alpha, u (T)."""
    return n + 1 + T


@always_inline
def pf_cvar_rows(T: Int, k: Int, has_target: Bool) -> Int:
    """The program's inequality rows: one per scenario, the target's, the caller's k linear rows."""
    return T + (1 if has_target else 0) + k


@always_inline
def pf_cvar_scratch[SPREAD: Bool = False](n: Int, T: Int, k: Int, has_target: Bool) -> Int:
    """Float32 words of one portfolio's scratch: the scenarios' losses (T), then PDLP's words, the program first (`SPREAD`:
    with the partial sums a solve on many threads keeps)."""
    var nv = pf_cvar_vars(n, T)
    var m = pf_cvar_rows(T, k, has_target) + 1
    comptime if SPREAD:
        return T + opt_pdlp_spread_scratch(nv, m, T)
    else:
        return T + opt_pdlp_scratch(nv, m, T)


def pf_cvar_words(n: Int, T: Int, k: Int, has_target: Bool) -> Int:
    """The words of the program that a product with it reads (module note, THE STRUCTURE)."""
    var m = pf_cvar_rows(T, k, has_target) + 1
    return LpLayout(pf_cvar_vars(n, T), m, m, T).c


def pf_cvar_spreads(n: Int, T: Int, k: Int, has_target: Bool, batch: Int) -> Bool:
    """The optimize family's COST RULE (optimize/words.mojo `opt_lp_spread`, its line for 'pdlp') for a batch of these
    portfolios, by the words their products read; the batch the portfolios that really run side by side."""
    return opt_lp_gradient_spread(pf_cvar_words(n, T, k, has_target), opt_range(pf_cvar_scratch(n, T, k, has_target), batch))


#: the plan's own word behind the table's LW_*: the scenarios, whose rows are the diagonal's
comptime PF_LP_TAIL = LW_LEN


@always_inline
def pf_cvar_layout(lpi: VI) -> LpLayout:
    """PDLP's layout of the program the plan words `lpi` (`pf_cvar_plan`) describe."""
    var mub = Int(lpi[LW_MUB])
    return LpLayout(Int(lpi[LW_N]), mub + 1, mub, Int(lpi[PF_LP_TAIL]))


def pf_cvar_plan(n: Int, T: Int, k: Int, has_target: Bool, max_iter: Int) -> List[Int]:
    """The optimize table's PDLP plan words (optimize/words.mojo LW_*) of ONE program: its own dimensions, a batch of
    one, every stride 0, PDLP's schedule; then PF_LP_TAIL. The same words on both columns."""
    var p = List[Int](length=LW_LEN + 1, fill=0)
    p[PF_LP_TAIL] = T
    p[LW_N] = pf_cvar_vars(n, T)
    p[LW_MUB] = pf_cvar_rows(T, k, has_target)
    p[LW_MEQ] = 1
    p[LW_BATCH] = 1
    p[LW_MAX_ITER] = max_iter
    p[LW_CHECK] = PF_PDLP_CHECK
    p[LW_SCALING] = PF_PDLP_SCALING
    return p^


def pf_cvar_settings(eps_abs: Float64, eps_rel: Float64) -> List[Float64]:
    """The optimize table's PDLP settings (LF_* order) as Float64; each column converts them once."""
    var f = List[Float64](length=LF_LEN, fill=0.0)
    f[LF_EPS_ABS] = eps_abs
    f[LF_EPS_REL] = eps_rel
    f[LF_STEP] = PF_PDLP_STEP
    f[LF_RESTART_SUFFICIENT] = PF_PDLP_SUFFICIENT
    f[LF_RESTART_NECESSARY] = PF_PDLP_NECESSARY
    f[LF_RESTART_ARTIFICIAL] = PF_PDLP_ARTIFICIAL
    f[LF_WEIGHT_SMOOTHING] = PF_PDLP_SMOOTHING
    return f^


@always_inline
def pf_cvar_value(R: PF, n: Int, T: Int, w: PF, alpha: Float32, kappa: Float32) -> Float32:
    """alpha + kappa sum_t max(0, -r_t . w - alpha), scenarios ascending (the CVaR of w at alpha)."""
    var s = Float32(0)
    for t in range(T):  # small-loop(over the scenarios of one portfolio)
        var loss = -opt_dot(R + t * n, w, n)
        s = _nd_add(s, opt_max(_nd_sub(loss, alpha), Float32(0)))
    return _nd_add(alpha, _nd_mul(kappa, s))


@always_inline
def pf_var_rank(beta: Float32, T: Int) -> Int:
    """The rank m (1-based) of the value-at-risk among the T ascending losses: the smallest m with m >= beta T
    (m = ceil(beta T), clamped to [1, T]). L_(m) minimises F(alpha) = alpha + kappa sum_t max(0, L_t - alpha):
    F's right slope at L_(m) is 1 - #(L_t > L_(m)) / ((1 - beta) T) >= 0 because #(L_t > L_(m)) <= T - m <=
    (1 - beta) T, and its left slope 1 - #(L_t >= L_(m)) / ((1 - beta) T) <= 0 because T - m + 1 >= (1 - beta) T.
    beta T is formed in float64 from the float32 beta the column holds, less 1e-6, so a product that is an integer
    up to rounding (0.95 x 100) takes that integer (the lower end of the minimisers when beta T is an integer: the
    CVaR is the same at every minimiser)."""
    # One body on every column (AGENTS.md "One body per operation"): the binary64 words of core/d64_words.mojo, the
    # double unit on the host, NVIDIA and AMD and the integer arithmetic on Apple, which has no float64 (8ac5cdbb6f
    # had split the host / CUDA spelling from the Apple one). The product of a binary32 beta and T is exact, the
    # subtraction one rounding, the ceiling exact: the same word everywhere. Once per portfolio, never per scenario.
    var m = dceil_int(dsub(dmul(dfrom_f32(beta), dfrom_int(T)), PF_VAR_RANK_TOL_BITS))
    if m < 1:
        m = 1
    if m > T:
        m = T
    return m


from core.heap_words import heap_sort_ascending


@always_inline
def pf_sort_ascending(v: PF, count: Int):
    """`count` finite float32 words ascending in place: the one heap sort (core/heap_words.mojo), inlined. Serial by
    nature: it runs inside one portfolio's thread / task, after its solve."""
    heap_sort_ascending[DType.float32](v, count)


@always_inline
def pf_cvar_by_definition(R: PF, n: Int, T: Int, w: PF, beta: Float32, kappa: Float32,
                          losses: PF) -> Tuple[Float32, Float32]:
    """(CVaR, VaR) of weights w over the T scenarios BY THE DEFINITION, never from the program's alpha (which is one
    point of the minimiser set, and only to the solver's tolerance): the losses L_t = -r_t . w into `losses` (T words
    of scratch), sorted ascending, VaR = L_(m) with m = `pf_var_rank(beta, T)`, CVaR = VaR + kappa sum_t max(0, L_t -
    VaR) folded over the sorted losses ascending from +0 (kappa = 1 / ((1 - beta) T)). This is min over alpha of
    Rockafellar and Uryasev's F(w, alpha): the CVaR of w itself, at or below what the program's objective reports."""
    for t in range(T):  # small-loop(over the scenarios of one portfolio)
        losses[unsafe_offset=t] = -opt_dot(R.unsafe_offset(t * n), w, n)
    pf_sort_ascending(losses, T)
    var var_ = losses[unsafe_offset=pf_var_rank(beta, T) - 1]
    var s = Float32(0)
    for t in range(T):  # small-loop(over the sorted losses)
        s = _nd_add(s, opt_max(_nd_sub(losses[unsafe_offset=t], var_), Float32(0)))
    return (_nd_add(var_, _nd_mul(kappa, s)), var_)


@always_inline
def _invalid(wo: VF, ib: VF, n: Int):
    for j in range(n):  # small-loop(over the assets)
        wo[j] = _nd_nan()
    ib[CI_STATUS] = Float32(PS_INVALID)
    ib[CI_ITER] = Float32(0)
    for i in range(CI_RETURN, CI_LEN):  # small-loop(over the info row's values)
        ib[i] = _nd_nan()


def pf_cvar_problem[SPREAD: Bool](bidx: Int, R: VF, mu: VF, lo: VF, hi: VF, tgt: VF, A: VF, bvec: VF, wo: VF, info: VF,
                                  pi: VI, pf: VF, lpi: VI, lpf: VF, ws: VF):
    """Portfolio `bidx` of the batch, whole, on the host: its inputs at bidx times each stride, scratch `ws`
    (`pf_cvar_scratch[SPREAD]` words), the PDLP plan `lpi` / `lpf` (`pf_cvar_plan`, `pf_cvar_settings`), outputs
    w_out[bidx] (n) and info[bidx] (CI_LEN). `SPREAD`: the solve across the host's workers, a large program's."""
    var C = PfCvarCall(bidx, R, mu, lo, hi, tgt, A, bvec, pi, pf)
    var L = pf_cvar_layout(lpi)
    var lp = ws.words_from(C.T)
    pf_cvar_open(C, L, lpi, lpf, lp)
    while pd_advance[SPREAD, True](L, lp, 1 << 30):  # native data loop (one pass: the steps are above any limit)
        pass
    pf_cvar_finish(C, L, lp, ws, wo.words_from(bidx * C.n), info.words_from(bidx * CI_LEN))


struct PfCvarCall(ImplicitlyCopyable, Movable):
    """One portfolio of a call: its sizes, its settings and its inputs."""
    var n: Int
    var T: Int
    var k: Int
    var method: Int
    var has_mu: Bool
    var has_target: Bool
    var beta: Float32
    var budget: Float32
    var kappa: Float32
    var r: VF
    var mu: VF
    var lo: VF
    var hi: VF
    var target: VF
    var a: VF
    var b: VF

    @always_inline
    def __init__(out self, bidx: Int, R: VF, mu: VF, lo: VF, hi: VF, tgt: VF, A: VF, bvec: VF, pi: VI, pf: VF):
        """Portfolio `bidx`: its inputs at bidx times each stride (CW_S*)."""
        self.n = Int(pi[CW_N])
        self.T = Int(pi[CW_T])
        self.k = Int(pi[CW_K])
        self.method = Int(pi[CW_METHOD])
        self.has_mu = pi[CW_HAS_MU] != 0
        self.has_target = pi[CW_HAS_TARGET] != 0
        self.beta = pf[CF_BETA]
        self.budget = pf[CF_BUDGET]
        self.kappa = _nd_div(Float32(1), _nd_mul(_nd_sub(Float32(1), self.beta), Float32(self.T)))
        self.r = R.words_from(bidx * Int(pi[CW_SR]))
        self.mu = mu.words_from(bidx * Int(pi[CW_SMU]))
        self.lo = lo.words_from(bidx * Int(pi[CW_SLO]))
        self.hi = hi.words_from(bidx * Int(pi[CW_SHI]))
        self.target = tgt.words_from(bidx * Int(pi[CW_STARGET]))
        self.a = A.words_from(bidx * Int(pi[CW_SA]))
        self.b = bvec.words_from(bidx * Int(pi[CW_SB]))


@always_inline
def pf_cvar_row_cell(C: PfCvarCall, L: LpLayout, lp: VF, i: Int):
    """Row i of the program (module note, THE PROGRAM; the budget's last) and its side into PDLP's words `lp`."""
    var n = C.n
    if i < C.T:
        # -r_t . w - alpha - u_t <= 0: the row's n + 1 first words, and its word of the diagonal
        var head = lp.words_from(L.k + i * (n + 1))
        for j in range(n):  # small-loop(over the assets)
            head[j] = -C.r[i * n + j]
        head[n] = Float32(-1)
        lp[L.kd + i] = Float32(-1)
        pd_set_side(L, lp, i, Float32(0))
        return
    var own = i - C.T  # the rows behind the scenarios': the target's, then the caller's, then the budget's
    var row = lp.words_from(L.kr + own * L.n)
    for j in range(L.n):  # small-loop(over the row's words: zero first)
        row[j] = Float32(0)
    var side = Float32(0)
    if i == L.mub:
        # sum(w) = budget
        for j in range(n):  # small-loop(over the assets)
            row[j] = Float32(1)
        side = C.budget
    elif C.has_target and own == 0:
        if C.method == CM_MAX_RETURN:
            # alpha + kappa sum u <= target_cvar
            row[n] = Float32(1)
            for t in range(C.T):  # small-loop(over the scenarios)
                row[n + 1 + t] = C.kappa
            side = C.target[0]
        else:
            # -mu . w <= -target_return
            for j in range(n):  # small-loop(over the assets)
                row[j] = -C.mu[j]
            side = -C.target[0]
    else:
        var at = own - 1 if C.has_target else own
        for j in range(n):  # small-loop(over the assets)
            row[j] = C.a[at * n + j]
        side = C.b[at]
    pd_set_side(L, lp, i, side)


@always_inline
def pf_cvar_column_cell(C: PfCvarCall, L: LpLayout, lp: VF, j: Int):
    """Variable j's cost and bounds into PDLP's words `lp`."""
    var n = C.n
    var cost = Float32(0)
    var low = Float32(0)
    var high = LP_INF
    if j < n:
        if C.method == CM_MAX_RETURN:
            cost = -C.mu[j]
        low = C.lo[j]
        high = C.hi[j]
    elif C.method != CM_MAX_RETURN:
        cost = Float32(1) if j == n else C.kappa
    if j == n:
        low = -LP_INF
    pd_set_column(L, lp, j, cost, low, high)


@always_inline
def pf_cvar_admits(C: PfCvarCall) -> Bool:
    """Whether the bounds admit a portfolio: no pair lo > hi, no NaN (a NaN return or mu was refused by the caller's
    finite test)."""
    for j in range(C.n):  # small-loop(over the assets)
        if not (C.lo[j] <= C.hi[j]):
            return False
    return True


@always_inline
def pf_cvar_open_cell(C: PfCvarCall, L: LpLayout, lp: VF, lpi: VI, lpf: VF, t: Int):
    """Cell t < m + n + 1 of the program's load into PDLP's words `lp`: the rows, the variables, then PDLP's state (a program
    that admits no portfolio takes no iteration)."""
    if t < L.m:
        pf_cvar_row_cell(C, L, lp, t)
    elif t < L.m + L.n:
        pf_cvar_column_cell(C, L, lp, t - L.m)
    else:
        pd_open_state(L, lp, lpi, lpf)
        if not pf_cvar_admits(C):
            lp[L.st + PS_LIMIT] = Float32(0)


@always_inline
def pf_cvar_open(C: PfCvarCall, L: LpLayout, lpi: VI, lpf: VF, lp: VF):
    """The program into PDLP's words, in one thread."""
    for t in range(L.m + L.n + 1):  # small-loop(over the rows, the variables and the state)
        pf_cvar_open_cell(C, L, lp, lpi, lpf, t)


@always_inline
def pf_cvar_finish(C: PfCvarCall, L: LpLayout, lp: VF, losses: VF, wob: VF, ib: VF):
    """The weights and the info row from PDLP's words after the solve, in one thread: T folds of n words and a sort of the T
    words at `losses`."""
    var n = C.n
    if not pf_cvar_admits(C):
        _invalid(wob, ib, n)
        return
    var x = L.xa if lp[L.st + PS_AVERAGE] != Float32(0) else L.x + Int(lp[L.st + PS_CUR]) * L.n
    for j in range(n):  # small-loop(over the assets): x = D x~; a solver's NaN is the one NaN word (portfolio/stats_body.mojo)
        wob[j] = canonicalize_nan(_nd_mul(lp[L.d + j], lp[x + j]))
    var code = Int(lp[L.st + PS_STATUS])
    ib[CI_STATUS] = Float32(PS_SOLVED) if code == LP_SUCCESS else (
        Float32(PS_MAX_ITER) if code == LP_ITERATION_LIMIT else Float32(PS_INVALID))
    ib[CI_ITER] = lp[L.st + PS_ITERS]
    var ret = _nd_nan()
    if C.has_mu:
        ret = opt_dot(C.mu.raw(), wob.raw(), n)
    ib[CI_RETURN] = ret
    # CVaR and VaR of the returned weights by the definition (audit-new-finance: they were read at the program's
    # alpha, which is one point of the minimiser set and only to the solver's tolerance, so the CVaR was an upper
    # bound and the VaR any point of [L_(m), L_(m+1)])
    var by_def = pf_cvar_by_definition(C.r.raw(), n, C.T, wob.raw(), C.beta, C.kappa, losses.raw())
    var cvar = by_def[0]
    ib[CI_CVAR] = cvar
    ib[CI_VAR] = by_def[1]
    # the residuals on the caller's data
    var total = Float32(0)
    var bound = Float32(0)
    for j in range(n):  # small-loop(over the assets)
        total = _nd_add(total, wob[j])
        bound = opt_max(bound, opt_max(_nd_sub(C.lo[j], wob[j]), _nd_sub(wob[j], C.hi[j])))
    ib[CI_BUDGET_RES] = opt_abs(_nd_sub(total, C.budget))
    ib[CI_BOUND_RES] = bound
    var target_res = Float32(0)
    if C.has_target:
        if C.method == CM_MAX_RETURN:
            target_res = opt_max(_nd_sub(cvar, C.target[0]), Float32(0))
        else:
            target_res = opt_max(_nd_sub(C.target[0], ret), Float32(0))
    ib[CI_TARGET_RES] = target_res
    var linear = Float32(0)
    for i in range(C.k):  # small-loop(over the caller's linear rows)
        linear = opt_max(linear, _nd_sub(opt_dot(C.a.words_from(i * n).raw(), wob.raw(), n), C.b[i]))
    ib[CI_LINEAR_RES] = linear
    # a computed NaN carries the vendor's payload: the info row's figures are the one NaN word on every column
    # (lane w70-portfolio, 2026-12-14; portfolio/stats_body.mojo "ONE NaN WORD")
    for i in range(CI_RETURN, CI_LEN):  # small-loop(over the info row's values)
        ib[i] = canonicalize_nan(ib[i])
