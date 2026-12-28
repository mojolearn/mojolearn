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
pinned termination test) on the formed dense program in this portfolio's scratch, every input stride 0 (each portfolio
hands the solver its own formed program), exactly as portfolio/qp_form.mojo hands the ADMM body its formed quadratic
program. NO NEW SOLVER.

THE OUTPUTS (the info row CI_*): the status (PS_SOLVED when PDLP's test holds, PS_MAX_ITER at its iteration limit,
PS_INVALID for a bound pair lo > hi or a NaN input: weights NaN), the iterations, mu . w (NaN without mu), the CVaR
and the VaR of the returned weights BY THE DEFINITION (`pf_cvar_by_definition`: the sorted scenario losses, VaR the
ceil(beta T)-th, CVaR = VaR + kappa sum max(0, L_t - VaR); audit-new-finance: never the program's alpha, which is
one minimiser among several and only to the solver's tolerance),
and the constraint residuals: |sum(w) - budget|, the largest bound violation, the target's violation (return below
target, or CVaR above the ceiling) and the largest violation of A w <= b. Every fold ascending from +0.

COST (one portfolio): the formed program holds (T + 1 + k) x (n + 1 + T) words and the PDLP scratch a copy of it;
each PDHG iteration is two dense products over it. The iterations are a chain; the portfolios of a batch (an efficient
frontier's targets, resampled scenario sets) are independent, and within one iteration the rows and the variables are:
above the optimize family's cost rule (`pf_cvar_spreads`) a portfolio's program runs on every device thread.
A structured product (the scenario rows are -r_t, -1 and one unit: O(T n) per product, threads over the scenarios)
is PROPOSED NEXT in the lane's RESULT.
"""
from std.memory import bitcast
from core.d64_words import dfrom_f32, dfrom_int, dmul, dsub, dceil_int
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from core.canonical_nan import canonicalize_nan
from optimize.linalg_body import PF, opt_abs, opt_max, opt_dot
from optimize.lp_body import (
    LP_INF, LpLayout, PS_LIMIT, opt_pdlp_close, opt_pdlp_scratch, opt_pdlp_spread_scratch, opt_pdlp_spreads, pd_advance,
    pd_layout_of, pd_load_column, pd_load_row, pd_open_state,
)
from optimize.simplex_body import VF, VI
from optimize.words import (
    LW_N, LW_MUB, LW_MEQ, LW_BATCH, LW_MAX_ITER, LW_CHECK, LW_SCALING, LW_LEN, LF_EPS_ABS, LF_EPS_REL, LF_STEP,
    LF_RESTART_SUFFICIENT, LF_RESTART_NECESSARY, LF_RESTART_ARTIFICIAL, LF_WEIGHT_SMOOTHING, LF_LEN,
    LI_STATUS, LI_ITER, LI_LEN, LP_SUCCESS, LP_ITERATION_LIMIT,
)
from portfolio.words import (
    CW_N, CW_METHOD, CW_T, CW_HAS_MU, CW_HAS_TARGET, CW_K, CW_SR, CW_SMU, CW_SLO, CW_SHI, CW_STARGET, CW_SA, CW_SB,
    CF_BETA, CF_BUDGET, CM_MIN_CVAR, CM_MAX_RETURN,
    CI_STATUS, CI_ITER, CI_RETURN, CI_CVAR, CI_VAR, CI_BUDGET_RES, CI_BOUND_RES, CI_TARGET_RES, CI_LINEAR_RES, CI_LEN,
    PS_SOLVED, PS_MAX_ITER, PS_INVALID,
)

#: PDLP's schedule and defaults for the formed program (Google PDLP's names; bindings/mojolearn/optimize.py
#: linprog(method='pdlp') documents the same defaults): termination and restart checks every 64 iterations, 10 Ruiz
#: passes, step 0.9, restart thresholds 0.2 / 0.8 / 0.36, primal weight smoothing 0.5.
comptime PF_VAR_RANK_TOL_BITS = bitcast[DType.uint64](Float64(1e-6))
comptime PF_PDLP_CHECK = 64
comptime PF_PDLP_SCALING = 10
comptime PF_PDLP_STEP = 0.9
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


struct PfCvarLayout(ImplicitlyCopyable, Movable):
    """Offsets of one portfolio's scratch: the formed program (A_ub, b_ub, the budget row, c, the bounds), PDLP's
    outputs (x, the marginals and residuals, its info row) and PDLP's own scratch."""
    var aub: Int
    var bub: Int
    var aeq: Int
    var beq: Int
    var c: Int
    var lb: Int
    var ub: Int
    var x: Int
    var dual: Int
    var info: Int
    var lp: Int

    @always_inline
    def __init__(out self, nv: Int, mub: Int):
        self.aub = 0
        self.bub = mub * nv
        self.aeq = self.bub + mub
        self.beq = self.aeq + nv
        self.c = self.beq + 1
        self.lb = self.c + nv
        self.ub = self.lb + nv
        self.x = self.ub + nv
        self.dual = self.x + nv
        self.info = self.dual + 2 * (mub + 1)
        self.lp = self.info + LI_LEN


@always_inline
def pf_cvar_scratch[SPREAD: Bool = False](n: Int, T: Int, k: Int, has_target: Bool) -> Int:
    """Float32 words of one portfolio's scratch: the formed program, then PDLP's words (`SPREAD`: with the partial sums a
    solve on many threads keeps)."""
    var nv = pf_cvar_vars(n, T)
    var rows = pf_cvar_rows(T, k, has_target)
    comptime if SPREAD:
        return PfCvarLayout(nv, rows).lp + opt_pdlp_spread_scratch(nv, rows + 1)
    else:
        return PfCvarLayout(nv, rows).lp + opt_pdlp_scratch(nv, rows + 1)


def pf_cvar_spreads(n: Int, T: Int, k: Int, has_target: Bool, batch: Int) -> Bool:
    """The optimize family's COST RULE (optimize/lp_body.mojo `opt_pdlp_spreads`) for a batch of these portfolios."""
    return opt_pdlp_spreads(pf_cvar_vars(n, T), pf_cvar_rows(T, k, has_target), 1, batch)


def pf_cvar_plan(n: Int, T: Int, k: Int, has_target: Bool, max_iter: Int) -> List[Int]:
    """The optimize table's PDLP plan words (optimize/words.mojo LW_*) of ONE formed program: its own dimensions, a
    batch of one, every stride 0, PDLP's schedule. The same words on both columns."""
    var p = List[Int](length=LW_LEN, fill=0)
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


@always_inline
def _pf_sift(v: PF, start: Int, end: Int):
    """Heap sift-down of v[start] within v[0 .. end] (a max-heap)."""
    var root = start
    while 2 * root + 1 <= end:  # small-loop(down one heap path: at most log2 T levels)
        var child = 2 * root + 1
        if child + 1 <= end and v[unsafe_offset=child] < v[unsafe_offset=child + 1]:
            child += 1
        if v[unsafe_offset=root] < v[unsafe_offset=child]:
            var tmp = v[unsafe_offset=root]
            v[unsafe_offset=root] = v[unsafe_offset=child]
            v[unsafe_offset=child] = tmp
            root = child
        else:
            return


@always_inline
def pf_sort_ascending(v: PF, count: Int):
    """Heapsort of `count` finite float32 words in place, ascending (O(T log T), no scratch). The sorted sequence of
    values is unique, so every column writes the same words whatever order equal values are met in. Serial by
    nature: it runs inside one portfolio's thread / task, after its solve."""
    if count < 2:
        return
    var start = (count - 2) // 2
    while start >= 0:  # small-loop(over the heap's inner nodes, once)
        _pf_sift(v, start, count - 1)
        start -= 1
    var end = count - 1
    while end > 0:  # small-loop(over the sorted tail, once per word)
        var tmp = v[unsafe_offset=0]
        v[unsafe_offset=0] = v[unsafe_offset=end]
        v[unsafe_offset=end] = tmp
        end -= 1
        _pf_sift(v, 0, end)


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
    pf_cvar_open(C, lpi, lpf, ws)
    var lay = C.layout()
    var L = pd_layout_of(lpi)
    while pd_advance[SPREAD](L, ws.words_from(lay.lp), 1 << 30):  # native data loop (one pass: the steps are above any limit)
        pass
    pf_cvar_close[SPREAD](C, lpi, ws, wo.words_from(bidx * C.n), info.words_from(bidx * CI_LEN))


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
    var nv: Int      # the formed program's variables and inequality rows
    var rows: Int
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
        self.nv = pf_cvar_vars(self.n, self.T)
        self.rows = pf_cvar_rows(self.T, self.k, self.has_target)
        self.r = R.words_from(bidx * Int(pi[CW_SR]))
        self.mu = mu.words_from(bidx * Int(pi[CW_SMU]))
        self.lo = lo.words_from(bidx * Int(pi[CW_SLO]))
        self.hi = hi.words_from(bidx * Int(pi[CW_SHI]))
        self.target = tgt.words_from(bidx * Int(pi[CW_STARGET]))
        self.a = A.words_from(bidx * Int(pi[CW_SA]))
        self.b = bvec.words_from(bidx * Int(pi[CW_SB]))

    @always_inline
    def layout(self) -> PfCvarLayout:
        return PfCvarLayout(self.nv, self.rows)


@always_inline
def pf_cvar_row_cell(C: PfCvarCall, ws: VF, i: Int):
    """Inequality row i of the formed program and its side (module note, THE PROGRAM)."""
    var lay = C.layout()
    var n = C.n
    var row = ws.words_from(lay.aub + i * C.nv)
    for j in range(C.nv):  # small-loop(over the row's words: zero first)
        row[j] = Float32(0)
    var side = Float32(0)
    var own = i - C.T  # the rows behind the scenarios': the target's, then the caller's
    if own < 0:
        # -r_t . w - alpha - u_t <= 0
        for j in range(n):  # small-loop(over the assets)
            row[j] = -C.r[i * n + j]
        row[n] = Float32(-1)
        row[n + 1 + i] = Float32(-1)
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
    ws[lay.bub + i] = side


@always_inline
def pf_cvar_column_cell(C: PfCvarCall, ws: VF, j: Int):
    """Variable j of the formed program: its cost, its bounds and its entry of the budget row (whose side is variable
    0's to write)."""
    var lay = C.layout()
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
    ws[lay.c + j] = cost
    ws[lay.lb + j] = low
    ws[lay.ub + j] = high
    ws[lay.aeq + j] = Float32(1) if j < n else Float32(0)
    if j == 0:
        ws[lay.beq] = C.budget


@always_inline
def pf_cvar_admits(ws: VF, lay: PfCvarLayout, n: Int) -> Bool:
    """Whether the formed program's bounds admit a portfolio: no pair lo > hi, no NaN (a NaN return or mu was refused by
    the caller's finite test)."""
    for j in range(n):  # small-loop(over the assets)
        if not (ws[lay.lb + j] <= ws[lay.ub + j]):
            return False
    return True


@always_inline
def pf_cvar_open_state(L: LpLayout, lay: PfCvarLayout, ws: VF, lp: VF, lpi: VI, lpf: VF, n: Int):
    """PDLP's state (its words `lp`) for the formed program at `ws`; one that admits no portfolio takes no iteration."""
    pd_open_state(L, lp, lpi, lpf)
    if not pf_cvar_admits(ws, lay, n):
        lp[L.st + PS_LIMIT] = Float32(0)


@always_inline
def pf_cvar_open(C: PfCvarCall, lpi: VI, lpf: VF, ws: VF):
    """The program formed in the scratch `ws` and loaded into PDLP's words behind it, in one thread."""
    var lay = C.layout()
    for i in range(C.rows):  # small-loop(over the formed program's inequality rows)
        pf_cvar_row_cell(C, ws, i)
    for j in range(C.nv):  # small-loop(over its variables)
        pf_cvar_column_cell(C, ws, j)
    var L = pd_layout_of(lpi)
    var lp = ws.words_from(lay.lp)
    for i in range(L.m):  # small-loop(over the rows, the budget's last)
        pf_cvar_load_cell(L, lay, ws, lp, i)
    for j in range(L.n):  # small-loop(over the variables)
        pf_cvar_load_cell(L, lay, ws, lp, L.m + j)
    pf_cvar_open_state(L, lay, ws, lp, lpi, lpf, C.n)


@always_inline
def pf_cvar_load_cell(L: LpLayout, lay: PfCvarLayout, ws: VF, lp: VF, t: Int):
    """Cell t of the formed program's load into PDLP's words `lp`: row t < m, then the variables."""
    if t < L.m:
        pd_load_row(L, lp, t, ws.words_from(lay.aub), ws.words_from(lay.bub), ws.words_from(lay.aeq), ws.words_from(lay.beq))
    else:
        pd_load_column(L, lp, t - L.m, ws.words_from(lay.c), ws.words_from(lay.lb), ws.words_from(lay.ub))


@always_inline
def pf_cvar_close[SPREAD: Bool](C: PfCvarCall, lpi: VI, ws: VF, wob: VF, ib: VF):
    """After the solve in the words behind `ws`: PDLP's answer, then the portfolio's (`pf_cvar_finish`)."""
    var lay = C.layout()
    opt_pdlp_close[SPREAD](0, ws.words_from(lay.c), ws.words_from(lay.aub), ws.words_from(lay.bub), ws.words_from(lay.aeq),
                           ws.words_from(lay.beq), ws.words_from(lay.x), ws.words_from(lay.dual), ws.words_from(lay.info),
                           lpi, ws.words_from(lay.lp))
    pf_cvar_finish(C, ws, wob, ib)


@always_inline
def pf_cvar_finish(C: PfCvarCall, ws: VF, wob: VF, ib: VF):
    """The weights and the info row from PDLP's x and info row (at lay.x and lay.info of `ws`), in one thread: T folds
    of n words and a sort of T."""
    var lay = C.layout()
    var n = C.n
    if not pf_cvar_admits(ws, lay, n):
        _invalid(wob, ib, n)
        return
    for j in range(n):  # small-loop(over the assets): a solver's NaN is the one NaN word (portfolio/stats_body.mojo)
        wob[j] = canonicalize_nan(ws[lay.x + j])
    var code = Int(ws[lay.info + LI_STATUS])
    ib[CI_STATUS] = Float32(PS_SOLVED) if code == LP_SUCCESS else (
        Float32(PS_MAX_ITER) if code == LP_ITERATION_LIMIT else Float32(PS_INVALID))
    ib[CI_ITER] = ws[lay.info + LI_ITER]
    var ret = _nd_nan()
    if C.has_mu:
        ret = opt_dot(C.mu.raw(), wob.raw(), n)
    ib[CI_RETURN] = ret
    # CVaR and VaR of the returned weights by the definition (audit-new-finance: they were read at the program's
    # alpha, which is one point of the minimiser set and only to the solver's tolerance, so the CVaR was an upper
    # bound and the VaR any point of [L_(m), L_(m+1)]). The formed program's inequality block is dead after the
    # solve: its first T words hold the losses.
    var by_def = pf_cvar_by_definition(C.r.raw(), n, C.T, wob.raw(), C.beta, C.kappa, ws.words_from(lay.aub).raw())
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
