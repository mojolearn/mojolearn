# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The minimum-CVaR portfolio of ONE problem (lane new-finance, 2026-12-06), written once: the device kernel
(portfolio/device.mojo `pf_cvar_kernel`, one thread per portfolio of a batch) and the host task
(portfolio/host/host.mojo `portfolio_cvar_host`) both call `pf_cvar_problem`, so the host column and every vendor
write the same words.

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

solved by the optimize family's PDLP body (optimize/lp_body.mojo `opt_pdlp_problem`: restarted average PDHG,
float32, Ruiz scaling, the pinned termination test) on the formed dense program in this portfolio's scratch, every
input stride 0 (each thread hands the solver its own formed program), exactly as portfolio/qp_form.mojo hands the
ADMM body its formed quadratic program. NO NEW SOLVER.

THE OUTPUTS (the info row CI_*): the status (PS_SOLVED when PDLP's test holds, PS_MAX_ITER at its iteration limit,
PS_INVALID for a bound pair lo > hi or a NaN input: weights NaN), the iterations, mu . w (NaN without mu), the CVaR
and the VaR of the returned weights BY THE DEFINITION (`pf_cvar_by_definition`: the sorted scenario losses, VaR the
ceil(beta T)-th, CVaR = VaR + kappa sum max(0, L_t - VaR); audit-new-finance: never the program's alpha, which is
one minimiser among several and only to the solver's tolerance),
and the constraint residuals: |sum(w) - budget|, the largest bound violation, the target's violation (return below
target, or CVaR above the ceiling) and the largest violation of A w <= b. Every fold ascending from +0.

COST (one portfolio): the formed program holds (T + 1 + k) x (n + 1 + T) words and the PDLP scratch a copy of it;
each PDHG iteration is two dense products over it. Serial by nature within a portfolio (a chain of iterations);
the independent units are the portfolios of a batch (an efficient frontier's targets, resampled scenario sets).
A structured product (the scenario rows are -r_t, -1 and one unit: O(T n) per product, threads over the scenarios)
is PROPOSED NEXT in the lane's RESULT.
"""
from std.memory import bitcast
from core.d64_words import dfrom_f32, dfrom_int, dmul, dsub, dceil_int
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from core.canonical_nan import canonicalize_nan
from optimize.linalg_body import PF, PI, opt_abs, opt_max, opt_dot
from optimize.lp_body import opt_pdlp_problem, opt_pdlp_scratch, LP_INF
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
    var total: Int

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
        self.total = self.lp + opt_pdlp_scratch(nv, mub + 1)


@always_inline
def pf_cvar_scratch(n: Int, T: Int, k: Int, has_target: Bool) -> Int:
    """Float32 words of one portfolio's scratch."""
    return PfCvarLayout(pf_cvar_vars(n, T), pf_cvar_rows(T, k, has_target)).total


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
def _invalid(wo: PF, ib: PF, n: Int):
    for j in range(n):  # small-loop(over the assets)
        wo[unsafe_offset=j] = _nd_nan()
    ib[unsafe_offset=CI_STATUS] = Float32(PS_INVALID)
    ib[unsafe_offset=CI_ITER] = Float32(0)
    for i in range(CI_RETURN, CI_LEN):  # small-loop(over the info row's values)
        ib[unsafe_offset=i] = _nd_nan()


@always_inline
def pf_cvar_problem(bidx: Int, R: PF, mu: PF, lo: PF, hi: PF, tgt: PF, A: PF, bvec: PF, wo: PF, info: PF,
                    pi: PI, pf: PF, lpi: PI, lpf: PF, ws: PF):
    """Portfolio `bidx` of the batch: its inputs at bidx times each stride, scratch `ws` (`pf_cvar_scratch` words),
    the PDLP plan `lpi` / `lpf` (`pf_cvar_plan`, `pf_cvar_settings`), outputs w_out[bidx] (n) and info[bidx]
    (CI_LEN)."""
    var n = Int(pi[unsafe_offset=CW_N])
    var T = Int(pi[unsafe_offset=CW_T])
    var k = Int(pi[unsafe_offset=CW_K])
    var method = Int(pi[unsafe_offset=CW_METHOD])
    var has_mu = pi[unsafe_offset=CW_HAS_MU] != 0
    var has_target = pi[unsafe_offset=CW_HAS_TARGET] != 0
    var beta = pf[unsafe_offset=CF_BETA]
    var budget = pf[unsafe_offset=CF_BUDGET]
    var Rb = R.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_SR]))
    var mub = mu.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_SMU]))
    var lob = lo.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_SLO]))
    var hib = hi.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_SHI]))
    var tb = tgt.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_STARGET]))
    var Ab = A.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_SA]))
    var bb = bvec.unsafe_offset(bidx * Int(pi[unsafe_offset=CW_SB]))
    var wob = wo.unsafe_offset(bidx * n)
    var ib = info.unsafe_offset(bidx * CI_LEN)
    # inputs that admit no portfolio: a bound pair lo > hi, a NaN bound (a NaN return or mu was refused by the
    # caller's finite test)
    for j in range(n):  # small-loop(over the assets)
        if not (lob[unsafe_offset=j] <= hib[unsafe_offset=j]):
            _invalid(wob, ib, n)
            return
    var nv = pf_cvar_vars(n, T)
    var mrows = pf_cvar_rows(T, k, has_target)
    var lay = PfCvarLayout(nv, mrows)
    var aub = ws.unsafe_offset(lay.aub)
    var bub = ws.unsafe_offset(lay.bub)
    var aeq = ws.unsafe_offset(lay.aeq)
    var c = ws.unsafe_offset(lay.c)
    var lb = ws.unsafe_offset(lay.lb)
    var ub = ws.unsafe_offset(lay.ub)
    var kappa = _nd_div(Float32(1), _nd_mul(_nd_sub(Float32(1), beta), Float32(T)))
    for i in range(mrows * nv):  # small-loop(over the formed program's inequality words: zero first)
        aub[unsafe_offset=i] = Float32(0)
    # the scenario rows: -r_t . w - alpha - u_t <= 0
    for t in range(T):  # small-loop(over the scenarios)
        var row = aub.unsafe_offset(t * nv)
        for j in range(n):  # small-loop(over the assets)
            row[unsafe_offset=j] = -Rb[unsafe_offset=t * n + j]
        row[unsafe_offset=n] = Float32(-1)
        row[unsafe_offset=n + 1 + t] = Float32(-1)
        bub[unsafe_offset=t] = Float32(0)
    var at = T
    if has_target:
        var row = aub.unsafe_offset(at * nv)
        if method == CM_MAX_RETURN:
            # alpha + kappa sum u <= target_cvar
            row[unsafe_offset=n] = Float32(1)
            for t in range(T):  # small-loop(over the scenarios)
                row[unsafe_offset=n + 1 + t] = kappa
        else:
            # -mu . w <= -target_return
            for j in range(n):  # small-loop(over the assets)
                row[unsafe_offset=j] = -mub[unsafe_offset=j]
            bub[unsafe_offset=at] = -tb[unsafe_offset=0]
        if method == CM_MAX_RETURN:
            bub[unsafe_offset=at] = tb[unsafe_offset=0]
        at += 1
    for i in range(k):  # small-loop(over the caller's linear rows)
        var row = aub.unsafe_offset((at + i) * nv)
        for j in range(n):  # small-loop(over the assets)
            row[unsafe_offset=j] = Ab[unsafe_offset=i * n + j]
        bub[unsafe_offset=at + i] = bb[unsafe_offset=i]
    # the budget row
    for j in range(nv):  # small-loop(over the variables)
        aeq[unsafe_offset=j] = Float32(1) if j < n else Float32(0)
    ws[unsafe_offset=lay.beq] = budget
    # the objective and the bounds
    for j in range(nv):  # small-loop(over the variables)
        c[unsafe_offset=j] = Float32(0)
    if method == CM_MAX_RETURN:
        for j in range(n):  # small-loop(over the assets)
            c[unsafe_offset=j] = -mub[unsafe_offset=j]
    else:
        c[unsafe_offset=n] = Float32(1)
        for t in range(T):  # small-loop(over the scenarios)
            c[unsafe_offset=n + 1 + t] = kappa
    for j in range(n):  # small-loop(over the assets)
        lb[unsafe_offset=j] = lob[unsafe_offset=j]
        ub[unsafe_offset=j] = hib[unsafe_offset=j]
    lb[unsafe_offset=n] = -LP_INF
    ub[unsafe_offset=n] = LP_INF
    for t in range(T):  # small-loop(over the scenarios)
        lb[unsafe_offset=n + 1 + t] = Float32(0)
        ub[unsafe_offset=n + 1 + t] = LP_INF
    opt_pdlp_problem(0, c, aub, bub, aeq, ws.unsafe_offset(lay.beq), lb, ub, ws.unsafe_offset(lay.x), ws.unsafe_offset(lay.dual), ws.unsafe_offset(lay.info), lpi, lpf,
                     ws.unsafe_offset(lay.lp))
    var x = ws.unsafe_offset(lay.x)
    var lpinfo = ws.unsafe_offset(lay.info)
    for j in range(n):  # small-loop(over the assets): a solver's NaN is the one NaN word (portfolio/stats_body.mojo)
        wob[unsafe_offset=j] = canonicalize_nan(x[unsafe_offset=j])
    var code = Int(lpinfo[unsafe_offset=LI_STATUS])
    ib[unsafe_offset=CI_STATUS] = Float32(PS_SOLVED) if code == LP_SUCCESS else (
        Float32(PS_MAX_ITER) if code == LP_ITERATION_LIMIT else Float32(PS_INVALID))
    ib[unsafe_offset=CI_ITER] = lpinfo[unsafe_offset=LI_ITER]
    var ret = _nd_nan()
    if has_mu:
        ret = opt_dot(mub, wob, n)
    ib[unsafe_offset=CI_RETURN] = ret
    # CVaR and VaR of the returned weights by the definition (audit-new-finance: they were read at the program's
    # alpha, which is one point of the minimiser set and only to the solver's tolerance, so the CVaR was an upper
    # bound and the VaR any point of [L_(m), L_(m+1)]). The formed program's inequality block is dead after the
    # solve: its first T words hold the losses.
    var by_def = pf_cvar_by_definition(Rb, n, T, wob, beta, kappa, aub)
    var cvar = by_def[0]
    ib[unsafe_offset=CI_CVAR] = cvar
    ib[unsafe_offset=CI_VAR] = by_def[1]
    # the residuals on the caller's data
    var total = Float32(0)
    var bound = Float32(0)
    for j in range(n):  # small-loop(over the assets)
        total = _nd_add(total, wob[unsafe_offset=j])
        bound = opt_max(bound, opt_max(_nd_sub(lob[unsafe_offset=j], wob[unsafe_offset=j]), _nd_sub(wob[unsafe_offset=j], hib[unsafe_offset=j])))
    ib[unsafe_offset=CI_BUDGET_RES] = opt_abs(_nd_sub(total, budget))
    ib[unsafe_offset=CI_BOUND_RES] = bound
    var target_res = Float32(0)
    if has_target:
        if method == CM_MAX_RETURN:
            target_res = opt_max(_nd_sub(cvar, tb[unsafe_offset=0]), Float32(0))
        else:
            target_res = opt_max(_nd_sub(tb[unsafe_offset=0], ret), Float32(0))
    ib[unsafe_offset=CI_TARGET_RES] = target_res
    var linear = Float32(0)
    for i in range(k):  # small-loop(over the caller's linear rows)
        linear = opt_max(linear, _nd_sub(opt_dot(Ab.unsafe_offset(i * n), wob, n), bb[unsafe_offset=i]))
    ib[unsafe_offset=CI_LINEAR_RES] = linear
    # a computed NaN carries the vendor's payload: the info row's figures are the one NaN word on every column
    # (lane w70-portfolio, 2026-12-14; portfolio/stats_body.mojo "ONE NaN WORD")
    for i in range(CI_RETURN, CI_LEN):  # small-loop(over the info row's values)
        ib[unsafe_offset=i] = canonicalize_nan(ib[unsafe_offset=i])
