# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Parametric accelerated failure time models (lane nf-survx, 2026-12-01), as lifelines' `WeibullAFTFitter`,
`LogNormalAFTFitter`, `LogLogisticAFTFitter`, and the exponential model (the Weibull model with its shape fixed at 1).

THE MODEL. log T = eta + sigma * eps, eta = intercept + x . beta, sigma = exp(s), eps a standard variable of the
model's family:
    Weibull (and exponential, s = 0):  S_eps(w) = exp(-e^w)       (the minimum extreme-value law)
    log-normal:                        S_eps(w) = Q(w)            (the standard normal upper tail)
    log-logistic:                      S_eps(w) = 1 / (1 + e^w)
With y = log t and w = (y - eta) / sigma, a subject with an event adds log f_eps(w) - s - y (the log density of T,
lifelines' log-likelihood), a censored subject adds log S_eps(w); each is multiplied by the subject's weight.
lifelines' names: Weibull lambda_ = exp(eta), rho_ = 1 / sigma (its published ancillary coefficient is log rho =
-s); log-normal mu_ = eta, sigma_ (log sigma = s); log-logistic alpha_ = exp(eta), beta_ = 1 / sigma (log beta = -s).

THE DERIVATIVES. With g(w) = log f_eps(w) (event) or log S_eps(w) (censored) and its derivatives g', g'':
    d/d beta_j = -g' x_j / sigma,          d/ds = -g' w - delta,
    d2/d beta_j d beta_l = g'' x_j x_l / sigma^2,
    d2/d beta_j ds = x_j (g'' w + g') / sigma,  d2/ds2 = w (g'' w + g'),
(x_j = 1 for the intercept), from the closed forms
    Weibull event g = w - e^w (g' = 1 - e^w, g'' = -e^w); censored g = -e^w (g' = g'' = -e^w);
    log-logistic, p = 1 / (1 + e^-w): event g = w - 2 softplus(w) (g' = 1 - 2p, g'' = -2p(1 - p)); censored
        g = -softplus(w) (g' = -p, g'' = -p(1 - p)); softplus(w) = max(w, 0) + log1p(e^-|w|);
    log-normal event g = -w^2 / 2 - log sqrt(2 pi) (g' = -w, g'' = -1); censored g = log Q(w) (g' = -m(w),
        g'' = -m(w) (m(w) - w)), m(w) = phi(w) / Q(w) the inverse Mills ratio.
PINNED (log-normal tail): Q(w) is core/tails64.mojo `normal_sf2(|w|) / 2` (or one minus it for w < 0, through
log1p for the logarithm); above w = 30 (where Q is below 1e-197) both log Q and m come from the asymptotic series
Q(w) / phi(w) = (1 / w)(1 - 1/w^2 + 3/w^4 - 15/w^6 + 105/w^8), relative error below 1e-13 there. The branch is a
compare of one float64 word.

COVARIATES OF THE ANCILLARY PARAMETER (lifelines' `ancillary` and `model_ancillary`; survx/aft_body.mojo `AftLayout`):
s is then s_i = g_0 + a_i . g for the subject's q ancillary covariates a_i, with d/dg_k = a_k d/ds and the products of
the second derivatives by the chain rule; the slopes g are standardized, penalized and started at 0 as the
location's are, and published with the ancillary parameter's sign (rho_, beta_: -g). fit_intercept=False leaves out
the location's intercept, and g_0 when there are ancillary covariates; covariates without an intercept are scaled and
not centred, and the start's spread is taken about 0.

THE FIT. Covariates are centred and divided by their standard deviation (ddof 1, survival/cox.mojo
`column_moments`, the fixed fold) once per fit; a constant column is refused. The parameters, in order: the p
standardized slopes, the intercept, then s (absent for the exponential). START (pinned): slopes 0, the intercept the
weighted mean of y, s = log of the weighted standard deviation of y (0 when that is 0). The log-likelihood, gradient
and packed Hessian are per-row terms (`aft_row_body`) summed over the rows by survival/scan.mojo
`fixed_column_sums` (chunks of SURV_CHUNK rows, a constant; the words do not depend on the core count). The L2
penalty (lifelines' `penalizer` on the mean log-likelihood, so penalizer * sum of weights here) applies to the
standardized slopes and to s where the ancillary parameter has no covariates: ll -= c / 2 sum b_j^2. That is lifelines
0.30.3's rule (fitters/__init__.py `_find_cols_to_not_penalize`: a constant is left out only beside covariates).
NEWTON (pinned schedule; survx/aft_newton.mojo's bodies on both columns):
  1. delta solves (-H + mu I) delta = grad by Cholesky (cholesky/chol_cell.mojo), with mu = 0,
     then mu = 1e-8 m, 1e-7 m, ... (twenty tries, m the largest |H_jj|, 1 if 0) while -H + mu I is not positive
     definite; no factor found stops the fit with a refusal.
  2. When |delta| < precision or grad . delta / 2 < precision, delta is the LAST step: it is tried at t = 1 (lifelines
     adds delta before its test) and the fit stops, converged, accepted or not (a rounding decrease keeps the
     parameters); the gradient and Hessian are at the returned parameters, so the variance is the Hessian there.
  3. STOP, not converged, after max_steps iterations.
  4. LINE SEARCH: the step t delta with t = 1, 1/2, 1/4, ... (31 tries) is taken at the first t whose log-likelihood
     is finite and at least the current one (a tie is accepted); none found stops, not converged.
  5. STOP, converged, when |ll_new - ll| / |ll| < r_precision (|ll_new - ll| when ll is 0); else repeat.
Defaults: precision 1e-7, r_precision 1e-9, max_steps 500 (survival's CoxPHFitter's).
THE VARIANCE: (-H)^-1 at the returned parameters (penalized), carried to the published parameters by their Jacobian:
beta_j = b_j / std_j, intercept = b_0 - sum_j b_j mean_j / std_j (j ascending), the ancillary coefficient = +-s;
V = A Vb A^T, the products in ascending index order.

PARALLEL PLAN. Every n-sized pass (standardizing, log times, the starting sums, the per-row terms) is ONE body of
survx/aft_body.mojo over binary64 words, run one row per task unit here and one row per thread on the device
(survx/survx_device.mojo), summed in the survival family's fixed tree order on both columns. THE TWO COLUMNS (lane
cov-nf-b, GPU-gap round, 2026-12-01): the Newton schedule is survx/aft_newton.mojo's four bodies over one state of
words, called here on host memory (`aft_newton_host`) and launched as one-thread kernels on the device (the device
driver reads one flag word per evaluation, never the step sums); the moments (survival/cox.mojo `column_moments` /
the survival device kernels) and the timeline (a sort and its unique values) are the survival family's two-column
steps. After the last iteration the P x P variance and the published parameters are the host finish of both
columns (`aft_finish`). The predictions are survx/reads.mojo `aft_read_body` on both columns. MEMORY: the work
matrix holds n x (1 + P + P(P + 1) / 2) words, P = p + 2. No module state.
"""
from std.math import sqrt, inf, isfinite
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, mul, logd, expd, tasks_for, sort_ids, segments, normal_quantile
from survival.scan import fixed_column_sums
from survival.w64 import WP64, wp, words_of, floats_of, places_of
from survx.aft_newton import (
    NS_LL, NS_FLAG, NS_ACC, NS_PEN, NS_PREC, NS_RPREC, NS_Q, NS_LOC, AFT_RUNNING, AFT_CONVERGED, ns_b, ns_cb, ns_grad, ns_hess, ns_len,
    ns_sums, aft_start_body, aft_direction_body, aft_candidate_body, aft_accept_body, aft_state_errors,
)
from survx.aft_body import (
    aft_row_body, aft_standardize_body, aft_log_body, aft_start_first_body, aft_start_mid_body, aft_start_second_body,
    aft_start_finish_body, aft_uncentred_body, aft_layout, AftLayout,
)
from survival.cox import CoxStep, cox_step_from_sums, tri_count, tri_index, column_moments, cholesky
from cholesky.chol_cell import chol_inverse64

comptime AFT_WEIBULL = 0
comptime AFT_EXPONENTIAL = 1
comptime AFT_LOGNORMAL = 2
comptime AFT_LOGLOGISTIC = 3

#: the reads of `aft_predict_body`
comptime AFT_SURVIVAL = 0
comptime AFT_CUMULATIVE_HAZARD = 1
comptime AFT_PERCENTILE = 2
comptime AFT_EXPECTATION = 3

#: the log-normal tail's switch to the asymptotic series (module docstring PINNED)
comptime AFT_TAIL_SWITCH = 30.0


@always_inline
def aft_has_scale(kind: Int) -> Bool:
    return kind != AFT_EXPONENTIAL


@always_inline
def aft_param_count(kind: Int, p: Int, q: Int = 0, intercept: Bool = True) -> Int:
    return aft_layout(kind, p, q, intercept).total


@always_inline
def aft_ancillary_sign(kind: Int) -> Float64:
    """The published ancillary coefficient is sign * s: log rho = -s (Weibull), log beta = -s (log-logistic),
    log sigma = s (log-normal)."""
    return 1.0 if kind == AFT_LOGNORMAL else -1.0


@always_inline
def aft_width(big_p: Int) -> Int:
    """Words of a work row: loglik, the gradient (P), the packed Hessian (P(P + 1) / 2)."""
    return 1 + big_p + tri_count(big_p)


struct AftSteps(Movable):
    """The host column's step: the prepared data and its work words, allocated once per fit."""
    var kind: Int
    var n: Int
    var p: Int
    var big_p: Int
    var width: Int
    var lay: AftLayout
    var z: List[Float64]
    var za: List[Float64]
    var y: List[Float64]
    var d: F64P
    var wt: F64P
    var rows: List[Float64]
    var penalty: Float64

    def __init__(out self, kind: Int, n: Int, lay: AftLayout, var z: List[Float64], var za: List[Float64],
                 var y: List[Float64], d: F64P, wt: F64P, penalty: Float64):
        self.kind = kind
        self.n = n
        self.p = lay.p
        self.big_p = lay.total
        self.width = aft_width(self.big_p)
        self.lay = lay
        self.za = za^
        self.z = z^
        self.y = y^
        self.d = d
        self.wt = wt
        self.rows = List[Float64](length=max(n, 1) * self.width, fill=0.0)
        self.penalty = penalty

    def sums(mut self, ns: WP64, at_b: Int):
        """The rows of survx/aft_body.mojo `aft_row_body` at the parameters ns[at_b ..], one per task unit, then
        their fixed column sums into the state's sums (survx/aft_newton.mojo `ns_sums`)."""
        var n = self.n
        var p = self.p
        var big_p = self.big_p
        var width = self.width
        var kind = self.kind
        var zw = words_of(self.z)
        var yw = words_of(self.y)
        var dw = wp(Int(self.d))
        var ww = wp(Int(self.wt))
        var bw = ns.unsafe_offset(at_b)
        var rw = words_of(self.rows)
        var units = tasks_for(n, n * (4 * width + 96))  # a row: the scale's exponential and the family's two or three
        var chunk = host_predict_chunk(n, units)
        var aw = words_of(self.za)
        var lay = self.lay
        var plain = lay.plain(kind)

        def rows(unit: Int) {imm chunk, imm n, imm kind, imm zw, imm p, imm yw, imm dw, imm ww, imm bw, imm big_p,
                             imm width, imm rw, imm aw, imm lay, imm plain}:
            if plain:  # once per task: the parameters' form is a compile-time word of the body
                for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                    aft_row_body[True](i, kind, zw, p, yw, dw, ww, bw, big_p, width, rw, aw, 1, 0, 1)
                return
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                aft_row_body[False](i, kind, zw, p, yw, dw, ww, bw, big_p, width, rw, aw, lay.ic, lay.q, lay.sc)

        host_parallelize(rows, units)
        fixed_column_sums(floats_of(self.rows), n, width,
                          F64P(unsafe_from_address=Int(ns.unsafe_offset(ns_sums(big_p)))))


struct AftFit(Movable):
    """The fitted model: the published parameters (slopes, intercept, ancillary) and their variance, the internal
    log scale s, the log-likelihood, the iterations, the moments and the training timeline."""
    var params: List[Float64]
    var variance: List[Float64]
    var grad: List[Float64]
    var log_scale: Float64
    var loglik: Float64
    var iterations: Int
    var converged: Bool
    var mean: List[Float64]
    var std: List[Float64]
    var timeline: List[Float64]

    def __init__(out self):
        self.params = List[Float64]()
        self.variance = List[Float64]()
        self.grad = List[Float64]()
        self.log_scale = 0.0
        self.loglik = 0.0
        self.iterations = 0
        self.converged = False
        self.mean = List[Float64]()
        self.std = List[Float64]()
        self.timeline = List[Float64]()


def _neg(h: List[Float64], big_p: Int) -> List[Float64]:
    var neg = List[Float64](length=big_p * big_p, fill=0.0)
    for q in range(big_p * big_p):  # small-loop(P x P)
        neg[q] = -h[q]
    return neg^


def aft_standardize(x: F64P, n: Int, p: Int, mean: List[Float64], std: List[Float64]) -> List[Float64]:
    """(x - mean) / std, n x p, one row per task unit (survx/aft_body.mojo `aft_standardize_body`)."""
    var z = List[Float64](length=max(n * p, 1), fill=0.0)
    if p == 0:
        return z^
    var zw = words_of(z)
    var xw = wp(Int(x))
    var mw = words_of(mean)
    var sw = words_of(std)
    var units = tasks_for(n, n * p * 8)  # a division a cell
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm p, imm xw, imm mw, imm sw, imm zw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            aft_standardize_body(i, xw, mw, sw, zw, p)

    host_parallelize(body, units)
    return z^


def aft_log_times(t: F64P, n: Int) -> List[Float64]:
    """log t of every duration, one row per task unit (survx/aft_body.mojo `aft_log_body`)."""
    var y = List[Float64](length=max(n, 1), fill=0.0)
    var yw = words_of(y)
    var tw = wp(Int(t))
    var units = tasks_for(n, 32 * n)  # a logarithm a row
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm tw, imm yw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            aft_log_body(i, tw, yw)

    host_parallelize(body, units)
    return y^


def aft_start(y: List[Float64], wt: F64P, n: Int, intercept: Bool = True) -> Tuple[Float64, Float64, Float64]:
    """The weighted mean of y, the log of its weighted standard deviation (0 when that is 0) and the weight total:
    the pinned starting point (module docstring THE FIT), two fixed-order column sums; the passes and the two scalar
    steps are survx/aft_body.mojo's `aft_start_*_body`, the device column's too."""
    var work = List[Float64](length=max(n, 1) * 2, fill=0.0)
    var wkw = words_of(work)
    var yw = words_of(y)
    var ww = wp(Int(wt))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def first(unit: Int) {imm chunk, imm n, imm yw, imm ww, imm wkw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            aft_start_first_body(i, yw, ww, wkw)

    host_parallelize(first, units)
    var sums = List[Float64](length=2, fill=0.0)
    fixed_column_sums(floats_of(work), n, 2, floats_of(sums))
    var st = List[Float64](length=3, fill=0.0)
    var stw = words_of(st)
    aft_start_mid_body(words_of(sums), stw, intercept)
    _ = len(sums)  # the body reads sums through its address: keep it alive past the call

    def second(unit: Int) {imm chunk, imm n, imm yw, imm ww, imm stw, imm wkw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            aft_start_second_body(i, yw, ww, stw, wkw)

    host_parallelize(second, units)
    var spread = List[Float64](length=1, fill=0.0)
    fixed_column_sums(floats_of(work), n, 1, floats_of(spread))
    aft_start_finish_body(words_of(spread), stw)
    _ = len(spread)  # the body reads spread through its address: keep it alive past the call
    _ = len(work)
    return (st[0], st[1], st[2])


def aft_timeline(t: F64P, n: Int) -> List[Float64]:
    """The unique durations, ascending (the default times of the curve reads)."""
    var ids = sort_ids(t, n)
    var starts = segments(t, ids)
    var count = len(starts) - 1
    var out = List[Float64](length=max(count, 1), fill=0.0)
    var op = floats_of(out)
    var ip = places_of(ids)
    var sp = places_of(starts)
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def body(unit: Int) {imm chunk, imm count, imm t, imm ip, imm sp, imm op}:
        for s in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's unique durations
            op[unsafe_offset=s] = t[unsafe_offset=ip[unsafe_offset=sp[unsafe_offset=s]]]

    host_parallelize(body, units)
    _ = len(ids)
    _ = len(starts)
    if count < 1:
        return List[Float64]()
    return out^


struct AftPrepared(Movable):
    """What a fit prepares on the host once (module docstring THE FIT): the moments, the standardized covariates,
    the log times, the pinned start and the training timeline (the device column's `aft_prepare_device` builds the
    same fields, its rows kept on the device)."""
    var mean: List[Float64]
    var std: List[Float64]
    var z: List[Float64]
    var y: List[Float64]
    var ybar: Float64
    var s0: Float64
    var total: Float64
    var timeline: List[Float64]
    var lay: AftLayout
    var amean: List[Float64]  # the ancillary covariates' moments and standardized rows (one word without any)
    var astd: List[Float64]
    var za: List[Float64]

    def __init__(out self, var mean: List[Float64], var std: List[Float64], var z: List[Float64], var y: List[Float64],
                 ybar: Float64, s0: Float64, total: Float64, var timeline: List[Float64], lay: AftLayout,
                 var amean: List[Float64], var astd: List[Float64], var za: List[Float64]):
        self.mean = mean^
        self.std = std^
        self.z = z^
        self.y = y^
        self.ybar = ybar
        self.s0 = s0
        self.total = total
        self.timeline = timeline^
        self.lay = lay
        self.amean = amean^
        self.astd = astd^
        self.za = za^


def aft_slot_means(mean: List[Float64], p: Int, who: String) raises:
    """An X in a device slot (lane w1132c) that holds a NaN or an infinity: a column's float64 mean of float32 words is
    finite when they are. The words of the host's test. p words, once a parameter's covariates."""
    for j in range(p):  # small-loop(p: covariates)
        if not isfinite(mean[j]):
            raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")


def aft_constant_column(std: List[Float64], p: Int, who: String, what: String) raises:
    """A constant column beside an intercept is refused, on either column of the library."""
    for j in range(p):  # small-loop(p: covariates)
        if not (std[j] > 0.0):
            raise Error("ValueError: " + who + ": column " + String(j) + " of " + what + " is constant; remove it (the "
                        + "intercept is fitted separately)")


def _aft_design(x: F64P, n: Int, p: Int, centred: Bool, who: String, what: String, mut mean: List[Float64],
                mut std: List[Float64]) raises -> List[Float64]:
    """One parameter's covariates standardized: their moments into `mean` and `std` (max(p, 1) words each), centred
    beside an intercept, else scaled only (survx/aft_body.mojo `aft_uncentred_body`)."""
    if p > 0:
        var moments = column_moments(x, n, p)
        mean = moments[0].copy()
        std = moments[1].copy()
        if centred:
            aft_constant_column(std, p, who, what)
        else:
            for j in range(p):  # small-loop(p: covariates)
                aft_uncentred_body(j, words_of(mean), words_of(std))
    return aft_standardize(x, n, p, mean, std)


def aft_prepare(x: F64P, n: Int, lay: AftLayout, xa: F64P, t: F64P, wt: F64P, who: String) raises -> AftPrepared:
    """The moments (a constant column refused beside an intercept), the standardized covariates of both parameters, the
    log times and the start."""
    var mean = List[Float64](length=max(lay.p, 1), fill=0.0)
    var std = List[Float64](length=max(lay.p, 1), fill=1.0)
    var z = _aft_design(x, n, lay.p, lay.ic == 1, who, "X", mean, std)
    var amean = List[Float64](length=max(lay.q, 1), fill=0.0)
    var astd = List[Float64](length=max(lay.q, 1), fill=1.0)
    var za = _aft_design(xa, n, lay.q, lay.sc == 1, who, "ancillary", amean, astd)
    var y = aft_log_times(t, n)
    var start = aft_start(y, wt, n, lay.ic == 1)
    return AftPrepared(mean^, std^, z^, y^, start[0], start[1], start[2], aft_timeline(t, n), lay, amean^, astd^, za^)


def aft_fit(kind: Int, x: F64P, n: Int, p: Int, t: F64P, d: F64P, wt: F64P, penalizer: Float64, precision: Float64,
            r_precision: Float64, max_steps: Int, who: String, init_addr: Int = 0, xa_addr: Int = 0, q: Int = 0,
            intercept: Bool = True) raises -> AftFit:
    """Fit the model `kind` to n subjects on the host column (module docstring). `init_addr` (fast-kernels2): the
    address of the P start words (`aft_state_init`), 0 for the pinned start. `xa_addr`, `q`: the ancillary parameter's
    n x q covariates; `intercept`: fit_intercept."""
    var lay = aft_layout(kind, p, q, intercept)
    var prep = aft_prepare(x, n, lay, F64P(unsafe_from_address=xa_addr) if q > 0 else x, t, wt, who)
    # the prepared rows move into the steps (swapped with empty lists: AGENTS.md part 6), never copied
    var z = List[Float64]()
    var za = List[Float64]()
    var y = List[Float64]()
    swap(z, prep.z)
    swap(za, prep.za)
    swap(y, prep.y)
    var steps = AftSteps(kind, n, lay, z^, za^, y^, d, wt, mul(penalizer, prep.total))
    var fit = aft_newton_host(steps, prep, kind, n, p, precision, r_precision, max_steps, who, init_addr)
    _ = steps^
    return fit^


def aft_state_init(prep: AftPrepared, kind: Int, p: Int, penalty: Float64, precision: Float64,
                   r_precision: Float64, width: Int, init_addr: Int = 0) -> List[UInt64]:
    """The Newton state's first words (survx/aft_newton.mojo THE STATE): the start (slopes 0, the intercept at the
    weighted mean log duration, s at the log weighted standard deviation), the penalty and the tolerances.
    fast-kernels2 (2026-12-07): `init_addr` != 0 is a fit's initial_point, the P start words in the state's
    own order (`AftLayout`: the p standardized slopes, the intercept, then s), taken in place of the pinned start. One
    compare per fit."""
    var lay = prep.lay
    var big_p = lay.total
    var state = List[UInt64](length=ns_len(big_p, width), fill=UInt64(0))
    state[NS_PEN] = bitcast[DType.uint64](penalty)
    state[NS_PREC] = bitcast[DType.uint64](precision)
    state[NS_RPREC] = bitcast[DType.uint64](r_precision)
    # an ancillary parameter without covariates is its intercept alone, which the penalty takes (module docstring THE FIT)
    state[NS_Q] = UInt64(lay.q if lay.q > 0 else lay.sc)
    state[NS_LOC] = UInt64(lay.loc)
    if init_addr != 0:
        var start = F64P(unsafe_from_address=init_addr)
        for k in range(big_p):  # small-loop(P: the start's parameters, once per fit)
            state[ns_b(big_p) + k] = bitcast[DType.uint64](start[unsafe_offset=k])
        return state^
    if lay.ic == 1:
        state[ns_b(big_p) + p] = bitcast[DType.uint64](prep.ybar)
    if lay.sc == 1:
        state[ns_b(big_p) + big_p - 1] = bitcast[DType.uint64](prep.s0)
    return state^


def aft_newton_host(mut steps: AftSteps, prep: AftPrepared, kind: Int, n: Int, p: Int, precision: Float64,
                    r_precision: Float64, max_steps: Int, who: String, init_addr: Int = 0) raises -> AftFit:
    """The pinned Newton schedule on the host column: survx/aft_newton.mojo's bodies on host memory, the rows and
    sums of `AftSteps`; the device column runs the same bodies in kernels (survx/survx_device.mojo)."""
    var big_p = prep.lay.total
    var state = aft_state_init(prep, kind, p, steps.penalty, precision, r_precision, steps.width, init_addr)
    var ns = wp(Int(state.unsafe_ptr()))
    steps.sums(ns, ns_b(big_p))
    aft_start_body(ns, p, big_p)
    aft_state_errors(Int(state[NS_FLAG]), who)
    var it = 0
    while True:  # driver-loop: over Newton iterations
        if Int(state[NS_FLAG]) != AFT_RUNNING or it >= max_steps:
            break
        it += 1
        aft_direction_body(ns, big_p)
        if Int(state[NS_FLAG]) != AFT_RUNNING:
            break
        for _ in range(31):  # driver-loop: over the line search's pinned halvings
            aft_candidate_body(ns, big_p)
            steps.sums(ns, ns_cb(big_p))
            aft_accept_body(ns, p, big_p)
            if Int(state[NS_ACC]) == 1 or Int(state[NS_FLAG]) != AFT_RUNNING:
                break
    var flag = Int(state[NS_FLAG])
    aft_state_errors(flag, who)
    return aft_finish(prep, kind, p, state, it, flag == AFT_CONVERGED, who)


def aft_finish(prep: AftPrepared, kind: Int, p: Int, state: List[UInt64], it: Int, converged: Bool,
               who: String) raises -> AftFit:
    """The variance at the returned parameters, then the published parameters and their variance (module docstring
    THE VARIANCE): the P x P finish after the last iteration, the same host step for both columns (the device
    column hands back its final state)."""
    var fit = AftFit()
    var lay = prep.lay
    var big_p = lay.total
    var mean = prep.mean.copy()
    var std = prep.std.copy()
    var b = List[Float64](length=big_p, fill=0.0)
    var step = CoxStep(big_p)
    for k in range(big_p):  # small-loop(P: parameters)
        b[k] = bitcast[DType.float64](state[ns_b(big_p) + k])
        step.grad[k] = bitcast[DType.float64](state[ns_grad(big_p) + k])
    for q in range(big_p * big_p):  # small-loop(P x P)
        step.hess[q] = bitcast[DType.float64](state[ns_hess(big_p) + q])
    step.loglik = bitcast[DType.float64](state[NS_LL])
    # the variance at the returned parameters, then the published parameters and their variance
    var neg = _neg(step.hess, big_p)
    var vb = List[Float64]()
    try:
        vb = chol_inverse64(cholesky(neg, big_p), big_p)
    except:
        raise Error("ValueError: " + who + ": the Hessian at the fitted parameters is not negative definite; the "
                    + "standard errors are undefined (the covariates may be collinear): try a penalizer")
    var sign = aft_ancillary_sign(kind)
    var jac = List[Float64](length=big_p * big_p, fill=0.0)
    for j in range(p):  # small-loop(p: the slopes' rows of the Jacobian)
        jac[j * big_p + j] = 1.0 / std[j]
        if lay.ic == 1:
            jac[p * big_p + j] = -(mean[j] / std[j])
    if lay.ic == 1:
        jac[p * big_p + p] = 1.0
    for k in range(lay.q):  # small-loop(q: the ancillary slopes' rows, published with the ancillary parameter's sign)
        var at = lay.loc + k
        jac[at * big_p + at] = mul(sign, 1.0 / prep.astd[k])
        if lay.sc == 1:
            jac[(big_p - 1) * big_p + at] = -mul(sign, prep.amean[k] / prep.astd[k])
    if lay.sc == 1:
        jac[(big_p - 1) * big_p + big_p - 1] = sign
    fit.params = List[Float64](length=big_p, fill=0.0)
    for j in range(p):  # small-loop(p: slopes)
        fit.params[j] = b[j] / std[j]
    var icpt = b[p] if lay.ic == 1 else 0.0
    for j in range(p):  # small-loop(p: the intercept's centring, j ascending)
        icpt = icpt - mul(b[j], mean[j] / std[j])
    if lay.ic == 1:
        fit.params[p] = icpt
    var log_scale = b[big_p - 1] if lay.sc == 1 else 0.0
    for k in range(lay.q):  # small-loop(q: the ancillary slopes, and their intercept's centring, ascending)
        var g = b[lay.loc + k]
        fit.params[lay.loc + k] = mul(sign, g / prep.astd[k])
        log_scale = log_scale - mul(g, prep.amean[k] / prep.astd[k])
    if lay.sc == 1:
        fit.params[big_p - 1] = mul(sign, log_scale)
        fit.log_scale = log_scale
    var tmp = List[Float64](length=big_p * big_p, fill=0.0)
    for r in range(big_p):  # small-loop(P x P x P: A Vb)
        for c in range(big_p):
            var acc = 0.0
            for k in range(big_p):
                acc += mul(jac[r * big_p + k], vb[k * big_p + c])
            tmp[r * big_p + c] = acc
    fit.variance = List[Float64](length=big_p * big_p, fill=0.0)
    for r in range(big_p):  # small-loop(P x P x P: (A Vb) A^T)
        for c in range(big_p):
            var acc = 0.0
            for k in range(big_p):
                acc += mul(tmp[r * big_p + k], jac[c * big_p + k])
            fit.variance[r * big_p + c] = acc
    fit.grad = step.grad.copy()
    fit.loglik = step.loglik
    fit.iterations = it
    fit.converged = converged
    fit.mean = mean^
    fit.std = std^
    fit.timeline = prep.timeline.copy()
    return fit^




@always_inline
def aft_quantile_eps(kind: Int, q: Float64) -> Float64:
    """The eps with S_eps(eps) = q, 0 < q < 1 (the survival probability q is reached at exp(eta + sigma eps))."""
    if kind == AFT_LOGNORMAL:
        return normal_quantile(1.0 - q)
    if kind == AFT_LOGLOGISTIC:
        return logd((1.0 - q) / q)
    return logd(-logd(q))


# ================================================================ the fit request of the GPU image


def aft_who(kind: Int) -> String:
    """The public class of a model kind (the words of a refusal)."""
    if kind == AFT_WEIBULL:
        return "WeibullAFTFitter"
    if kind == AFT_EXPONENTIAL:
        return "ExponentialAFTFitter"
    if kind == AFT_LOGNORMAL:
        return "LogNormalAFTFitter"
    return "LogLogisticAFTFitter"


#: The request words of an AFT fit run by the survx GPU image (`x_survx_native_api_v1`; survx/survx_device.mojo
#: `aft_fit_device_run`): the door (bindings/survx_aft_door.mojo) writes them and owns every buffer they name for the
#: call; the image fits on its device and publishes into the output buffers (`aft_publish`), which the door reads
#: back (`aft_read_back`) and PACKs as it does a host fit.
comptime RUN_AFT_FIT = 5
comptime FW_OP = 0
comptime FW_KIND = 1
comptime FW_N = 2
comptime FW_P = 3
comptime FW_X = 4
comptime FW_T = 5
comptime FW_D = 6
comptime FW_WT = 7
comptime FW_PEN = 8  # a binary64 word
comptime FW_PREC = 9  # a binary64 word
comptime FW_RPREC = 10  # a binary64 word
comptime FW_MAXSTEPS = 11
comptime FW_PARAMS = 12  # out: P words
comptime FW_VAR = 13  # out: P x P
comptime FW_GRAD = 14  # out: P
comptime FW_MEAN = 15  # out: max(p, 1)
comptime FW_STD = 16  # out: max(p, 1)
comptime FW_TIMELINE = 17  # out: max(n, 1)
comptime FW_SCALARS = 18  # out: log scale, loglik, iterations, converged, timeline count
comptime FW_INIT = 19  # in: the start's P binary64 words (fast-kernels2: initial_point), or 0 for the pinned start
comptime FW_XA = 20  # in: the ancillary parameter's covariates, n x q (0: none)
comptime FW_Q = 21
comptime FW_IC = 22  # fit_intercept, 1 or 0
comptime FW_LEN = 23
comptime AFT_SCALARS = 5


def aft_publish(fit: AftFit, r: MutPointer[Int, MutAnyOrigin], big_p: Int, p: Int):
    """Write a fit into the request's output buffers (the GPU image's side)."""
    var po = F64P(unsafe_from_address=r[unsafe_offset=FW_PARAMS])
    var vo = F64P(unsafe_from_address=r[unsafe_offset=FW_VAR])
    var go = F64P(unsafe_from_address=r[unsafe_offset=FW_GRAD])
    for j in range(big_p):  # small-loop(P: parameters)
        po[unsafe_offset=j] = fit.params[j]
        go[unsafe_offset=j] = fit.grad[j]
    for q in range(big_p * big_p):  # small-loop(P x P)
        vo[unsafe_offset=q] = fit.variance[q]
    var mo = F64P(unsafe_from_address=r[unsafe_offset=FW_MEAN])
    var so = F64P(unsafe_from_address=r[unsafe_offset=FW_STD])
    for j in range(p):  # small-loop(p: covariates)
        mo[unsafe_offset=j] = fit.mean[j]
        so[unsafe_offset=j] = fit.std[j]
    var to = F64P(unsafe_from_address=r[unsafe_offset=FW_TIMELINE])
    var nt = len(fit.timeline)
    for c in range(nt):  # driver-loop: over the unique durations, one copy of the fit's timeline into the door's buffer
        to[unsafe_offset=c] = fit.timeline[c]
    var sc = F64P(unsafe_from_address=r[unsafe_offset=FW_SCALARS])
    sc[unsafe_offset=0] = fit.log_scale
    sc[unsafe_offset=1] = fit.loglik
    sc[unsafe_offset=2] = Float64(fit.iterations)
    sc[unsafe_offset=3] = 1.0 if fit.converged else 0.0
    sc[unsafe_offset=4] = Float64(nt)


def aft_read_back(params: List[Float64], variance: List[Float64], grad: List[Float64], mean: List[Float64],
                  std: List[Float64], timeline: List[Float64], scalars: List[Float64], big_p: Int, p: Int) -> AftFit:
    """The fit the GPU image published (the door's side): the same fields `aft_fit` returns."""
    var fit = AftFit()
    fit.params = List[Float64](length=big_p, fill=0.0)
    fit.grad = List[Float64](length=big_p, fill=0.0)
    for j in range(big_p):  # small-loop(P: parameters)
        fit.params[j] = params[j]
        fit.grad[j] = grad[j]
    fit.variance = List[Float64](length=big_p * big_p, fill=0.0)
    for q in range(big_p * big_p):  # small-loop(P x P)
        fit.variance[q] = variance[q]
    fit.mean = List[Float64](length=max(p, 1), fill=0.0)
    fit.std = List[Float64](length=max(p, 1), fill=1.0)
    for j in range(p):  # small-loop(p: covariates)
        fit.mean[j] = mean[j]
        fit.std[j] = std[j]
    var nt = Int(scalars[4])
    fit.timeline = List[Float64](length=nt, fill=0.0)
    for c in range(nt):  # driver-loop: over the unique durations, one copy into the fit
        fit.timeline[c] = timeline[c]
    fit.log_scale = scalars[0]
    fit.loglik = scalars[1]
    fit.iterations = Int(scalars[2])
    fit.converged = scalars[3] != 0.0
    return fit^
