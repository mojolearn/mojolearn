# SPDX-License-Identifier: Apache-2.0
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

THE FIT. Covariates are centred and divided by their standard deviation (ddof 1, survival/cox.mojo
`column_moments`, the fixed fold) once per fit; a constant column is refused. The parameters, in order: the p
standardized slopes, the intercept, then s (absent for the exponential). START (pinned): slopes 0, the intercept the
weighted mean of y, s = log of the weighted standard deviation of y (0 when that is 0). The log-likelihood, gradient
and packed Hessian are per-row terms (`aft_row_body`) summed over the rows by survival/scan.mojo
`fixed_column_sums` (chunks of SURV_CHUNK rows, a constant; the words do not depend on the core count). The L2
penalty (lifelines' `penalizer` on the mean log-likelihood, so penalizer * sum of weights here) applies to the
standardized slopes only: ll -= c / 2 sum beta_j^2.
NEWTON (pinned schedule; the p x p work is the documented host step):
  1. delta solves (-H + mu I) delta = grad by Cholesky (survival/cox.mojo `cholesky`, `chol_solve`), with mu = 0,
     then mu = 1e-8 m, 1e-7 m, ... (twenty tries, m the largest |H_jj|, 1 if 0) while -H + mu I is not positive
     definite; no factor found stops the fit with a refusal.
  2. STOP, converged, when |delta| < precision or grad . delta / 2 < precision (the step is at the returned
     parameters, so the variance is the Hessian there).
  3. STOP, not converged, after max_steps iterations.
  4. LINE SEARCH: the step t delta with t = 1, 1/2, 1/4, ... (31 tries) is taken at the first t whose log-likelihood
     is finite and at least the current one (a tie is accepted); none found stops, not converged.
  5. STOP, converged, when |ll_new - ll| / |ll| < r_precision (|ll_new - ll| when ll is 0); else repeat.
Defaults: precision 1e-7, r_precision 1e-9, max_steps 500 (survival's CoxPHFitter's).
THE VARIANCE: (-H)^-1 at the returned parameters (penalized), carried to the published parameters by their Jacobian:
beta_j = b_j / std_j, intercept = b_0 - sum_j b_j mean_j / std_j (j ascending), the ancillary coefficient = +-s;
V = A Vb A^T, the products in ascending index order.

PARALLEL PLAN. Every n-sized pass (standardizing, log times, the per-row terms, the starting sums, the predictions)
splits the rows across the host cores, one row per unit of a task's chunk; the sums are the fixed chunk tree. The
Newton driver, its line search and the p x p solves are the sequential host step, as in the Cox model. The models
run on the host cores in float64 (the plan's "where it runs today" is CPU; the per-row Hessian of a small p is not a
GPU-shaped kernel, and the device route would need the survival family's binary64 word form). MEMORY: the work matrix
holds n x (1 + P + P(P + 1) / 2) words, P = p + 2. No module state.
"""
from std.math import sqrt, inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.tails64 import normal_sf2, log1p64, log_gamma
from survival.common import F64P, WP, mul, logd, expd, tasks_for, sort_ids, segments, normal_quantile
from survival.scan import fixed_column_sums
from survival.w64 import wp
from survival.cox import CoxStep, cox_step_from_sums, tri_count, tri_index, column_moments, cholesky, chol_solve
from survival.cox import chol_inverse

comptime AFT_WEIBULL = 0
comptime AFT_EXPONENTIAL = 1
comptime AFT_LOGNORMAL = 2
comptime AFT_LOGLOGISTIC = 3

#: the reads of `aft_predict_body`
comptime AFT_SURVIVAL = 0
comptime AFT_CUMULATIVE_HAZARD = 1
comptime AFT_PERCENTILE = 2
comptime AFT_EXPECTATION = 3

comptime _INV_SQRT_2PI = 0.3989422804014327
comptime _HALF_LOG_2PI = 0.9189385332046728
#: the log-normal tail's switch to the asymptotic series (module docstring PINNED)
comptime AFT_TAIL_SWITCH = 30.0


@always_inline
def aft_has_scale(kind: Int) -> Bool:
    return kind != AFT_EXPONENTIAL


@always_inline
def aft_param_count(kind: Int, p: Int) -> Int:
    return p + 2 if aft_has_scale(kind) else p + 1


@always_inline
def aft_ancillary_sign(kind: Int) -> Float64:
    """The published ancillary coefficient is sign * s: log rho = -s (Weibull), log beta = -s (log-logistic),
    log sigma = s (log-normal)."""
    return 1.0 if kind == AFT_LOGNORMAL else -1.0


@always_inline
def softplus(w: Float64) -> Float64:
    """log(1 + e^w), stable."""
    if w > 0.0:
        return w + log1p64(expd(-w))
    return log1p64(expd(w))


@always_inline
def sigmoid(w: Float64) -> Float64:
    """1 / (1 + e^-w), stable."""
    if w >= 0.0:
        return 1.0 / (1.0 + expd(-w))
    var e = expd(w)
    return e / (1.0 + e)


@always_inline
def _mills_series(w: Float64) -> Float64:
    """(1 - 1/w^2 + 3/w^4 - 15/w^6 + 105/w^8), w > AFT_TAIL_SWITCH (module docstring PINNED), Horner in 1/w^2."""
    var r = 1.0 / mul(w, w)
    var acc = 105.0
    acc = mul(acc, r) - 15.0
    acc = mul(acc, r) + 3.0
    acc = mul(acc, r) - 1.0
    acc = mul(acc, r) + 1.0
    return acc


@always_inline
def log_q(w: Float64) -> Float64:
    """log Q(w), Q(w) = P(N(0, 1) > w)."""
    if w > AFT_TAIL_SWITCH:
        return -mul(0.5, mul(w, w)) - _HALF_LOG_2PI + logd(_mills_series(w)) - logd(w)
    if w >= 0.0:
        return logd(mul(0.5, normal_sf2(w)))
    return log1p64(-mul(0.5, normal_sf2(-w)))


@always_inline
def mills(w: Float64) -> Float64:
    """phi(w) / Q(w), the inverse Mills ratio."""
    if w > AFT_TAIL_SWITCH:
        return w / _mills_series(w)
    var q = mul(0.5, normal_sf2(w)) if w >= 0.0 else 1.0 - mul(0.5, normal_sf2(-w))
    return mul(_INV_SQRT_2PI, expd(-mul(0.5, mul(w, w)))) / q


@always_inline
def aft_g(kind: Int, w: Float64, event: Bool) -> Tuple[Float64, Float64, Float64]:
    """g, g', g'' of the module docstring THE DERIVATIVES."""
    if kind == AFT_LOGNORMAL:
        if event:
            return (-mul(0.5, mul(w, w)) - _HALF_LOG_2PI, -w, -1.0)
        var lam = mills(w)
        return (log_q(w), -lam, -mul(lam, lam - w))
    if kind == AFT_LOGLOGISTIC:
        var pr = sigmoid(w)
        var sp = softplus(w)
        var pq = mul(pr, 1.0 - pr)
        if event:
            return (w - mul(2.0, sp), 1.0 - mul(2.0, pr), -mul(2.0, pq))
        return (-sp, -pr, -pq)
    var ew = expd(w)
    if event:
        return (w - ew, 1.0 - ew, -ew)
    return (-ew, -ew, -ew)


@always_inline
def aft_width(big_p: Int) -> Int:
    """Words of a work row: loglik, the gradient (P), the packed Hessian (P(P + 1) / 2)."""
    return 1 + big_p + tri_count(big_p)


@always_inline
def aft_row_body(i: Int, kind: Int, z: F64P, p: Int, y: F64P, d: F64P, wt: F64P, b: F64P, big_p: Int, width: Int,
                 dst: F64P):
    """Row i's weighted log-likelihood, gradient and packed Hessian terms (module docstring) at the standardized
    parameters b (slopes, intercept, s)."""
    var has_scale = aft_has_scale(kind)
    var eta = b[p]
    for j in range(p):  # covariates, ascending
        eta += mul(z[i * p + j], b[j])
    var s = b[p + 1] if has_scale else 0.0
    var inv = expd(-s) if has_scale else 1.0
    var w = mul(y[i] - eta, inv)
    var ev = d[i] != 0.0
    var g = aft_g(kind, w, ev)
    var g1 = g[1]
    var g2 = g[2]
    var wi = wt[i]
    var row = dst + i * width
    var ll = g[0]
    if ev:
        ll = ll - (s + y[i])
    row[0] = mul(wi, ll)
    var gl = mul(-g1, inv)
    for j in range(p):  # covariates, ascending
        row[1 + j] = mul(wi, mul(gl, z[i * p + j]))
    row[1 + p] = mul(wi, gl)
    var mix = mul(g2, w) + g1
    if has_scale:
        row[2 + p] = mul(wi, -mul(g1, w) - (1.0 if ev else 0.0))
    var base = 1 + big_p
    var hb = mul(g2, mul(inv, inv))
    var hs = mul(inv, mix)
    for k in range(p + 1):  # location parameters, ascending (the intercept last, x = 1)
        var xk = z[i * p + k] if k < p else 1.0
        for l in range(k, p + 1):
            var xl = z[i * p + l] if l < p else 1.0
            row[base + tri_index(big_p, k, l)] = mul(wi, mul(hb, mul(xk, xl)))
        if has_scale:
            row[base + tri_index(big_p, k, p + 1)] = mul(wi, mul(hs, xk))
    if has_scale:
        row[base + tri_index(big_p, p + 1, p + 1)] = mul(wi, mul(w, mix))


struct AftSteps(Movable):
    """The prepared data of one fit and its work words, allocated once per fit."""
    var kind: Int
    var n: Int
    var p: Int
    var big_p: Int
    var width: Int
    var z: List[Float64]
    var y: List[Float64]
    var d: F64P
    var wt: F64P
    var rows: List[Float64]
    var sums: List[Float64]
    var penalty: Float64

    def __init__(out self, kind: Int, n: Int, p: Int, var z: List[Float64], var y: List[Float64], d: F64P, wt: F64P,
                 penalty: Float64):
        self.kind = kind
        self.n = n
        self.p = p
        self.big_p = aft_param_count(kind, p)
        self.width = aft_width(self.big_p)
        self.z = z^
        self.y = y^
        self.d = d
        self.wt = wt
        self.rows = List[Float64](length=max(n, 1) * self.width, fill=0.0)
        self.sums = List[Float64](length=self.width, fill=0.0)
        self.penalty = penalty

    def evaluate(mut self, b: List[Float64]) -> CoxStep:
        """The penalized log-likelihood, gradient and Hessian at b (module docstring THE FIT)."""
        var n = self.n
        var p = self.p
        var big_p = self.big_p
        var width = self.width
        var kind = self.kind
        var zp = F64P(unsafe_from_address=Int(self.z.unsafe_ptr()))
        var yp = F64P(unsafe_from_address=Int(self.y.unsafe_ptr()))
        var dp = self.d
        var wtp = self.wt
        var bp = F64P(unsafe_from_address=Int(b.unsafe_ptr()))
        var rp = F64P(unsafe_from_address=Int(self.rows.unsafe_ptr()))
        var units = tasks_for(n, n * width)
        var chunk = host_predict_chunk(n, units)

        def rows(unit: Int) {imm chunk, imm n, imm kind, imm zp, imm p, imm yp, imm dp, imm wtp, imm bp, imm big_p,
                             imm width, imm rp}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                aft_row_body(i, kind, zp, p, yp, dp, wtp, bp, big_p, width, rp)

        host_parallelize(rows, units)
        var sp = F64P(unsafe_from_address=Int(self.sums.unsafe_ptr()))
        fixed_column_sums(rp, n, width, sp)
        var step = cox_step_from_sums(wp(Int(self.sums.unsafe_ptr())), big_p)
        var c = self.penalty
        if c != 0.0:
            for j in range(p):  # small-loop(p: the standardized slopes, the only penalized parameters)
                step.loglik -= mul(mul(0.5, c), mul(b[j], b[j]))
                step.grad[j] -= mul(c, b[j])
                step.hess[j * big_p + j] -= c
        return step^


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


def aft_direction(hess: List[Float64], grad: List[Float64], big_p: Int, who: String) raises -> List[Float64]:
    """The Newton direction with the pinned damping of the module docstring (step 1)."""
    var neg = _neg(hess, big_p)
    try:
        return chol_solve(cholesky(neg, big_p), grad, big_p)
    except:
        pass
    var m = 0.0
    for j in range(big_p):  # small-loop(P: the diagonal)
        m = max(m, abs(neg[j * big_p + j]))
    if not (m > 0.0):
        m = 1.0
    var mu = mul(m, 1.0e-8)
    for _ in range(20):  # small-loop(the twenty pinned damping tries)
        var damped = neg.copy()
        for j in range(big_p):  # small-loop(P: the diagonal)
            damped[j * big_p + j] = neg[j * big_p + j] + mu
        try:
            return chol_solve(cholesky(damped, big_p), grad, big_p)
        except:
            pass
        mu = mul(mu, 10.0)
    raise Error("ValueError: " + who + ": the Hessian of the log-likelihood could not be made negative definite "
                + "(convergence halted); the covariates may be collinear or separate the events: try a penalizer")


def aft_standardize(x: F64P, n: Int, p: Int, mean: List[Float64], std: List[Float64]) -> List[Float64]:
    """(x - mean) / std, n x p, one row per task unit."""
    var z = List[Float64](length=max(n * p, 1), fill=0.0)
    if p == 0:
        return z^
    var zp = F64P(unsafe_from_address=Int(z.unsafe_ptr()))
    var mp = F64P(unsafe_from_address=Int(mean.unsafe_ptr()))
    var sp = F64P(unsafe_from_address=Int(std.unsafe_ptr()))
    var units = tasks_for(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm p, imm x, imm mp, imm sp, imm zp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for j in range(p):  # covariates
                zp[i * p + j] = (x[i * p + j] - mp[j]) / sp[j]

    host_parallelize(body, units)
    return z^


def aft_log_times(t: F64P, n: Int) -> List[Float64]:
    """log t of every duration (each positive: the door refuses others), one row per task unit."""
    var y = List[Float64](length=max(n, 1), fill=0.0)
    var yp = F64P(unsafe_from_address=Int(y.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm t, imm yp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            yp[i] = logd(t[i])

    host_parallelize(body, units)
    return y^


def aft_start(y: List[Float64], wt: F64P, n: Int) -> Tuple[Float64, Float64, Float64]:
    """The weighted mean of y, the log of its weighted standard deviation (0 when that is 0) and the weight total:
    the pinned starting point (module docstring THE FIT), two fixed-order column sums."""
    var work = List[Float64](length=max(n, 1) * 2, fill=0.0)
    var wkp = F64P(unsafe_from_address=Int(work.unsafe_ptr()))
    var yp = F64P(unsafe_from_address=Int(y.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def first(unit: Int) {imm chunk, imm n, imm yp, imm wt, imm wkp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            wkp[2 * i] = mul(wt[i], yp[i])
            wkp[2 * i + 1] = wt[i]

    host_parallelize(first, units)
    var sums = List[Float64](length=2, fill=0.0)
    fixed_column_sums(wkp, n, 2, F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
    var total = sums[1]
    var ybar = sums[0] / total

    def second(unit: Int) {imm chunk, imm n, imm yp, imm wt, imm wkp, imm ybar}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var dv = yp[i] - ybar
            wkp[i] = mul(wt[i], mul(dv, dv))

    host_parallelize(second, units)
    var spread = List[Float64](length=1, fill=0.0)
    fixed_column_sums(wkp, n, 1, F64P(unsafe_from_address=Int(spread.unsafe_ptr())))
    var var_y = spread[0] / total
    var s0 = mul(0.5, logd(var_y)) if var_y > 0.0 else 0.0
    _ = len(work)
    return (ybar, s0, total)


def aft_timeline(t: F64P, n: Int) -> List[Float64]:
    """The unique durations, ascending (the default times of the curve reads)."""
    var ids = sort_ids(t, n)
    var starts = segments(t, ids)
    var count = len(starts) - 1
    var out = List[Float64](length=max(count, 1), fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var ip = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var sp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def body(unit: Int) {imm chunk, imm count, imm t, imm ip, imm sp, imm op}:
        for s in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's unique durations
            op[s] = t[ip[sp[s]]]

    host_parallelize(body, units)
    _ = len(ids)
    _ = len(starts)
    if count < 1:
        return List[Float64]()
    return out^


def aft_fit(kind: Int, x: F64P, n: Int, p: Int, t: F64P, d: F64P, wt: F64P, penalizer: Float64, precision: Float64,
            r_precision: Float64, max_steps: Int, who: String) raises -> AftFit:
    """Fit the model `kind` to n subjects (module docstring)."""
    var fit = AftFit()
    var big_p = aft_param_count(kind, p)
    var mean = List[Float64](length=max(p, 1), fill=0.0)
    var std = List[Float64](length=max(p, 1), fill=1.0)
    if p > 0:
        var moments = column_moments(x, n, p)
        mean = moments[0].copy()
        std = moments[1].copy()
        for j in range(p):  # small-loop(p: covariates)
            if not (std[j] > 0.0):
                raise Error("ValueError: " + who + ": column " + String(j) + " of X is constant; remove it (the "
                            + "intercept is fitted separately)")
    var z = aft_standardize(x, n, p, mean, std)
    var y = aft_log_times(t, n)
    var start = aft_start(y, wt, n)
    var steps = AftSteps(kind, n, p, z^, y^, d, wt, mul(penalizer, start[2]))
    var b = List[Float64](length=big_p, fill=0.0)
    b[p] = start[0]
    if aft_has_scale(kind):
        b[p + 1] = start[1]
    var step = steps.evaluate(b)
    if not (abs(step.loglik) < 1.0e308):
        raise Error("ValueError: " + who + ": the log-likelihood is not finite at the starting point")
    var it = 0
    var converged = False
    while True:  # driver-loop: over Newton iterations
        if it >= max_steps:
            break
        it += 1
        var delta = aft_direction(step.hess, step.grad, big_p, who)
        var norm2 = 0.0
        var decrement = 0.0
        for k in range(big_p):  # small-loop(P: parameters)
            norm2 += mul(delta[k], delta[k])
            decrement += mul(step.grad[k], delta[k])
        decrement = mul(0.5, decrement)
        if sqrt(norm2) < precision or decrement < precision:
            converged = True
            break
        var t_step = 1.0
        var accepted = False
        var cand_b = b.copy()
        var cand = CoxStep(big_p)
        for _ in range(31):  # small-loop(the 31 pinned halvings of the line search)
            for k in range(big_p):  # small-loop(P: parameters)
                cand_b[k] = b[k] + mul(t_step, delta[k])
            cand = steps.evaluate(cand_b)
            if abs(cand.loglik) < 1.0e308 and cand.loglik >= step.loglik:
                accepted = True
                break
            t_step = mul(t_step, 0.5)
        if not accepted:
            break
        var change = abs(cand.loglik - step.loglik)
        var rel = change / abs(step.loglik) if step.loglik != 0.0 else change
        b = cand_b^
        step = cand^
        if rel < r_precision:
            converged = True
            break
    # the variance at the returned parameters, then the published parameters and their variance
    var neg = _neg(step.hess, big_p)
    var vb = List[Float64]()
    try:
        vb = chol_inverse(cholesky(neg, big_p), big_p)
    except:
        raise Error("ValueError: " + who + ": the Hessian at the fitted parameters is not negative definite; the "
                    + "standard errors are undefined (the covariates may be collinear): try a penalizer")
    var sign = aft_ancillary_sign(kind)
    var jac = List[Float64](length=big_p * big_p, fill=0.0)
    for j in range(p):  # small-loop(p: the slopes' rows of the Jacobian)
        jac[j * big_p + j] = 1.0 / std[j]
        jac[p * big_p + j] = -(mean[j] / std[j])
    jac[p * big_p + p] = 1.0
    if aft_has_scale(kind):
        jac[(p + 1) * big_p + p + 1] = sign
    fit.params = List[Float64](length=big_p, fill=0.0)
    for j in range(p):  # small-loop(p: slopes)
        fit.params[j] = b[j] / std[j]
    var icpt = b[p]
    for j in range(p):  # small-loop(p: the intercept's centring, j ascending)
        icpt = icpt - mul(b[j], mean[j] / std[j])
    fit.params[p] = icpt
    if aft_has_scale(kind):
        fit.params[p + 1] = mul(sign, b[p + 1])
        fit.log_scale = b[p + 1]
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
    fit.timeline = aft_timeline(t, n)
    _ = steps^
    return fit^


@always_inline
def aft_quantile_eps(kind: Int, q: Float64) -> Float64:
    """The eps with S_eps(eps) = q, 0 < q < 1 (the survival probability q is reached at exp(eta + sigma eps))."""
    if kind == AFT_LOGNORMAL:
        return normal_quantile(1.0 - q)
    if kind == AFT_LOGLOGISTIC:
        return logd((1.0 - q) / q)
    return logd(-logd(q))


@always_inline
def aft_expectation(kind: Int, eta: Float64, log_scale: Float64) -> Float64:
    """E[T] for a subject with location eta: Weibull exp(eta) Gamma(1 + sigma); exponential exp(eta); log-normal
    exp(eta + sigma^2 / 2); log-logistic exp(eta) Gamma(1 + sigma) Gamma(1 - sigma) for sigma < 1, else inf."""
    if kind == AFT_EXPONENTIAL:
        return expd(eta)
    var sigma = expd(log_scale)
    if kind == AFT_LOGNORMAL:
        return expd(eta + mul(0.5, mul(sigma, sigma)))
    if kind == AFT_LOGLOGISTIC:
        if not (sigma < 1.0):
            return inf[DType.float64]()
        return expd(eta + log_gamma(1.0 + sigma) + log_gamma(1.0 - sigma))
    return expd(eta + log_gamma(1.0 + sigma))


@always_inline
def aft_predict_body(i: Int, kind: Int, read: Int, eps: Float64, x: F64P, p: Int, params: F64P, log_scale: Float64,
                     times: F64P, nt: Int, dst: F64P, m: Int):
    """Row i of a prediction: eta = intercept + x . beta in the published units (j ascending); then the survival
    function or cumulative hazard at the nt times (dst[c * m + i], lifelines' layout: one row per time), the time
    exp(eta + sigma eps) of a percentile, or the expectation."""
    var eta = params[p]
    for j in range(p):  # covariates, ascending
        eta += mul(x[i * p + j], params[j])
    var sigma = expd(log_scale)
    if read == AFT_PERCENTILE:
        dst[i] = expd(eta + mul(sigma, eps))
        return
    if read == AFT_EXPECTATION:
        dst[i] = aft_expectation(kind, eta, log_scale)
        return
    var inv = expd(-log_scale)
    for c in range(nt):  # the evaluation times
        var tc = times[c]
        var surv = 1.0
        var cum = 0.0
        if tc > 0.0:
            var w = mul(logd(tc) - eta, inv)
            if kind == AFT_LOGNORMAL:
                var lq = log_q(w)
                surv = expd(lq)
                cum = -lq
            elif kind == AFT_LOGLOGISTIC:
                cum = softplus(w)
                surv = expd(-cum)
            else:
                cum = expd(w)
                surv = expd(-cum)
        dst[c * m + i] = surv if read == AFT_SURVIVAL else cum


def aft_predict(kind: Int, read: Int, q: Float64, x: F64P, m: Int, p: Int, params: F64P, log_scale: Float64,
                times: F64P, nt: Int, dst: F64P):
    """A prediction for the m rows of x (`aft_predict_body`), one row per task unit."""
    var eps = aft_quantile_eps(kind, q) if read == AFT_PERCENTILE else 0.0
    var units = tasks_for(m, m * (p + nt + 1))
    var chunk = host_predict_chunk(m, units)

    def rows(unit: Int) {imm chunk, imm m, imm kind, imm read, imm eps, imm x, imm p, imm params, imm log_scale,
                         imm times, imm nt, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            aft_predict_body(i, kind, read, eps, x, p, params, log_scale, times, nt, dst, m)

    host_parallelize(rows, units)
