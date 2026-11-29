# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Cox proportional hazards model (lane survival-2, 2026-11-29), as lifelines 0.27 `CoxPHFitter` with the Breslow
baseline.

STANDARDIZED FIT (lifelines'). Every covariate is centred by its mean and divided by its standard deviation (ddof 1)
before the fit; the penalty applies to the standardized coefficients beta; the published coefficients are
beta / std, the naive variance -H^-1 / (std std^T) (H the penalized Hessian of the last step), the partial hazard
exp((x - mean) . params) = exp(x_std . beta).

THE PARTIAL LIKELIHOOD. Rows are ordered by stratum, then time descending, then row index ascending (`cox_prepare`,
once per fit). A TIE GROUP is the rows of one (stratum, time); the risk set of a group is every row of its stratum at or
before the group's end in that order (time >= t). With the risk sums R0 = sum w e^eta, R1 = sum w e^eta x,
R2 = sum w e^eta x x^T, the tie group's events' sums G0, G1, G2 of the same terms, Dw the weighted events, m their
count and the events' sums of w x and w eta:
  Efron (lifelines' only method):  for l = 0 .. m - 1, phi = l / m, D. = R. - phi G.:
      loglik += sum w eta - (Dw / m) sum_l log D0
      grad   += sum w x   - (Dw / m) sum_l D1 / D0
      hess   += (Dw / m) sum_l (D1 D1^T / D0^2 - D2 / D0)
  Breslow:                          the same with one term phi = 0 weighted Dw.
The penalty (lifelines' elastic net on the standardized beta, `penalizer` c_k per coefficient):
  P(beta) = 1/2 sum_k c_k ((1 - l1_ratio) beta_k^2 + l1_ratio softabs(beta_k, a_i)),
  softabs(x, a) = (log(1 + e^(-a x)) + log(1 + e^(a x))) / a, a_i = 1.3^i at iteration i,
subtracted from the log-likelihood with its gradient and (diagonal) Hessian.

NEWTON-RAPHSON (lifelines `_newton_rhaphson_for_efron_model` and `StepSizer`). beta starts at `initial_point` (zero);
each iteration adds step_size * delta of the previous one, evaluates loglik, grad, hess, and solves -hess delta = grad
(float64 Cholesky of the p x p matrix on the host: the documented final step of an iteration, never over data). It
stops when |delta| < precision, or the relative log-likelihood change < r_precision, or the Newton decrement
grad . delta / 2 < precision (converged), or at max_steps or a step size below 1e-5 (not converged). The step sizer
multiplies the step by 0.1 after |delta| >= 15, by 0.25 after 5 < |delta| < 15 (then grows it back by 1.3 per
iteration up to the initial step), by 0.98 when the last three |delta| are not decreasing and grows it by 1.3 (at most
1) when they are.

PARALLEL PLAN AND ORDER. Every n-sized step is split across the host cores with a fixed fold order (survival/scan.mojo:
chunks of a constant row count, ascending rows within a chunk, ascending chunks): the per-row terms (one unit per row
block), the risk and tie-group prefix sums (two segmented scans), the per-group terms (one unit per group block), and
their sum. The words do not depend on the core count. Float64, products through `identical_mul64`, exp and log through
the portable `identical_exp64` / `identical_log64`. Everything that does not change across iterations (the order, the
groups, the standardized sorted covariates, the work matrix) is built once per fit, before the Newton loop.
No module state.
"""
from std.math import sqrt
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, WP, mul, logd, expd, tasks_for, sort_ids, segments, last_at_or_before
from survival.scan import I8P, seg_scan, fixed_column_sums, flag_starts

comptime COX_EFRON = 0
comptime COX_BRESLOW = 1


@always_inline
def tri_count(p: Int) -> Int:
    return p * (p + 1) // 2


@always_inline
def tri_index(p: Int, k: Int, l: Int) -> Int:
    """The packed index of (k, l), k <= l, row-major upper triangle."""
    return k * p - k * (k - 1) // 2 + (l - k)


struct CoxData(Movable):
    """The fit's sorted, standardized rows and their tie groups (built once per fit)."""
    var n: Int
    var p: Int
    var k: Int
    var order: List[Int]
    var x: List[Float64]
    var t: List[Float64]
    var e: List[Float64]
    var w: List[Float64]
    var stratum: List[Int]
    var gstart: List[Int8]
    var sstart: List[Int8]
    var groups: List[Int]
    var group_of: List[Int]
    var mean: List[Float64]
    var std: List[Float64]

    def __init__(out self):
        self.n = 0
        self.p = 0
        self.k = 1
        self.order = List[Int]()
        self.x = List[Float64]()
        self.t = List[Float64]()
        self.e = List[Float64]()
        self.w = List[Float64]()
        self.stratum = List[Int]()
        self.gstart = List[Int8]()
        self.sstart = List[Int8]()
        self.groups = List[Int]()
        self.group_of = List[Int]()
        self.mean = List[Float64]()
        self.std = List[Float64]()


def column_moments(x: F64P, n: Int, p: Int) -> Tuple[List[Float64], List[Float64]]:
    """The column means and standard deviations (ddof 1, as pandas) of the n x p matrix, in the fixed fold order."""
    var mean = List[Float64](length=p, fill=0.0)
    var std = List[Float64](length=p, fill=0.0)
    var mp = F64P(unsafe_from_address=Int(mean.unsafe_ptr()))
    fixed_column_sums(x, n, p, mp)
    for j in range(p):  # small-loop(p: covariates)
        mean[j] = mean[j] / Float64(n)
    var dev = List[Float64](length=n * p, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(dev.unsafe_ptr()))
    var units = tasks_for(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def square(unit: Int) {imm x, imm n, imm p, imm mp, imm dp, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for j in range(p):  # covariates
                var d = x[i * p + j] - mp[j]
                dp[i * p + j] = mul(d, d)

    host_parallelize(square, units)
    var sp = F64P(unsafe_from_address=Int(std.unsafe_ptr()))
    fixed_column_sums(dp, n, p, sp)
    for j in range(p):  # small-loop(p: covariates)
        std[j] = sqrt(std[j] / Float64(n - 1)) if n > 1 else 0.0
    _ = len(dev)
    return (mean^, std^)


def _stable_by_code(ids: List[Int], codes: I32P, k: Int) -> List[Int]:
    """`ids` reordered by codes[ids[r]] ascending, stably (a counting sort: counts per task and code, one prefix in
    (code, task) order, every task places its own rows)."""
    var n = len(ids)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units * k, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var ip = WP(unsafe_from_address=Int(ids.unsafe_ptr()))

    def count(unit: Int) {imm n, imm chunk, imm cp, imm ip, imm codes, imm k}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            cp[unit * k + Int(codes[ip[r]])] += 1

    host_parallelize(count, units)
    var total = 0
    for c in range(k):  # small-loop(strata x tasks: the exclusive prefix in (code, task) order)
        for u in range(units):
            var v = counts[u * k + c]
            counts[u * k + c] = total
            total += v
    var out = List[Int](length=n, fill=0)
    var op = WP(unsafe_from_address=Int(out.unsafe_ptr()))

    def place(unit: Int) {imm n, imm chunk, imm cp, imm ip, imm codes, imm k, imm op}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions, in order
            var c = Int(codes[ip[r]])
            op[cp[unit * k + c]] = ip[r]
            cp[unit * k + c] += 1

    host_parallelize(place, units)
    _ = len(counts)
    _ = len(ids)
    return out^


def cox_prepare(x: F64P, t: F64P, e: F64P, w: F64P, codes: I32P, has_strata: Bool, n: Int, p: Int, k: Int,
                var mean: List[Float64], var std: List[Float64]) -> CoxData:
    """The fit's order, its standardized sorted rows and its tie groups."""
    var d = CoxData()
    d.n = n
    d.p = p
    d.k = k
    var neg = List[Float64](length=n, fill=0.0)
    var np_ = F64P(unsafe_from_address=Int(neg.unsafe_ptr()))
    var units = tasks_for(n, n * (p + 1))
    var chunk = host_predict_chunk(n, units)

    def negate(unit: Int) {imm t, imm np_, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            np_[i] = -t[i]

    host_parallelize(negate, units)
    var ids = sort_ids(np_, n)  # time descending, then row index ascending
    if has_strata and k > 1:
        ids = _stable_by_code(ids, codes, k)
    d.order = ids^
    d.x = List[Float64](length=n * p, fill=0.0)
    d.t = List[Float64](length=n, fill=0.0)
    d.e = List[Float64](length=n, fill=0.0)
    d.w = List[Float64](length=n, fill=0.0)
    d.stratum = List[Int](length=n, fill=0)
    d.gstart = List[Int8](length=n, fill=Int8(0))
    d.sstart = List[Int8](length=n, fill=Int8(0))
    var op = WP(unsafe_from_address=Int(d.order.unsafe_ptr()))
    var xp = F64P(unsafe_from_address=Int(d.x.unsafe_ptr()))
    var tp = F64P(unsafe_from_address=Int(d.t.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(d.e.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(d.w.unsafe_ptr()))
    var sp = WP(unsafe_from_address=Int(d.stratum.unsafe_ptr()))
    var gp = I8P(unsafe_from_address=Int(d.gstart.unsafe_ptr()))
    var ssp = I8P(unsafe_from_address=Int(d.sstart.unsafe_ptr()))
    var mp = F64P(unsafe_from_address=Int(mean.unsafe_ptr()))
    var sdp = F64P(unsafe_from_address=Int(std.unsafe_ptr()))

    def gather(unit: Int) {imm x, imm t, imm e, imm w, imm codes, imm has_strata, imm p, imm n, imm chunk, imm op,
                           imm xp, imm tp, imm ep, imm wp, imm sp, imm mp, imm sdp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var i = op[r]
            for j in range(p):  # covariates
                xp[r * p + j] = (x[i * p + j] - mp[j]) / sdp[j]
            tp[r] = t[i]
            ep[r] = e[i]
            wp[r] = w[i]
            sp[r] = Int(codes[i]) if has_strata else 0

    host_parallelize(gather, units)

    def flags(unit: Int) {imm n, imm chunk, imm tp, imm sp, imm gp, imm ssp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var new_stratum = r == 0 or sp[r] != sp[r - 1]
            ssp[r] = Int8(1) if new_stratum else Int8(0)
            gp[r] = Int8(1) if (new_stratum or tp[r] != tp[r - 1]) else Int8(0)

    host_parallelize(flags, units)
    d.groups = flag_starts(gp, n)
    d.group_of = List[Int](length=n, fill=0)
    var gop = WP(unsafe_from_address=Int(d.group_of.unsafe_ptr()))
    var grp = WP(unsafe_from_address=Int(d.groups.unsafe_ptr()))
    var n_groups = len(d.groups) - 1
    var g_units = tasks_for(n_groups, n)
    var g_chunk = host_predict_chunk(n_groups, g_units)

    def owners(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm gop}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            for r in range(grp[g], grp[g + 1]):  # the group's rows
                gop[r] = g

    host_parallelize(owners, g_units)
    d.mean = mean^
    d.std = std^
    _ = len(neg)
    return d^


struct CoxWork(Movable):
    """The per-iteration work matrices, allocated once per fit (row-major, `width` words a row)."""
    var width: Int
    var rows: List[Float64]
    var per_group: List[Float64]
    var eta: List[Float64]

    def __init__(out self, n: Int, p: Int, n_groups: Int):
        var m = 1 + p + tri_count(p)
        var width = 2 * m + p + 3
        self.width = width
        self.rows = List[Float64](length=n * width, fill=0.0)
        self.per_group = List[Float64](length=n_groups * m, fill=0.0)
        self.eta = List[Float64](length=n, fill=0.0)


struct CoxStep(Movable):
    """The log-likelihood, gradient (p) and Hessian (p x p, full) at one beta (standardized), unpenalized."""
    var loglik: Float64
    var grad: List[Float64]
    var hess: List[Float64]

    def __init__(out self, p: Int):
        self.loglik = 0.0
        self.grad = List[Float64](length=p, fill=0.0)
        self.hess = List[Float64](length=p * p, fill=0.0)


def cox_eta(d: CoxData, beta: F64P, eta: F64P):
    """eta[r] = x_std[r] . beta over the sorted rows (ascending covariates)."""
    var n = d.n
    var p = d.p
    var xp = F64P(unsafe_from_address=Int(d.x.unsafe_ptr()))
    var units = tasks_for(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def dot(unit: Int) {imm n, imm p, imm xp, imm beta, imm eta, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var s = 0.0
            for j in range(p):  # covariates, ascending
                s += mul(xp[r * p + j], beta[j])
            eta[r] = s

    host_parallelize(dot, units)


def cox_step(d: CoxData, mut work: CoxWork, beta: F64P, ties: Int) -> CoxStep:
    """loglik, gradient and Hessian of the partial likelihood at `beta` (module docstring), every sum in the fixed
    order of survival/scan.mojo."""
    var n = d.n
    var p = d.p
    var tc = tri_count(p)
    var m = 1 + p + tc
    var width = work.width
    var ap = F64P(unsafe_from_address=Int(work.rows.unsafe_ptr()))
    var etap = F64P(unsafe_from_address=Int(work.eta.unsafe_ptr()))
    cox_eta(d, beta, etap)
    var xp = F64P(unsafe_from_address=Int(d.x.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(d.e.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(d.w.unsafe_ptr()))
    var units = tasks_for(n, n * width)
    var chunk = host_predict_chunk(n, units)

    def terms(unit: Int) {imm n, imm p, imm m, imm width, imm ap, imm etap, imm xp, imm ep, imm wp, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var row = ap + r * width
            var ew = mul(wp[r], expd(etap[r]))
            var ev = ep[r]
            row[0] = ew
            row[m] = mul(ew, ev)
            var at = 1 + p
            for k in range(p):  # covariates
                var a = mul(ew, xp[r * p + k])
                row[1 + k] = a
                row[m + 1 + k] = mul(a, ev)
                row[2 * m + k] = mul(mul(wp[r], ev), xp[r * p + k])
                for l in range(k, p):  # the packed upper triangle
                    var b = mul(a, xp[r * p + l])
                    row[at] = b
                    row[m + at] = mul(b, ev)
                    at += 1
            row[2 * m + p] = mul(wp[r], ev)
            row[2 * m + p + 1] = mul(mul(wp[r], ev), etap[r])
            row[2 * m + p + 2] = ev

    host_parallelize(terms, units)
    seg_scan(ap, n, width, 0, m, I8P(unsafe_from_address=Int(d.sstart.unsafe_ptr())))
    seg_scan(ap, n, width, m, width, I8P(unsafe_from_address=Int(d.gstart.unsafe_ptr())))
    var n_groups = len(d.groups) - 1
    var qp = F64P(unsafe_from_address=Int(work.per_group.unsafe_ptr()))
    var grp = WP(unsafe_from_address=Int(d.groups.unsafe_ptr()))
    var g_units = tasks_for(n_groups, n * m)
    var g_chunk = host_predict_chunk(n_groups, g_units)

    def groups(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm ap, imm qp, imm width, imm m, imm p, imm tc,
                           imm ties}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            var q = qp + g * m
            for c in range(m):  # the group's output words
                q[c] = 0.0
            var row = ap + (grp[g + 1] - 1) * width  # the group's last row: risk and group sums
            var count = row[2 * m + p + 2]
            if count < 0.5:
                continue
            var dw = row[2 * m + p]
            var terms_n = Int(count + 0.5) if ties == COX_EFRON else 1
            var wa = dw / Float64(terms_n)
            q[0] = row[2 * m + p + 1]
            for k in range(p):  # covariates
                q[1 + k] = row[2 * m + k]
            for l_term in range(terms_n):  # Efron's terms of the tie group (one for Breslow)
                var phi = Float64(l_term) / Float64(terms_n) if ties == COX_EFRON else 0.0
                var d0 = row[0] - mul(phi, row[m])
                q[0] -= mul(wa, logd(d0))
                var at = 1 + p
                for k in range(p):  # covariates
                    var d1k = row[1 + k] - mul(phi, row[m + 1 + k])
                    q[1 + k] -= mul(wa, d1k / d0)
                    for l in range(k, p):  # the packed upper triangle
                        var d1l = row[1 + l] - mul(phi, row[m + 1 + l])
                        var d2 = row[at] - mul(phi, row[m + at])
                        q[at] += mul(wa, mul(d1k / d0, d1l / d0) - d2 / d0)
                        at += 1

    host_parallelize(groups, g_units)
    var sums = List[Float64](length=m, fill=0.0)
    fixed_column_sums(qp, n_groups, m, F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
    var out = CoxStep(p)
    out.loglik = sums[0]
    for k in range(p):  # small-loop(p: covariates)
        out.grad[k] = sums[1 + k]
    for k in range(p):  # small-loop(p x p: the Hessian from its packed triangle)
        for l in range(k, p):
            var v = sums[1 + p + tri_index(p, k, l)]
            out.hess[k * p + l] = v
            out.hess[l * p + k] = v
    return out^


# ---------------------------------------------------------------- the penalty and the p x p algebra


@always_inline
def _log1p_exp(y: Float64) -> Float64:
    """log(1 + e^y), stable."""
    if y > 0.0:
        return y + logd(1.0 + expd(-y))
    return logd(1.0 + expd(y))


@always_inline
def _tanh_half(y: Float64) -> Float64:
    """tanh(y / 2) = (1 - e^-y) / (1 + e^-y), stable."""
    if y >= 0.0:
        var z = expd(-y)
        return (1.0 - z) / (1.0 + z)
    var z = expd(y)
    return (z - 1.0) / (z + 1.0)


def cox_penalize(mut step: CoxStep, beta: F64P, pen: F64P, l1: Float64, a: Float64, p: Int):
    """Subtract the elastic-net penalty (module docstring) and its gradient and diagonal Hessian."""
    for k in range(p):  # small-loop(p: coefficients)
        var c = pen[k]
        if c == 0.0:
            continue
        var b = beta[k]
        var ab = mul(a, b)
        var soft = (_log1p_exp(-ab) + _log1p_exp(ab)) / a
        var th = _tanh_half(ab)
        step.loglik -= mul(0.5 * c, mul(1.0 - l1, mul(b, b)) + mul(l1, soft))
        step.grad[k] -= mul(0.5 * c, mul(2.0 * (1.0 - l1), b) + mul(l1, th))
        step.hess[k * p + k] -= mul(0.5 * c, 2.0 * (1.0 - l1) + mul(l1, mul(0.5 * a, 1.0 - mul(th, th))))


def cholesky(a: List[Float64], p: Int) raises -> List[Float64]:
    """The lower Cholesky factor of the symmetric positive definite p x p matrix `a`; raises when it is not."""
    var lower = List[Float64](length=p * p, fill=0.0)
    for j in range(p):  # small-loop(p: columns of a p x p factor)
        var s = a[j * p + j]
        for q in range(j):
            s -= mul(lower[j * p + q], lower[j * p + q])
        if not (s > 0.0):
            raise Error("ValueError: CoxPHFitter: the Hessian is not negative definite (convergence halted); the "
                        + "covariates may be collinear or a column may separate the events: try a penalizer")
        var root = sqrt(s)
        lower[j * p + j] = root
        for i in range(j + 1, p):
            var v = a[i * p + j]
            for q in range(j):
                v -= mul(lower[i * p + q], lower[j * p + q])
            lower[i * p + j] = v / root
    return lower^


def chol_solve(lower: List[Float64], b: List[Float64], p: Int) -> List[Float64]:
    var y = List[Float64](length=p, fill=0.0)
    for i in range(p):  # small-loop(p: forward substitution)
        var v = b[i]
        for q in range(i):
            v -= mul(lower[i * p + q], y[q])
        y[i] = v / lower[i * p + i]
    var x = List[Float64](length=p, fill=0.0)
    for ii in range(p):  # small-loop(p: back substitution)
        var i = p - 1 - ii
        var v = y[i]
        for q in range(i + 1, p):
            v -= mul(lower[q * p + i], x[q])
        x[i] = v / lower[i * p + i]
    return x^


def chol_inverse(lower: List[Float64], p: Int) -> List[Float64]:
    """The inverse of L L^T, one solve per unit vector."""
    var inv = List[Float64](length=p * p, fill=0.0)
    for j in range(p):  # small-loop(p: columns of the inverse)
        var unit = List[Float64](length=p, fill=0.0)
        unit[j] = 1.0
        var col = chol_solve(lower, unit, p)
        for i in range(p):
            inv[i * p + j] = col[i]
    return inv^


# ---------------------------------------------------------------- Newton-Raphson


struct CoxOptions(Copyable, Movable):
    var ties: Int
    var l1_ratio: Float64
    var step_size: Float64
    var precision: Float64
    var r_precision: Float64
    var max_steps: Int

    def __init__(out self, ties: Int, l1_ratio: Float64, step_size: Float64, precision: Float64,
                 r_precision: Float64, max_steps: Int):
        self.ties = ties
        self.l1_ratio = l1_ratio
        self.step_size = step_size
        self.precision = precision
        self.r_precision = r_precision
        self.max_steps = max_steps


struct CoxNewton(Movable):
    """The fit in standardized units: beta, the last (penalized) loglik, gradient and Hessian, the iteration count
    and whether a convergence rule stopped it."""
    var beta: List[Float64]
    var step: CoxStep
    var iterations: Int
    var converged: Bool

    def __init__(out self, var beta: List[Float64], var step: CoxStep, iterations: Int, converged: Bool):
        self.beta = beta^
        self.step = step^
        self.iterations = iterations
        self.converged = converged


def _decreasing(norms: List[Float64]) -> Bool:
    var c = len(norms)
    return norms[c - 2] < norms[c - 3] and norms[c - 1] < norms[c - 2]


def cox_newton(d: CoxData, var beta: List[Float64], pen: List[Float64], opts: CoxOptions) raises -> CoxNewton:
    var p = d.p
    var work = CoxWork(d.n, p, len(d.groups) - 1)  # once per fit, reused by every iteration
    var delta = List[Float64](length=p, fill=0.0)
    var step_size = opts.step_size
    var initial = opts.step_size
    var temper = False
    var norms = List[Float64]()
    var previous = 0.0
    var i = 0
    var any_pen = False
    for k in range(p):  # small-loop(p: coefficients)
        if pen[k] != 0.0:
            any_pen = True
    var pp = F64P(unsafe_from_address=Int(pen.unsafe_ptr()))
    while True:  # driver-loop: over Newton iterations
        for k in range(p):  # small-loop(p: coefficients)
            beta[k] += mul(step_size, delta[k])
        i += 1
        var bp = F64P(unsafe_from_address=Int(beta.unsafe_ptr()))
        var step = cox_step(d, work, bp, opts.ties)
        if any_pen:
            var a = expd(mul(Float64(i), logd(1.3)))
            cox_penalize(step, bp, pp, opts.l1_ratio, a, p)
        if not (abs(step.loglik) < 1.0e308):
            raise Error("ValueError: CoxPHFitter: the log-likelihood is not finite (convergence halted); the "
                        + "covariates may separate the events: try a penalizer or rescale them")
        var neg = List[Float64](length=p * p, fill=0.0)
        for q in range(p * p):  # small-loop(p x p)
            neg[q] = -step.hess[q]
        var solved = List[Float64]()
        if p > 0:
            solved = chol_solve(cholesky(neg, p), step.grad, p)
        var norm2 = 0.0
        var decrement = 0.0
        for k in range(p):  # small-loop(p: coefficients)
            norm2 += mul(solved[k], solved[k])
            decrement += mul(step.grad[k], solved[k])
        var norm_delta = sqrt(norm2)
        decrement = 0.5 * decrement
        delta = solved^
        var stop = False
        var success = False
        if norm_delta < opts.precision:
            stop = True
            success = True
        elif previous != 0.0 and abs(step.loglik - previous) / (-previous) < opts.r_precision:
            stop = True
            success = True
        elif decrement < opts.precision:
            stop = True
            success = True
        elif i >= opts.max_steps:
            stop = True
        elif step_size <= 0.00001:
            stop = True
        if stop:
            return CoxNewton(beta^, step^, i, success)
        previous = step.loglik
        # lifelines' StepSizer.update
        norms.append(norm_delta)
        if temper:
            step_size = min(mul(step_size, 1.3), initial)
        if norm_delta >= 15.0:
            step_size = mul(step_size, 0.1)
            temper = True
        elif norm_delta > 5.0:
            step_size = mul(step_size, 0.25)
            temper = True
        if len(norms) >= 3:
            if _decreasing(norms):
                step_size = min(mul(step_size, 1.3), 1.0)
            else:
                step_size = mul(step_size, 0.98)
    raise Error("RuntimeError: CoxPHFitter: the Newton loop ended without a result")


def cox_loglik_at(d: CoxData, beta: List[Float64], ties: Int) -> Float64:
    """The unpenalized log partial likelihood at `beta` (the null model at zeros)."""
    var work = CoxWork(d.n, d.p, len(d.groups) - 1)
    var step = cox_step(d, work, F64P(unsafe_from_address=Int(beta.unsafe_ptr())), ties)
    return step.loglik


# ---------------------------------------------------------------- after the fit


struct CoxRisk(Movable):
    """Per tie group of the fitted model: its stratum, time, weighted events Dw, risk sum R0 and R1 (p)."""
    var count: Int
    var stratum: List[Int]
    var time: List[Float64]
    var dw: List[Float64]
    var r0: List[Float64]
    var r1: List[Float64]
    var eta: List[Float64]

    def __init__(out self):
        self.count = 0
        self.stratum = List[Int]()
        self.time = List[Float64]()
        self.dw = List[Float64]()
        self.r0 = List[Float64]()
        self.r1 = List[Float64]()
        self.eta = List[Float64]()


def cox_risk(d: CoxData, beta: List[Float64]) -> CoxRisk:
    """The fitted model's risk sums per tie group (one risk scan at beta)."""
    var n = d.n
    var p = d.p
    var width = 2 + p
    var rows = List[Float64](length=n * width, fill=0.0)
    var ap = F64P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var out = CoxRisk()
    out.eta = List[Float64](length=n, fill=0.0)
    var etap = F64P(unsafe_from_address=Int(out.eta.unsafe_ptr()))
    cox_eta(d, F64P(unsafe_from_address=Int(beta.unsafe_ptr())), etap)
    var xp = F64P(unsafe_from_address=Int(d.x.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(d.e.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(d.w.unsafe_ptr()))
    var units = tasks_for(n, n * width)
    var chunk = host_predict_chunk(n, units)

    def terms(unit: Int) {imm n, imm p, imm width, imm ap, imm etap, imm xp, imm ep, imm wp, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var ew = mul(wp[r], expd(etap[r]))
            ap[r * width] = ew
            for k in range(p):  # covariates
                ap[r * width + 1 + k] = mul(ew, xp[r * p + k])
            ap[r * width + 1 + p] = mul(wp[r], ep[r])

    host_parallelize(terms, units)
    seg_scan(ap, n, width, 0, 1 + p, I8P(unsafe_from_address=Int(d.sstart.unsafe_ptr())))
    seg_scan(ap, n, width, 1 + p, width, I8P(unsafe_from_address=Int(d.gstart.unsafe_ptr())))
    var n_groups = len(d.groups) - 1
    out.count = n_groups
    out.stratum = List[Int](length=n_groups, fill=0)
    out.time = List[Float64](length=n_groups, fill=0.0)
    out.dw = List[Float64](length=n_groups, fill=0.0)
    out.r0 = List[Float64](length=n_groups, fill=0.0)
    out.r1 = List[Float64](length=n_groups * p, fill=0.0)
    var grp = WP(unsafe_from_address=Int(d.groups.unsafe_ptr()))
    var sp = WP(unsafe_from_address=Int(d.stratum.unsafe_ptr()))
    var tp = F64P(unsafe_from_address=Int(d.t.unsafe_ptr()))
    var osp = WP(unsafe_from_address=Int(out.stratum.unsafe_ptr()))
    var otp = F64P(unsafe_from_address=Int(out.time.unsafe_ptr()))
    var odp = F64P(unsafe_from_address=Int(out.dw.unsafe_ptr()))
    var o0 = F64P(unsafe_from_address=Int(out.r0.unsafe_ptr()))
    var o1 = F64P(unsafe_from_address=Int(out.r1.unsafe_ptr()))
    var g_units = tasks_for(n_groups, n_groups * width)
    var g_chunk = host_predict_chunk(n_groups, g_units)

    def take(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm ap, imm width, imm p, imm sp, imm tp, imm osp,
                         imm otp, imm odp, imm o0, imm o1}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            var last = grp[g + 1] - 1
            osp[g] = sp[last]
            otp[g] = tp[last]
            odp[g] = ap[last * width + 1 + p]
            o0[g] = ap[last * width]
            for k in range(p):  # covariates
                o1[g * p + k] = ap[last * width + 1 + k]

    host_parallelize(take, g_units)
    _ = len(rows)
    return out^


def cox_score_residuals(d: CoxData, risk: CoxRisk) -> List[Float64]:
    """The weighted score residuals w_i r_i (n x p, in the caller's row order; standardized units), Breslow form:
    r_i = e_i (x_i - a(t_i)) - e^eta_i (x_i C0(t_i) - C1(t_i)), a = R1 / R0, C0(t) and C1(t) the sums over the event
    groups of the row's stratum at or before t of Dw / R0 and Dw R1 / R0^2."""
    var n = d.n
    var p = d.p
    var g_count = risk.count
    var width = 1 + p
    # per group, in REVERSED order (time ascending within each stratum), then a segmented scan restarting at every
    # stratum's first (earliest) group: C at each group
    var rev = List[Float64](length=g_count * width, fill=0.0)
    var flags = List[Int8](length=g_count, fill=Int8(0))
    var rp = F64P(unsafe_from_address=Int(rev.unsafe_ptr()))
    var fp = I8P(unsafe_from_address=Int(flags.unsafe_ptr()))
    var osp = WP(unsafe_from_address=Int(risk.stratum.unsafe_ptr()))
    var odp = F64P(unsafe_from_address=Int(risk.dw.unsafe_ptr()))
    var o0 = F64P(unsafe_from_address=Int(risk.r0.unsafe_ptr()))
    var o1 = F64P(unsafe_from_address=Int(risk.r1.unsafe_ptr()))
    var g_units = tasks_for(g_count, g_count * width)
    var g_chunk = host_predict_chunk(g_count, g_units)

    def fill(unit: Int) {imm g_count, imm g_chunk, imm width, imm p, imm rp, imm fp, imm osp, imm odp, imm o0,
                         imm o1}:
        for gg in range(unit * g_chunk, min((unit + 1) * g_chunk, g_count)):  # this task's reversed positions
            var g = g_count - 1 - gg
            var h = odp[g] / o0[g]
            rp[gg * width] = h
            for k in range(p):  # covariates
                rp[gg * width + 1 + k] = mul(h, o1[g * p + k] / o0[g])
            fp[gg] = Int8(1) if (g == g_count - 1 or osp[g + 1] != osp[g]) else Int8(0)

    host_parallelize(fill, g_units)
    seg_scan(rp, g_count, width, 0, width, fp)
    var res = List[Float64](length=n * p, fill=0.0)
    var resp = F64P(unsafe_from_address=Int(res.unsafe_ptr()))
    var op = WP(unsafe_from_address=Int(d.order.unsafe_ptr()))
    var gop = WP(unsafe_from_address=Int(d.group_of.unsafe_ptr()))
    var xp = F64P(unsafe_from_address=Int(d.x.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(d.e.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(d.w.unsafe_ptr()))
    var etap = F64P(unsafe_from_address=Int(risk.eta.unsafe_ptr()))
    var units = tasks_for(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def resid(unit: Int) {imm n, imm p, imm chunk, imm op, imm gop, imm xp, imm ep, imm wp, imm etap, imm rp,
                          imm width, imm o0, imm o1, imm resp, imm g_count}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var g = gop[r]
            var gg = g_count - 1 - g
            var c0 = rp[gg * width]
            var ex = expd(etap[r])
            var i = op[r]
            for k in range(p):  # covariates
                var x = xp[r * p + k]
                var v = -mul(ex, mul(x, c0) - rp[gg * width + 1 + k])
                if ep[r] != 0.0:
                    v += x - o1[g * p + k] / o0[g]
                resp[i * p + k] = mul(wp[r], v)

    host_parallelize(resid, units)
    _ = len(rev)
    _ = len(flags)
    return res^
