# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COX ELASTIC-NET REGULARIZATION PATH (lane NEW-BIOMED, 2026-12-06; exact zeros: audit-new-biomed, 2026-12-06):
a SEQUENCE of penalty strengths fitted on the existing Cox estimator's partial likelihood (survival/cox.mojo: the same
data preparation and the same step on either column, `CoxSteps.evaluate`: loglik, gradient and Hessian), as
scikit-survival's CoxnetSurvivalAnalysis (sksurv/linear_model/coxnet.py, src/coxnet/coxnet.h) and glmnet's Cox
family: alphas_, the coefficient path, the deviance ratio, which coefficients have ENTERED the model.

THE PROBLEM AT EACH alpha (scikit-survival's scale): minimize over the scaled coefficients beta
    -loglik(beta) / n + alpha sum_k f_k (l1_ratio |beta_k| + (1 - l1_ratio) beta_k^2 / 2)
with the EXACT absolute value, f_k the penalty_factor rescaled to sum to p (coxnet.py `_check_penalty_factor`:
pf * p / sum(pf); 0: an unpenalized covariate). The covariates are centred (always, coxnet.py `_pre_fit`) and, with
normalize=True only, divided by the l2 norm of the centred column (computed as std * sqrt(n - 1), std with ddof 1);
normalize=False (scikit-survival's default) penalizes the coefficients in the covariates' own units. The published
coefficients are beta / scale (coxnet.py: coef /= X_scale).

THE SOLVER: PROXIMAL NEWTON WITH EXACT SOFT-THRESHOLDING. At the current beta one evaluation of the shared step gives
g = grad loglik and H = hess loglik (the Cox fit's own step, nothing of the likelihood copied); A = -H / n. Coordinate
descent on the quadratic model with the exact L1 term (scikit-survival's update with the full Hessian in place of
its diagonal IRLS weights):
    u_j = A_jj z_j - q_j,  z_j <- S(u_j, alpha l1_ratio f_j) / (A_jj + alpha (1 - l1_ratio) f_j),
q = A (z - beta) - g / n kept current after every move, S(u, t) = sign(u) max(|u| - t, 0) with scikit-survival's zero
test (|u| - t within 1e-12 is 0: soft_threshold.h `is_zero`). So a coefficient is EXACTLY 0 until the gradient at it
exceeds its L1 threshold: the path shows which coefficients enter and when. Passes repeat until the largest
A_jj dz_j^2 is below eps = tol * null deviance / n (coxnet.h: `eps *= deviance_null`); then beta moves to z (halved
toward beta while the penalized objective rises: a safeguard, idle near the optimum), one evaluation, and the outer
loop stops when the largest A_jj dbeta_j^2 is below eps. `max_iter` bounds the coordinate passes of the WHOLE path, as
coxnet.h's n_iterations. The coordinate algebra is p x p host work per pass (the documented host step of the Newton
loop, never over rows); every row-sized sum is the shared step's, on the host cores or the device.
CoxPHFitter's own fit is unchanged: it keeps lifelines' smoothed absolute value (survival/cox.mojo `cox_penalize`).
COST: the shared step forms the full p x p Hessian (O(n p^2) per evaluation); a path over p >> n features wants the
diagonal (IRLS) form of the same step: PROPOSED NEXT in the lane RESULT.

THE GRID (coxnet.h `fit`): alpha_max = max_k |g_k(b_u)| / (n l1_ratio f_k) over the penalized covariates (the smallest
alpha at which every penalized coefficient is 0; b_u the fit of the unpenalized covariates alone, 0 when there are
none: `cox_path_steps`, glmnet's first lambda), then alpha_{i+1} = alpha_i * factor, factor =
alpha_min_ratio^(1 / (n_alphas - 1)); alpha_min_ratio None ('auto'): 1e-4 when n > p, else 0.01 (coxnet.py
`_check_alpha_min_ratio`). Given alphas are used as given, in the caller's order.

THE EARLY STOP (coxnet.h): from the sixth alpha on (i >= 5), the path ends after alpha i when
dev_ratio[i - 4] / dev_ratio[i] > 0.999; alpha i is kept. So the path may be shorter than n_alphas, as alphas_ is.

WARM STARTS: alpha i starts from alpha i - 1's solution: the path is SERIAL BY NATURE over the alphas; every step is
the shared step, parallel over rows and tie groups on the host cores or the device. The data preparation (sorts,
groups, scaled rows) is made ONCE for the whole path.

THE DEVIANCE RATIO (coxnet.h): 1 - (ll_sat - ll(beta)) / (ll_sat - ll_null), which in the unscaled log partial
likelihood is 1 - ll(beta) / ll_null. ll_null is scikit-survival's: -sum over events of log(position + 1), positions
in the stable descending-time order (`cox_null_loglik_positions`; equal to ll(0) when no event time is tied), used
when neither weights, strata nor entry is given (scikit-survival has none of them); otherwise ll(0) of the step.
"""
from std.math import nan
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, mul, logd, powd, sqrtd, sort_ids, tasks_for
from survival.scan import fixed_column_sums
from survival.cox import CoxSteps, CoxStep, HostCoxSteps, cox_prepare, column_moments, COX_EFRON, COX_BRESLOW
from survival.run import check_moments

#: coxnet.h's early stop: from this alpha index on, compare with the alpha MIN_ALPHAS - 1 back (constants.h: 5)
comptime COXNET_MIN_ALPHAS = 5
#: soft_threshold.h `is_zero` (Eigen's dummy_precision for double)
comptime COXNET_ZERO = 1.0e-12


struct CoxPathSpec(Copyable, Movable):
    """The path's settings (the function's words; scikit-survival's defaults)."""
    var l1_ratio: Float64
    var n_alphas: Int
    var alpha_min_ratio: Float64    # <= 0: 'auto'
    var ties: Int
    var normalize: Bool
    var tol: Float64
    var max_iter: Int

    def __init__(out self):
        self.l1_ratio = 0.5
        self.n_alphas = 100
        self.alpha_min_ratio = -1.0
        self.ties = COX_BRESLOW
        self.normalize = False
        self.tol = 1.0e-7
        self.max_iter = 100000


struct CoxPath(Movable):
    """The fitted path, one entry per alpha (r of them): coef (r x p, covariates' units), the unpenalized
    log-likelihood, the deviance ratio, the coordinate passes, whether the tolerance was met, the entered
    coefficients (exactly nonzero)."""
    var r: Int
    var p: Int
    var alphas: List[Float64]
    var coef: List[Float64]
    var loglik: List[Float64]
    var dev_ratio: List[Float64]
    var n_iter: List[Float64]
    var converged: List[Float64]
    var n_nonzero: List[Float64]
    var ll_null: Float64

    def __init__(out self, r: Int, p: Int):
        self.r = r
        self.p = p
        self.alphas = List[Float64](length=max(r, 1), fill=0.0)
        self.coef = List[Float64](length=max(r * p, 1), fill=0.0)
        self.loglik = List[Float64](length=max(r, 1), fill=0.0)
        self.dev_ratio = List[Float64](length=max(r, 1), fill=0.0)
        self.n_iter = List[Float64](length=max(r, 1), fill=0.0)
        self.converged = List[Float64](length=max(r, 1), fill=0.0)
        self.n_nonzero = List[Float64](length=max(r, 1), fill=0.0)
        self.ll_null = 0.0


@always_inline
def coxnet_soft_threshold(z: Float64, t: Float64) -> Float64:
    """soft_threshold.h: sign(z) (|z| - t) when that is positive and not within COXNET_ZERO of 0, else exactly 0."""
    var v = abs(z) - t
    if v > COXNET_ZERO:
        return v if z > 0.0 else -v
    return 0.0


def coxnet_penalty(beta: List[Float64], alpha: Float64, l1: Float64, factor: List[Float64], p: Int) -> Float64:
    """alpha sum_k f_k (l1 |beta_k| + (1 - l1) beta_k^2 / 2), covariates ascending."""
    var s = 0.0
    for k in range(p):  # small-loop(p: coefficients)
        var b = beta[k]
        s += mul(factor[k], mul(l1, abs(b)) + mul(0.5 * (1.0 - l1), mul(b, b)))
    return mul(alpha, s)


def cox_path_factor(raw: List[Float64], p: Int) raises -> List[Float64]:
    """coxnet.py `_check_penalty_factor`: the factors rescaled to sum to p (pf * p / sum(pf)); all-zero refused."""
    var total = 0.0
    for k in range(p):  # small-loop(p: the penalty factors)
        total += raw[k]
    if not (total > 0.0):
        raise Error("ValueError: penalty_factor must hold at least one positive value (every covariate unpenalized"
            + " leaves no path to follow)")
    var out = List[Float64](length=max(p, 1), fill=0.0)
    for k in range(p):  # small-loop(p: the penalty factors)
        out[k] = mul(raw[k], Float64(p)) / total
    return out^


def cox_path_scale(std: List[Float64], n: Int, p: Int, normalize: Bool) -> List[Float64]:
    """The covariates' divisors (module note): 1 (normalize=False) or the l2 norm of the centred column,
    std * sqrt(n - 1)."""
    var scale = List[Float64](length=max(p, 1), fill=1.0)
    if normalize:
        var root = sqrtd(Float64(n - 1))
        for k in range(p):  # small-loop(p: covariates)
            scale[k] = mul(std[k], root)
    return scale^


def cox_path_refuse_rows(event: Bool, weight: Bool, entry: Bool) raises:
    """The refusals of the path's rows, in order (CoxPHFitter's words): an event flag, a weight, a left-truncation entry."""
    if event:
        raise Error("ValueError: CoxPHFitter: event_observed must hold only 0 and 1")
    if weight:
        raise Error("ValueError: values in weights_col must be positive.")
    if entry:
        raise Error("ValueError: CoxPHFitter: each entry must be before its duration")


def cox_null_loglik_positions(t: F64P, e: F64P, n: Int) -> Float64:
    """scikit-survival's null log partial likelihood (coxnet.h `null_deviance`): -sum over the events of
    log(position + 1), the rows in stable descending-time order (np.argsort(-time, kind='mergesort')). One parallel
    sort, one term per row across the host cores, the fixed-order sum."""
    var keys = List[Float64](length=max(n, 1), fill=0.0)
    var kp = F64P(unsafe_from_address=Int(keys.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def neg(unit: Int) {imm n, imm chunk, imm kp, imm t}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            kp[unsafe_offset=i] = -t[unsafe_offset=i]

    host_parallelize(neg, units)
    var ids = sort_ids(kp, n)
    var terms = List[Float64](length=max(n, 1), fill=0.0)
    var tp = F64P(unsafe_from_address=Int(terms.unsafe_ptr()))
    var idp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))

    def term(unit: Int) {imm n, imm chunk, imm tp, imm idp, imm e}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            tp[unsafe_offset=r] = -logd(Float64(r + 1)) if e[unsafe_offset=idp[unsafe_offset=r]] != 0.0 else 0.0

    host_parallelize(term, units)
    var total = List[Float64](length=1, fill=0.0)
    fixed_column_sums(tp, n, 1, F64P(unsafe_from_address=Int(total.unsafe_ptr())))
    _ = len(keys)
    _ = len(ids)
    _ = len(terms)
    return total[0]


def cox_path_grid(grad0: List[Float64], n: Int, p: Int, factor: List[Float64], spec: CoxPathSpec) raises -> List[Float64]:
    """scikit-survival's alpha grid (module note, THE GRID) from the gradient at the unpenalized covariates' fit
    (zero when every covariate is penalized; `cox_path_steps`), in scaled units."""
    if not (spec.l1_ratio > 0.0 and spec.l1_ratio <= 1.0):
        raise Error("ValueError: l1_ratio must be in interval ]0;1], got " + String(spec.l1_ratio)
            + " (the grid's largest alpha divides by it; give alphas for a ridge path)")
    if spec.n_alphas < 1:
        raise Error("ValueError: n_alphas must be a positive integer")
    var top = 0.0
    for k in range(p):  # small-loop(p: the penalized covariates)
        if factor[k] > 0.0:
            var v = abs(grad0[k]) / mul(mul(Float64(n), spec.l1_ratio), factor[k])
            if v > top:
                top = v
    if not (top > 0.0):
        raise Error("ValueError: the largest alpha is 0: no penalized covariate moves the partial likelihood at zero"
            + " (no event, or every penalized covariate is unrelated to the event order)")
    var ratio = spec.alpha_min_ratio
    if not (ratio > 0.0):
        ratio = 1.0e-4 if n > p else 0.01
    var grid = List[Float64](length=spec.n_alphas, fill=top)
    if spec.n_alphas > 1:
        var factor_step = powd(ratio, 1.0 / (Float64(spec.n_alphas) - 1.0))
        for i in range(1, spec.n_alphas):  # small-loop(n_alphas: coxnet.h's alpha *= factor)
            grid[i] = mul(grid[i - 1], factor_step)
    return grid^


def cox_prox_newton[S: CoxSteps](mut steps: S, mut beta: List[Float64], mut step: CoxStep, alpha: Float64,
                                 factor: List[Float64], n: Int, p: Int, spec: CoxPathSpec, eps: Float64,
                                 budget: Int) raises -> Tuple[Int, Bool]:
    """Proximal Newton at one alpha from `beta` (whose unpenalized `step` is given), both updated in place to the
    solution: module note, THE SOLVER. `budget` is the coordinate passes left of the path's max_iter. Returns the
    passes made and whether the tolerance was met."""
    var l1 = spec.l1_ratio
    var inv_n = 1.0 / Float64(n)
    var passes = 0
    var converged = False
    var objective = mul(-step.loglik, inv_n) + coxnet_penalty(beta, alpha, l1, factor, p)
    # the quadratic model's words, one buffer each for the whole solve, rewritten whole at every iteration (lane
    # care-survival: they were allocated per Newton iteration)
    var a = List[Float64](length=max(p * p, 1), fill=0.0)
    var q = List[Float64](length=max(p, 1), fill=0.0)
    # the model's point z and the accepted candidate, one buffer each for the whole solve (care-trees-stats: both were
    # copies of beta / z allocated per Newton iteration); the candidate is swapped into beta when accepted
    var nb = len(beta)
    var z = List[Float64](length=nb, fill=0.0)
    var cand = List[Float64](length=nb, fill=0.0)
    while True:  # driver-loop: over proximal Newton iterations (one shared step each)
        # the quadratic model: A = -H / n, q = A (z - beta) - g / n (z = beta: q = -g / n)
        for j in range(p):  # small-loop(p x p: the model's matrix)
            q[j] = mul(-step.grad[j], inv_n)
            for k in range(p):
                a[j * p + k] = mul(-step.hess[j * p + k], inv_n)
        for j in range(nb):  # small-loop(p: z starts at beta)
            z[j] = beta[j]
        while True:  # small-loop(coordinate passes over the p x p model)
            passes += 1
            var max_update = 0.0
            for j in range(p):  # small-loop(p: one coordinate each)
                var ajj = a[j * p + j]
                var denom = ajj + mul(mul(alpha, 1.0 - l1), factor[j])
                if not (denom > 0.0):
                    continue
                var u = mul(ajj, z[j]) - q[j]
                var moved = coxnet_soft_threshold(u, mul(mul(alpha, l1), factor[j])) / denom
                var d = moved - z[j]
                if d != 0.0:
                    z[j] = moved
                    for k in range(p):  # small-loop(p: the model's gradient after the move)
                        q[k] += mul(a[k * p + j], d)
                    var change = mul(ajj, mul(d, d))
                    if change > max_update:
                        max_update = change
            if max_update <= eps or passes >= budget:
                break
        var moved_any = False
        for j in range(p):  # small-loop(p: did the model move beta at all?)
            if z[j] != beta[j]:
                moved_any = True
        if not moved_any:
            # the model's optimum is beta itself (every alpha above a coefficient's entry, e.g. alpha_max at 0):
            # converged, and `step` is already beta's, so no evaluation is spent
            converged = True
            break
        # the move, halved toward beta while the penalized objective rises (a safeguard; idle near the optimum)
        var t = 1.0
        for j in range(nb):  # small-loop(p: the candidate starts at z)
            cand[j] = z[j]
        var trial = steps.evaluate(cand, spec.ties)
        var trial_objective = mul(-trial.loglik, inv_n) + coxnet_penalty(cand, alpha, l1, factor, p)
        var halvings = 0
        while trial_objective > objective and halvings < 30:  # small-loop(at most 30 halvings of one step)
            t = 0.5 * t
            halvings += 1
            for j in range(p):  # small-loop(p: the shortened move)
                cand[j] = beta[j] + mul(t, z[j] - beta[j])
            trial = steps.evaluate(cand, spec.ties)
            trial_objective = mul(-trial.loglik, inv_n) + coxnet_penalty(cand, alpha, l1, factor, p)
        var largest = 0.0
        for j in range(p):  # small-loop(p: the outer convergence measure)
            var d = cand[j] - beta[j]
            var change = mul(a[j * p + j], mul(d, d))
            if change > largest:
                largest = change
        swap(beta, cand)  # the accepted candidate is beta; the old beta's buffer is the next candidate's
        step = trial^
        objective = trial_objective
        if largest <= eps:
            converged = True
            break
        if passes >= budget:
            break
    return (passes, converged)


#: glmnet's `big` (the first lambda of a path with unpenalized covariates): an alpha whose L1 thresholds alpha l1 f_k
#: keep every penalized coefficient at exactly 0 while the unpenalized ones (f_k = 0: threshold and ridge term 0) are
#: fitted; finite, so alpha x 0 stays 0 in the penalty and the coordinate denominators
comptime COXNET_BIG = 9.9e35


def cox_path_steps[S: CoxSteps](mut steps: S, n: Int, p: Int, scale: List[Float64], factor: List[Float64],
                                given: List[Float64], spec: CoxPathSpec, ll_null_given: Float64,
                                use_given_null: Bool) raises -> CoxPath:
    """The path on a column's prepared steps, ONE body for the host and every device (wave34 fold: cox_path_host and
    survival/cox_path_device.mojo each held this tail). The step at beta = 0; then THE GRID (unless `given` holds
    the alphas) and the path. wave34 (biomed_check "at alpha_max only the unpenalized covariate is in the model"):
    with an UNPENALIZED covariate (f_k = 0) the grid read the gradient at beta = 0, but the penalized coefficients
    are all 0 at alpha only while |g_k| / n <= alpha l1 f_k holds at the optimum of the unpenalized covariates alone,
    where g_k has moved; so alpha_max was too small and a penalized coefficient entered at the first alpha. Now (as
    glmnet's first lambda, alm = big) the unpenalized covariates are fitted first (`cox_prox_newton` at COXNET_BIG:
    the penalized thresholds hold them at 0), alpha_max is read from the gradient there (the smallest alpha at which
    every penalized coefficient is 0, the module note's definition), and the path starts from that fit (its first
    alpha's model optimum is that point: no move). Only a path with an unpenalized covariate and no given alphas pays
    the extra solve; every other path is unchanged."""
    var zero = List[Float64](length=max(p, 1), fill=0.0)
    var step = steps.evaluate(zero, spec.ties)
    var ll_null = ll_null_given if use_given_null else step.loglik
    var eps = mul(spec.tol, mul(-ll_null, 1.0 / Float64(n)))
    var used = 0
    var alphas = given.copy()
    if len(alphas) == 0:
        var free = False
        for k in range(p):  # small-loop(p: is any covariate unpenalized?)
            if not (factor[k] > 0.0):
                free = True
        if free:
            var fitted = cox_prox_newton(steps, zero, step, COXNET_BIG, factor, n, p, spec, eps, max(spec.max_iter, 1))
            used = fitted[0]
        alphas = cox_path_grid(step.grad, n, p, factor, spec)
    return cox_path_run(steps, n, p, scale, factor, alphas, spec, ll_null, zero^, step^, used)


def cox_path_run[S: CoxSteps](mut steps: S, n: Int, p: Int, scale: List[Float64], factor: List[Float64],
                              alphas: List[Float64], spec: CoxPathSpec, ll_null: Float64, var beta: List[Float64],
                              var step: CoxStep, used_before: Int) raises -> CoxPath:
    """The path on a column's prepared steps (module note): each alpha warm-started from the previous solution, the
    first from `beta` (whose step `step` is: beta = 0, or the unpenalized covariates' fit, `cox_path_steps`); the
    early stop shortens it. `ll_null` the null log-likelihood the deviance ratio and the tolerance read;
    `used_before` the coordinate passes already spent of max_iter."""
    var r = len(alphas)
    var path = CoxPath(r, p)
    path.ll_null = ll_null
    var eps = mul(spec.tol, mul(-path.ll_null, 1.0 / Float64(n)))
    var used = used_before
    var kept = r
    for i in range(r):  # driver-loop: over the path's alphas (serial by nature: each starts from the previous one)
        var fit = cox_prox_newton(steps, beta, step, alphas[i], factor, n, p, spec, eps,
                                  max(spec.max_iter - used, 1))
        used += fit[0]
        var ll = step.loglik
        path.alphas[i] = alphas[i]
        path.loglik[i] = ll
        path.dev_ratio[i] = 1.0 - ll / path.ll_null if path.ll_null != 0.0 else nan[DType.float64]()
        path.n_iter[i] = Float64(fit[0])
        path.converged[i] = 1.0 if fit[1] else 0.0
        var entered = 0
        for k in range(p):  # small-loop(p: the coefficients in the covariates' units)
            path.coef[i * p + k] = beta[k] / scale[k]
            if beta[k] != 0.0:
                entered += 1
        path.n_nonzero[i] = Float64(entered)
        if i >= COXNET_MIN_ALPHAS and path.dev_ratio[i - COXNET_MIN_ALPHAS + 1] / path.dev_ratio[i] > 0.999:
            kept = i + 1
            break
    path.r = kept
    return path^


def cox_path_host(x: F64P, t: F64P, e: F64P, w: F64P, codes: I32P, has_strata: Bool, k: Int, entry: F64P,
                  has_entry: Bool, n: Int, p: Int, factor: List[Float64], given: List[Float64],
                  spec: CoxPathSpec, plain: Bool) raises -> CoxPath:
    """The path on the host column: the shared preparation once (survival/cox.mojo `column_moments`,
    `cox_prepare` with the path's scale), the grid (unless `given` holds the alphas), then `cox_path_run` on
    `HostCoxSteps`. `plain`: no weights, strata or entry given (scikit-survival's null deviance applies)."""
    var moments = column_moments(x, n, p)
    var mean = moments[0].copy()
    var std = moments[1].copy()
    check_moments(F64P(unsafe_from_address=Int(std.unsafe_ptr())), p)
    var scale = cox_path_scale(std, n, p, spec.normalize)
    var d = cox_prepare(x, t, e, w, codes, has_strata, entry, has_entry, n, p, k, mean^, scale.copy())
    var steps = HostCoxSteps(d^)
    var ll_null = cox_null_loglik_positions(t, e, n) if plain else 0.0
    return cox_path_steps(steps, n, p, scale, factor, given, spec, ll_null, plain)
