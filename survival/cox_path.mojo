# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COX ELASTIC-NET REGULARIZATION PATH (lane NEW-BIOMED, 2026-12-06): a SEQUENCE of penalty strengths fitted on
the existing Cox estimator's solver (survival/cox.mojo: the same data preparation, the same step on either column,
the same Newton loop `cox_newton` and penalty `cox_penalize`), the companion of CoxPHFitter that scikit-survival's
CoxnetSurvivalAnalysis and glmnet's Cox family offer: alphas_, coef_path, the deviance ratio, the iterations.

THE PROBLEM AT EACH alpha (CoxPHFitter's scale, which is glmnet's and scikit-survival's: the log partial likelihood
divided by n against the penalty): maximize over the STANDARDIZED coefficients beta
    loglik(beta) - n alpha sum_k f_k (l1_ratio softabs(beta_k) + (1 - l1_ratio) beta_k^2 / 2)
f_k the penalty_factor (0: an unpenalized covariate). The covariates are standardized (mean, standard deviation with
ddof 1) as CoxPHFitter's fit; the published coefficients are in the covariates' units (beta / std).
DIFFERENCES FROM COORDINATE DESCENT (scikit-survival, glmnet), stated because the user will see them: the existing
solver is Newton-Raphson with lifelines' smoothed absolute value (softabs, sharpness 1.3^iteration), so an L1
coefficient that coordinate descent sets exactly to 0 comes out NEAR 0 here (its size shrinks with the sharpness
reached); `n_nonzero` counts the coefficients with |beta| above NONZERO_TOL (standardized units). Strong-rule
screening is not applied: it is sound only for the exact L1 problem (a screened coefficient fixed at 0 is not the
smoothed problem's optimum), and the Newton step already costs O(n p^2) for every coefficient at once.

THE GRID (scikit-survival's): alpha_max = max_k |grad_k(0)| / (n l1_ratio f_k) over the penalized covariates (the
smallest alpha at which every penalized coefficient of the exact L1 problem is 0), then n_alphas values down to
alpha_max * alpha_min_ratio, evenly spaced in log scale; alpha_min_ratio None ('auto'): 0.01 when n < p, else 1e-4.
Given alphas are used as given (descending is the useful order for warm starts; the caller's order is kept).

WARM STARTS: alpha i starts from alpha i - 1's solution. The path is therefore SERIAL BY NATURE over the alphas (each
fit starts where the previous one ended); every fit's step is the shared step, parallel over rows and tie groups on
the host cores or the device. The data preparation (sorts, groups, standardized rows) is made ONCE for the whole path.

THE DEVIANCE RATIO (glmnet's dev.ratio): 1 - (ll_sat - ll(beta)) / (ll_sat - ll(0)) with the unpenalized log partial
likelihood ll and ll_sat = 0 (the saturated model of the partial likelihood without ties; glmnet's convention),
i.e. 1 - ll(beta) / ll(0). Its unpenalized ll is one more evaluation of the step per alpha.
"""
from std.math import nan
from survival.common import F64P, I32P, mul, logd, expd
from survival.cox import (
    CoxSteps, CoxNewton, CoxOptions, HostCoxSteps, cox_newton, cox_prepare, column_moments, COX_EFRON,
)
from survival.run import check_moments

#: |beta| (standardized) above which a coefficient counts as entered (`n_nonzero`): the smoothed L1 leaves a
#: coefficient the exact problem zeroes at about 1 / (sharpness) times its gradient scale, far below this
comptime NONZERO_TOL = 1.0e-4


struct CoxPathSpec(Copyable, Movable):
    """The path's settings (the function's words)."""
    var l1_ratio: Float64
    var n_alphas: Int
    var alpha_min_ratio: Float64    # <= 0: 'auto'
    var ties: Int
    var step_size: Float64
    var precision: Float64
    var r_precision: Float64
    var max_steps: Int

    def __init__(out self):
        self.l1_ratio = 0.5
        self.n_alphas = 100
        self.alpha_min_ratio = -1.0
        self.ties = COX_EFRON
        self.step_size = 0.95
        self.precision = 1.0e-7
        self.r_precision = 1.0e-9
        self.max_steps = 500


struct CoxPath(Movable):
    """The fitted path, one entry per alpha (r of them): coef (r x p, covariates' units), the unpenalized
    log-likelihood, the deviance ratio, the Newton iterations, whether a convergence rule stopped them, the entered
    coefficients."""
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


def cox_path_grid(grad0: List[Float64], n: Int, p: Int, factor: List[Float64], spec: CoxPathSpec) raises -> List[Float64]:
    """scikit-survival's alpha grid (module note, THE GRID) from the gradient at zero (standardized units)."""
    if not (spec.l1_ratio > 0.0 and spec.l1_ratio <= 1.0):
        raise Error("ValueError: l1_ratio must be in interval ]0;1], got " + String(spec.l1_ratio)
            + " (the grid's largest alpha divides by it; give alphas for a ridge path)")
    if spec.n_alphas < 1:
        raise Error("ValueError: n_alphas must be a positive integer")
    var top = 0.0
    var any_pen = False
    for k in range(p):  # small-loop(p: the penalized covariates)
        if factor[k] > 0.0:
            any_pen = True
            var v = abs(grad0[k]) / mul(mul(Float64(n), spec.l1_ratio), factor[k])
            if v > top:
                top = v
    if not any_pen or not (top > 0.0):
        raise Error("ValueError: the largest alpha is 0: no penalized covariate moves the partial likelihood at zero")
    var ratio = spec.alpha_min_ratio
    if not (ratio > 0.0):
        ratio = 0.01 if n < p else 1.0e-4
    var out = List[Float64](length=spec.n_alphas, fill=top)
    if spec.n_alphas > 1:
        var step = logd(ratio) / Float64(spec.n_alphas - 1)
        for i in range(1, spec.n_alphas):  # small-loop(n_alphas: the log-spaced grid)
            out[i] = expd(logd(top) + mul(Float64(i), step))
    return out^


def cox_path_run[S: CoxSteps](mut steps: S, n: Int, p: Int, std: List[Float64], factor: List[Float64],
                              alphas: List[Float64], spec: CoxPathSpec) raises -> CoxPath:
    """The path on a column's prepared steps (module note): each alpha warm-started from the previous solution."""
    var r = len(alphas)
    var out = CoxPath(r, p)
    var zero = List[Float64](length=max(p, 1), fill=0.0)
    out.ll_null = steps.evaluate(zero, spec.ties).loglik
    var opts = CoxOptions(spec.ties, spec.l1_ratio, spec.step_size, spec.precision, spec.r_precision, spec.max_steps)
    var beta = List[Float64](length=max(p, 1), fill=0.0)
    for i in range(r):  # driver-loop: over the path's alphas (serial by nature: each starts from the previous one)
        var pen = List[Float64](length=max(p, 1), fill=0.0)
        for k in range(p):  # small-loop(p: each coefficient's penalty)
            pen[k] = mul(alphas[i], factor[k])
        var fit = cox_newton(steps, p, n, beta.copy(), pen, opts)
        beta = fit.beta.copy()
        var ll = steps.evaluate(beta, spec.ties).loglik
        out.alphas[i] = alphas[i]
        out.loglik[i] = ll
        out.dev_ratio[i] = 1.0 - ll / out.ll_null if out.ll_null != 0.0 else nan[DType.float64]()
        out.n_iter[i] = Float64(fit.iterations)
        out.converged[i] = 1.0 if fit.converged else 0.0
        var entered = 0
        for k in range(p):  # small-loop(p: the coefficients in the covariates' units)
            out.coef[i * p + k] = beta[k] / std[k]
            if abs(beta[k]) > NONZERO_TOL:
                entered += 1
        out.n_nonzero[i] = Float64(entered)
    return out^


def cox_path_host(x: F64P, t: F64P, e: F64P, w: F64P, codes: I32P, has_strata: Bool, k: Int, entry: F64P,
                  has_entry: Bool, n: Int, p: Int, factor: List[Float64], given: List[Float64],
                  spec: CoxPathSpec) raises -> CoxPath:
    """The path on the host column: the shared preparation once (survival/cox.mojo `column_moments`,
    `cox_prepare`), the grid (unless `given` holds the alphas), then `cox_path_run` on `HostCoxSteps`."""
    var moments = column_moments(x, n, p)
    var mean = moments[0].copy()
    var std = moments[1].copy()
    check_moments(F64P(unsafe_from_address=Int(std.unsafe_ptr())), p)
    var d = cox_prepare(x, t, e, w, codes, has_strata, entry, has_entry, n, p, k, mean^, std.copy())
    var steps = HostCoxSteps(d^)
    var alphas = given.copy()
    if len(alphas) == 0:
        var zero = List[Float64](length=max(p, 1), fill=0.0)
        var grad0 = steps.evaluate(zero, spec.ties).grad.copy()
        alphas = cox_path_grid(grad0, n, p, factor, spec)
    return cox_path_run(steps, n, p, std, factor, alphas, spec)
