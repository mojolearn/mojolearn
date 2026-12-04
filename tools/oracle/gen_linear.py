#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the linear-model fits that run on the x_linear fit entry (`mojolearn.PoissonRegressor`,
`GammaRegressor`, `TweedieRegressor`, `HuberRegressor`, `BayesianRidge`, `ARDRegression`, `Lars`, `LassoLars`,
`QuantileRegressor`, `IsotonicRegression`; lane oracle-G6, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linear.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/linear/ differ from what it would write (exit 1
when any does); with --write it rewrites them. scikit-learn is called here, offline, ONCE per regeneration, on the
float32-rounded inputs the door hands the native fit; nothing here is imported by a test or by the product.

The fixture's words are the door's request (bindings/x_linear_regressors_unpack.mojo, x_linear_isotonic_unpack.mojo):
`op` the fit route (GLM, HUBER, BAYES, ARD, LARS, QUANTILE, ISOTONIC: x_linear/door_run.mojo ALGO_*); `items` the
rows n; word D the features; words named IP_* are the request's int words and floats named FP_* its float words, in
the order the door lists them (the check appends them in the order they appear); FIT_INTERCEPT sizes the fit as the
door does (x_linear/door_run.mojo `xl_fit_sizes`). Input slot 0 is X (n x d, C order), slot 1 is y (n targets, then
n sample weights when IP_SW is 1). Output slot k compares the result words from word OUT<k>_AT on (the layouts in
each fit's docstring). The check (checks/native_tests/oracle_linear.mojo) runs x_linear/x_linear_host_impl.mojo
`x_linear_fit_host`, the host column the door's XL_OP_FIT reaches.

Tolerances. Our fits run in float32 and stop at a float32 resolution; the references run in float64 to a tolerance
far below it (tol 1e-10 or the solver's exact answer), so a reference is the optimum and the band is the float32
solver's distance from it, stated per case.
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn import linear_model as lm
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "linear"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linear.py --write"
SK = f"scikit-learn {sklearn.__version__}"
LINK = {"identity": 0, "log": 1}


def fx(name, function, call):
    return Fixture(FAMILY, "mojolearn." + name, f"{SK} {function}", call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def head(c, op, X, y, sw=None, fit_intercept=True):
    """items, op, D and FIT_INTERCEPT words and the X / y(+weights) slots; returns the float32-rounded operands."""
    X = f32(X)
    y = f32(y)
    n, d = X.shape
    c.items(n).op(op).word("D", d).word("FIT_INTERCEPT", 1 if fit_intercept else 0)
    c.input(X, d)
    if sw is None:
        c.input(y, 1)
        return X, y, None
    sw = f32(sw)
    c.input(np.concatenate([y, sw]), 1)
    return X, y, sw


def out(c, k, at, want, rtol, atol):
    c.word(f"OUT{k}_AT", at)
    c.output(np.atleast_1d(np.asarray(want, dtype=np.float64)), 1, rtol, atol)


def regression(r, n, d, noise=0.1, scale=1.0):
    X = r.normal(size=(n, d)) * scale
    w = r.uniform(-1.0, 1.0, size=d)
    y = X @ w + 0.5 + noise * r.normal(size=n)
    return X, y


# ------------------------------------------------------------------------------------------------- GLMs


def glm_case(f, name, X, y, sw, power, link, alpha, fit_intercept, why, rtol=2e-3, atol=2e-3):
    c = f.case(name)
    X, y, sw = head(c, "GLM", X, y, sw, fit_intercept)
    d = X.shape[1]
    # the door's words: ip [max_iter, fit_intercept, link, sample_weight]; fp [power, alpha, tol]
    c.word("IP_MAX_ITER", 100).word("IP_FIT_INTERCEPT", 1 if fit_intercept else 0).word("IP_LINK", link)
    c.word("IP_SW", 0 if sw is None else 1)
    c.float("FP_POWER", power).float("FP_ALPHA", alpha).float("FP_TOL", 1e-7)
    ref = lm.TweedieRegressor(power=power, link="log" if link == 1 else "identity", alpha=alpha,
                              fit_intercept=fit_intercept, solver="newton-cholesky", tol=1e-12, max_iter=1000)
    ref.fit(X, y, sample_weight=sw)
    out(c, 0, 0, ref.coef_, rtol, atol)
    out(c, 1, d, ref.intercept_, rtol, atol)
    c.why(why)
    return c


GLM_WHY = ("float32 Newton-Cholesky against float64 newton-cholesky at tol 1e-12 (the optimum): coefficients of "
           "order 1 on a problem of condition ~10, so 2e-3 covers the float32 objective's resolution at the stop")


def gen_glm(name, power, ydraw):
    f = fx(name, f"sklearn.linear_model.TweedieRegressor(power={power}) solver='newton-cholesky' tol=1e-12 (the "
           f"{name} objective: same loss, link and alpha/2 |w|^2)", f"mojolearn.{name}(...).fit(X, y, sample_weight)")
    r = rng(name)
    X = r.normal(size=(300, 4)) * 0.5
    eta = X @ np.array([0.4, -0.3, 0.2, 0.0]) + 0.3
    y = ydraw(r, eta)
    glm_case(f, "random", X, y, None, power, 1, 0.1, True, GLM_WHY)
    glm_case(f, "alpha_zero", X, y, None, power, 1, 0.0, True, GLM_WHY + "; alpha 0: the unpenalized optimum")
    glm_case(f, "no_intercept", X, y, None, power, 1, 0.05, False, GLM_WHY)
    sw = r.uniform(0.2, 2.0, size=len(y))
    glm_case(f, "sample_weight", X, y, sw, power, 1, 0.1, True,
             GLM_WHY + "; weights: the objective is (1/sum w) sum w loss (theirs)")
    glm_case(f, "one_feature", X[:, :1], y, None, power, 1, 0.1, True, GLM_WHY)
    big_alpha = glm_case(f, "large_alpha", X, y, None, power, 1, 100.0, True,
                         GLM_WHY + "; alpha 100 drives the weights to ~1e-3 (an absolute band)")
    del big_alpha
    # a target outside the loss's range: the fit is refused in the converged word (-1), coefficients zero
    c = f.case("target_out_of_range")
    bad = y.copy()
    bad[3] = -1.0
    Xb, _, _ = head(c, "GLM", X, bad, None, True)
    c.word("IP_MAX_ITER", 100).word("IP_FIT_INTERCEPT", 1).word("IP_LINK", 1).word("IP_SW", 0)
    c.float("FP_POWER", power).float("FP_ALPHA", 0.1).float("FP_TOL", 1e-7)
    out(c, 0, Xb.shape[1] + 2, -1.0, 0.0, 0.0)
    c.why("a negative target is outside the range of the loss (theirs: ValueError from _check_y); the native fit "
          "writes -1 in the converged word and the door raises")
    return f


def gen_poisson():
    return gen_glm("PoissonRegressor", 1.0, lambda r, eta: r.poisson(np.exp(eta)).astype(np.float64))


def gen_gamma():
    return gen_glm("GammaRegressor", 2.0, lambda r, eta: r.gamma(4.0, np.exp(eta) / 4.0))


def gen_tweedie():
    f = gen_glm("TweedieRegressor", 1.5,
                lambda r, eta: r.poisson(np.exp(eta)) * r.gamma(2.0, 0.5, size=eta.shape) + 0.0)
    r = rng("tweedie-extra")
    X, y = regression(r, 200, 3)
    glm_case(f, "power0_identity", X, y, None, 0.0, 0, 0.1, True,
             GLM_WHY + "; power 0 with the identity link is ridge with alpha/2 |w|^2 on the mean loss")
    Xp = r.normal(size=(300, 3)) * 0.4
    yp = r.wald(np.exp(Xp @ np.array([0.2, -0.1, 0.3]) + 0.5), 4.0)
    glm_case(f, "power3_inverse_gaussian", Xp, yp, None, 3.0, 1, 0.05, True, GLM_WHY)
    return f


# ------------------------------------------------------------------------------------------------- Huber


def gen_huber():
    f = fx("HuberRegressor", "sklearn.linear_model.HuberRegressor tol=1e-10 max_iter=10000",
           "mojolearn.HuberRegressor(...).fit(X, y, sample_weight)")
    r = rng("huber")
    X, y = regression(r, 300, 4, noise=0.3)
    y[::25] += r.choice([-8.0, 8.0], size=len(y[::25]))
    why = ("float32 L-BFGS against float64 L-BFGS-B at tol 1e-10 over the joint (w, sigma) objective: 5e-3 covers "
           "the float32 gradient's resolution at the stop; scale_ is the fitted sigma")

    def case(name, X, y, sw, eps, alpha, fi):
        c = f.case(name)
        X, y, sw = head(c, "HUBER", X, y, sw, fi)
        d = X.shape[1]
        c.word("IP_MAX_ITER", 1000).word("IP_FIT_INTERCEPT", 1 if fi else 0).word("IP_SW", 0 if sw is None else 1)
        c.float("FP_EPSILON", eps).float("FP_ALPHA", alpha).float("FP_TOL", 1e-7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = lm.HuberRegressor(epsilon=eps, alpha=alpha, fit_intercept=fi, tol=1e-10, max_iter=10000)
            ref.fit(X, y, sample_weight=sw)
        out(c, 0, 0, ref.coef_, 5e-3, 5e-3)
        out(c, 1, d, ref.intercept_, 5e-3, 5e-3)
        out(c, 2, d + 1, ref.scale_, 5e-3, 5e-3)
        c.why(why)

    case("outliers", X, y, None, 1.35, 1e-4, True)
    case("no_intercept", X, y, None, 1.35, 1e-4, False)
    case("epsilon_2", X, y, None, 2.0, 1e-3, True)
    case("sample_weight", X, y, r.uniform(0.5, 1.5, size=len(y)), 1.35, 1e-4, True)
    case("strong_alpha", X, y, None, 1.35, 10.0, True)
    return f


# ------------------------------------------------------------------------------------------------- Bayesian


def gen_bayes():
    f = fx("BayesianRidge", "sklearn.linear_model.BayesianRidge tol=1e-10 max_iter=10000",
           "mojolearn.BayesianRidge(...).fit(X, y, sample_weight)")
    r = rng("bayes")
    why = ("float32 evidence iterations against float64 at tol 1e-10: coef, intercept and the precisions alpha_ and "
           "lambda_ are fixed points the float32 loop reaches to ~1e-4 relative; 2e-3 covers the stop at our tol")

    def case(name, X, y, sw, fi, a_init=None, l_init=None):
        c = f.case(name)
        X, y, sw = head(c, "BAYES", X, y, sw, fi)
        d = X.shape[1]
        c.word("IP_MAX_ITER", 300).word("IP_FIT_INTERCEPT", 1 if fi else 0).word("IP_SW", 0 if sw is None else 1)
        c.float("FP_TOL", 1e-7).float("FP_ALPHA_1", 1e-6).float("FP_ALPHA_2", 1e-6).float("FP_LAMBDA_1", 1e-6)
        c.float("FP_LAMBDA_2", 1e-6).float("FP_ALPHA_INIT", -1.0 if a_init is None else a_init)
        c.float("FP_LAMBDA_INIT", -1.0 if l_init is None else l_init)
        ref = lm.BayesianRidge(fit_intercept=fi, tol=1e-10, max_iter=10000, alpha_init=a_init, lambda_init=l_init)
        ref.fit(X, y, sample_weight=sw)
        out(c, 0, 0, ref.coef_, 2e-3, 2e-3)
        out(c, 1, d, ref.intercept_, 2e-3, 2e-3)
        out(c, 2, d + 1, ref.alpha_, 2e-3, 0.0)
        out(c, 3, d + 2, ref.lambda_, 2e-3, 0.0)
        c.why(why)

    X, y = regression(r, 200, 5, noise=0.3)
    case("random", X, y, None, True)
    case("no_intercept", X, y, None, False)
    case("sample_weight", X, y, r.uniform(0.5, 2.0, size=len(y)), True)
    case("inits", X, y, None, True, a_init=2.0, l_init=0.5)
    Xw, yw = regression(r, 40, 12, noise=1.0)
    case("few_rows", Xw, yw, None, True)
    return f


def gen_ard():
    f = fx("ARDRegression", "sklearn.linear_model.ARDRegression tol=1e-10 max_iter=10000",
           "mojolearn.ARDRegression(...).fit(X, y)")
    r = rng("ard")
    why = ("float32 ARD iterations against float64 at tol 1e-10: the kept coefficients and alpha_ are fixed points "
           "the float32 loop reaches to ~1e-4; a pruned feature's coefficient is exactly 0 in both; 5e-3 covers the "
           "stop at our tol")

    def case(name, X, y, fi, thr=1e4):
        c = f.case(name)
        X, y, _ = head(c, "ARD", X, y, None, fi)
        d = X.shape[1]
        c.word("IP_MAX_ITER", 300).word("IP_FIT_INTERCEPT", 1 if fi else 0)
        c.float("FP_TOL", 1e-7).float("FP_ALPHA_1", 1e-6).float("FP_ALPHA_2", 1e-6).float("FP_LAMBDA_1", 1e-6)
        c.float("FP_LAMBDA_2", 1e-6).float("FP_THRESHOLD_LAMBDA", thr)
        ref = lm.ARDRegression(fit_intercept=fi, tol=1e-10, max_iter=10000, threshold_lambda=thr).fit(X, y)
        out(c, 0, 0, ref.coef_, 5e-3, 5e-3)
        out(c, 1, d, ref.intercept_, 5e-3, 5e-3)
        out(c, 2, d + 1, ref.alpha_, 5e-3, 0.0)
        c.why(why)

    X = r.normal(size=(200, 5))
    y = X @ np.array([1.0, -2.0, 0.0, 0.5, 0.0]) + 1.0 + 0.1 * r.normal(size=200)
    case("sparse_truth", X, y, True)
    case("no_intercept", X, y, False)
    Xd, yd = regression(r, 150, 3, noise=0.2)
    case("dense_truth", Xd, yd, True)
    return f


# ------------------------------------------------------------------------------------------------- LARS


def gen_lars_family(name, lasso):
    ref_name = "LassoLars" if lasso else "Lars"
    f = fx(name, f"sklearn.linear_model.{ref_name}", f"mojolearn.{name}(...).fit(X, y)")
    r = rng(name)
    why = ("the LARS path is a finite algorithm: the same steps in float32 against float64; 2e-4 relative covers a "
           "float32 Cholesky of a well-conditioned Gram; n_iter_ is an exact count")

    def case(name_, X, y, fi, max_iter, alpha=0.0, positive=False):
        c = f.case(name_)
        X, y, _ = head(c, "LARS", X, y, None, fi)
        d = X.shape[1]
        c.word("IP_MAX_ITER", max_iter).word("IP_FIT_INTERCEPT", 1 if fi else 0).word("IP_LASSO", 1 if lasso else 0)
        c.word("IP_POSITIVE", 1 if positive else 0)
        c.float("FP_ALPHA_MIN", alpha)
        if lasso:
            ref = lm.LassoLars(alpha=alpha, fit_intercept=fi, max_iter=max_iter, positive=positive).fit(X, y)
        else:
            ref = lm.Lars(fit_intercept=fi, n_nonzero_coefs=max_iter).fit(X, y)
        out(c, 0, 0, ref.coef_, 2e-4, 2e-4)
        out(c, 1, d, ref.intercept_, 2e-4, 2e-4)
        out(c, 2, d + 1, ref.n_iter_, 0.0, 0.0)
        if lasso:
            out(c, 3, d + 2, ref.alphas_[-1], 2e-4, 1e-6)
        c.why(why + ("; alpha_ is the path's last alpha (theirs alphas_[-1])" if lasso else ""))

    X, y = regression(r, 120, 6, noise=0.2)
    if lasso:
        case("alpha_0_05", X, y, True, 500, alpha=0.05)
        case("alpha_0_3", X, y, True, 500, alpha=0.3)
        case("no_intercept", X, y, False, 500, alpha=0.05)
        case("positive", X, y, True, 500, alpha=0.05, positive=True)
        case("max_iter_2", X, y, True, 2, alpha=0.01)
    else:
        case("full_path", X, y, True, 500)
        case("two_nonzero", X, y, True, 2)
        case("no_intercept", X, y, False, 500)
        Xs, ys = regression(r, 80, 3, noise=0.05)
        case("three_features", Xs, ys, True, 500)
    return f


def gen_lars():
    return gen_lars_family("Lars", False)


def gen_lassolars():
    return gen_lars_family("LassoLars", True)


# ------------------------------------------------------------------------------------------------- quantile


def gen_quantile():
    f = fx("QuantileRegressor", "sklearn.linear_model.QuantileRegressor solver='highs' (the exact LP optimum)",
           "mojolearn.QuantileRegressor(...).fit(X, y, sample_weight)")
    r = rng("quantile")
    why = ("our ADMM (float32, the default tol 1e-4: eps_rel 1e-4, eps_abs 1e-6, at most 5000 iterations) against "
           "the exact LP optimum (HiGHS); a unique optimum on continuous data; 1e-2 covers ADMM's stop at eps_rel")

    def case(name, X, y, sw, q, alpha, fi):
        c = f.case(name)
        X, y, sw = head(c, "QUANTILE", X, y, sw, fi)
        d = X.shape[1]
        tol = 1e-4
        c.word("IP_MAX_ITER", 5000).word("IP_FIT_INTERCEPT", 1 if fi else 0).word("IP_SW", 0 if sw is None else 1)
        c.float("FP_QUANTILE", q).float("FP_ALPHA", alpha).float("FP_EPS_ABS", tol / 100.0).float("FP_EPS_REL", tol)
        c.float("FP_UNREAD", 1.0)
        ref = lm.QuantileRegressor(quantile=q, alpha=alpha, fit_intercept=fi, solver="highs").fit(X, y, sample_weight=sw)
        out(c, 0, 0, ref.coef_, 1e-2, 1e-2)
        out(c, 1, d, ref.intercept_, 1e-2, 1e-2)
        c.why(why)

    X, y = regression(r, 200, 3, noise=0.5)
    case("median", X, y, None, 0.5, 0.0, True)
    case("q90", X, y, None, 0.9, 0.0, True)
    case("q10_alpha", X, y, None, 0.1, 0.01, True)
    case("no_intercept", X, y, None, 0.5, 0.0, False)
    case("sample_weight", X, y, r.uniform(0.5, 2.0, size=len(y)), 0.5, 0.0, True)
    return f


# ------------------------------------------------------------------------------------------------- isotonic


def gen_isotonic():
    f = fx("IsotonicRegression", "sklearn.isotonic.IsotonicRegression",
           "mojolearn.IsotonicRegression(increasing=..., y_min=..., y_max=...).fit(X, y, sample_weight)")
    r = rng("isotonic")
    why = ("pool-adjacent-violators is exact up to the float32 pooled means (sums of at most n float32 products); "
           "1e-5 relative covers them; the threshold count is exact")

    def case(name, x, y, sw=None, increasing=True, y_min=None, y_max=None):
        c = f.case(name)
        X, y, sw = head(c, "ISOTONIC", np.asarray(x).reshape(-1, 1), y, sw, False)
        n = len(y)
        c.word("IP_INCREASING", 1 if increasing else 0).word("IP_HAS_Y_MIN", 0 if y_min is None else 1)
        c.word("IP_HAS_Y_MAX", 0 if y_max is None else 1).word("IP_SW", 0 if sw is None else 1)
        c.float("FP_Y_MIN", 0.0 if y_min is None else y_min).float("FP_Y_MAX", 0.0 if y_max is None else y_max)
        ref = IsotonicRegression(increasing=increasing, y_min=y_min, y_max=y_max).fit(X[:, 0], y, sample_weight=sw)
        m = len(ref.X_thresholds_)
        out(c, 0, 0, m, 0.0, 0.0)
        out(c, 1, 1, ref.X_min_, 0.0, 0.0)
        out(c, 2, 2, ref.X_max_, 0.0, 0.0)
        out(c, 3, 3, ref.X_thresholds_, 1e-6, 0.0)
        out(c, 4, 3 + n, ref.y_thresholds_, 1e-5, 1e-6)
        c.why(why)

    x = r.uniform(0, 10, size=80)
    y = np.log1p(x) + 0.3 * r.normal(size=80)
    case("increasing", x, y)
    case("decreasing", x, -y, increasing=False)
    case("bounds", x, y, y_min=0.5, y_max=2.0)
    case("sample_weight", x, y, sw=r.uniform(0.1, 3.0, size=80))
    xt = np.repeat(np.arange(10.0), 4)
    case("tied_x", xt, xt * 0.2 + r.normal(size=40) * 0.5)
    case("already_monotone", np.arange(12.0), np.arange(12.0) * 0.5)
    case("constant_y", np.arange(9.0), np.full(9, 2.5))
    return f


BUILDERS = [gen_poisson, gen_gamma, gen_tweedie, gen_huber, gen_bayes, gen_ard, gen_lars, gen_lassolars,
            gen_quantile, gen_isotonic]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
