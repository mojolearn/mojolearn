#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the linear-model fits that run on the x_linear fit entry (`mojolearn.PoissonRegressor`,
`GammaRegressor`, `TweedieRegressor`, `HuberRegressor`, `BayesianRidge`, `ARDRegression`, `Lars`, `LassoLars`,
`QuantileRegressor`, `IsotonicRegression`; lane oracle-G6, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linear.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/linear/ differ from what it would write (exit 1
when any does); with --write it rewrites them. scikit-learn is called here, offline, ONCE per regeneration, on the
float32-rounded inputs the door hands the native fit; nothing here is imported by a test or by the product.

The fixture's words are the door's request (bindings/x_linear_regressors_unpack.mojo; isotonic: x_linear/xlinear_member.mojo `_isotonic_fit`):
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
        ref = lm.QuantileRegressor(quantile=q, alpha=alpha, fit_intercept=fi, solver="highs")
        ref.fit(X, y, sample_weight=sw)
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


# ------------------------------------------------------------------------------------------------- SGD family

SGD_CLF_LOSS = {"hinge": 0, "log_loss": 1, "modified_huber": 2, "squared_hinge": 3, "perceptron": 4}
SGD_REG_LOSS = {"squared_error": 10, "huber": 11, "epsilon_insensitive": 12, "squared_epsilon_insensitive": 13}
SGD_PENALTY = {None: 0, "l2": 1, "l1": 2, "elasticnet": 3}
SGD_LR = {"constant": 0, "optimal": 1, "invscaling": 2, "adaptive": 3, "pa1": 5, "pa2": 6}
SGD_WHY = ("the per-sample SGD (batch_size=0, shuffle=False, tol=None: a fixed number of epochs in row order, "
           "scikit-learn's _plain_sgd schedule) in float32 against scikit-learn's float64: the same updates, so "
           "1e-3 covers the float32 rounding over a few hundred steps")


def sgd_case(f, name, X, y, n_classes, loss_code, penalty, lr, alpha, l1_ratio, eta0, power_t, epsilon, fi, epochs,
             ref, sw=None, one_class=False):
    """The door's words (bindings/x_linear_sgd_unpack.mojo `_xl_sgd_build`) and the reference's coef / intercept.
    For the one-class model the intercept slot holds offset_ itself (x_linear/sgd.mojo `sgd_one` stores
    `oc_offset` = 1 - intercept there; bindings read it as offset_), so the reference's offset_ is compared as is.
    (oracle-1, 2026-12-05: the slot was compared with 1 - offset_, the internal intercept, which no word holds.)"""
    c = f.case(name)
    X, y, sw = head(c, "SGD", X, y, sw, fi)
    d = X.shape[1]
    problems = n_classes if n_classes > 2 else 1
    c.word("PROBLEMS", problems)
    for k, v in (("N_CLASSES", n_classes), ("LOSS", loss_code), ("PENALTY", SGD_PENALTY[penalty]), ("LR", SGD_LR[lr]),
                 ("FIT_INTERCEPT", 1 if fi else 0), ("MAX_ITER", epochs), ("N_ITER_NO_CHANGE", 5), ("SHUFFLE", 0),
                 ("SEED_LO", 0), ("SEED_HI", 0), ("SW", 0 if sw is None else 1), ("CW", 0), ("BATCH", 0),
                 ("BATCH_SUM", 0)):
        c.word("IP_" + k, v)
    for k, v in (("ALPHA", alpha), ("L1_RATIO", l1_ratio), ("ETA0", eta0), ("POWER_T", power_t),
                 ("EPSILON", epsilon), ("TOL", -3.0e38)):
        c.float("FP_" + k, v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if one_class:
            ref.fit(X)
        elif sw is None:
            ref.fit(X, y)
        else:
            ref.fit(X, y, sample_weight=sw)
    out(c, 0, 0, np.asarray(ref.coef_).ravel(), 1e-3, 1e-3)
    if one_class:
        out(c, 1, problems * d, np.asarray(ref.offset_).ravel(), 1e-3, 1e-3)
    elif fi:
        out(c, 1, problems * d, np.asarray(ref.intercept_).ravel(), 1e-3, 1e-3)
    c.why(SGD_WHY)


def clf_data(r, n, d, k):
    X = r.normal(size=(n, d))
    W = r.normal(size=(k, d))
    y = np.argmax(X @ W.T + 0.5 * r.normal(size=(n, k)), axis=1) if k > 2 else (X @ W[0] + 0.3 * r.normal(size=n) > 0)
    return X, y.astype(np.float64)


def gen_sgd_regressor():
    f = fx("SGDRegressor", "sklearn.linear_model.SGDRegressor shuffle=False tol=None (per sample)",
           "mojolearn.SGDRegressor(batch_size=0, shuffle=False, tol=None, ...).fit(X, y, sample_weight)")
    r = rng("sgdreg")
    X, y = regression(r, 120, 4, noise=0.2)
    for name, loss, pen, lr, eta0, sw in (("squared_l2_invscaling", "squared_error", "l2", "invscaling", 0.01, None),
                                          ("huber_constant", "huber", "l2", "constant", 0.005, None),
                                          ("eps_insensitive_l1", "epsilon_insensitive", "l1", "invscaling", 0.02, None),
                                          ("elasticnet_weighted", "squared_error", "elasticnet", "invscaling", 0.01,
                                           r.uniform(0.5, 1.5, size=120)),
                                          ("optimal_rate", "squared_error", "l2", "optimal", 0.01, None)):
        # The optimal rate starts at eta = alpha^(-1/4) (scikit-learn's _plain_sgd `typw`; 5.6 at alpha 1e-3) and the
        # intercept steps like a unit feature, so every squared-loss step with eta (1 + |x|^2) > 2 overshoots: at
        # alpha 1e-3 on unit-variance rows both fits ran into the 1e12 gradient clip, where the clipped sign walk
        # cannot be followed across float32 and float64 (oracle-1, 2026-12-05: both answers ~1e12, signs differing).
        # The optimal case therefore takes alpha 0.3 (eta 1.35 at the first step) on rows scaled by 0.1 (|x|^2 below
        # 0.15): eta (1 + |x|^2) < 1.6 from the first step, a contraction, so the schedule is what the case compares.
        alpha = 0.3 if lr == "optimal" else 1e-3
        xs = 0.1 * X if lr == "optimal" else X
        ref = lm.SGDRegressor(loss=loss, penalty=pen, alpha=alpha, l1_ratio=0.15, learning_rate=lr, eta0=eta0,
                              power_t=0.25, epsilon=0.1, max_iter=5, tol=None, shuffle=False)
        sgd_case(f, name, xs, y, 0, SGD_REG_LOSS[loss], pen, lr, alpha, 0.15, eta0, 0.25, 0.1, True, 5, ref, sw=sw)
    return f


def gen_sgd_classifier():
    f = fx("SGDClassifier", "sklearn.linear_model.SGDClassifier shuffle=False tol=None (per sample, one-vs-rest)",
           "mojolearn.SGDClassifier(batch_size=0, shuffle=False, tol=None, ...).fit(X, y, sample_weight)")
    r = rng("sgdclf")
    Xb, yb = clf_data(r, 100, 3, 2)
    Xm, ym = clf_data(r, 120, 3, 3)
    for name, X, y, k, loss, lr in (("hinge_binary_optimal", Xb, yb, 2, "hinge", "optimal"),
                                    ("log_binary_constant", Xb, yb, 2, "log_loss", "constant"),
                                    ("modified_huber_multiclass", Xm, ym, 3, "modified_huber", "invscaling"),
                                    ("squared_hinge_multiclass", Xm, ym, 3, "squared_hinge", "constant")):
        ref = lm.SGDClassifier(loss=loss, penalty="l2", alpha=1e-3, learning_rate=lr, eta0=0.01, power_t=0.5,
                               max_iter=4, tol=None, shuffle=False)
        sgd_case(f, name, X, y, k, SGD_CLF_LOSS[loss], "l2", lr, 1e-3, 0.15, 0.01, 0.5, 0.1, True, 4, ref)
    return f


def gen_perceptron():
    f = fx("Perceptron", "sklearn.linear_model.Perceptron shuffle=False tol=None",
           "mojolearn.Perceptron(batch_size=0, shuffle=False, tol=None, ...).fit(X, y)")
    r = rng("perceptron")
    Xb, yb = clf_data(r, 80, 3, 2)
    Xm, ym = clf_data(r, 90, 3, 3)
    for name, X, y, k, pen in (("binary", Xb, yb, 2, None), ("multiclass_l2", Xm, ym, 3, "l2")):
        ref = lm.Perceptron(penalty=pen, alpha=1e-4, eta0=1.0, max_iter=3, tol=None, shuffle=False)
        sgd_case(f, name, X, y, k, SGD_CLF_LOSS["perceptron"], pen, "constant", 1e-4, 0.15, 1.0, 0.5, 0.1, True, 3,
                 ref)
    return f


def gen_pa_classifier():
    f = fx("PassiveAggressiveClassifier", "sklearn.linear_model.PassiveAggressiveClassifier shuffle=False tol=None",
           "mojolearn.PassiveAggressiveClassifier(batch_size=0, shuffle=False, tol=None, ...).fit(X, y)")
    r = rng("pa_clf")
    Xb, yb = clf_data(r, 80, 3, 2)
    Xm, ym = clf_data(r, 90, 3, 3)
    for name, X, y, k, loss in (("pa1_binary", Xb, yb, 2, "hinge"), ("pa2_multiclass", Xm, ym, 3, "squared_hinge")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = lm.PassiveAggressiveClassifier(C=0.5, loss=loss, max_iter=3, tol=None, shuffle=False)
        sgd_case(f, name, X, y, k, SGD_CLF_LOSS["hinge"], None, "pa1" if loss == "hinge" else "pa2", 1.0, 0.0, 0.5,
                 0.5, 0.1, True, 3, ref)
    return f


def gen_pa_regressor():
    f = fx("PassiveAggressiveRegressor", "sklearn.linear_model.PassiveAggressiveRegressor shuffle=False tol=None",
           "mojolearn.PassiveAggressiveRegressor(batch_size=0, shuffle=False, tol=None, ...).fit(X, y)")
    r = rng("pa_reg")
    X, y = regression(r, 100, 3, noise=0.2)
    for name, loss in (("pa1", "epsilon_insensitive"), ("pa2", "squared_epsilon_insensitive")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = lm.PassiveAggressiveRegressor(C=0.5, loss=loss, epsilon=0.1, max_iter=3, tol=None, shuffle=False)
        sgd_case(f, name, X, y, 0, SGD_REG_LOSS["epsilon_insensitive"], None, "pa1" if name == "pa1" else "pa2", 1.0,
                 0.0, 0.5, 0.5, 0.1, True, 3, ref)
    return f


def gen_one_class():
    f = fx("SGDOneClassSVM", "sklearn.linear_model.SGDOneClassSVM shuffle=False tol=None",
           "mojolearn.SGDOneClassSVM(batch_size=0, shuffle=False, tol=None, ...).fit(X)")
    r = rng("ocsvm")
    X = r.normal(size=(100, 3)) + 1.0
    for name, lr, nu in (("optimal", "optimal", 0.5), ("constant_nu_0_2", "constant", 0.2)):
        ref = lm.SGDOneClassSVM(nu=nu, learning_rate=lr, eta0=0.01, power_t=0.5, max_iter=3, tol=None,
                                shuffle=False)
        sgd_case(f, name, X, np.zeros(len(X)), 1, SGD_CLF_LOSS["hinge"], "l2", lr, nu, 0.0, 0.01, 0.5, 0.1, True, 3,
                 ref, one_class=True)
    return f


# ------------------------------------------------------------------------------------------------- ridge routes


def codes_as_words(codes):
    """int32 class codes as the float32 words of their bits (the door's 32-bit code words)."""
    return np.asarray(codes, dtype=np.int32).view(np.float32).astype(np.float64)


def gen_ridge_classifier():
    f = fx("RidgeClassifier", "sklearn.linear_model.RidgeClassifier", "mojolearn.RidgeClassifier(...).fit(X, y, "
           "sample_weight)")
    r = rng("ridgeclf")
    why = ("a closed-form ridge solve of the +-1 targets in float32 (float-float refinement) against float64: "
           "1e-4 relative")

    def case(name, X, y, k, alpha, fi, sw=None):
        c = f.case(name)
        X = f32(X)
        n, d = X.shape
        t = 1 if k == 2 else k
        c.items(n).op("RIDGE").word("D", d).word("FIT_INTERCEPT", 1 if fi else 0).word("TARGETS", t)
        c.input(X, d)
        yw = codes_as_words(y)
        if sw is not None:
            sw = f32(sw)
            yw = np.concatenate([yw, sw])
        c.input(yw, 1)
        for kk, v in (("T", t), ("FIT_INTERCEPT", 1 if fi else 0), ("GRID", 1), ("SW", 0 if sw is None else 1),
                      ("CODES", 1)):
            c.word("IP_" + kk, v)
        c.float("FP_ALPHA", alpha)
        ref = lm.RidgeClassifier(alpha=alpha, fit_intercept=fi, solver="cholesky").fit(X, y.astype(int),
                                                                                       sample_weight=sw)
        out(c, 0, 0, ref.coef_.ravel(), 1e-4, 1e-5)
        out(c, 1, t * d, np.atleast_1d(ref.intercept_), 1e-4, 1e-5)
        c.why(why)

    Xb, yb = clf_data(r, 80, 4, 2)
    Xm, ym = clf_data(r, 90, 4, 3)
    case("binary", Xb, yb, 2, 1.0, True)
    case("multiclass", Xm, ym, 3, 0.5, True)
    case("no_intercept", Xm, ym, 3, 2.0, False)
    case("sample_weight", Xb, yb, 2, 1.0, True, sw=r.uniform(0.5, 2.0, size=80))
    return f


def gen_ridge_cv():
    f = fx("RidgeCV", "sklearn.linear_model.RidgeCV cv=None (the efficient leave-one-out / GCV)",
           "mojolearn.RidgeCV(alphas, cv=None).fit(X, y, sample_weight)")
    r = rng("ridgecv")
    why = ("each alpha's ridge solve and leave-one-out errors in float32 against float64; the chosen alpha is "
           "exact (the grid is spread so the errors differ by far more than float32 rounding); coef 1e-4")

    def case(name, X, y, alphas, fi, sw=None):
        c = f.case(name)
        X, y, sw = head(c, "RIDGE", X, y, sw, fi)
        n, d = X.shape
        c.word("TARGETS", 1)
        for kk, v in (("T", 1), ("FIT_INTERCEPT", 1 if fi else 0), ("GRID", len(alphas)),
                      ("SW", 0 if sw is None else 1)):
            c.word("IP_" + kk, v)
        for i, a in enumerate(alphas):
            c.float(f"FP_ALPHA{i}", a)
        ref = lm.RidgeCV(alphas=alphas, fit_intercept=fi).fit(X, y, sample_weight=sw)
        out(c, 0, 0, ref.coef_, 1e-4, 1e-5)
        out(c, 1, d, ref.intercept_, 1e-4, 1e-5)
        out(c, 2, d + 1, ref.alpha_, 1e-6, 0.0)
        c.why(why)

    X, y = regression(r, 60, 5, noise=1.0)
    case("default_grid", X, y, [0.1, 1.0, 10.0], True)
    case("wide_grid", X, y, [1e-3, 0.3, 30.0, 3000.0], True)
    case("no_intercept", X, y, [0.1, 1.0, 10.0], False)
    case("sample_weight", X, y, [0.1, 1.0, 10.0], True, sw=r.uniform(0.5, 2.0, size=60))
    return f


# ------------------------------------------------------------------------------------------------- coordinate descent


def gen_cd(name, l1_default):
    f = fx(name, f"sklearn.linear_model.{name} tol=1e-12 max_iter=100000",
           f"mojolearn.{name}(..., tol, max_iter).fit(X, y, sample_weight)")
    r = rng(name)
    why = ("cyclic coordinate descent in float32 at tol 1e-7 against float64 at 1e-12 (the optimum): 1e-3 covers the "
           "float32 coordinate updates' stop")

    def case(cname, X, y, alpha, l1, fi, sw=None):
        c = f.case(cname)
        X = f32(X)
        y = f32(y)
        n, d = X.shape
        row_major = n > 1 and d > 1
        c.items(n).op("CD").word("D", d).word("FIT_INTERCEPT", 1 if fi else 0).word("ROW_MAJOR", 1 if row_major else 0)
        c.word("EPOCHS", 100000).word("SW", 0 if sw is None else 1)
        c.float("ALPHA", alpha).float("L1_RATIO", l1).float("TOL", 1e-7)
        c.input(X if row_major else X.T, d if row_major else n)
        c.input(y, 1)
        if sw is not None:
            sw = f32(sw)
            c.input(sw, 1)
        ref = (lm.Lasso(alpha=alpha, fit_intercept=fi, tol=1e-12, max_iter=100000) if l1_default == 1.0 else
               lm.ElasticNet(alpha=alpha, l1_ratio=l1, fit_intercept=fi, tol=1e-12, max_iter=100000))
        ref.fit(X, y, sample_weight=sw)
        out(c, 0, 0, ref.coef_, 1e-3, 1e-3)
        out(c, 1, d, ref.intercept_, 1e-3, 1e-3)
        c.why(why)

    X = r.normal(size=(150, 6))
    y = X @ np.array([1.5, -2.0, 0.0, 0.0, 0.7, 0.0]) + 0.5 + 0.3 * r.normal(size=150)
    l1 = l1_default
    case("alpha_0_1", X, y, 0.1, l1, True)
    case("alpha_0_01", X, y, 0.01, l1, True)
    case("no_intercept", X, y, 0.1, l1, False)
    case("sample_weight", X, y, 0.1, l1, True, sw=r.uniform(0.5, 2.0, size=150))
    case("one_feature", X[:, :1], y, 0.05, l1, True)
    case("all_zero", X, y, 10.0, l1, True)
    if l1_default != 1.0:
        case("l1_ratio_0_9", X, y, 0.1, 0.9, True)
    return f


def gen_lasso():
    return gen_cd("Lasso", 1.0)


def gen_elasticnet():
    return gen_cd("ElasticNet", 0.5)


def gen_enetcv(name, l1s):
    f = fx(name, f"sklearn.linear_model.{name} cv=KFold(5) tol=1e-12 (explicit alphas)",
           f"mojolearn.{name}(alphas=..., cv=5).fit(X, y)")
    r = rng(name)
    why = ("the coordinate-descent path per fold in float32 against float64: the fold errors (mse path) to 1e-3, the "
           "chosen alpha exact (the grid's errors differ by far more), the refit coefficients to 1e-3")
    from sklearn.model_selection import KFold

    def case(cname, X, y, alphas, fi):
        c = f.case(cname)
        X = f32(X)
        y = f32(y)
        n, d = X.shape
        folds = 5
        ids = np.zeros(n)
        for k, (_, test) in enumerate(KFold(folds).split(X)):
            ids[test] = k
        c.items(n).op("ENETCV").word("D", d).word("FIT_INTERCEPT", 1 if fi else 0)
        c.word("GRID", len(alphas)).word("FOLDS", folds).word("L1S", len(l1s))
        c.input(X, d).input(np.concatenate([y, ids]), 1)
        for kk, v in (("MAX_ITER", 100000), ("FIT_INTERCEPT", 1 if fi else 0), ("GRID", len(alphas)),
                      ("FOLDS", folds), ("L", len(l1s)), ("EXPLICIT", 1), ("POSITIVE", 0), ("WEIGHTED", 0)):
            c.word("IP_" + kk, v)
        c.float("FP_EPS", 1e-3).float("FP_TOL", 1e-7)
        for i, v in enumerate(l1s):
            c.float(f"FP_L1_{i}", v)
        desc = sorted(alphas, reverse=True)
        for i, v in enumerate(desc):
            c.float(f"FP_ALPHA_{i}", v)
        if name == "LassoCV":
            ref = lm.LassoCV(alphas=desc, cv=KFold(folds), fit_intercept=fi, tol=1e-12, max_iter=100000).fit(X, y)
            mse = np.asarray(ref.mse_path_)[None]
            l1_ = 1.0
        else:
            ref = lm.ElasticNetCV(alphas=desc, l1_ratio=l1s, cv=KFold(folds), fit_intercept=fi, tol=1e-12,
                                  max_iter=100000).fit(X, y)
            mse = np.asarray(ref.mse_path_).reshape(len(l1s), len(desc), folds)
            l1_ = ref.l1_ratio_
        out(c, 0, 0, ref.coef_, 1e-3, 1e-3)
        out(c, 1, d, ref.intercept_, 1e-3, 1e-3)
        out(c, 2, d + 1, ref.alpha_, 1e-6, 0.0)
        out(c, 3, d + 2, l1_, 1e-6, 0.0)
        out(c, 4, d + 4 + len(l1s) * len(desc), mse.ravel(), 1e-3, 1e-5)
        c.why(why)

    X = r.normal(size=(100, 5))
    y = X @ np.array([1.0, -0.5, 0.0, 0.3, 0.0]) + 0.2 + 0.5 * r.normal(size=100)
    case("grid4", X, y, [0.001, 0.03, 0.3, 3.0], True)
    case("no_intercept", X, y, [0.001, 0.03, 0.3, 3.0], False)
    return f


def gen_lassocv():
    return gen_enetcv("LassoCV", [1.0])


def gen_elasticnetcv():
    return gen_enetcv("ElasticNetCV", [0.2, 0.9])


# ------------------------------------------------------------------------------------------- QN (LogisticRegression)


def gen_logistic():
    f = fx("LogisticRegression", "sklearn.linear_model.LogisticRegression solver='lbfgs' tol=1e-12 (the optimum)",
           "mojolearn.LogisticRegression(C, tol, max_iter).fit(X, y, sample_weight)")
    r = rng("logistic")
    why = ("float32 L-BFGS (cuML's QN: mean loss + l2 / (2 n) |w|^2 with l2 = 1 / C, the same minimizer as theirs) at "
           "gradient tolerance 1e-6 against float64 lbfgs at 1e-12: 2e-3 relative on weights of order 1")

    def case(name, X, y, k, C, fi, sw=None):
        c = f.case(name)
        X = f32(X)
        n, d = X.shape
        t = 1 if k == 2 else k
        c.items(n).op("QN").word("D", d).word("CLASSES", k).word("TARGETS", t).word("INTERCEPT", 1 if fi else 0)
        c.word("MAX_ITER", 10000).word("LS_MAX", 50).word("MEMORY", 5).word("NORMALIZED", 1)
        c.word("LOSS", 0 if k == 2 else 2).word("SW", 0 if sw is None else 1)
        c.float("L1", 0.0).float("L2", 1.0 / C).float("GTOL", 1e-6).float("CTOL", 1e-8)
        c.input(X, d).input(y.astype(np.float64), 1)
        if sw is not None:
            sw = f32(sw)
            c.input(sw, 1)
        ref = lm.LogisticRegression(C=C, fit_intercept=fi, tol=1e-12, max_iter=100000).fit(X, y.astype(int),
                                                                                         sample_weight=sw)
        coef = np.atleast_2d(ref.coef_)
        w = np.zeros(t * d + (t if fi else 0))
        for tt in range(t):
            for j in range(d):
                w[tt + t * j] = coef[tt, j]
            if fi:
                w[t * d + tt] = np.atleast_1d(ref.intercept_)[tt]
        out(c, 0, 0, w, 2e-3, 2e-3)
        c.why(why)

    Xb, yb = clf_data(r, 200, 4, 2)
    Xm, ym = clf_data(r, 240, 4, 3)
    case("binary_C1", Xb, yb, 2, 1.0, True)
    case("binary_C0_1_no_intercept", Xb, yb, 2, 0.1, False)
    case("binary_weighted", Xb, yb, 2, 1.0, True, sw=r.uniform(0.5, 2.0, size=200))
    case("multinomial_C1", Xm, ym, 3, 1.0, True)
    case("multinomial_C10", Xm, ym, 3, 10.0, True)
    return f


def gen_logistic_cv():
    f = fx("LogisticRegressionCV", "sklearn.linear_model.LogisticRegressionCV cv=5 (StratifiedKFold) tol=1e-12",
           "mojolearn.LogisticRegressionCV(Cs=[C], cv=5).fit(X, y)")
    r = rng("logcv")
    why = ("one C (no choice to tie): the stratified folds are exact, the fold accuracies are counts over identical "
           "folds (exact unless a held-out row sits on the boundary: none here), the refit is float32 L-BFGS against "
           "float64 lbfgs: 2e-3")
    from sklearn.model_selection import StratifiedKFold

    def case(name, X, y, k, C, fi):
        c = f.case(name)
        X = f32(X)
        n, d = X.shape
        kp = 1 if k == 2 else k
        folds = 5
        c.items(n).op("LOGCV").word("D", d).word("KP", kp).word("FOLDS", folds).word("NCS", 1)
        c.input(X, d).input(np.concatenate([y.astype(np.float64), np.zeros(n)]), 1)
        for kk, v in (("MAX_ITER", 10000), ("FIT_INTERCEPT", 1 if fi else 0), ("KP", kp), ("NCS", 1), ("FOLDS", folds),
                      ("SW", 0)):
            c.word("IP_" + kk, v)
        c.float("FP_TOL", 1e-6).float("FP_C0", C)
        ref = lm.LogisticRegressionCV(Cs=[C], cv=StratifiedKFold(folds), fit_intercept=fi, tol=1e-12,
                                      max_iter=100000).fit(X, y.astype(int))
        out(c, 0, 0, np.atleast_2d(ref.coef_).ravel(), 2e-3, 2e-3)
        if fi:
            out(c, 1, kp * d, np.atleast_1d(ref.intercept_), 2e-3, 2e-3)
        scores = np.asarray(next(iter(ref.scores_.values())))[:, 0]
        out(c, 2, kp * d + kp + 2, scores, 0.0, 1e-6)
        c.why(why)

    Xb, yb = clf_data(r, 150, 3, 2)
    Xm, ym = clf_data(r, 180, 3, 3)
    case("binary_C1", Xb, yb, 2, 1.0, True)
    case("binary_C0_05", Xb, yb, 2, 0.05, True)
    case("multinomial_C1", Xm, ym, 3, 1.0, True)
    return f


BUILDERS = [gen_poisson, gen_gamma, gen_tweedie, gen_huber, gen_bayes, gen_ard, gen_lars, gen_lassolars,
            gen_quantile, gen_isotonic, gen_sgd_regressor, gen_sgd_classifier, gen_perceptron, gen_pa_classifier,
            gen_pa_regressor, gen_one_class, gen_ridge_classifier, gen_ridge_cv, gen_lasso, gen_elasticnet,
            gen_lassocv, gen_elasticnetcv, gen_logistic, gen_logistic_cv]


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
