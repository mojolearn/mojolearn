#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the probabilistic classifiers (lane oracle-G5b, 2026-12-04): `GaussianNB`, `MultinomialNB`,
`BernoulliNB`, `ComplementNB`, `CategoricalNB`, `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis`.

    python3 -I tools/oracle/gen_classify.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/classify/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run it with the oracle environment's interpreter
(~/mojolearn-evidence/oracle-venv/bin/python: scikit-learn 1.9.1); the reference is called here, offline, ONCE per
regeneration; nothing here is imported by a test or by the product. The format is tools/oracle/oracle_fixture.py's;
the check is checks/native_tests/oracle_classify.mojo.

Every input is rounded to float32 first and the reference is fitted in float64 on those words, so a tolerance
measures the float32 body's error, not the input's rounding. Labels are the class codes 0..K-1 (the public boundary
encodes labels to these codes, the native programs never see the labels). The held-out rows are kept only where the
reference's two largest probabilities differ by more than 1e-3, so `predict` is decided and compared exactly.

The family's words (the check maps them onto the typed programs the doors build, bindings/prep_classify_prog_run.mojo):
- CLS_OP_GNB: N, D, K, M (held-out rows), WEIGHTED, NPRI (0: priors=None), the float VAR_SMOOTHING; slots X (N x D),
  the codes (N, as float32 values), the held-out rows (M x D), the sample weights (one word when not WEIGHTED), the
  priors (in64; one word when NPRI is 0). Outputs theta_, var_, class_prior_, class_count_, predict_proba,
  predict_log_proba, predict (the codes).
- CLS_OP_DNB: KIND 1 MultinomialNB, 2 BernoulliNB, 3 ComplementNB; N, D, K, M, WEIGHTED, PRIOR (the program's word:
  0 given class_prior, 1 fit_prior=True, 2 fit_prior=False), NPRI, HAS_THRESHOLD (BernoulliNB binarize not None),
  NORM (ComplementNB), the floats ALPHA (the alpha the door hands the program: `nb_alpha`, so force_alpha=False with
  alpha below 1e-10 is 1e-10) and THRESHOLD; slots as CLS_OP_GNB. Outputs class_count_, feature_count_,
  class_log_prior_, feature_log_prob_, predict_proba, predict_log_proba, predict.
- CLS_OP_CAT: N, D, K, M, WEIGHTED, MINCAT (0 None, else one integer for every feature), the float ALPHA; slots as
  CLS_OP_GNB without priors. Outputs class_count_, class_log_prior_, n_categories_, the feature_log_prob_ blocks
  concatenated in feature order, predict_proba, predict.
- CLS_OP_LDA: N, D, K, M, SOLVER 0 svd, 1 lsqr, 2 eigen; SHRINK 0 none, 1 a float, 2 'auto' (the float SHRINKAGE);
  NPRI; STORE_COV; TRANSFORM (svd / eigen); slots X, codes, held rows, priors (in64). Outputs coef_, intercept_,
  predict_proba, predict, then explained_variance_ratio_ and transform (every column's sign made so its largest
  magnitude entry is positive, on both sides) when TRANSFORM, then covariance_ when STORE_COV.
- CLS_OP_QDA: N, D, K, M, REG_PARAM float, NPRI, STORE_COV; slots as CLS_OP_LDA. Outputs means_, scalings_,
  predict_proba, predict_log_proba, predict, then decision_function when K is 2, then covariance_ when STORE_COV.
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn import discriminant_analysis as da
from sklearn import naive_bayes as nb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "classify"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_classify.py --write"
SKLEARN = f"scikit-learn {sklearn.__version__}"
PRIOR_GIVEN, PRIOR_FIT, PRIOR_UNIFORM = 0, 1, 2

FIT_WHY = ("float32 class sums over at most a few hundred rows: fitted means, counts and log terms within rtol 2e-4"
           " plus atol 2e-5 (variances and feature_log_prob_ are differences of such sums)")
PROBA_WHY = ("predict_proba is a float32 softmax of joint log likelihoods built from float32 sums: atol 1e-4 plus"
             " rtol 1e-3; predict_log_proba rtol 1e-3 plus atol 1e-3 (its large negative values carry the jll's"
             " relative error); predict exact: the held-out rows keep a reference margin above 1e-3")


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def decided(model, xh):
    """The held-out rows whose reference argmax is decided (top two probabilities 1e-3 apart)."""
    p = np.sort(model.predict_proba(xh), axis=1)
    keep = (p[:, -1] - p[:, -2] > 1e-3) if p.shape[1] > 1 else np.ones(len(xh), bool)
    assert keep.sum() >= max(3, len(xh) // 2), "too few decided held-out rows"
    return xh[keep]


def blobs(r, n, d, K, spread=1.0, scale=1.0, offset=0.0):
    y = np.concatenate([np.arange(K), r.integers(0, K, n - K)])
    centers = r.normal(0, 2.0, (K, d))
    x = offset + scale * (centers[y] + spread * r.normal(0, 1, (n, d)))
    return f32(x), y


def head(c, n, d, K, m):
    return c.items(d).word("N", n).word("D", d).word("K", K).word("M", m)


def proba_outputs(c, model, xh, log=True):
    c.output(model.predict_proba(xh), K_STRIDE(model), 1e-3, 1e-4)
    if log:
        c.output(model.predict_log_proba(xh), K_STRIDE(model), 1e-3, 1e-3)
    c.output(model.predict(xh).astype(float), 1, 0.0, 0.0)


def K_STRIDE(model):
    return len(model.classes_)


# ---------------------------------------------------------------------------------------------------- GaussianNB


def gnb_case(fix, name, x, y, xh, w=None, priors=None, var_smoothing=1e-9):
    K = int(y.max()) + 1
    m = nb.GaussianNB(priors=priors, var_smoothing=var_smoothing).fit(x, y, sample_weight=w)
    xh = decided(m, xh)
    n, d = x.shape
    c = head(fix.case(name).op("CLS_OP_GNB"), n, d, K, len(xh)).word("WEIGHTED", int(w is not None))
    c.word("NPRI", 0 if priors is None else len(priors)).float("VAR_SMOOTHING", var_smoothing)
    c.input(x, 0).input(y.astype(np.float32), 0).input(xh, 0)
    c.input(f32(w) if w is not None else f32([0.0]), 0)
    c.input64(priors if priors is not None else [0.0], 0)
    c.output(m.theta_, d, 2e-4, 2e-5).output(m.var_, d, 2e-4, 2e-5)
    c.output(m.class_prior_, 1, 2e-4, 2e-5).output(m.class_count_, 1, 2e-4, 2e-5)
    proba_outputs(c, m, xh)
    return c.why(FIT_WHY + "; " + PROBA_WHY)


def gen_gnb():
    fix = fx("GaussianNB", f"{SKLEARN} sklearn.naive_bayes.GaussianNB(priors, var_smoothing).fit(X, y,"
             " sample_weight)", "mojolearn.GaussianNB(priors=..., var_smoothing=...).fit(X, y)")
    r = rng("gnb")
    x, y = blobs(r, 240, 5, 3)
    xh, _ = blobs(rng("gnb-held"), 60, 5, 3)
    gnb_case(fix, "three_classes", x, y, xh)
    gnb_case(fix, "weighted", x, y, xh, w=r.uniform(0.2, 3.0, 240))
    gnb_case(fix, "given_priors", x, y, xh, priors=[0.5, 0.3, 0.2])
    gnb_case(fix, "var_smoothing_large", x, y, xh, var_smoothing=0.05)
    xc = x.copy()
    xc[:, 2] = 1.5  # a constant column: the variance is epsilon alone
    gnb_case(fix, "constant_column", xc, y, xh)
    xo, yo = blobs(r, 200, 3, 2, spread=0.01, offset=1000.0)
    xho, _ = blobs(rng("gnb-held"), 40, 3, 2, spread=0.01, offset=1000.0)
    gnb_case(fix, "offset_small_spread", xo, yo, xho)
    xk, yk = blobs(r, 400, 2, 7)
    gnb_case(fix, "seven_classes_two_features", xk, yk, blobs(rng("gnb-k"), 80, 2, 7)[0])
    return fix


# ---------------------------------------------------------------------------------------------------- discrete NB

DNB_KIND = {"mnb": 1, "bnb": 2, "cnb": 3}


def dnb_case(fix, kind, name, x, y, xh, w=None, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None,
             binarize=0.0, norm=False):
    K = int(y.max()) + 1
    kw = dict(alpha=alpha, force_alpha=force_alpha, fit_prior=fit_prior, class_prior=class_prior)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "mnb":
            m = nb.MultinomialNB(**kw)
        elif kind == "bnb":
            m = nb.BernoulliNB(binarize=binarize, **kw)
        else:
            m = nb.ComplementNB(norm=norm, **kw)
        m.fit(x, y, sample_weight=w)
    xh = decided(m, xh)
    n, d = x.shape
    eff = max(alpha, 1e-10) if not force_alpha else alpha  # the door's nb_alpha
    prior = PRIOR_GIVEN if class_prior is not None else (PRIOR_FIT if fit_prior else PRIOR_UNIFORM)
    c = head(fix.case(name).op("CLS_OP_DNB"), n, d, K, len(xh)).word("KIND", DNB_KIND[kind])
    c.word("WEIGHTED", int(w is not None)).word("PRIOR", prior)
    c.word("NPRI", 0 if class_prior is None else len(class_prior))
    c.word("HAS_THRESHOLD", int(kind == "bnb" and binarize is not None)).word("NORM", int(norm))
    c.float("ALPHA", eff).float("THRESHOLD", binarize if (kind == "bnb" and binarize is not None) else 0.0)
    c.input(x, 0).input(y.astype(np.float32), 0).input(xh, 0)
    c.input(f32(w) if w is not None else f32([0.0]), 0)
    c.input64(class_prior if class_prior is not None else [0.0], 0)
    c.output(m.class_count_, 1, 2e-4, 2e-5).output(m.feature_count_, d, 2e-4, 2e-5)
    c.output(m.class_log_prior_, 1, 2e-4, 2e-5).output(m.feature_log_prob_, d, 2e-4, 2e-5)
    proba_outputs(c, m, xh)
    return c.why(FIT_WHY + "; " + PROBA_WHY)


def counts(r, n, d, K, rate=3.0):
    y = np.concatenate([np.arange(K), r.integers(0, K, n - K)])
    lam = r.uniform(0.5, rate, (K, d))
    return f32(r.poisson(lam[y])), y


def gen_mnb():
    fix = fx("MultinomialNB", f"{SKLEARN} sklearn.naive_bayes.MultinomialNB(alpha, force_alpha, fit_prior,"
             " class_prior).fit(X, y, sample_weight)", "mojolearn.MultinomialNB(...).fit(X, y)")
    r = rng("mnb")
    x, y = counts(r, 300, 6, 3)
    xh, _ = counts(rng("mnb-held"), 80, 6, 3)
    dnb_case(fix, "mnb", "default", x, y, xh)
    dnb_case(fix, "mnb", "alpha_small", x, y, xh, alpha=0.01)
    dnb_case(fix, "mnb", "uniform_prior", x, y, xh, fit_prior=False)
    dnb_case(fix, "mnb", "given_prior", x, y, xh, class_prior=[0.2, 0.2, 0.6])
    dnb_case(fix, "mnb", "weighted", x, y, xh, w=r.uniform(0.1, 2.0, 300))
    xz = x.copy()
    xz[:, 4] = 0.0  # a feature never seen: its log probability is the smoothing alone
    dnb_case(fix, "mnb", "zero_feature_force_alpha_false", xz, y, xh, alpha=0.0, force_alpha=False)
    xf = f32(r.uniform(0, 1, (300, 6)) * (1 + y[:, None]))
    dnb_case(fix, "mnb", "fractional_counts", xf, y, f32(rng("mnb-f").uniform(0, 3, (60, 6))))
    return fix


def gen_bnb():
    fix = fx("BernoulliNB", f"{SKLEARN} sklearn.naive_bayes.BernoulliNB(alpha, force_alpha, binarize, fit_prior,"
             " class_prior).fit(X, y, sample_weight)", "mojolearn.BernoulliNB(...).fit(X, y)")
    r = rng("bnb")
    x, y = blobs(r, 240, 6, 3)
    xh, _ = blobs(rng("bnb-held"), 80, 6, 3)
    dnb_case(fix, "bnb", "binarize_zero", x, y, xh)
    dnb_case(fix, "bnb", "binarize_half", x, y, xh, binarize=0.5)
    xb = f32(x > 0.3)
    dnb_case(fix, "bnb", "binarize_none_binary_input", xb, y, f32(xh > 0.3), binarize=None)
    dnb_case(fix, "bnb", "uniform_prior_alpha_half", x, y, xh, fit_prior=False, alpha=0.5)
    dnb_case(fix, "bnb", "weighted", x, y, xh, w=r.uniform(0.1, 2.0, 240))
    return fix


def gen_cnb():
    fix = fx("ComplementNB", f"{SKLEARN} sklearn.naive_bayes.ComplementNB(alpha, force_alpha, fit_prior,"
             " class_prior, norm).fit(X, y, sample_weight)", "mojolearn.ComplementNB(...).fit(X, y)")
    r = rng("cnb")
    x, y = counts(r, 300, 6, 3)
    xh, _ = counts(rng("cnb-held"), 80, 6, 3)
    dnb_case(fix, "cnb", "default", x, y, xh)
    dnb_case(fix, "cnb", "norm", x, y, xh, norm=True)
    dnb_case(fix, "cnb", "alpha_small_weighted", x, y, xh, alpha=0.05, w=r.uniform(0.1, 2.0, 300))
    x2, y2 = counts(r, 200, 5, 2)
    dnb_case(fix, "cnb", "two_classes", x2, y2, counts(rng("cnb-2"), 60, 5, 2)[0])
    return fix


# ---------------------------------------------------------------------------------------------------- CategoricalNB


def cat_case(fix, name, x, y, xh, w=None, alpha=1.0, min_categories=None):
    K = int(y.max()) + 1
    m = nb.CategoricalNB(alpha=alpha, min_categories=min_categories).fit(x, y, sample_weight=w)
    xh = decided(m, xh)
    n, d = x.shape
    c = head(fix.case(name).op("CLS_OP_CAT"), n, d, K, len(xh)).word("WEIGHTED", int(w is not None))
    c.word("MINCAT", 0 if min_categories is None else int(min_categories)).float("ALPHA", alpha)
    c.input(x, 0).input(y.astype(np.float32), 0).input(xh, 0)
    c.input(f32(w) if w is not None else f32([0.0]), 0)
    c.output(m.class_count_, 1, 2e-4, 2e-5).output(m.class_log_prior_, 1, 2e-4, 2e-5)
    c.output(m.n_categories_.astype(float), 1, 0.0, 0.0)
    c.output(np.concatenate([b.ravel() for b in m.feature_log_prob_]), 1, 2e-4, 2e-5)
    c.output(m.predict_proba(xh), K, 1e-3, 1e-4).output(m.predict(xh).astype(float), 1, 0.0, 0.0)
    return c.why(FIT_WHY + "; n_categories_ exact; " + PROBA_WHY)


def gen_cat():
    fix = fx("CategoricalNB", f"{SKLEARN} sklearn.naive_bayes.CategoricalNB(alpha, min_categories).fit(X, y,"
             " sample_weight)", "mojolearn.CategoricalNB(...).fit(X, y)")
    r = rng("cat")
    K, d, n = 3, 4, 300
    y = np.concatenate([np.arange(K), r.integers(0, K, n - K)])
    probs = r.dirichlet(np.ones(5), (K, d))
    x = np.stack([[r.choice(5, p=probs[y[i], j]) for j in range(d)] for i in range(n)]).astype(float)
    x[:, 3] = np.minimum(x[:, 3], 2)  # a feature with fewer categories
    xh = np.stack([[r.choice(5, p=probs[k, j]) for j in range(d)] for k in r.integers(0, K, 80)]).astype(float)
    xh[:, 3] = np.minimum(xh[:, 3], 2)
    cat_case(fix, "default", f32(x), y, f32(xh))
    cat_case(fix, "alpha_half_weighted", f32(x), y, f32(xh), alpha=0.5, w=r.uniform(0.2, 2.0, n))
    cat_case(fix, "min_categories_seven", f32(x), y, f32(xh), min_categories=7)
    return fix


# ---------------------------------------------------------------------------------------------------- LDA / QDA

SOLVERS = {"svd": 0, "lsqr": 1, "eigen": 2}
DA_WHY = ("float32 class means and a float32 within-class covariance (or its SVD) over at most a few hundred rows:"
          " coef_, intercept_, means_, scalings_, covariance_ and the transform within rtol 2e-3 plus atol 2e-3"
          " (the solve's conditioning, about 10 here, times the float32 sums' error); explained_variance_ratio_"
          " atol 1e-3")


def sign_columns(t):
    """Each column's sign so its largest-magnitude entry is positive (the check applies the same rule)."""
    t = np.array(t, float)
    for j in range(t.shape[1]):
        if t[np.argmax(np.abs(t[:, j])), j] < 0:
            t[:, j] = -t[:, j]
    return t


def lda_case(fix, name, x, y, xh, solver="svd", shrinkage=None, priors=None, store_covariance=False):
    K = int(y.max()) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = da.LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage, priors=priors,
                                          store_covariance=store_covariance).fit(x, y)
    xh = decided(m, xh)
    n, d = x.shape
    shrink = 0 if shrinkage is None else (2 if shrinkage == "auto" else 1)
    transform = solver != "lsqr"
    c = head(fix.case(name).op("CLS_OP_LDA"), n, d, K, len(xh)).word("SOLVER", SOLVERS[solver])
    c.word("SHRINK", shrink).float("SHRINKAGE", shrinkage if shrink == 1 else 0.0)
    c.word("NPRI", 0 if priors is None else len(priors)).word("STORE_COV", int(store_covariance))
    c.word("TRANSFORM", int(transform))
    c.input(x, 0).input(y.astype(np.float32), 0).input(xh, 0).input64(priors if priors is not None else [0.0], 0)
    c.output(m.coef_, d, 2e-3, 2e-3).output(m.intercept_, 1, 2e-3, 2e-3)
    c.output(m.predict_proba(xh), K, 1e-3, 2e-3).output(m.predict(xh).astype(float), 1, 0.0, 0.0)
    if transform:
        c.output(m.explained_variance_ratio_, 1, 0.0, 1e-3)
        t = m.transform(xh)
        c.output(sign_columns(t), t.shape[1], 2e-3, 2e-3)
    if store_covariance:
        c.output(m.covariance_, d, 2e-3, 2e-3)
    return c.why(DA_WHY + "; " + PROBA_WHY)


def gen_lda():
    fix = fx("LinearDiscriminantAnalysis", f"{SKLEARN} sklearn.discriminant_analysis.LinearDiscriminantAnalysis("
             "solver, shrinkage, priors, store_covariance).fit(X, y)", "mojolearn.LinearDiscriminantAnalysis(...)"
             ".fit(X, y)")
    r = rng("lda")
    x, y = blobs(r, 300, 5, 3, spread=1.2)
    xh, _ = blobs(rng("lda-held"), 80, 5, 3, spread=1.2)
    lda_case(fix, "svd_three_classes", x, y, xh)
    lda_case(fix, "svd_store_covariance", x, y, xh, store_covariance=True)
    lda_case(fix, "svd_priors", x, y, xh, priors=[0.6, 0.3, 0.1])
    lda_case(fix, "lsqr", x, y, xh, solver="lsqr")
    lda_case(fix, "lsqr_shrinkage_auto", x, y, xh, solver="lsqr", shrinkage="auto")
    lda_case(fix, "eigen", x, y, xh, solver="eigen")
    lda_case(fix, "eigen_shrinkage_point_three", x, y, xh, solver="eigen", shrinkage=0.3)
    x2, y2 = blobs(r, 160, 4, 2, spread=1.5)
    lda_case(fix, "svd_two_classes", x2, y2, blobs(rng("lda-2"), 60, 4, 2, spread=1.5)[0])
    xr = x.copy()
    xr[:, 4] = xr[:, 0] + xr[:, 1]  # rank 4 of 5: the svd solver drops the null direction
    lda_case(fix, "svd_rank_deficient", xr, y, xh)
    return fix


def qda_case(fix, name, x, y, xh, reg_param=0.0, priors=None, store_covariance=False):
    K = int(y.max()) + 1
    m = da.QuadraticDiscriminantAnalysis(reg_param=reg_param, priors=priors,
                                         store_covariance=store_covariance).fit(x, y)
    xh = decided(m, xh)
    n, d = x.shape
    c = head(fix.case(name).op("CLS_OP_QDA"), n, d, K, len(xh)).float("REG_PARAM", reg_param)
    c.word("NPRI", 0 if priors is None else len(priors)).word("STORE_COV", int(store_covariance))
    c.input(x, 0).input(y.astype(np.float32), 0).input(xh, 0).input64(priors if priors is not None else [0.0], 0)
    c.output(np.asarray(m.means_), d, 2e-3, 2e-3).output(np.asarray(m.scalings_), d, 2e-3, 2e-3)
    proba_outputs(c, m, xh)
    if K == 2:
        c.output(m.decision_function(xh), 1, 2e-3, 2e-3)
    if store_covariance:
        c.output(np.asarray(m.covariance_), d, 2e-3, 2e-3)
    return c.why(DA_WHY + "; " + PROBA_WHY)


def gen_qda():
    fix = fx("QuadraticDiscriminantAnalysis", f"{SKLEARN} sklearn.discriminant_analysis."
             "QuadraticDiscriminantAnalysis(reg_param, priors, store_covariance).fit(X, y)",
             "mojolearn.QuadraticDiscriminantAnalysis(...).fit(X, y)")
    r = rng("qda")
    x, y = blobs(r, 300, 4, 3, spread=1.0)
    xh, _ = blobs(rng("qda-held"), 80, 4, 3)
    qda_case(fix, "three_classes", x, y, xh)
    qda_case(fix, "reg_param", x, y, xh, reg_param=0.2)
    qda_case(fix, "priors_store_covariance", x, y, xh, priors=[0.2, 0.5, 0.3], store_covariance=True)
    x2, y2 = blobs(r, 160, 3, 2)
    qda_case(fix, "two_classes_decision", x2, y2, blobs(rng("qda-2"), 60, 3, 2)[0])
    return fix


BUILDERS = [gen_gnb, gen_mnb, gen_bnb, gen_cnb, gen_cat, gen_lda, gen_qda]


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
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
