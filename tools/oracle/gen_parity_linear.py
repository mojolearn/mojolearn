#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 1): the scikit-learn comparisons of the old linear sanity script that no pinned fixture
held, written once, offline, as oracle fixtures for src/checks/native_tests/parity_a_linear_check.mojo (AGENTS.md "Testing
is in Mojo": moving a library comparison means storing its expected values as fixtures, never dropping it).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_parity_linear.py [--write] [--jobs N]

Without --write it reports which files under src/checks/native_tests/fixtures/parity_linear/ differ from what it
would write (exit 1 when any does); with --write it rewrites them and their INDEX. Nothing here is imported by a test
or by the product.

The old script: bindings/mojolearn/tests/test_x_linear_sanity.py at e8b04101e1^ (cases "lars-crossing", "cd-pos",
"logistic-cv-w", "sgd-w", "ridge-w"). The words of each case are the request the core's door builds, in the same
format and order as tools/oracle/gen_linear.py (whose helpers this module reuses: `head`, `out`, `sgd_case`'s words,
`codes_as_words`), so the check runs them on the same host fit entry (x_linear/x_linear_host_impl.mojo
`x_linear_fit_host`). What each file adds to the pinned family checks/oracle_fixtures/linear/:

- Lars.oracle: correlated features where an active LAR coefficient crosses zero (DEVIATION 5010). With every feature
  active the LAR path ends at least squares, so the reference is the least-squares solution (numpy.linalg.lstsq
  in float64), not scikit-learn's Lars (whose lar sign flip ends far from it). Tolerance 2e-3, the old script's.
- LassoCV.oracle / ElasticNetCV.oracle: positive=True (IP_POSITIVE 1), explicit alphas, KFold(5).
- LogisticRegressionCV.oracle: sample_weight (IP_SW 1; the y slot is labels | folds | fit weights | score weights,
  x_linear/logcv_host.mojo `logcv_fit`).
- SGDClassifier.oracle / Perceptron.oracle: class weights (IP_CW 1; the weights follow the float words, binary
  (w1, w0), k classes the k weights then k ones: x_linear/door_run.mojo `xl_sgd_class_floats`), a dict and
  'balanced' (n / (k * count), unweighted, scikit-learn's compute_class_weight).
- RidgeClassifier.oracle: class_weight='balanced' with sample weights: the core's class step folds them into row
  weights (sample_weight * class_weight[y], x_linear/door_run.mojo XlClassPrepRequest), so the case's weights are
  those row weights and the reference is scikit-learn's RidgeClassifier(class_weight='balanced').fit(X, y, sw).

Parallel plan: each file is an independent unit, one process per unit across `--jobs` workers (default the host's
cores), as gen_linear.py.
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn import linear_model as lm
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, SRC  # noqa: E402
from gen_linear import (SGD_CLF_LOSS, SGD_LR, SGD_PENALTY, SGD_WHY, clf_data, codes_as_words, head,  # noqa: E402
                        out)

FAMILY = "parity_linear"
ROOT = SRC / "checks" / "native_tests" / "fixtures" / FAMILY
SEED = 20261209
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_parity_linear.py --write"
SK = f"scikit-learn {sklearn.__version__}"


class ParityFixture(Fixture):
    def path(self):
        return ROOT / (self.endpoint.rsplit(".", 1)[-1] + ".oracle")


def fx(name, function, call):
    return ParityFixture(FAMILY, "mojolearn." + name, function, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def gen_lars_crossing():
    f = fx("Lars", "numpy.linalg.lstsq (float64 least squares; DEVIATION 5010)",
           "mojolearn.Lars(n_nonzero_coefs=500).fit(X, y)")
    why = ("every feature active: the LAR path ends at least squares; float32 LARS on correlated columns against the "
           "float64 least-squares solution: 2e-3, the old sanity script's band")
    for n, d, seed in ((60, 5, 58), (100, 6, 44), (200, 8, 2)):
        r = np.random.default_rng(seed)
        Z = r.standard_normal((n, 3))
        X = Z @ r.standard_normal((3, d)) + 0.3 * r.standard_normal((n, d))
        y = X @ r.standard_normal(d) + r.standard_normal(n)
        c = f.case(f"crossing_n{n}_d{d}_seed{seed}")
        X, y, _ = head(c, "LARS", X, y, None, True)
        c.word("IP_MAX_ITER", 500).word("IP_FIT_INTERCEPT", 1).word("IP_LASSO", 0).word("IP_POSITIVE", 0)
        c.float("FP_ALPHA_MIN", 0.0)
        A = np.c_[X.astype(np.float64), np.ones(n)]
        w = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)[0]
        out(c, 0, 0, w[:d], 2e-3, 2e-3)
        out(c, 1, d, w[d], 2e-3, 2e-3)
        c.why(why)
    return f


def gen_cd_positive(name, l1s):
    f = fx(name, f"{SK} sklearn.linear_model.{name} positive=True cv=KFold(5) tol=1e-12 (explicit alphas)",
           f"mojolearn.{name}(alphas=..., cv=5, positive=True).fit(X, y)")
    r = rng(name + "pos")
    why = ("positive coordinate descent per fold in float32 against float64: the fold errors to 1e-3, the chosen "
           "alpha exact, the refit coefficients (every one >= 0) to 1e-3")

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
                      ("FOLDS", folds), ("L", len(l1s)), ("EXPLICIT", 1), ("POSITIVE", 1), ("WEIGHTED", 0)):
            c.word("IP_" + kk, v)
        c.float("FP_EPS", 1e-3).float("FP_TOL", 1e-7)
        for i, v in enumerate(l1s):
            c.float(f"FP_L1_{i}", v)
        desc = sorted(alphas, reverse=True)
        for i, v in enumerate(desc):
            c.float(f"FP_ALPHA_{i}", v)
        if name == "LassoCV":
            ref = lm.LassoCV(alphas=desc, cv=KFold(folds), fit_intercept=fi, tol=1e-12, max_iter=100000,
                             positive=True).fit(X, y)
            mse = np.asarray(ref.mse_path_)[None]
            l1_ = 1.0
        else:
            ref = lm.ElasticNetCV(alphas=desc, l1_ratio=l1s, cv=KFold(folds), fit_intercept=fi, tol=1e-12,
                                  max_iter=100000, positive=True).fit(X, y)
            mse = np.asarray(ref.mse_path_).reshape(len(l1s), len(desc), folds)
            l1_ = ref.l1_ratio_
        assert np.all(ref.coef_ >= 0)
        out(c, 0, 0, ref.coef_, 1e-3, 1e-3)
        out(c, 1, d, ref.intercept_, 1e-3, 1e-3)
        out(c, 2, d + 1, ref.alpha_, 1e-6, 0.0)
        out(c, 3, d + 2, l1_, 1e-6, 0.0)
        out(c, 4, d + 4 + len(l1s) * len(desc), mse.ravel(), 1e-3, 1e-5)
        c.why(why)

    X = r.normal(size=(100, 5))
    # two negative true weights: positive=True must clip them at zero
    y = X @ np.array([1.0, -0.5, 0.0, 0.3, -0.8]) + 0.2 + 0.5 * r.normal(size=100)
    case("positive_grid4", X, y, [0.001, 0.03, 0.3, 3.0], True)
    case("positive_no_intercept", X, y, [0.001, 0.03, 0.3, 3.0], False)
    return f


def gen_cd_positive_lasso():
    return gen_cd_positive("LassoCV", [1.0])


def gen_cd_positive_enet():
    return gen_cd_positive("ElasticNetCV", [0.3, 0.9])


def gen_logistic_cv_weighted():
    f = fx("LogisticRegressionCV", f"{SK} sklearn.linear_model.LogisticRegressionCV cv=5 (StratifiedKFold) "
           "tol=1e-12 sample_weight", "mojolearn.LogisticRegressionCV(Cs=[C], cv=5).fit(X, y, sample_weight)")
    r = rng("logcvw")
    why = ("one C: the stratified folds are exact, the weighted fold accuracies are sums of the same weights over "
           "identical folds, the refit is float32 L-BFGS against float64 lbfgs: 2e-3")

    def case(name, X, y, C, sw):
        c = f.case(name)
        X = f32(X)
        sw = f32(sw)
        n, d = X.shape
        folds = 5
        c.items(n).op("LOGCV").word("D", d).word("KP", 1).word("FOLDS", folds).word("NCS", 1)
        # labels | folds (built by the fit, as gen_linear's cases) | fit weights (sample x class, K' = 1) | score weights
        c.input(X, d).input(np.concatenate([y.astype(np.float64), np.zeros(n), sw, sw]), 1)
        for kk, v in (("MAX_ITER", 10000), ("FIT_INTERCEPT", 1), ("KP", 1), ("NCS", 1), ("FOLDS", folds), ("SW", 1)):
            c.word("IP_" + kk, v)
        c.float("FP_TOL", 1e-6).float("FP_C0", C)
        ref = lm.LogisticRegressionCV(Cs=[C], cv=StratifiedKFold(folds), tol=1e-12, max_iter=100000).fit(
            X, y.astype(int), sample_weight=sw)
        out(c, 0, 0, np.atleast_2d(ref.coef_).ravel(), 2e-3, 2e-3)
        out(c, 1, d, np.atleast_1d(ref.intercept_), 2e-3, 2e-3)
        scores = np.asarray(next(iter(ref.scores_.values())))[:, 0]
        out(c, 2, d + 1 + 2, scores, 0.0, 1e-6)
        c.why(why)

    Xb, yb = clf_data(r, 150, 3, 2)
    case("binary_weighted_C1", Xb, yb, 1.0, r.uniform(0.2, 3.0, size=150))
    case("binary_weighted_C0_05", Xb, yb, 0.05, r.uniform(0.2, 3.0, size=150))
    return f


def _sgd_class_case(f, name, X, y, k, loss, penalty, lr, alpha, eta0, epochs, ref, cw, sw=None):
    """gen_linear.sgd_case's words with IP_CW 1 and the class weights after the float words."""
    c = f.case(name)
    X, y, sw = head(c, "SGD", X, y, sw, True)
    d = X.shape[1]
    problems = k if k > 2 else 1
    c.word("PROBLEMS", problems)
    for kk, v in (("N_CLASSES", k), ("LOSS", SGD_CLF_LOSS[loss]), ("PENALTY", SGD_PENALTY[penalty]),
                  ("LR", SGD_LR[lr]), ("FIT_INTERCEPT", 1), ("MAX_ITER", epochs), ("N_ITER_NO_CHANGE", 5),
                  ("SHUFFLE", 0), ("SEED_LO", 0), ("SEED_HI", 0), ("SW", 0 if sw is None else 1), ("CW", 1),
                  ("BATCH", 0), ("BATCH_SUM", 0)):
        c.word("IP_" + kk, v)
    for kk, v in (("ALPHA", alpha), ("L1_RATIO", 0.15), ("ETA0", eta0), ("POWER_T", 0.5), ("EPSILON", 0.1),
                  ("TOL", -3.0e38)):
        c.float("FP_" + kk, v)
    cw = [float(v) for v in cw]
    words = [cw[1], cw[0]] if k == 2 else cw + [1.0] * k
    for i, v in enumerate(words):
        c.float(f"FP_CW_{i}", v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref.fit(X, y, sample_weight=sw)
    out(c, 0, 0, np.asarray(ref.coef_).ravel(), 1e-3, 1e-3)
    out(c, 1, problems * d, np.asarray(ref.intercept_).ravel(), 1e-3, 1e-3)
    c.why(SGD_WHY + "; the class weights scale each update by the row's class weight (theirs: class_weight * "
          "sample_weight)")


def gen_sgd_class_weight():
    f = fx("SGDClassifier", f"{SK} sklearn.linear_model.SGDClassifier shuffle=False tol=None class_weight",
           "mojolearn.SGDClassifier(batch_size=0, shuffle=False, tol=None, class_weight=...).fit(X, y, sample_weight)")
    r = rng("sgdcw")
    Xb, yb = clf_data(r, 100, 3, 2)
    Xm, ym = clf_data(r, 120, 3, 3)
    keep = (ym != 2) | (np.arange(len(ym)) % 5 == 0)  # an imbalanced third class, as the old script
    Xm, ym = Xm[keep], ym[keep]
    sw = r.uniform(0.2, 2.0, size=len(ym))
    cw_dict = {0: 1.0, 1: 2.0}
    ref = lm.SGDClassifier(loss="hinge", penalty="l2", alpha=1e-3, learning_rate="optimal", eta0=0.01, max_iter=4,
                           tol=None, shuffle=False, class_weight=cw_dict)
    _sgd_class_case(f, "hinge_binary_dict", Xb, yb, 2, "hinge", "l2", "optimal", 1e-3, 0.01, 4, ref,
                    [cw_dict[0], cw_dict[1]])
    bal = compute_class_weight("balanced", classes=np.unique(ym), y=ym)
    ref = lm.SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-3, learning_rate="constant", eta0=0.01,
                           max_iter=4, tol=None, shuffle=False, class_weight="balanced")
    _sgd_class_case(f, "log_multiclass_balanced_weighted", Xm, ym, 3, "log_loss", "l2", "constant", 1e-3, 0.01, 4,
                    ref, bal, sw=sw)
    return f


def gen_perceptron_class_weight():
    f = fx("Perceptron", f"{SK} sklearn.linear_model.Perceptron shuffle=False tol=None class_weight='balanced'",
           "mojolearn.Perceptron(batch_size=0, shuffle=False, tol=None, class_weight='balanced').fit(X, y, "
           "sample_weight)")
    r = rng("perceptroncw")
    Xm, ym = clf_data(r, 120, 3, 3)
    keep = (ym != 2) | (np.arange(len(ym)) % 5 == 0)
    Xm, ym = Xm[keep], ym[keep]
    sw = r.uniform(0.2, 2.0, size=len(ym))
    bal = compute_class_weight("balanced", classes=np.unique(ym), y=ym)
    ref = lm.Perceptron(penalty=None, alpha=1e-4, eta0=1.0, max_iter=3, tol=None, shuffle=False,
                        class_weight="balanced")
    _sgd_class_case(f, "multiclass_balanced_weighted", Xm, ym, 3, "perceptron", None, "constant", 1e-4, 1.0, 3, ref,
                    bal, sw=sw)
    return f


def gen_ridge_classifier_balanced():
    f = fx("RidgeClassifier", f"{SK} sklearn.linear_model.RidgeClassifier class_weight='balanced' solver='cholesky'",
           "mojolearn.RidgeClassifier(class_weight='balanced').fit(X, y, sample_weight)")
    r = rng("ridgeclfbal")
    why = ("a closed-form ridge solve of the +-1 targets in float32 with the row weights sample_weight * "
           "class_weight[y] (the core's class step) against float64: 1e-4 relative")

    def case(name, X, y, k, alpha, fi, sw):
        c = f.case(name)
        X = f32(X)
        sw = f32(sw)
        n, d = X.shape
        t = 1 if k == 2 else k
        cw = compute_class_weight("balanced", classes=np.unique(y), y=y)
        rows = f32(sw * cw[np.searchsorted(np.unique(y), y)])
        c.items(n).op("RIDGE").word("D", d).word("FIT_INTERCEPT", 1 if fi else 0).word("TARGETS", t)
        c.input(X, d).input(np.concatenate([codes_as_words(y), rows]), 1)
        for kk, v in (("T", t), ("FIT_INTERCEPT", 1 if fi else 0), ("GRID", 1), ("SW", 1), ("CODES", 1)):
            c.word("IP_" + kk, v)
        c.float("FP_ALPHA", alpha)
        ref = lm.RidgeClassifier(alpha=alpha, fit_intercept=fi, solver="cholesky", class_weight="balanced").fit(
            X, y.astype(int), sample_weight=sw)
        out(c, 0, 0, ref.coef_.ravel(), 1e-4, 1e-5)
        out(c, 1, t * d, np.atleast_1d(ref.intercept_), 1e-4, 1e-5)
        c.why(why)

    Xm, ym = clf_data(r, 90, 4, 3)
    keep = (ym != 2) | (np.arange(len(ym)) % 3 == 0)
    Xm, ym = Xm[keep], ym[keep]
    sw = r.uniform(0.0, 3.0, size=len(ym))
    sw[::9] = 0.0
    case("balanced_weighted", Xm, ym, 3, 2.0, True, sw)
    case("balanced_weighted_no_intercept", Xm, ym, 3, 2.0, False, sw)
    return f


BUILDERS = [gen_lars_crossing, gen_cd_positive_lasso, gen_cd_positive_enet, gen_logistic_cv_weighted,
            gen_sgd_class_weight, gen_perceptron_class_weight, gen_ridge_classifier_balanced]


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
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    texts = {f.path(): f.text() for f in fixtures}
    texts[ROOT / "INDEX"] = "".join(p.name + "\n" for p in sorted(p for p in texts if p.name != "INDEX"))
    differ = 0
    for path, text in sorted(texts.items()):
        old = path.read_text() if path.exists() else None
        if old != text:
            differ += 1
            print(f"{'WROTE' if write else 'DIFFERS'} {path.relative_to(SRC)}")
            if write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    print(f"ORACLE family={FAMILY} files={len(fixtures)} cases={sum(len(f.cases) for f in fixtures)} differ={differ}")
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
