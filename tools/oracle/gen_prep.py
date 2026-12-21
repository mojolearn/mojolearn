#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the preprocessing family (lane oracle-G5, 2026-12-04): `rankdata`, the univariate scores
(`f_classif`, `chi2`, `f_regression`, `r_regression`) and the scaler / transformer classes that run as members
(`MinMaxScaler`, `StandardScaler`, `RobustScaler`, `MaxAbsScaler`, `Normalizer`, `Binarizer`,
`PolynomialFeatures`, `QuantileTransformer`, `PowerTransformer`, `SimpleImputer`), `ks_2samp`, `population_stability_index` and `characteristic_stability_index`.

    python3 -I tools/oracle/gen_prep.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/prep/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run it with the oracle environment's interpreter
(~/mojolearn-evidence/oracle-venv/bin/python: scikit-learn 1.9.1, SciPy 1.18.1); the references are called here,
offline, ONCE per regeneration; nothing here is imported by a test or by the product. The format is
tools/oracle/oracle_fixture.py's; the check is checks/native_tests/oracle_prep.mojo.

Every input is rounded to float32 first and every reference is computed in float64 from those words, so a tolerance
measures the float32 body's error, not the input's rounding.

The family's words (the check maps them onto the native entries):
- PREP_OP_RANKDATA: ROWS, COLS, BY_COLUMN 0 / 1 (axis 0 of a matrix), METHOD 0 average, 1 min, 2 max, 3 dense,
  4 ordinal, POLICY 0 propagate, 1 omit, 2 raise; one input slot (the C-order words); one output (the ranks).
- PREP_OP_CLASSIF: N, D, K (class count), CHI 0 f_classif / 1 chi2; slot 0 X (n x d), slot 1 the class codes
  (0..K-1, the label input step's sorted order, as float32 values the check turns into int32 words); outputs the d
  scores and the d p-values. The check runs every case on both routes the door picks between (the identical
  image's blocked family bits and the plain stages) against the same expectation.
- PREP_OP_PEARSON: N, D, CENTER, FORCE_FINITE, R_ONLY (r_regression: the correlations only); slot 0 X, slot 1 y;
  outputs scores and p-values (f_regression) or the correlations (r_regression); both routes as above.
- PREP_OP_KS: N1, N2, D (columns), ALTERNATIVE 0 two-sided, 1 less, 2 greater, METHOD 0 auto, 1 exact, 2 asymp
  (x_prep/scorecard.mojo SC_KS_*); slots data1 (N1 x D) and data2 (N2 x D), row-major; outputs per column: the
  statistic, the p-value, the location, the sign (the table op SC_OP_KS through the host table entry).
- PREP_OP_PSI: NE, NA (the two samples' rows), D (columns), NB (bins), METHOD 0 quantile, 1 uniform, 2 given
  edges (x_prep/scorecard.mojo SC_PSI_*), NGIVEN, the float EPS; slots expected (NE x D), actual (NA x D), the given
  edges (one word when none); outputs: the index per column, then (closed-form cases) the expected and the actual
  counts of the NB bins and the missing row per column (SC_OP_PSI through the host table entry).
- PREP_OP_MEMBER: the class's member (x_prep/prep_member.mojo `prep_member_v2`, MEMBER 0; preprocessing/scaler_member.mojo
  `scaler_member_v2`, MEMBER 1) on the host column's x_prep transport: slot 0 (in64) the MEMBER_OP_NEW parameter
  words the public UNPACK writes, slot 1 the fit rows (N x D), slot 2 the held-out rows (M x D), slot 3 the
  sample weights when WEIGHTED; FAM_AT >= 0 names the parameter word the check sets from the host image's
  `x_prep_idn_fam` (FAM_BIT 0: the whole word, else 1 when that bit is set); BLOCKS a mask of the fitted float32
  blocks compared (bit k = block index k, ascending), then the transform of the held-out rows when TRANSFORM, then
  the inverse_transform of OUR transform when INV (against the reference's inverse of its own transform).
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.stats as st
import sklearn
from sklearn import feature_selection as fs
from sklearn import preprocessing as pp
from sklearn.impute import SimpleImputer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "prep"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_prep.py --write"
SCIPY = f"scipy {scipy.__version__}"
SKLEARN = f"scikit-learn {sklearn.__version__}"
RD_METHODS = ["average", "min", "max", "dense", "ordinal"]
RD_POLICY = {"propagate": 0, "omit": 1, "raise": 2}
NAN_REFUSAL = "The input contains nan values"


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


# ---------------------------------------------------------------------------------------------------- rankdata

RANK_WHY = ("ranks are exact in float32 below 2^23 values (an average of two integers is a half-integer): exact,"
            " NaN only against NaN")


def gen_rankdata():
    fix = fx("stats.rankdata", f"{SCIPY} scipy.stats.rankdata(a, method, axis, nan_policy)",
             "mojolearn.stats.rankdata(a, method=m, axis=axis, nan_policy=p)")
    r = rng("rankdata")
    vec = f32(np.round(r.normal(0, 2, 40)))  # ties
    mat = f32(np.round(r.normal(0, 1.5, (9, 6))))
    nanv = vec.copy()
    nanv[[3, 17, 30]] = np.nan
    nanm = mat.copy()
    nanm[2, 1] = np.nan
    nanm[5, 4] = np.nan
    signed = f32([0.0, -0.0, 1.0, -0.0, -1.0, 0.0])
    big = f32(r.integers(0, 7, 3000))  # ties across the sort's chunks
    cases = []
    for m in RD_METHODS:
        cases.append(("vector_" + m, vec, None, m, "propagate"))
        cases.append(("rows_" + m, mat, 1, m, "propagate"))
        cases.append(("columns_" + m, mat, 0, m, "propagate"))
    cases += [("flat_matrix", mat, None, "average", "propagate"),
              ("nan_propagate_vector", nanv, None, "average", "propagate"),
              ("nan_omit_vector", nanv, None, "min", "omit"),
              ("nan_propagate_rows", nanm, 1, "average", "propagate"),
              ("nan_omit_columns", nanm, 0, "dense", "omit"),
              ("signed_zero_ties", signed, None, "average", "propagate"),
              ("one_value", f32([3.5]), None, "average", "propagate"),
              ("chunked_ties_dense", big, None, "dense", "propagate"),
              ("chunked_ties_ordinal", big, None, "ordinal", "propagate"),
              ("chunked_ties_max", big, None, "max", "propagate")]
    for name, a, axis, m, policy in cases:
        want = st.rankdata(a, method=m, axis=axis, nan_policy=policy)
        rows, cols = (1, a.size) if a.ndim == 1 or axis is None else a.shape
        c = fix.case(name).op("PREP_OP_RANKDATA").items(a.size).word("ROWS", rows).word("COLS", cols)
        c.word("BY_COLUMN", int(axis == 0 and a.ndim == 2)).word("METHOD", RD_METHODS.index(m))
        c.word("POLICY", RD_POLICY[policy]).input(a, 1)
        c.output(np.asarray(want, float).ravel(), 1, 0.0, 0.0).why(RANK_WHY)
    c = fix.case("nan_raise").op("PREP_OP_RANKDATA").items(nanv.size).word("ROWS", 1).word("COLS", nanv.size)
    c.word("BY_COLUMN", 0).word("METHOD", 0).word("POLICY", 2).input(nanv, 1)
    try:
        st.rankdata(nanv, nan_policy="raise")
        raise AssertionError("SciPy ranked a NaN under nan_policy='raise'")
    except ValueError as e:
        assert NAN_REFUSAL in str(e)
    c.refuse(NAN_REFUSAL)
    return fix


# ---------------------------------------------------------------------------------------------------- scores

SCORE_WHY = ("float32 class (or column) sums over at most a few hundred rows: the statistic within rtol 2e-4; the"
             " p-value is the float32 regularized incomplete beta / gamma tail of that statistic, whose relative"
             " error is the statistic's times |d ln p / d ln F| (below 20 for the p-values here): rtol 5e-3 plus"
             " 1e-7; +inf and NaN only against themselves")


def classif_case(fix, name, x, labels, chi):
    x = f32(x)
    labels = np.asarray(labels)
    classes, codes = np.unique(labels, return_inverse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, p = (fs.chi2 if chi else fs.f_classif)(x, labels)
    c = fix.case(name).op("PREP_OP_CLASSIF").items(x.shape[1]).word("N", x.shape[0]).word("D", x.shape[1])
    c.word("K", classes.size).word("CHI", int(chi)).input(x, 0).input(codes.astype(np.float32), 0)
    c.output(s, 1, 2e-4, 1e-6).output(p, 1, 5e-3, 1e-7)
    return c.why(SCORE_WHY)


def gen_f_classif():
    fix = fx("feature_selection.f_classif", f"{SKLEARN} sklearn.feature_selection.f_classif(X, y)",
             "mojolearn.feature_selection.f_classif(X, y)")
    r = rng("f_classif")
    y = r.integers(0, 3, 240)
    x = r.normal(0, 1, (240, 6))
    x[:, 0] += 0.25 * y
    x[:, 1] += 0.05 * y
    classif_case(fix, "three_classes", x, y, False)
    yb = r.integers(0, 2, 150)
    xb = r.normal(3.0, 2.0, (150, 4))
    xb[:, 2] += 0.3 * yb
    classif_case(fix, "two_classes_offset", xb, np.where(yb == 1, "b", "a"), False)
    ye = np.repeat([0, 1, 2], 10)
    xe = r.normal(0, 1, (30, 4))
    xe[:, 1] = 2.5                               # constant: NaN, NaN
    xe[:, 2] = np.repeat([1.0, -2.0, 4.0], 10)   # constant within each class: +inf, 0
    xe[:, 3] = np.repeat([1.0, 1.0, 1.0], 10)    # constant again
    classif_case(fix, "constant_and_within_class_constant", xe, ye, False)
    classif_case(fix, "one_class", r.normal(0, 1, (12, 3)), np.zeros(12, int), False)
    yk = r.integers(0, 7, 400)
    xk = r.normal(0, 1, (400, 3)) + 0.04 * yk[:, None]
    classif_case(fix, "seven_classes", xk, yk, False)
    return fix


def gen_chi2():
    fix = fx("feature_selection.chi2", f"{SKLEARN} sklearn.feature_selection.chi2(X, y)",
             "mojolearn.feature_selection.chi2(X, y)")
    r = rng("chi2")
    y = r.integers(0, 3, 300)
    x = r.poisson(3.0, (300, 5)).astype(float)
    x[:, 0] += (y == 2) * r.poisson(0.6, 300)
    classif_case(fix, "counts_three_classes", x, y, True)
    yb = r.integers(0, 2, 80)
    xb = r.uniform(0, 1, (80, 4))
    xb[:, 3] = 0.0                               # an all-zero column: NaN, NaN
    classif_case(fix, "frequencies_zero_column", xb, yb, True)
    c = fix.case("negative_refused").op("PREP_OP_CLASSIF").items(2).word("N", 4).word("D", 2).word("K", 2)
    c.word("CHI", 1).input(f32([[1, 0], [2, -1], [0, 3], [1, 1]]), 0).input(f32([0, 1, 0, 1]), 0)
    try:
        fs.chi2(np.array([[1, 0], [2, -1], [0, 3], [1, 1]], float), [0, 1, 0, 1])
        raise AssertionError("scikit-learn scored a negative chi2 input")
    except ValueError as e:
        assert "non-negative" in str(e)
    c.refuse("Input X must be non-negative")
    return fix


PEARSON_WHY = ("float32 means and cross sums over at most a few hundred rows: r within 1e-5 absolute (r is bounded"
               " by 1); F = r^2 / (1 - r^2) dof within rtol 5e-4 plus 1e-3; the p-value is the float32 F tail:"
               " rtol 5e-3 plus 1e-7; the largest float32, +inf and NaN only against themselves")


def pearson_case(fix, name, x, y, center, force_finite, r_only):
    x, y = f32(x), f32(y)
    c = fix.case(name).op("PREP_OP_PEARSON").items(x.shape[1]).word("N", x.shape[0]).word("D", x.shape[1])
    c.word("CENTER", int(center)).word("FORCE_FINITE", int(force_finite)).word("R_ONLY", int(r_only))
    c.input(x, 0).input(y, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if r_only:
            c.output(fs.r_regression(x, y, center=center, force_finite=force_finite), 1, 0.0, 1e-5)
        else:
            s, p = fs.f_regression(x, y, center=center, force_finite=force_finite)
            # scikit-learn's forced F for |r| = 1 is the float64 maximum of its float64 statistic; the float32
            # body writes the float32 maximum (its docstring): a documented difference, pinned as such
            s = np.where(np.asarray(s) == np.finfo(np.float64).max, float(np.finfo(np.float32).max), s)
            c.output(s, 1, 5e-4, 1e-3).output(p, 1, 5e-3, 1e-7)
    return c.why(PEARSON_WHY)


def gen_f_regression():
    fix = fx("feature_selection.f_regression", f"{SKLEARN} sklearn.feature_selection.f_regression(X, y, center, force_finite)",
             "mojolearn.feature_selection.f_regression(X, y, center=center, force_finite=ff)")
    r = rng("f_regression")
    x = r.normal(0, 1, (200, 6))
    y = 0.3 * x[:, 0] - 0.1 * x[:, 3] + r.normal(0, 1, 200)
    pearson_case(fix, "centered", x, y, True, True, False)
    pearson_case(fix, "uncentered_offset", x + 2.0, y + 1.0, False, True, False)
    # |r| = 1 exactly in float32 as in float64: y = +-1 alternating (mean 0), x = 2 y, n = 64 a perfect square,
    # so every sum, mean and square root is exact and r^2 = 1 on both sides (a perturbed r^2 would leave the
    # reference's F a round-off size, 1e17, not a property of the data)
    ye = np.tile([1.0, -1.0], 32)
    xe = r.normal(0, 1, (64, 3))
    xe[:, 1] = 4.0          # constant column
    xe[:, 2] = 2.0 * ye     # r = 1
    pearson_case(fix, "edges_force_finite", xe, ye, True, True, False)
    pearson_case(fix, "edges_raw", xe, ye, True, False, False)
    pearson_case(fix, "constant_target", r.normal(0, 1, (30, 2)), np.full(30, 1.5), True, True, False)
    return fix


def gen_r_regression():
    fix = fx("feature_selection.r_regression", f"{SKLEARN} sklearn.feature_selection.r_regression(X, y, center, force_finite)",
             "mojolearn.feature_selection.r_regression(X, y, center=center, force_finite=ff)")
    r = rng("r_regression")
    x = r.normal(0, 1, (180, 5))
    y = 0.5 * x[:, 1] + r.normal(0, 1, 180)
    pearson_case(fix, "centered", x, y, True, True, True)
    pearson_case(fix, "uncentered", x + 1.0, y, False, True, True)
    ye = np.tile([1.0, -1.0], 32)   # r = -1 exactly (see f_regression's edges)
    xe = r.normal(0, 1, (64, 3))
    xe[:, 0] = -1.25
    xe[:, 2] = -3.0 * ye
    pearson_case(fix, "constant_force_finite", xe, ye, True, True, True)
    pearson_case(fix, "constant_raw", xe, ye, True, False, True)
    return fix


# ---------------------------------------------------------------------------------------------------- members

def member_case(fix, name, member, params, x, xh, blocks, want_blocks, transform, inv, why, weights=None,
                fam_at=-1, fam_bit=0, tol=(1e-6, 1e-6), block_tol=None):
    """One fit of the member on x, its fitted blocks, the transform of xh and (inv) the inverse of that transform."""
    x, xh = f32(x), f32(xh)
    n, d = x.shape
    c = fix.case(name).op("PREP_OP_MEMBER").items(d).word("MEMBER", member).word("N", n).word("D", d)
    c.word("M", xh.shape[0]).word("WEIGHTED", int(weights is not None)).word("FAM_AT", fam_at)
    c.word("FAM_BIT", fam_bit).word("BLOCKS", sum(1 << k for k in blocks)).word("TRANSFORM", int(transform is not None))
    c.word("INV", int(inv is not None))
    c.input64(params, 1).input(x, d).input(xh, d)
    if weights is not None:
        c.input(f32(weights), 1)
    bt = block_tol or tol
    for k, want in zip(blocks, want_blocks):
        c.output(np.asarray(want, float).ravel(), 1, bt[0], bt[1])
    if transform is not None:
        c.output(np.asarray(transform, float).ravel(), 1, tol[0], tol[1])
    if inv is not None:
        c.output(np.asarray(inv, float).ravel(), 1, tol[0], tol[1])
    return c.why(why)


def as64(a):
    return np.asarray(a, np.float64)


def gen_minmax():
    fix = fx("MinMaxScaler", f"{SKLEARN} sklearn.preprocessing.MinMaxScaler(feature_range, clip)",
             "mojolearn.MinMaxScaler(feature_range=r, clip=clip).fit(X); transform(Xh); inverse_transform")
    r = rng("minmax")
    why = ("data_min_ / data_max_ are input words (exact); data_range_, scale_ and min_ one or two float32"
           " roundings (rtol 1e-6, atol 1e-7 of the unit data scale); the transform X scale_ + min_ and its inverse"
           " within 2e-6 of the feature range (two roundings and a cancellation)")
    for name, rngv, clip, extra in (("unit_range", (0, 1), False, None), ("shifted_range", (-2, 3), False, None),
                                    ("clip_held_out_of_range", (0, 1), True, None),
                                    ("constant_and_nan_columns", (0, 1), False, "edges")):
        x = r.normal(0, 3, (120, 5)) + np.arange(5)
        xh = r.normal(0, 4, (30, 5)) + np.arange(5)
        if extra == "edges":
            x[:, 1] = 7.0               # constant: range below 10 eps, denominator one
            x[::7, 2] = np.nan          # NaN ignored by fit, kept by transform
            xh[::5, 2] = np.nan
            x[:, 3] = x[:, 3] * 1e-9    # a tiny nonzero range (~2e-8), below 10 float32 eps: scale one
        x, xh = f32(x), f32(xh)
        sk = pp.MinMaxScaler(feature_range=rngv, clip=clip).fit(as64(x))
        # scikit-learn's `_handle_zeros_in_scale` maps a range below 10 eps OF THE DATA'S DTYPE to one. The member
        # works on float32 words, where scikit-learn fitting the same float32 array uses float32's eps (1.19e-6);
        # the float64 fit used float64's and gave column 3 a scale of 6e7 (oracle-1, 2026-12-05). The float64
        # reference keeps its values and takes the float32 dtype's rule.
        tiny = sk.data_range_ < 10 * np.finfo(np.float32).eps
        if tiny.any():
            sk.scale_ = (rngv[1] - rngv[0]) / np.where(tiny, 1.0, sk.data_range_)
            sk.min_ = rngv[0] - sk.data_min_ * sk.scale_
        blocks = [np.concatenate([sk.data_min_, sk.data_max_, sk.data_range_, sk.scale_, sk.min_])]
        z = sk.transform(as64(xh))
        inv = None if clip else sk.inverse_transform(z)
        params = [1.0, 1.0 if clip else 0.0, 0.0, float(rngv[0]), float(rngv[1]), 1.0]
        member_case(fix, name, 1, params, x, xh, [1], blocks, z, inv, why, tol=(1e-6, 2e-6), block_tol=(1e-6, 1e-7))
    return fix


def gen_standard():
    fix = fx("StandardScaler", f"{SKLEARN} sklearn.preprocessing.StandardScaler(with_mean, with_std)"
             " .fit(X, sample_weight)", "mojolearn.StandardScaler(with_mean=m, with_std=s).fit(X, sample_weight=w);"
             " transform(Xh); inverse_transform")
    r = rng("standard")
    why = ("float32 mean and population variance over at most 150 rows of data of scale up to 10: mean_, var_ and"
           " scale_ within rtol 2e-5 plus 2e-6; the transform (x - mean) / scale and its inverse within rtol 3e-5"
           " plus 5e-6")
    for name, wm, ws, weighted, edges in (("default", True, True, False, False),
                                          ("no_mean", False, True, False, False),
                                          ("no_std", True, False, False, False),
                                          ("weighted", True, True, True, False),
                                          ("nan_and_constant", True, True, False, True)):
        x = r.normal(1.0, 2.0, (150, 4)) * [1, 10, 0.1, 1] + [0, 5, -1, 3]
        xh = r.normal(1.0, 2.0, (25, 4)) * [1, 10, 0.1, 1] + [0, 5, -1, 3]
        w = r.uniform(0.2, 3.0, 150) if weighted else None
        if edges:
            x[:, 3] = 2.5          # zero variance: scale one
            x[::6, 0] = np.nan     # per-feature counts
            xh[::4, 0] = np.nan
        x, xh = f32(x), f32(xh)
        sk = pp.StandardScaler(with_mean=wm, with_std=ws).fit(as64(x), sample_weight=None if w is None else as64(f32(w)))
        d = x.shape[1]
        mean = sk.mean_ if sk.mean_ is not None else np.zeros(d)
        stats = [np.concatenate([mean, sk.var_, sk.scale_])] if ws else []
        blocks = [1] if ws else []
        z = sk.transform(as64(xh))
        inv = sk.inverse_transform(z)
        params = [0.0, 1.0 if wm else 0.0, 1.0 if ws else 0.0, 0.0, 0.0, 1.0]
        member_case(fix, name, 1, params, x, xh, blocks, stats, z, inv, why, weights=w, tol=(3e-5, 5e-6),
                    block_tol=(2e-5, 2e-6))
    return fix


def gen_robust():
    fix = fx("RobustScaler", f"{SKLEARN} sklearn.preprocessing.RobustScaler(with_centering, with_scaling,"
             " quantile_range, unit_variance)", "mojolearn.RobustScaler(...).fit(X); transform(Xh)")
    r = rng("robust")
    why = ("center_ is a float32 linear-interpolation median of input words (rtol 1e-6 plus 1e-6); scale_ the"
           " difference of two such quantiles, divided by a float64 normal-quantile gap for unit_variance (rtol"
           " 2e-6 plus 2e-6); the transform within rtol 1e-5 plus 1e-5")
    for name, c_, s_, q, uv, edges in (("default", True, True, (25, 75), False, False),
                                       ("wide_range", True, True, (10, 90), False, False),
                                       ("no_centering", False, True, (25, 75), False, False),
                                       ("unit_variance", True, True, (5, 80), True, False),
                                       ("nan_constant_ties", True, True, (25, 75), False, True)):
        x = r.standard_t(3, (101, 4)) * [1, 3, 0.5, 2]
        xh = r.standard_t(3, (20, 4)) * [1, 3, 0.5, 2]
        if edges:
            x = np.round(x)
            x[:, 2] = -1.0           # zero IQR: scale one
            x[::9, 1] = np.nan
            xh[::3, 1] = np.nan
        x, xh = f32(x), f32(xh)
        sk = pp.RobustScaler(with_centering=c_, with_scaling=s_, quantile_range=q, unit_variance=uv).fit(as64(x))
        blocks, want = [], []
        if c_:
            blocks.append(1)
            want.append(sk.center_)
        if s_:
            blocks.append(2)
            want.append(sk.scale_)
        params = [0.0, float(c_), float(s_), float(q[0]), float(q[1]), float(uv), 0.0, 1.0, 1.0]
        member_case(fix, name, 0, params, x, xh, blocks, want, sk.transform(as64(xh)), None, why,
                    tol=(1e-5, 1e-5), block_tol=(2e-6, 2e-6))
    return fix


def gen_maxabs():
    fix = fx("MaxAbsScaler", f"{SKLEARN} sklearn.preprocessing.MaxAbsScaler(clip)",
             "mojolearn.MaxAbsScaler(clip=clip).fit(X); transform(Xh)")
    r = rng("maxabs")
    why = "max_abs_ and scale_ are input words (exact); the transform one float32 division: rtol 2e-7 plus 1e-12"
    x = r.normal(0, 3, (64, 4))
    xh = r.normal(0, 4, (16, 4))
    x[:, 2] = 0.0                 # all zero: scale one
    x[::5, 3] = np.nan
    xh[::4, 3] = np.nan
    x[7, 0] = -50.0               # the largest magnitude is negative
    x, xh = f32(x), f32(xh)
    sk = pp.MaxAbsScaler().fit(as64(x))
    # the member's four parameter words (src/core/schema/prep.json MaxAbsScaler "words": 4): the three fixed words,
    # then word 3 clip (lane w520-s5; 0 = scikit-learn's default clip=False). Lane w612: the fixture still wrote the
    # three words of the class before clip, and the member refused it ("takes 4 parameter words").
    member_case(fix, "zero_nan_negative_extreme", 0, [1.0, 1.0, 1.0, 0.0], x, xh, [1, 2], [sk.max_abs_, sk.scale_],
                sk.transform(as64(xh)), None, why, tol=(2e-7, 1e-12), block_tol=(0.0, 0.0))
    # clip=True (lane w612): held-out rows drawn wider than the fit's, so values beyond max_abs_ are held to [-1, 1]
    # (scikit-learn's np.clip after the division), NaN kept
    xc = r.normal(0, 2, (48, 3))
    xch = r.normal(0, 5, (12, 3))
    xc[::6, 1] = np.nan
    xch[::5, 2] = np.nan
    xc, xch = f32(xc), f32(xch)
    skc = pp.MaxAbsScaler(clip=True).fit(as64(xc))
    member_case(fix, "clip_held_out_of_range", 0, [1.0, 1.0, 1.0, 1.0], xc, xch, [1, 2],
                [skc.max_abs_, skc.scale_], skc.transform(as64(xch)), None, why, tol=(2e-7, 1e-12),
                block_tol=(0.0, 0.0))
    return fix


def gen_normalizer():
    fix = fx("Normalizer", f"{SKLEARN} sklearn.preprocessing.Normalizer(norm)",
             "mojolearn.Normalizer(norm=n).fit(X).transform(Xh)")
    r = rng("normalizer")
    why = "a float32 row norm over at most 7 columns and one division: rtol 1e-6 plus 1e-7"
    xh = r.normal(0, 2, (20, 7))
    xh[4] = 0.0                    # a zero row stays zero
    xh[9, 3] = -40.0
    xh = f32(xh)
    for k, norm in enumerate(("l1", "l2", "max")):
        z = pp.Normalizer(norm=norm).fit_transform(as64(xh))
        member_case(fix, norm, 0, [3.0, float(k)], xh[:2], xh, [], [], z, None, why, tol=(1e-6, 1e-7))
    return fix


def gen_binarizer():
    fix = fx("Binarizer", f"{SKLEARN} sklearn.preprocessing.Binarizer(threshold)",
             "mojolearn.Binarizer(threshold=t).fit(X).transform(Xh)")
    r = rng("binarizer")
    xh = f32(np.round(r.normal(0, 1, (30, 5)), 1))
    for name, t in (("zero", 0.0), ("positive", 0.3), ("negative", -1.0)):
        # The reference binarizes the float32 words as a float32 user's array: scikit-learn keeps float32 and
        # compares x > threshold in float32 (NumPy's weak Python scalar), as the member does. Widened to float64,
        # the word 0.3f (0.30000001) compared above the float64 threshold 0.3 (oracle-1, 2026-12-05).
        z = pp.Binarizer(threshold=t).fit_transform(xh.astype(np.float32))
        member_case(fix, name, 0, [2.0, t], xh[:2], xh, [], [], z, None,
                    "x > threshold is an exact comparison of float32 words: exact", tol=(0.0, 0.0))
    xn = xh[:4].copy()
    xn[1, 2] = np.nan
    z = np.where(np.isnan(xn), np.nan, (xn > 0.0).astype(float))
    try:
        pp.Binarizer().fit_transform(as64(xn))
        raise AssertionError("scikit-learn binarized a NaN")
    except ValueError:
        pass
    member_case(fix, "nan_kept", 0, [2.0, 0.0], xn[:2], xn, [], [], z, None,
                "DOCUMENTED DIFFERENCE: scikit-learn 1.9.1 refuses NaN in Binarizer; Mojolearn's Binarizer keeps NaN"
                " (its docstring: 'NaN is kept'), so the NaN cell is pinned as NaN and the rest exactly as"
                " x > threshold", tol=(0.0, 0.0))
    return fix


def gen_polynomial():
    fix = fx("PolynomialFeatures", f"{SKLEARN} sklearn.preprocessing.PolynomialFeatures(degree, interaction_only,"
             " include_bias)", "mojolearn.PolynomialFeatures(degree=d, ...).fit(X).transform(Xh)")
    r = rng("poly")
    xh = f32(r.normal(0, 1.5, (12, 3)))
    why = "products of at most three float32 words, left to right: rtol 4e-7 plus 1e-12 (the term order exact)"
    for name, deg, io, bias in (("degree2", 2, False, True), ("degree3_no_bias", 3, False, False),
                                ("interaction_only", 3, True, True), ("degree_range_2_3", (2, 3), False, False)):
        z = pp.PolynomialFeatures(degree=deg, interaction_only=io, include_bias=bias).fit_transform(as64(xh))
        lo, hi = (0, deg) if isinstance(deg, int) else deg
        member_case(fix, name, 0, [4.0, float(lo), float(hi), float(io), float(bias)], xh, xh, [], [], z, None,
                    why, tol=(4e-7, 1e-12))
    return fix


def gen_quantile():
    fix = fx("QuantileTransformer", f"{SKLEARN} sklearn.preprocessing.QuantileTransformer(n_quantiles,"
             " output_distribution, subsample=10000)", "mojolearn.QuantileTransformer(...).fit(X); transform(Xh);"
             " inverse_transform")
    r = rng("quantile")
    for name, dist, nq, n in (("uniform", "uniform", 50, 300), ("normal", "normal", 100, 300),
                              ("n_quantiles_above_rows", "uniform", 1000, 80)):
        x = np.column_stack([r.normal(0, 1, n), r.exponential(2, n), np.round(r.normal(0, 2, n))])
        xh = np.column_stack([r.normal(0, 1.5, 40), r.exponential(3, 40), np.round(r.normal(0, 3, 40))])
        x, xh = f32(x), f32(xh)
        sk = pp.QuantileTransformer(n_quantiles=nq, output_distribution=dist, subsample=10000).fit(as64(x))
        if nq >= n:
            # n_quantiles_ = n: quantile k sits at position (k / (n - 1)) (n - 1) = k, the k-th sorted word exactly
            # (numpy's linear percentile). scikit-learn's float64 position lands a hair below k and mixes 4e-15 of
            # the previous word in, which moves the start of a tied run by one index; a held-out word ON a tied
            # value then reads 26.5 / 79 where the exact quantiles give 26 / 79 (oracle-1, 2026-12-05). The exact
            # quantiles go into the fitted reference; its own transform then runs on them.
            sk.quantiles_ = np.sort(as64(x), axis=0)
        z = sk.transform(as64(xh))
        tol = (1e-5, 2e-5) if dist == "uniform" else (1e-4, 2e-4)
        why = ("quantiles_ are float32 linear interpolations between input words (rtol 1e-6 plus 1e-6); the"
               " transform interpolates in float32 (uniform: 2e-5 absolute; normal: the float32 normal quantile of"
               " that, 2e-4 absolute, the tails clipped at 1e-7 as scikit-learn's); the inverse maps back within"
               " the same bound times the local quantile slope (rtol 1e-4 plus 2e-4)")
        member_case(fix, name, 0, [5.0, float(dist == "normal"), float(nq), 10000.0, 0.0, 0.0, 0.0, 1.0], x, xh,
                    [3], [sk.quantiles_], z, None, why, fam_at=6, tol=tol, block_tol=(1e-6, 1e-6))
    return fix


def gen_power():
    fix = fx("PowerTransformer", f"{SKLEARN} sklearn.preprocessing.PowerTransformer(method, standardize)",
             "mojolearn.PowerTransformer(method=m, standardize=s).fit(X); transform(Xh)")
    r = rng("power")
    why = ("lambdas_ maximise the float32 log-likelihood by a bounded search (scikit-learn: Brent in float64 to"
           " xtol 1.48e-8): within 2e-3 (the search's tolerance on a flat optimum); the transform at those lambdas"
           " within 5e-3 (rtol and atol), which bounds the lambda difference's effect over the data's range")
    for name, method, stdz in (("yeo_johnson", "yeo-johnson", True), ("yeo_johnson_raw", "yeo-johnson", False),
                               ("box_cox", "box-cox", True)):
        x = np.column_stack([r.normal(0, 1, 300), r.exponential(2, 300), r.gamma(2, 1.5, 300)])
        xh = np.column_stack([r.normal(0, 1, 40), r.exponential(2, 40), r.gamma(2, 1.5, 40)])
        if method == "box-cox":
            x, xh = np.abs(x) + 0.1, np.abs(xh) + 0.1
        x, xh = f32(x), f32(xh)
        sk = pp.PowerTransformer(method=method, standardize=stdz).fit(as64(x))
        params = [6.0, float(method == "box-cox"), float(stdz), 0.0, 0.0, 1.0, 1.0, 1.0]
        member_case(fix, name, 0, params, x, xh, [3], [sk.lambdas_], sk.transform(as64(xh)), None, why, fam_at=3,
                    tol=(5e-3, 5e-3), block_tol=(2e-3, 2e-3))
    return fix


def gen_simple_imputer():
    fix = fx("SimpleImputer", f"{SKLEARN} sklearn.impute.SimpleImputer(strategy, fill_value, keep_empty_features,"
             " add_indicator)", "mojolearn.SimpleImputer(...).fit(X); transform(Xh)")
    r = rng("imputer")
    x = np.round(r.normal(0, 2, (41, 4)))
    x[r.uniform(size=x.shape) < 0.2] = np.nan
    x[:, 3] = [1, 1, 2, 2] * 10 + [np.nan]       # a most_frequent tie: the smallest wins
    xh = np.round(r.normal(0, 2, (15, 4)))
    xh[r.uniform(size=xh.shape) < 0.3] = np.nan
    x, xh = f32(x), f32(xh)
    why = ("mean: a float32 sum over at most 41 values (rtol 2e-6 plus 1e-6); median and most_frequent are input"
           " words or the mean of two (exact up to one rounding); the transform copies them: the same bound")
    for name, strategy, code, fill, ind in (("mean", "mean", 0, 0.0, False), ("median", "median", 1, 0.0, False),
                                            ("most_frequent_tie", "most_frequent", 2, 0.0, False),
                                            ("constant_indicator", "constant", 3, -3.0, True)):
        sk = SimpleImputer(strategy=strategy, fill_value=fill if strategy == "constant" else None,
                           add_indicator=ind).fit(as64(x))
        params = [7.0, float(code), 0.0, 0.0, 0.0, 0.0, fill, 0.0, float(ind), 1.0]
        member_case(fix, name, 0, params, x, xh, [1], [sk.statistics_], sk.transform(as64(xh)), None, why,
                    fam_at=5, fam_bit=1, tol=(2e-6, 1e-6))
    return fix


def gen_ks_2samp():
    fix = fx("stats.ks_2samp", f"{SCIPY} scipy.stats.ks_2samp(data1, data2, alternative, method)"
             " (statistic, pvalue, statistic_location, statistic_sign)",
             "mojolearn.stats.ks_2samp(data1, data2, alternative=alt, method=m)")
    r = rng("ks_2samp")
    alts = ["two-sided", "less", "greater"]
    methods = ["auto", "exact", "asymp"]
    why = ("D is a difference of two float32 fractions i / n1 - j / n2 (rtol 1e-6); the location is an input word"
           " (exact); the sign exact; the exact p-value is the float32 lattice recurrence; the asymptotic two-sided one"
           " scipy's kstwo.sf in the software double, the one-sided the float32 Hodges tail: rtol 2e-4 plus 1e-7")
    rows = [("exact_two_sided", 30, 25, 1, "two-sided", "exact", False),
            ("exact_less", 18, 22, 1, "less", "exact", False),
            ("exact_greater", 15, 15, 1, "greater", "exact", False),
            ("auto_columns", 40, 35, 3, "two-sided", "auto", False),
            ("asymp_two_sided", 200, 150, 1, "two-sided", "asymp", False),
            ("asymp_greater", 120, 90, 1, "greater", "asymp", False),
            ("ties_exact", 24, 20, 1, "two-sided", "exact", True),
            ("one_each", 1, 1, 1, "two-sided", "auto", False)]
    for name, n1, n2, d, alt, method, ties in rows:
        a = r.normal(0.0, 1.0, (n1, d))
        b = r.normal(0.4, 1.2, (n2, d))
        if ties:
            a, b = np.round(a), np.round(b)
        a, b = f32(a), f32(b)
        res = st.ks_2samp(a, b, alternative=alt, method=method, axis=0)
        c = fix.case(name).op("PREP_OP_KS").items(d).word("N1", n1).word("N2", n2).word("D", d)
        c.word("ALTERNATIVE", alts.index(alt)).word("METHOD", methods.index(method)).input(a, d).input(b, d)
        c.output(np.atleast_1d(res.statistic), 1, 1e-6, 0.0).output(np.atleast_1d(res.pvalue), 1, 2e-4, 1e-7)
        c.output(np.atleast_1d(res.statistic_location), 1, 0.0, 0.0)
        c.output(np.atleast_1d(res.statistic_sign).astype(float), 1, 0.0, 0.0).why(why)
    return fix


def psi_closed_form(e, a, edges, eps):
    """PSI per column from given interior edges, float64 (x_prep's documented rule, the formula of Siddiqi's credit
    scorecards; no library implements it): a value equal to an edge in the bin above it, NaN in the missing row,
    proportions over each sample's whole size, a zero proportion replaced by eps, PSI = sum (a - e) ln(a / e)."""
    def counts(x):
        nb = len(edges) + 1
        out = np.zeros(nb + 1)
        for v in x:
            if np.isnan(v):
                out[nb] += 1
            else:
                out[np.searchsorted(edges, v, side="right")] += 1
        return out
    ce, ca = counts(e), counts(a)
    pe, pa = ce / len(e), ca / len(a)
    pe, pa = np.where(pe == 0, eps, pe), np.where(pa == 0, eps, pa)
    return float(np.sum((pa - pe) * np.log(pa / pe))), ce, ca


PSI_METHODS = ["quantile", "uniform", "given"]
PSI_WHY = ("counts are exact integers; PSI a float32 sum of at most 12 terms (a - e) ln(a / e) of float32"
           " proportions: rtol 2e-5 plus 2e-6")


def psi_case(fix, name, e, a, nb, method, edges=None, eps=1e-4, want=None):
    e, a = f32(e), f32(a)
    if e.ndim == 1:
        e, a = e[:, None], a[:, None]
    d = e.shape[1]
    c = fix.case(name).op("PREP_OP_PSI").items(d).word("NE", e.shape[0]).word("NA", a.shape[0]).word("D", d)
    c.word("NB", nb).word("METHOD", PSI_METHODS.index(method)).word("NGIVEN", 0 if edges is None else len(edges))
    c.float("EPS", eps).input(e, d).input(a, d).input(f32(edges) if edges is not None else np.zeros(1), 1)
    if want == "zero":
        # PSI(x, x) = 0 for any edges: each row's two proportions are the same float32 word, every term exactly 0
        c.output(np.zeros(d), 1, 0.0, 0.0)
        return c.why("the invariant PSI(x, x) = 0: every term (a - e) ln(a / e) is exactly 0 when both samples are"
                     " the same words, whatever edges the strategy takes from them: exact")
    psi, ce, ca = [], [], []
    for j in range(d):
        v, x, y = psi_closed_form(e[:, j], a[:, j], f32(edges), np.float32(eps))
        psi.append(v)
        ce.append(x)
        ca.append(y)
    c.output(psi, 1, 2e-5, 2e-6).output(np.concatenate(ce), nb + 1, 0.0, 0.0)
    c.output(np.concatenate(ca), nb + 1, 0.0, 0.0)
    return c.why(PSI_WHY)


def gen_psi():
    fix = fx("population_stability_index", "the closed form PSI = sum (a - e) ln(a / e) over given interior edges"
             " (no library implements it; tools/oracle/gen_prep.py `psi_closed_form`, float64), and the invariants"
             " PSI(x, x) = 0 and PSI(e, a) = PSI(a, e) for given edges",
             "mojolearn.population_stability_index(expected, actual, bins=b, strategy=s, eps=eps)")
    r = rng("psi")
    e = r.normal(0, 1, 500)
    a = r.normal(0.3, 1.2, 400)
    e[::37] = np.nan
    edges = [-1.5, -0.5, 0.0, 0.5, 1.5]
    psi_case(fix, "given_edges", e, a, len(edges) + 1, "given", edges)
    psi_case(fix, "given_edges_swapped_symmetry", a, e, len(edges) + 1, "given", edges)
    psi_case(fix, "given_edge_values_go_above", f32([0.0, 0.5, 0.5, 1.0, 2.0]), f32([0.5, 1.0, 1.0, 3.0]), 3,
             "given", [0.5, 1.0])
    psi_case(fix, "empty_bin_eps", f32([0.1, 0.2, 0.3, 2.5]), f32([0.1, 2.6, 2.7, 2.8]), 3, "given", [1.0, 2.0],
             eps=1e-3)
    for method in ("quantile", "uniform"):
        x = f32(r.normal(0, 1, 300))
        psi_case(fix, "same_sample_" + method, x, x, 10, method, want="zero")
    c = fix.case("edges_not_increasing").op("PREP_OP_PSI").items(1).word("NE", 3).word("NA", 3).word("D", 1)
    c.word("NB", 3).word("METHOD", 2).word("NGIVEN", 2).float("EPS", 1e-4)
    c.input(f32([1.0, 2.0, 3.0]), 1).input(f32([1.0, 2.0, 3.0]), 1).input(f32([2.0, 1.0]), 1)
    c.refuse("bins edges must be strictly increasing")
    return fix


def gen_csi():
    fix = fx("characteristic_stability_index", "the closed form PSI of each column over given interior edges"
             " (tools/oracle/gen_prep.py `psi_closed_form`, float64) and the invariant CSI(X, X) = 0",
             "mojolearn.characteristic_stability_index(expected, actual, bins=b, strategy=s, eps=eps)")
    r = rng("csi")
    e = r.normal(0, 1, (300, 4)) * [1, 2, 0.5, 1]
    a = r.normal(0.2, 1, (250, 4)) * [1, 2, 0.5, 1]
    e[::23, 2] = np.nan
    psi_case(fix, "given_edges_columns", e, a, 5, "given", [-1.0, -0.25, 0.25, 1.0])
    x = f32(r.normal(0, 1, (200, 3)))
    psi_case(fix, "same_sample_quantile_columns", x, x, 8, "quantile", want="zero")
    return fix


BUILDERS = [gen_rankdata, gen_f_classif, gen_chi2, gen_f_regression, gen_r_regression, gen_minmax, gen_standard,
            gen_robust, gen_maxabs, gen_normalizer, gen_binarizer, gen_polynomial, gen_quantile, gen_power,
            gen_simple_imputer, gen_ks_2samp, gen_psi, gen_csi]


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
