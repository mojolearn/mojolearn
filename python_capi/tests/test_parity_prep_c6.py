# SPDX-License-Identifier: Apache-2.0
"""Preprocessing, selection, naive Bayes and discriminant estimators at the Python boundary, through the shipped
adapter over the C library (audit parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's tests (bindings/mojolearn/tests/, last held at e8b04101e1^): test_prep_endpoints_p2,
test_prep_public_coverage_p1, the public part of test_prep_support_provider_boundary and test_x_prep_twice. Each
refusal keeps the old exception class (and words where the old test matched them): an unfitted call, a wrong width,
an invalid option, mismatched rows, a model file of another kind. Results are checked against stored references
(src/checks/native_tests/fixtures/parity_prep_c6/reference.json, written by tools/oracle/gen_parity_prep_c6.py from
scikit-learn and NumPy), by exact invariants (fit_transform is fit then transform, a selector keeps the columns it
names, B-spline bases sum to one, a quantile lies in [0, 1], an inverse round-trips) or by the equality of two public
routes (score is accuracy_score of predict; partial_fit in two halves is fit). Sibling files already hold RFE's
refusals (test_parity_prepselect.py), the classifiers' missing fit_transform (test_parity_prep.py) and mutual
information's n_neighbors bound at 33. Independent tests (pytest -n <cores>).
"""
import json
import os

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi.exceptions import NotFittedError  # noqa: E402

pp = ml.preprocessing

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_prep_c6", "reference.json")


def _ref():
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_prep_c6.py --write first")
    with open(_FIXTURE) as f:
        return json.load(f)


def _xy(n=40, d=4, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    X = (rng.standard_normal((n, d)) + y[:, None] * 1.5).astype(np.float32)
    return X, y.astype(np.int64)


def _pos(n=30, d=3, seed=1):
    return (np.random.default_rng(seed).random((n, d)) + 0.1).astype(np.float32)


def _cats(n=24, seed=2):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, 3, n), rng.integers(0, 4, n)], axis=1).astype(np.float32)


def _p1():
    """The old coverage test's module data: X (30, 3), Y, X_CAT, X_GAPS (every fourth row of column 1 NaN)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3)).astype(np.float32)
    Y = (X[:, 0] > 0).astype(np.int32)
    X_CAT = rng.integers(0, 3, (30, 3)).astype(np.float32)
    X_GAPS = X.copy()
    X_GAPS[::4, 1] = np.nan
    return X, Y, X_CAT, X_GAPS


def _score_is_accuracy(model, X, y):
    assert model.score(X, y) == pytest.approx(float(ml.accuracy_score(y, model.predict(X))))


# ================================================================== old test_prep_endpoints_p2

def test_label_binarizer_fit_refuses_bad_labels_and_sparse():
    y = np.array([0, 1, 2, 1])
    with pytest.raises(ValueError):
        ml.LabelBinarizer(neg_label=1, pos_label=1).fit(y)
    with pytest.raises(NotImplementedError):
        ml.LabelBinarizer(sparse_output=True).fit(y)


def test_label_binarizer_transform_refuses_unfitted():
    with pytest.raises(NotFittedError):
        ml.LabelBinarizer().transform(np.array([0, 1]))


def test_label_binarizer_fit_transform_refuses_bad_labels():
    with pytest.raises(ValueError):
        ml.LabelBinarizer(neg_label=3, pos_label=0).fit_transform(np.array([0, 1, 1]))


def test_label_binarizer_inverse_transform_refuses_wrong_width():
    m = ml.LabelBinarizer().fit(np.array([0, 1, 2, 2]))
    with pytest.raises(ValueError):
        m.inverse_transform(np.eye(4, 2, dtype=np.float32))
    with pytest.raises(NotFittedError):
        ml.LabelBinarizer().inverse_transform(np.eye(3, dtype=np.float32))


def test_label_encoder_fit_and_fit_transform_refuse_a_string():
    with pytest.raises(ValueError):
        ml.LabelEncoder().fit("abc")
    with pytest.raises(ValueError):
        ml.LabelEncoder().fit_transform("abc")


def test_label_encoder_transform_refuses_unseen_and_unfitted():
    m = ml.LabelEncoder().fit(np.array([3, 5, 7]))
    with pytest.raises(ValueError):
        m.transform(np.array([3, 4]))
    with pytest.raises(NotFittedError):
        ml.LabelEncoder().transform(np.array([3]))


def test_label_encoder_inverse_transform_refuses_out_of_range_code():
    m = ml.LabelEncoder().fit(np.array([3, 5, 7]))
    assert np.asarray(m.inverse_transform(np.array([2, 0]))).tolist() == [7, 3]
    with pytest.raises(ValueError):
        m.inverse_transform(np.array([0, 9]))


def test_multilabel_binarizer_refusals():
    rows = [[1, 2], [3], [1]]
    with pytest.raises(NotImplementedError):
        ml.MultiLabelBinarizer(sparse_output=True).fit(rows)
    with pytest.raises(NotImplementedError):
        ml.MultiLabelBinarizer(sparse_output=True).fit_transform(rows)
    with pytest.raises(NotFittedError):
        ml.MultiLabelBinarizer().transform(rows)


def test_lda_fit_and_fit_transform_refuse_bad_options():
    X, y = _xy()
    with pytest.raises(ValueError):
        ml.LinearDiscriminantAnalysis(solver="nope").fit(X, y)
    with pytest.raises(NotImplementedError):
        ml.LinearDiscriminantAnalysis(solver="svd", shrinkage="auto").fit(X, y)
    with pytest.raises(ValueError):
        ml.LinearDiscriminantAnalysis().fit(X, np.zeros(len(X), np.int64))
    with pytest.raises(ValueError):
        ml.LinearDiscriminantAnalysis(solver="nope").fit_transform(X, y)


def test_lda_decision_function_and_transform_refusals():
    X, y = _xy()
    with pytest.raises(NotFittedError):
        ml.LinearDiscriminantAnalysis().decision_function(X)
    m = ml.LinearDiscriminantAnalysis().fit(X, y)
    with pytest.raises(ValueError):
        m.decision_function(X[:, :3])
    with pytest.raises(ValueError):
        m.transform(X[:, :3])
    with pytest.raises(NotImplementedError):
        ml.LinearDiscriminantAnalysis(solver="lsqr").fit(X, y).transform(X)


def test_lda_score_and_fit_transform():
    X, y = _xy()
    m = ml.LinearDiscriminantAnalysis()
    Z = np.asarray(m.fit_transform(X, y))
    assert np.allclose(Z, np.asarray(m.transform(X)), rtol=1e-5, atol=1e-5)
    _score_is_accuracy(m, X, y)
    with pytest.raises(ValueError):
        m.score(X, y[:-1])
    with pytest.raises(ValueError):
        m.score(X[:, :3], y)


def test_qda_refusals_and_score():
    X, y = _xy(n=60)
    with pytest.raises(ValueError):
        ml.QuadraticDiscriminantAnalysis(solver="nope").fit(X, y)
    with pytest.raises(ValueError):
        ml.QuadraticDiscriminantAnalysis().fit(X, np.zeros(len(X), np.int64))
    with pytest.raises(NotFittedError):
        ml.QuadraticDiscriminantAnalysis().decision_function(X)
    m = ml.QuadraticDiscriminantAnalysis().fit(X, y)
    with pytest.raises(ValueError):
        m.decision_function(X[:, :2])
    _score_is_accuracy(m, X, y)
    with pytest.raises(ValueError):
        m.score(X, y[:5])


def test_multinomial_nb_score():
    X = np.random.default_rng(3).integers(0, 5, (40, 6)).astype(np.float32)
    y = np.arange(40) % 3
    m = ml.MultinomialNB().fit(X, y)
    _score_is_accuracy(m, X, y)
    with pytest.raises(ValueError):
        m.score(X, y[:-3])
    with pytest.raises(ValueError):
        m.score(X[:, :4], y)


def test_ordinal_encoder_refusals():
    C = _cats()
    with pytest.raises(ValueError):
        ml.OrdinalEncoder(handle_unknown="drop").fit(C)
    with pytest.raises(ValueError):
        ml.OrdinalEncoder(handle_unknown="drop").fit_transform(C)
    m = ml.OrdinalEncoder().fit(C)
    with pytest.raises(ValueError):
        m.transform(C[:, :1])
    with pytest.raises(ValueError):
        m.transform(np.array([[9.0, 0.0]], np.float32))
    with pytest.raises(ValueError):
        m.inverse_transform(np.zeros((2, 3), np.float32))
    with pytest.raises(NotFittedError):
        ml.OrdinalEncoder().transform(C)


def test_one_hot_encoder_refusals():
    C = _cats()
    with pytest.raises(ValueError):
        ml.OneHotEncoder(handle_unknown="drop").fit(C)
    with pytest.raises(ValueError):
        ml.OneHotEncoder(handle_unknown="drop").fit_transform(C)
    m = ml.OneHotEncoder(sparse_output=False).fit(C)
    with pytest.raises(ValueError):
        m.transform(C[:, :1])
    with pytest.raises(ValueError):
        m.inverse_transform(np.zeros((2, 2), np.float32))
    with pytest.raises(NotFittedError):
        ml.OneHotEncoder().transform(C)


def test_target_encoder_refusals():
    C = _cats()
    y = (np.arange(len(C)) % 2).astype(np.int64)
    with pytest.raises(ValueError):
        ml.TargetEncoder(target_type="ordinal").fit(C, y)
    with pytest.raises(ValueError):
        ml.TargetEncoder(cv=1).fit_transform(C, y)
    with pytest.raises(ValueError):
        ml.TargetEncoder().fit(C, y[:-2])
    m = ml.TargetEncoder().fit(C, y)
    with pytest.raises(ValueError):
        m.transform(C[:, :1])


def test_simple_imputer_refusals():
    X = _pos()
    with pytest.raises(ValueError):
        ml.SimpleImputer(strategy="mode").fit(X)
    with pytest.raises(ValueError):
        ml.SimpleImputer(strategy="mode").fit_transform(X)
    m = ml.SimpleImputer().fit(X)
    with pytest.raises(ValueError):
        m.transform(X[:, :2])
    with pytest.raises(NotFittedError):
        ml.SimpleImputer().transform(X)


def test_normalizer_and_polynomial_transform_refusals():
    X = _pos()
    with pytest.raises(ValueError):
        ml.Normalizer(norm="l3").fit(X)
    with pytest.raises(ValueError):
        ml.Normalizer().fit(X).transform(X[:, :2])
    with pytest.raises(NotFittedError):
        ml.Normalizer().transform(X)
    with pytest.raises(ValueError):
        ml.PolynomialFeatures(order="Z").fit(X)
    with pytest.raises(ValueError):
        ml.PolynomialFeatures().fit(X).transform(X[:, :2])
    with pytest.raises(NotFittedError):
        ml.PolynomialFeatures().transform(X)


def test_power_transformer_fit_transform_and_refusals():
    X = _pos()
    m = ml.PowerTransformer()
    Z = np.asarray(m.fit_transform(X))
    assert np.allclose(Z, np.asarray(m.transform(X)), rtol=1e-5, atol=1e-5)
    assert np.allclose(np.asarray(m.inverse_transform(Z)), X, rtol=1e-3, atol=1e-3)
    with pytest.raises(ValueError):
        ml.PowerTransformer(method="log").fit(X)
    with pytest.raises(ValueError):
        ml.PowerTransformer(method="log").fit_transform(X)
    with pytest.raises(ValueError):
        ml.PowerTransformer(method="box-cox").fit(X - 1.0)
    with pytest.raises(ValueError):
        m.transform(X[:, :2])
    with pytest.raises(ValueError):
        m.inverse_transform(X[:, :2])


def test_quantile_transformer_fit_transform_and_refusals():
    X = _pos(n=50)
    m = ml.QuantileTransformer(n_quantiles=20)
    Z = np.asarray(m.fit_transform(X))
    assert np.allclose(Z, np.asarray(m.transform(X)), rtol=1e-6, atol=1e-6)
    assert Z.min() >= 0.0 and Z.max() <= 1.0
    with pytest.raises(ValueError):
        ml.QuantileTransformer(output_distribution="beta").fit(X)
    with pytest.raises(ValueError):
        ml.QuantileTransformer(output_distribution="beta").fit_transform(X)
    with pytest.raises(ValueError):
        m.transform(X[:, :2])
    with pytest.raises(ValueError):
        m.inverse_transform(X[:, :2])


def test_spline_transformer_fit_transform_and_refusals():
    X = _pos(n=30, d=2)
    m = ml.SplineTransformer(n_knots=4, degree=2)
    Z = np.asarray(m.fit_transform(X))
    assert np.allclose(Z, np.asarray(m.transform(X)), rtol=1e-5, atol=1e-5)
    # B-spline bases sum to one inside the knot range (include_bias=True): an invariant, not a reference
    assert np.allclose(Z.reshape(len(X), 2, -1).sum(axis=2), 1.0, atol=1e-4, rtol=0)
    with pytest.raises(ValueError):
        ml.SplineTransformer(extrapolation="wrap").fit(X)
    with pytest.raises(ValueError):
        ml.SplineTransformer(extrapolation="wrap").fit_transform(X)
    e = ml.SplineTransformer(n_knots=4, degree=2, extrapolation="error").fit(X)
    with pytest.raises(ValueError):
        e.transform(X + 5.0)
    with pytest.raises(ValueError):
        e.transform(X[:, :1])


def test_variance_threshold_fit_transform_and_refusals():
    X = _pos()
    X[:, 1] = 0.5
    m = ml.VarianceThreshold()
    Z = np.asarray(m.fit_transform(X))
    assert Z.tobytes() == np.ascontiguousarray(X[:, [0, 2]]).tobytes()
    with pytest.raises(ValueError):
        ml.VarianceThreshold().fit(np.full((5, 3), 2.0, np.float32))
    with pytest.raises(ValueError):
        ml.VarianceThreshold().fit_transform(np.full((5, 3), 2.0, np.float32))
    with pytest.raises(ValueError):
        m.transform(X[:, :2])


def test_select_k_best_fit_transform_and_refusals():
    X, y = _xy(d=5)
    m = ml.SelectKBest(k=2)
    Z = np.asarray(m.fit_transform(X, y))
    keep = np.asarray(m.get_support(indices=True))
    assert Z.shape == (len(X), 2)
    assert Z.tobytes() == np.ascontiguousarray(X[:, keep]).tobytes()
    with pytest.raises(ValueError):
        ml.SelectKBest(k=9).fit(X, y)
    with pytest.raises(ValueError):
        ml.SelectKBest(k=9).fit_transform(X, y)


def test_rfe_fit_transform_keeps_its_support():
    X, y = _xy(d=6)
    m = ml.RFE(ml.LinearDiscriminantAnalysis(), n_features_to_select=3, step=1)
    Z = np.asarray(m.fit_transform(X, y))
    keep = np.asarray(m.get_support(indices=True))
    assert Z.shape == (len(X), 3) and keep.size == 3
    assert Z.tobytes() == np.ascontiguousarray(X[:, keep]).tobytes()
    with pytest.raises(ValueError):
        ml.RFE(ml.LinearDiscriminantAnalysis(), importance_getter=5).fit_transform(X, y)


def test_univariate_score_functions_refuse_mismatched_rows():
    X, y = _xy()
    yr = X[:, 0].astype(np.float32)
    with pytest.raises(ValueError):
        ml.f_classif(X, y[:-1])
    with pytest.raises(ValueError):
        ml.f_regression(X, yr[:-1])
    with pytest.raises(ValueError):
        ml.r_regression(X, yr[:-1])
    with pytest.raises(ValueError):
        ml.mutual_info_classif(X, y[:-1])
    with pytest.raises(ValueError):
        ml.mutual_info_regression(X, yr[:-1])


def test_mutual_info_refuses_neighbour_count():
    X, y = _xy()
    with pytest.raises(NotImplementedError):
        ml.mutual_info_classif(X, y, n_neighbors=0)
    with pytest.raises(NotImplementedError):
        ml.mutual_info_regression(X, X[:, 0].copy(), n_neighbors=40)


def test_encoder_and_imputer_fit_transform_equal_fit_then_transform():
    y = np.array([7, 3, 7, 5, 3])
    assert np.asarray(ml.LabelEncoder().fit_transform(y)).tolist() == [2, 0, 2, 1, 0]
    C = _cats()
    for make in (ml.OrdinalEncoder, lambda: ml.OneHotEncoder(sparse_output=False)):  # driver-loop: two encoders
        a = np.asarray(make().fit_transform(C))
        b = np.asarray(make().fit(C).transform(C))
        assert a.tobytes() == b.tobytes()
    X = _pos()
    X[::4, 1] = np.nan
    a = np.asarray(ml.SimpleImputer().fit_transform(X))
    assert a.tobytes() == np.asarray(ml.SimpleImputer().fit(X).transform(X)).tobytes()
    assert not np.isnan(a).any()


# ================================================================== old test_prep_public_coverage_p1

def test_maxabs_fit_transform_matches_reference():
    ref = _ref()
    X = np.asarray(ref["X"], dtype=np.float32)
    got = np.asarray(ml.MaxAbsScaler().fit_transform(X))
    assert np.allclose(got, np.asarray(ref["maxabs"]), rtol=1e-6, atol=0)
    assert got.tobytes() == np.asarray(ml.MaxAbsScaler().fit(X).transform(X)).tobytes()


@pytest.mark.parametrize("which", ["1d", "unknown-keyword", "strings"])
def test_maxabs_fit_transform_refuses_bad_input(which):
    X = _p1()[0]
    if which == "1d":
        with pytest.raises(ValueError):
            ml.MaxAbsScaler().fit_transform(X[:, 0])
    elif which == "unknown-keyword":
        with pytest.raises(TypeError):
            ml.MaxAbsScaler().fit_transform(X, unknown=1)
    else:
        with pytest.raises(TypeError):
            ml.MaxAbsScaler().fit_transform([["a", "b"]])


def test_binarizer_transform_thresholds():
    ref = _ref()
    X = np.asarray(ref["X"], dtype=np.float32)
    got = np.asarray(ml.Binarizer(threshold=0.5).fit(X).transform(X))
    assert got.astype(np.float64).tolist() == ref["binarized"]


def test_binarizer_transform_refusals():
    X = _p1()[0]
    with pytest.raises(NotFittedError):
        ml.Binarizer().transform(X)
    fitted = ml.Binarizer().fit(X)
    with pytest.raises(ValueError, match="features"):
        fitted.transform(X[:, :2])
    with pytest.raises(ValueError):
        fitted.transform(X[:, 0])


def test_categorical_nb_partial_fit_matches_fit():
    _, Y, X_CAT, _ = _p1()
    whole = ml.CategoricalNB().fit(X_CAT, Y)
    parts = ml.CategoricalNB().partial_fit(X_CAT[:15], Y[:15], classes=[0, 1])
    parts.partial_fit(X_CAT[15:], Y[15:])
    assert np.asarray(parts.predict(X_CAT)).tobytes() == np.asarray(whole.predict(X_CAT)).tobytes()
    assert np.allclose(np.asarray(parts.predict_proba(X_CAT)), np.asarray(whole.predict_proba(X_CAT)),
                       rtol=1e-5, atol=1e-6)


def test_categorical_nb_partial_fit_refusals():
    _, Y, X_CAT, _ = _p1()
    with pytest.raises(ValueError, match="classes"):
        ml.CategoricalNB().partial_fit(X_CAT, Y)
    with pytest.raises(ValueError, match="Negative"):
        ml.CategoricalNB().partial_fit(-X_CAT - 1, Y, classes=[0, 1])
    started = ml.CategoricalNB().partial_fit(X_CAT, Y, classes=[0, 1])
    with pytest.raises(ValueError, match="initial classes"):
        started.partial_fit(X_CAT, Y + 5)
    with pytest.raises(ValueError, match="features"):
        started.partial_fit(X_CAT[:, :2], Y)


def test_gaussian_nb_fit_learns_class_means():
    ref = _ref()
    X = np.asarray(ref["X"], dtype=np.float32)
    Y = np.asarray(ref["Y"], dtype=np.int32)
    model = ml.GaussianNB().fit(X, Y)
    assert np.allclose(np.asarray(model.theta_), np.asarray(ref["gnb_theta"]), rtol=1e-4, atol=1e-5)
    assert np.asarray(model.classes_).tolist() == [0, 1]


@pytest.mark.parametrize("which", ["short-y", "nan", "negative-weight", "priors-sum"])
def test_gaussian_nb_fit_refusals(which):
    X, Y, _, _ = _p1()
    with pytest.raises(ValueError):
        if which == "short-y":
            ml.GaussianNB().fit(X, Y[:-1])
        elif which == "nan":
            ml.GaussianNB().fit(np.where(X > 1, np.nan, X), Y)
        elif which == "negative-weight":
            ml.GaussianNB().fit(X, Y, sample_weight=-np.ones(30, np.float32))
        else:
            ml.GaussianNB(priors=[0.9, 0.9]).fit(X, Y)


def test_gaussian_nb_partial_fit_matches_fit():
    X, Y, _, _ = _p1()
    whole = ml.GaussianNB().fit(X, Y)
    parts = ml.GaussianNB().partial_fit(X[:15], Y[:15], classes=[0, 1]).partial_fit(X[15:], Y[15:])
    assert np.allclose(np.asarray(parts.theta_), np.asarray(whole.theta_), rtol=1e-4, atol=1e-5)
    assert np.allclose(np.asarray(parts.var_), np.asarray(whole.var_), rtol=1e-3, atol=1e-5)


def test_gaussian_nb_partial_fit_refusals():
    X, Y, _, _ = _p1()
    with pytest.raises(ValueError, match="classes"):
        ml.GaussianNB().partial_fit(X, Y)
    started = ml.GaussianNB().partial_fit(X, Y, classes=[0, 1])
    with pytest.raises(ValueError, match="features"):
        started.partial_fit(X[:, :2], Y)
    with pytest.raises(ValueError, match="initial classes"):
        started.partial_fit(X, Y + 5)


def test_iterative_imputer_fit_transform_fills_gaps():
    X, _, _, X_GAPS = _p1()
    filled = np.asarray(ml.IterativeImputer(random_state=0).fit(X_GAPS).transform(X_GAPS))
    assert filled.shape == X.shape and np.isfinite(filled).all()
    seen = ~np.isnan(X_GAPS)
    assert filled[seen].tobytes() == X_GAPS[seen].tobytes()
    once = np.asarray(ml.IterativeImputer(random_state=0).fit_transform(X_GAPS))
    assert np.allclose(once, filled, rtol=1e-5, atol=1e-6)


def test_iterative_imputer_refusals():
    _, _, _, X_GAPS = _p1()
    with pytest.raises(NotFittedError):
        ml.IterativeImputer().transform(X_GAPS)
    fitted = ml.IterativeImputer(random_state=0).fit(X_GAPS)
    with pytest.raises(ValueError, match="features"):
        fitted.transform(X_GAPS[:, :2])
    with pytest.raises(ValueError):
        ml.IterativeImputer().fit(X_GAPS[:, 0])
    with pytest.raises(ValueError, match="strategy"):
        ml.IterativeImputer(initial_strategy="nope").fit(X_GAPS)
    with pytest.raises(ValueError, match="strategy"):
        ml.IterativeImputer(initial_strategy="nope").fit_transform(X_GAPS)


def test_kbins_fit_transform_inverse_match_reference():
    ref = _ref()
    X = np.asarray(ref["X"], dtype=np.float32)
    kw = dict(n_bins=3, encode="ordinal", strategy="uniform")
    ours = ml.KBinsDiscretizer(**kw).fit(X)
    assert len(ours.bin_edges_) == len(ref["kbins_edges"])
    for a, b in zip(ours.bin_edges_, ref["kbins_edges"]):  # driver-loop: one edge list per feature
        assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)
    codes = np.asarray(ours.transform(X))
    assert codes.astype(np.float64).tolist() == ref["kbins_codes"]
    assert np.asarray(ml.KBinsDiscretizer(**kw).fit_transform(X)).tobytes() == codes.tobytes()
    assert np.allclose(np.asarray(ours.inverse_transform(codes)), np.asarray(ref["kbins_inverse"]),
                       rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kw", [dict(n_bins=1), dict(strategy="nope"), dict(encode="nope")],
                         ids=["one-bin", "strategy", "encode"])
def test_kbins_fit_and_fit_transform_refuse_bad_options(kw):
    X = _p1()[0]
    with pytest.raises(ValueError):
        ml.KBinsDiscretizer(**kw).fit(X)
    with pytest.raises(ValueError):
        ml.KBinsDiscretizer(**kw).fit_transform(X)


def test_kbins_transform_and_inverse_refusals():
    X = _p1()[0]
    with pytest.raises(ValueError, match="NaN"):
        ml.KBinsDiscretizer().fit(np.where(X > 1, np.nan, X))
    with pytest.raises(NotFittedError):
        ml.KBinsDiscretizer().transform(X)
    with pytest.raises(NotFittedError):
        ml.KBinsDiscretizer().inverse_transform(X)
    fitted = ml.KBinsDiscretizer(n_bins=3, encode="ordinal").fit(X)
    with pytest.raises(ValueError, match="features"):
        fitted.transform(X[:, :2])
    with pytest.raises(ValueError, match="features"):
        fitted.inverse_transform(np.asarray(fitted.transform(X))[:, :2])
    with pytest.raises(ValueError, match="no bin"):
        fitted.inverse_transform(np.full_like(X, 7))


def test_minmax_inverse_transform_round_trips():
    X = _p1()[0]
    scaler = pp.MinMaxScaler().fit(X)
    assert np.allclose(np.asarray(scaler.inverse_transform(scaler.transform(X))), X, rtol=1e-5, atol=1e-6)


def test_minmax_inverse_transform_refusals():
    X = _p1()[0]
    with pytest.raises(NotFittedError):
        pp.MinMaxScaler().inverse_transform(X)
    fitted = pp.MinMaxScaler().fit(X)
    with pytest.raises(ValueError, match="feature count"):
        fitted.inverse_transform(X[:, :2])
    # float64 is converted to float32 once: the float32 result's bits
    assert np.asarray(fitted.inverse_transform(X.astype(np.float64))).tobytes() == \
        np.asarray(fitted.inverse_transform(X)).tobytes()


@pytest.mark.parametrize("name", ["MinMaxScaler", "StandardScaler"])
def test_scaler_load_round_trips(name, tmp_path):
    X = _p1()[0]
    scaler = getattr(pp, name)
    path = tmp_path / "scaler.model"
    fitted = scaler().fit(X)
    fitted.save(path)
    loaded = scaler.load(path)
    assert np.asarray(loaded.transform(X)).tobytes() == np.asarray(fitted.transform(X)).tobytes()


@pytest.mark.parametrize("name,other", [("MinMaxScaler", "StandardScaler"), ("StandardScaler", "MinMaxScaler")])
def test_scaler_load_refusals(name, other, tmp_path):
    X = _p1()[0]
    scaler = getattr(pp, name)
    with pytest.raises(FileNotFoundError):
        scaler.load(tmp_path / "missing.npz")
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not an npz")
    with pytest.raises(ValueError):
        scaler.load(junk)
    wrong_fields = tmp_path / "fields.npz"
    np.savez(wrong_fields, foo=np.zeros(3))
    with pytest.raises(ValueError, match="field"):
        scaler.load(wrong_fields)
    other_kind = tmp_path / "other.npz"
    getattr(pp, other)().fit(X).save(other_kind)
    with pytest.raises(ValueError):
        scaler.load(other_kind)


@pytest.mark.parametrize("which,match", [
    ("MaxAbsScaler-inf", "infinity"), ("MaxAbsScaler-neg-inf", "infinity"), ("IterativeImputer-inf", "infinity"),
    ("IterativeImputer-max_iter", "max_iter"), ("GaussianNB-var_smoothing", "var_smoothing"),
])
def test_sklearn_parameter_and_infinity_refusals(which, match):
    X, Y, _, X_GAPS = _p1()
    X_INF = X.copy()
    X_INF[3, 2] = np.inf
    with pytest.raises(ValueError, match=match):
        if which == "MaxAbsScaler-inf":
            ml.MaxAbsScaler().fit_transform(X_INF)
        elif which == "MaxAbsScaler-neg-inf":
            ml.MaxAbsScaler().fit(-X_INF)
        elif which == "IterativeImputer-inf":
            ml.IterativeImputer().fit(np.where(np.isnan(X_GAPS), np.nan, X_INF))
        elif which == "IterativeImputer-max_iter":
            ml.IterativeImputer(max_iter=-1).fit(X_GAPS)
        else:
            ml.GaussianNB(var_smoothing=-1.0).fit(X, Y)


def test_maxabs_nan_still_allowed():
    X_GAPS = _p1()[3]
    got = np.asarray(ml.MaxAbsScaler().fit_transform(X_GAPS))
    assert np.isnan(got[::4, 1]).all()


# ================================================================== old test_prep_support_provider_boundary (public part)

@pytest.mark.parametrize("name", ["VarianceThreshold", "SelectKBest"])
def test_public_names_are_the_feature_selection_classes(name):
    assert getattr(ml, name) is getattr(ml.feature_selection, name)


def _support_fitted(name):
    X = _pos(n=12, d=3)
    X[:, 1] = 0.5  # the one constant column: VarianceThreshold drops it, SelectKBest(k=2) scores it NaN/zero
    y = np.arange(12) % 2
    if name == "VarianceThreshold":
        return ml.VarianceThreshold().fit(X)
    return ml.SelectKBest(k=2).fit(X, y)


def test_get_support_mask_indices_and_ownership():
    m = _support_fitted("VarianceThreshold")
    mask = m.get_support()
    assert [bool(v) for v in mask] == [True, False, True]
    assert [int(v) for v in m.get_support(indices=True)] == [0, 2]
    mask[0] = False  # the caller's copy: the model's support is unchanged
    assert [bool(v) for v in m.get_support()] == [True, False, True]


@pytest.mark.parametrize("name", ["VarianceThreshold", "SelectKBest"])
def test_get_support_unfitted_is_refused(name):
    with pytest.raises(Exception, match="not fitted"):
        getattr(ml, name)().get_support()


@pytest.mark.parametrize("name", ["VarianceThreshold", "SelectKBest"])
def test_get_support_refuses_a_protocol_indices_without_calling_it(name):
    calls = []

    class Hook:
        def __bool__(self):
            calls.append("bool")
            return True

        def __iter__(self):
            calls.append("iter")
            return iter([True, False, True])

    m = _support_fitted(name)
    with pytest.raises(TypeError):
        m.get_support(indices=Hook())
    assert calls == []


# ================================================================== old test_x_prep_twice

def _prep_pass():
    rng = np.random.default_rng(7)
    X = np.ascontiguousarray(rng.normal(size=(120, 4)), dtype=np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64) + (X[:, 2] > 0.5)
    C = np.floor(np.abs(X) * 2).astype(np.float32)
    Xn = X.copy()
    Xn[::9, 1] = np.nan
    out = [
        ml.RobustScaler().fit(X).transform(X),
        ml.MaxAbsScaler().fit(X).transform(X),
        ml.QuantileTransformer(n_quantiles=50).fit(X).transform(X),
        ml.PowerTransformer().fit(X).transform(X),
        ml.OneHotEncoder().fit(C).transform(C),
        ml.OrdinalEncoder().fit(C).transform(C),
        ml.TargetEncoder(random_state=0).fit_transform(C, y),
        ml.SimpleImputer().fit(Xn).transform(Xn),
        ml.IterativeImputer(max_iter=3, random_state=0).fit(Xn).transform(Xn),
        ml.KBinsDiscretizer(n_bins=4, encode="ordinal").fit(X).transform(X),
        ml.SplineTransformer().fit(X).transform(X),
        ml.PolynomialFeatures(2).fit(X).transform(X),
    ]
    g = ml.GaussianNB().fit(X, y)
    out += [g.predict_proba(X), g.predict(X)]
    out.append(ml.MultinomialNB().fit(C, y).predict_proba(C))
    out.append(ml.CategoricalNB().fit(C, y).predict_proba(C))
    out.append(ml.LinearDiscriminantAnalysis().fit(X, y).predict_proba(X))
    out.append(ml.QuadraticDiscriminantAnalysis().fit(X, y).predict_proba(X))
    out.append(ml.SelectKBest(k=2).fit(X, y).scores_)
    out.append(ml.mutual_info_classif(X, y, random_state=0))
    return [np.asarray(v).tobytes() for v in out]


def test_prep_estimators_many_times_twice_in_one_process():
    first = _prep_pass()
    second = _prep_pass()
    assert len(first) == len(second) == 20
    for i, (u, v) in enumerate(zip(first, second)):  # driver-loop: over the pass's twenty outputs
        assert u == v, "output %d of the second pass differs from the first" % i
