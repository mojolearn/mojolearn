# SPDX-License-Identifier: Apache-2.0
"""`get_feature_names_out` of the transformers (bindings/feature_names_pack.mojo,
bindings/mojolearn/_feature_names.py; lane set-output-names-1): the names of each
rule, the `input_features` checks and errors, NotFittedError before fit, and the
`set_output` table that carries them.

The expected names are scikit-learn's documented names for these fixed inputs,
written out; nothing is computed with NumPy or scikit-learn here.
"""
import numpy as np
import pytest

import mojolearn as ml
from mojolearn.exceptions import NotFittedError


def _x(rows=24, cols=3, seed=3):
    return (np.abs(np.random.default_rng(seed).normal(size=(rows, cols))) + 0.25).astype(np.float32)


def _names(model, *args):
    out = model.get_feature_names_out(*args)
    assert all(type(name) is str for name in out)
    return list(out)


#: One fitted transformer per names rule, with its width on `_x()`.
MAKERS = {
    "StandardScaler": lambda x: ml.StandardScaler().fit(x),
    "MinMaxScaler": lambda x: ml.MinMaxScaler().fit(x),
    "MaxAbsScaler": lambda x: ml.MaxAbsScaler().fit(x),
    "RobustScaler": lambda x: ml.RobustScaler().fit(x),
    "Normalizer": lambda x: ml.Normalizer().fit(x),
    "Binarizer": lambda x: ml.Binarizer().fit(x),
    "QuantileTransformer": lambda x: ml.QuantileTransformer(n_quantiles=10).fit(x),
    "PowerTransformer": lambda x: ml.PowerTransformer().fit(x),
    "PCA": lambda x: ml.PCA(n_components=2).fit(x),
    "TruncatedSVD": lambda x: ml.TruncatedSVD(n_components=2).fit(x),
    "IncrementalPCA": lambda x: ml.IncrementalPCA(n_components=2).fit(x),
    "NMF": lambda x: ml.NMF(n_components=2, random_state=0, max_iter=50).fit(x),
    "FactorAnalysis": lambda x: ml.FactorAnalysis(n_components=2).fit(x),
    "GaussianRandomProjection": lambda x: ml.GaussianRandomProjection(n_components=2, random_state=0).fit(x),
    "Nystroem": lambda x: ml.Nystroem(n_components=5, random_state=0).fit(x),
    "RBFSampler": lambda x: ml.RBFSampler(n_components=5, random_state=0).fit(x),
    "KMeans": lambda x: ml.KMeans(n_clusters=3, n_init=1, random_state=0).fit(x),
    "Isomap": lambda x: ml.Isomap(n_neighbors=5, n_components=2).fit(x),
    "VarianceThreshold": lambda x: ml.VarianceThreshold().fit(x),
    "PolynomialFeatures": lambda x: ml.PolynomialFeatures(degree=2).fit(x),
    "SplineTransformer": lambda x: ml.SplineTransformer(n_knots=3, degree=2).fit(x),
    "KBinsDiscretizer": lambda x: ml.KBinsDiscretizer(n_bins=3, strategy="uniform").fit(x),
    "SimpleImputer": lambda x: ml.SimpleImputer().fit(x),
    "RandomTreesEmbedding": lambda x: ml.RandomTreesEmbedding(n_estimators=3, max_depth=2, random_state=0).fit(x),
}


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_one_name_per_output_column(name):
    x = _x()
    model = MAKERS[name](x)
    names = model.get_feature_names_out()
    assert type(names) is np.ndarray and names.dtype == object
    assert len(names) == np.asarray(model.transform(x)).shape[1]
    assert len(set(names)) == len(names)


def test_one_to_one_names_are_the_inputs():
    x = _x()
    assert _names(ml.StandardScaler().fit(x)) == ["x0", "x1", "x2"]
    assert _names(ml.StandardScaler().fit(x), ["a", "b", "c"]) == ["a", "b", "c"]


def test_a_named_table_gives_its_column_names():
    pd = pytest.importorskip("pandas")
    x = _x()
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    model = ml.Binarizer().fit(frame)
    assert list(model.feature_names_in_) == ["a", "b", "c"]
    assert _names(model) == ["a", "b", "c"]
    with pytest.raises(ValueError, match="input_features is not equal to feature_names_in_"):
        model.get_feature_names_out(["a", "b", "z"])


def test_input_features_of_the_wrong_length_are_refused():
    x = _x()
    with pytest.raises(ValueError, match=r"input_features should have length equal to number of features \(3\), got 2"):
        ml.StandardScaler().fit(x).get_feature_names_out(["a", "b"])
    with pytest.raises(ValueError, match="got 4"):
        ml.PCA(n_components=2).fit(x).get_feature_names_out(["a", "b", "c", "d"])
    with pytest.raises(TypeError):
        ml.StandardScaler().fit(x).get_feature_names_out("abc")


@pytest.mark.parametrize("model", [ml.StandardScaler(), ml.PCA(n_components=2), ml.PolynomialFeatures(),
                                   ml.OneHotEncoder(), ml.VarianceThreshold(), ml.SimpleImputer()])
def test_not_fitted_is_refused(model):
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()


def test_class_prefixed_names():
    x = _x()
    assert _names(ml.PCA(n_components=2).fit(x)) == ["pca0", "pca1"]
    assert _names(ml.KMeans(n_clusters=3, n_init=1, random_state=0).fit(x)) == ["kmeans0", "kmeans1", "kmeans2"]
    assert _names(ml.TruncatedSVD(n_components=2).fit(x)) == ["truncatedsvd0", "truncatedsvd1"]
    assert _names(ml.RBFSampler(n_components=3, random_state=0).fit(x)) == ["rbfsampler0", "rbfsampler1", "rbfsampler2"]
    # input_features is checked, then not used (scikit-learn's ClassNamePrefixFeaturesOutMixin).
    assert _names(ml.PCA(n_components=2).fit(x), ["a", "b", "c"]) == ["pca0", "pca1"]


def test_isotonic_regression_has_one_name():
    t = np.arange(8, dtype=np.float32)
    model = ml.IsotonicRegression().fit(t, t[::-1].copy())
    assert _names(model) == ["isotonicregression0"]


def test_selected_names():
    x = _x()
    x[:, 1] = 1.0  # a constant column: VarianceThreshold drops it
    assert _names(ml.VarianceThreshold().fit(x)) == ["x0", "x2"]
    assert _names(ml.VarianceThreshold().fit(x), ["a", "b", "c"]) == ["a", "c"]


def test_polynomial_power_names():
    x = _x(cols=2)
    assert _names(ml.PolynomialFeatures(degree=2).fit(x)) == ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    assert _names(ml.PolynomialFeatures(degree=2, include_bias=False, interaction_only=True).fit(x),
                  ["a", "b"]) == ["a", "b", "a b"]


def test_one_hot_names():
    x = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [0.5, 0.0]], dtype=np.float32)
    assert _names(ml.OneHotEncoder().fit(x)) == ["x0_0.0", "x0_0.5", "x0_1.0", "x0_2.0", "x1_0.0", "x1_1.0"]
    assert _names(ml.OneHotEncoder(drop="first").fit(x), ["a", "b"]) == ["a_0.5", "a_1.0", "a_2.0", "b_1.0"]
    rare = np.array([[0.0], [0.0], [0.0], [1.0], [2.0], [0.0]], dtype=np.float32)
    assert _names(ml.OneHotEncoder(min_frequency=2).fit(rare)) == ["x0_0.0", "x0_infrequent_sklearn"]


def test_binned_and_spline_names():
    x = _x(cols=2)
    assert _names(ml.KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform").fit(x)) == ["x0", "x1"]
    assert _names(ml.KBinsDiscretizer(n_bins=2, strategy="uniform").fit(x)) == ["x0_0.0", "x0_1.0", "x1_0.0", "x1_1.0"]
    # n_knots + degree - 1 splines per feature
    assert _names(ml.SplineTransformer(n_knots=3, degree=2).fit(x)) == [
        "x0_sp_0", "x0_sp_1", "x0_sp_2", "x0_sp_3", "x1_sp_0", "x1_sp_1", "x1_sp_2", "x1_sp_3"]


def test_imputer_names_drop_empty_columns_and_add_indicators():
    x = _x()
    x[:, 1] = np.nan
    x[0, 2] = np.nan
    assert _names(ml.SimpleImputer().fit(x)) == ["x0", "x2"]
    assert _names(ml.SimpleImputer(add_indicator=True).fit(x)) == [
        "x0", "x2", "missingindicator_x1", "missingindicator_x2"]
    assert _names(ml.SimpleImputer(keep_empty_features=True).fit(x)) == ["x0", "x1", "x2"]


def test_target_encoder_names_per_class():
    x = np.array([[0.0], [1.0], [0.0], [1.0], [2.0], [2.0]] * 4, dtype=np.float32)
    binary = np.array([0, 1] * 12, dtype=np.int64)
    assert _names(ml.TargetEncoder().fit(x, binary)) == ["x0"]
    three = np.array([0, 1, 2] * 8, dtype=np.int64)
    assert _names(ml.TargetEncoder().fit(x, three)) == ["x0_0", "x0_1", "x0_2"]


def test_ensemble_names():
    x = _x()
    y = x[:, 0] * 2.0
    model = ml.VotingRegressor([("a", ml.Ridge()), ("b", ml.LinearRegression())]).fit(x, y)
    assert _names(model) == ["votingregressor_a", "votingregressor_b"]
    assert len(model.get_feature_names_out()) == np.asarray(model.transform(x)).shape[1]


def test_trees_embedding_names():
    x = _x()
    model = ml.RandomTreesEmbedding(n_estimators=2, max_depth=1, random_state=0).fit(x)
    # one stump per tree: its two leaves are nodes 1 and 2
    assert _names(model) == ["randomtreesembedding_0_1", "randomtreesembedding_0_2",
                             "randomtreesembedding_1_1", "randomtreesembedding_1_2"]


@pytest.mark.parametrize("name", ["StandardScaler", "PCA", "PolynomialFeatures", "KBinsDiscretizer", "SimpleImputer",
                                  "VarianceThreshold", "KMeans"])
def test_set_output_tables_are_named_by_the_rule(name):
    pd = pytest.importorskip("pandas")
    x = _x()
    model = MAKERS[name](x)
    plain = model.transform(x)
    # "default" restores the estimator's own array type (mojolearn's Array
    # for most, NUMPY_FREE_CONTRACT.md), whatever it is, never a table.
    plain_type = type(plain)
    expected = np.asarray(plain)
    assert model.set_output(transform="pandas") is model
    out = model.transform(x)
    assert type(out) is pd.DataFrame
    assert list(out.columns) == list(model.get_feature_names_out())
    assert np.ascontiguousarray(out.to_numpy(dtype=expected.dtype)).tobytes() == np.ascontiguousarray(expected).tobytes()
    model.set_output(transform="default")
    assert type(model.transform(x)) is plain_type and plain_type is not pd.DataFrame


def test_a_transformer_that_never_asks_holds_nothing_new():
    # The names rule is a class attribute: fit and transform leave nothing new in the instance.
    x = _x()
    model = ml.StandardScaler().fit(x)
    model.transform(x)
    held = vars(model)
    for key in ("get_feature_names_out", "set_output", "transform", "fit_transform", "_sklearn_output_config"):
        assert key not in held
    assert "get_feature_names_out" in vars(ml.StandardScaler) and "set_output" in vars(ml.StandardScaler)
