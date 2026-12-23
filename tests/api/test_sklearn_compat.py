# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scikit-learn interoperability of every public mojolearn estimator.

Swapping `sklearn` for `mojolearn` in an import must keep working with
scikit-learn's own tools: `clone`, `Pipeline`, `GridSearchCV`,
`cross_val_score`, `is_classifier` / `is_regressor` and `check_estimator`.

Two parts:

1. STRUCTURAL (always runs, no binding needed, nothing is fitted): every
   public class with `fit` has `get_params` / `set_params` naming exactly its
   constructor parameters, clones, answers scikit-learn's tag protocol with
   the same estimator type as the scikit-learn class of the same name, sits
   in the module scikit-learn keeps it in, and builds inside a `Pipeline` and
   a `GridSearchCV`.
2. FITTING (opt-in, `MOJOLEARN_RUN_SKLEARN_CHECKS=1`, needs a device or CPU
   training binding): a `GridSearchCV` over a `Pipeline` and scikit-learn's
   `cross_val_score` actually run. scikit-learn's `parametrize_with_checks`
   over every twin runs in tests/api/test_sklearn_estimator_checks.py, with
   the instances (`_make`) and the expected-failure lists defined here.

Moved from the old package's tests (bindings/mojolearn/tests/test_sklearn_compat.py, last held at 838ad63a2e) onto the
shipped adapter over the C library (`mojolearn_capi`, imported as `mojolearn`) by lane old-python-core r3: the same
lists, instances and assertions. The old NumericModeMixin is gone (`numeric_mode` is in every generated signature),
the old module LAYOUT is the generated manifest's MODULES, and the old _NAMED_TRANSFORMERS list is every public class
with `set_output`.
"""

import importlib
import inspect
import os

import pytest

mojolearn = pytest.importorskip("mojolearn_capi")
from mojolearn_capi import _generated_estimators  # noqa: E402

#: scikit-learn's module layout as the generated manifest states it (module -> class names)
LAYOUT = {module: tuple(names) for module, names in getattr(_generated_estimators, "MODULES", {}).items()}

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
from sklearn.base import clone, is_classifier, is_regressor  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.utils import all_estimators, get_tags  # noqa: E402

RUN_FITS = os.environ.get("MOJOLEARN_RUN_SKLEARN_CHECKS") == "1"
FIT_REASON = ("fits on a device (or CPU training) binding: set MOJOLEARN_RUN_SKLEARN_CHECKS=1 "
              "on a machine that has one")

#: Public classes with `fit` that are not scikit-learn estimators and so have
#: no `get_params`.
NOT_SKLEARN_STYLE = {
    # torch-style layers and the CNN built from them (forward/backward
    # modules; not in the public docs, docs-site/api_exclude.txt)
    "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "AvgPool1d", "AvgPool2d", "BasicBlock", "BatchNorm1d",
    "BatchNorm2d", "CNNClassifier", "Conv1d", "Conv2d", "Dropout2d", "MaxPool1d", "MaxPool2d",
    # statsmodels-style: the series is a constructor argument, as in statsmodels
    "ExponentialSmoothing",
    # a model assembled layer by layer (add/compile/fit; docs-site/api_exclude.txt)
    "Sequential",
    # smoke2-pharm, 2026-11-30: classes whose API is their reference library's, not scikit-learn's (a fit that is not
    # fit(X, y), no clone or set_params there): lifelines' fitters (survival-1 4597067474, survival-2 9cae586611:
    # fit(durations, event_observed) and fit(X, durations, ...)), NONMEM's and nlmixr2's population model (nlme-1
    # 48f71976ff: fit(ID, TIME, DV, ...), from_nmtran / to_nmtran) and scvi-tools' model (38e42fb4cd: get_state /
    # save / load in place of get_params)
    "CoxPHFitter", "KaplanMeierFitter", "NonlinearMixedEffects", "SCVI",
}

#: Public names left out of the docs as unverified (docs-site/api_exclude.txt).
UNVERIFIED = {"ExperimentalTwoLevelFeatureFreq", "OrderedRMSE"}

#: Estimators without a default `score`: scikit-learn's MultiOutputClassifier
#: scores subset accuracy over 2-D labels, which the metrics binding does not
#: compute (multilabel targets are refused by name), so pass `scoring=`.
NO_DEFAULT_SCORE = {"MultiOutputClassifier"}

#: The modules scikit-learn has that are new files here (re-exports).
NEW_MODULES = {
    "calibration": ("CalibratedClassifierCV",),
    "covariance": ("EllipticEnvelope", "MinCovDet"),
    "cross_decomposition": ("CCA", "PLSCanonical", "PLSRegression", "PLSSVD"),
    "discriminant_analysis": ("LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis"),
    "dummy": ("DummyClassifier", "DummyRegressor"),
    "feature_selection": ("RFE", "SelectKBest", "VarianceThreshold", "chi2", "f_classif", "f_regression",
                          "mutual_info_classif", "mutual_info_regression", "r_regression"),
    "gaussian_process": ("GaussianProcessClassifier", "GaussianProcessRegressor", "ConstantKernel", "Matern",
                         "RBF", "WhiteKernel"),
    "impute": ("IterativeImputer", "KNNImputer", "SimpleImputer"),
    "isotonic": ("IsotonicRegression",),
    "kernel_approximation": ("AdditiveChi2Sampler", "Nystroem", "PolynomialCountSketch", "RBFSampler",
                             "SkewedChi2Sampler"),
    "kernel_ridge": ("KernelRidge",),
    "multiclass": ("OneVsRestClassifier",),
    "multioutput": ("MultiOutputClassifier", "MultiOutputRegressor"),
    "naive_bayes": ("BernoulliNB", "CategoricalNB", "ComplementNB", "GaussianNB", "MultinomialNB"),
    "random_projection": ("GaussianRandomProjection", "SparseRandomProjection"),
    "semi_supervised": ("LabelPropagation", "LabelSpreading"),
    "tree": ("DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor"),
}


def _factories():
    """Constructors for the classes whose `__init__` has required arguments."""
    ml = mojolearn
    rng = np.random.default_rng(0)
    # scikit-learn's SparseCoder check dictionary: 5 atoms over 3 features
    sparse_dictionary = rng.normal(size=(5, 3)).astype(np.float32)
    series = rng.random(42, dtype=np.float32)
    series2d = rng.random((42, 2), dtype=np.float32)
    # The meta-estimators and the classes whose defaults need more rows or
    # features than the checks' small data take scikit-learn's own test
    # parameters (sklearn/utils/_test_common/instance_generator.py,
    # INIT_PARAMS): the same instances scikit-learn checks itself with.
    def trees(cls):
        return [("est1", cls(max_depth=3, random_state=0)), ("est2", cls(max_depth=3, random_state=1))]
    return {
        "MultiOutputClassifier": lambda: ml.MultiOutputClassifier(ml.LogisticRegression(C=1)),
        "MultiOutputRegressor": lambda: ml.MultiOutputRegressor(ml.Ridge()),
        "OneVsRestClassifier": lambda: ml.OneVsRestClassifier(ml.LogisticRegression(C=1)),
        "RFE": lambda: ml.RFE(ml.LogisticRegression(C=1)),
        "CalibratedClassifierCV": lambda: ml.CalibratedClassifierCV(ml.LogisticRegression(C=1), cv=3),
        "SparseCoder": lambda: ml.SparseCoder(sparse_dictionary, transform_n_nonzero_coefs=2),
        "StackingClassifier": lambda: ml.StackingClassifier(trees(ml.DecisionTreeClassifier), cv=3),
        "StackingRegressor": lambda: ml.StackingRegressor(trees(ml.DecisionTreeRegressor), cv=3),
        "VotingClassifier": lambda: ml.VotingClassifier(trees(ml.DecisionTreeClassifier)),
        "VotingRegressor": lambda: ml.VotingRegressor(trees(ml.DecisionTreeRegressor)),
        "CCA": lambda: ml.CCA(n_components=1, max_iter=5),
        "PLSCanonical": lambda: ml.PLSCanonical(n_components=1, max_iter=5),
        "PLSRegression": lambda: ml.PLSRegression(n_components=1, max_iter=5),
        "PLSSVD": lambda: ml.PLSSVD(n_components=1),
        "MiniBatchNMF": lambda: ml.MiniBatchNMF(batch_size=20, fresh_restarts=True),
        "BernoulliRBM": lambda: ml.BernoulliRBM(n_iter=5, batch_size=10),
        "GaussianRandomProjection": lambda: ml.GaussianRandomProjection(n_components=2),
        "SparseRandomProjection": lambda: ml.SparseRandomProjection(n_components=2),
        "SelectKBest": lambda: ml.SelectKBest(k=1),
        "TSNE": lambda: ml.TSNE(perplexity=2),
        "TruncatedSVD": lambda: ml.TruncatedSVD(n_components=1, n_iter=5),
        "MeanShift": lambda: ml.MeanShift(bandwidth=1.0, max_iter=5),
        "HuberRegressor": lambda: ml.HuberRegressor(max_iter=5),
        # scikit-learn's INIT_PARAMS for both: five coordinate-descent passes
        # per alpha, so a weight-w row and w repeated rows run the same
        # passes (with the default tol=1e-4 stop, float32 rounding can end
        # one fit a pass before the other: LassoCV predict gap 1.4e-2)
        "LassoCV": lambda: ml.LassoCV(max_iter=5, cv=3),
        "ElasticNetCV": lambda: ml.ElasticNetCV(max_iter=5, cv=3),
        "HDBSCAN": lambda: ml.HDBSCAN(min_samples=1),
        # scikit-learn's own suite checks these with n_estimators=5 (its INIT_PARAMS); our default is
        # CatBoost's 1000 rounds by design (Andrew, 2026-10-15), which only makes every check slower.
        "GradientBoostingClassifier": lambda: ml.GradientBoostingClassifier(n_estimators=5),
        "GradientBoostingRegressor": lambda: ml.GradientBoostingRegressor(n_estimators=5),
        # scikit-learn's own test settings for these two (its
        # _test_common/instance_generator.py INIT_PARAMS): with the default
        # 'omp' transform, or NMF's default 200 iterations, fit_transform and
        # transform answer differently by design and its
        # check_transformer_general fails for scikit-learn too.
        "DictionaryLearning": lambda: ml.DictionaryLearning(max_iter=20, transform_algorithm="lasso_lars"),
        "NMF": lambda: ml.NMF(max_iter=500),
        # statsmodels-style: the series is the first constructor argument
        "AutoARIMA": lambda: ml.AutoARIMA(series),
        "STL": lambda: ml.STL(series, period=7),
        "VAR": lambda: ml.VAR(series2d),
        "IVFIndex": lambda: ml.IVFIndex(n_lists=4, n_probes=2),
        "IVFPQIndex": lambda: ml.IVFPQIndex(n_lists=4, n_probes=2),
        "IVFSQIndex": lambda: ml.IVFSQIndex(n_lists=4, n_probes=2),
        "IVFRaBitQIndex": lambda: ml.IVFRaBitQIndex(n_lists=4, n_probes=2),
    }


def _public_fit_classes():
    out = {}
    for name in mojolearn.__all__:
        try:
            obj = getattr(mojolearn, name)
        except (ImportError, OSError, AttributeError):
            continue  # an optional CPU-inference door absent from this install
        if inspect.isclass(obj) and callable(getattr(obj, "fit", None)):
            out[name] = obj
    return out


PUBLIC = _public_fit_classes()
ESTIMATOR_NAMES = sorted(n for n, c in PUBLIC.items()
                         if callable(getattr(c, "get_params", None)) and n not in UNVERIFIED)
SKLEARN = {n: c for n, c in all_estimators()}
SHARED_NAMES = sorted(n for n in ESTIMATOR_NAMES if n in SKLEARN)


#: Size-only settings scikit-learn's own suite uses to keep its checks fast (its INIT_PARAMS):
#: fewer trees, iterations, CV folds and restarts. A correctness check needs the code paths, not the
#: size; the library's defaults are untouched.
_FAST_KEYS = ("n_estimators", "max_iter", "n_iter", "cv", "n_init")


def _sklearn_fast_params(name, cls):
    try:
        from sklearn.utils._test_common.instance_generator import INIT_PARAMS
    except ImportError:
        return {}
    twin = dict(all_estimators()).get(name)
    spec = INIT_PARAMS.get(twin) if twin is not None else None
    if not isinstance(spec, dict):
        return {}
    ours = _constructor_params(cls)
    return {k: v for k, v in spec.items()
            if k in _FAST_KEYS and k in ours and isinstance(v, int) and not isinstance(v, bool)}


def _make(name):
    factory = _factories().get(name)
    if factory is not None:
        return factory()
    cls = PUBLIC[name]
    return cls(**_sklearn_fast_params(name, cls))


def _constructor_params(cls):
    params = inspect.signature(cls.__init__).parameters.values()
    return {p.name for p in params
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}


# ----------------------------------------------------------------- structural

def test_every_class_with_fit_reports_its_parameters():
    missing = sorted(n for n, c in PUBLIC.items()
                     if not callable(getattr(c, "get_params", None)) and n not in NOT_SKLEARN_STYLE)
    assert not missing, f"public classes with fit but no get_params: {missing}"


@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_params_clone_and_tags(name):
    est = _make(name)
    params = est.get_params(deep=False)
    assert set(params) == _constructor_params(type(est)), name
    assert est.set_params(**params) is est
    twin = clone(est)
    assert type(twin) is type(est)
    assert set(twin.get_params(deep=False)) == set(params)
    tags = get_tags(est)
    assert tags.estimator_type in (None, "classifier", "regressor", "clusterer", "outlier_detector",
                                   "density_estimator")
    if callable(getattr(est, "transform", None)):
        assert tags.transformer_tags is not None, name
    if tags.estimator_type in ("classifier", "regressor"):
        assert tags.target_tags.required, name
        if name not in NO_DEFAULT_SCORE:
            assert callable(getattr(est, "score", None)), f"{name} has no default score for GridSearchCV"


@pytest.mark.parametrize("name", SHARED_NAMES)
def test_estimator_type_matches_scikit_learn(name):
    ours = _make(name)
    theirs_cls = SKLEARN[name]
    try:
        theirs = theirs_cls()
    except TypeError:
        theirs = None  # a scikit-learn meta-estimator with required arguments
    kind = get_tags(ours).estimator_type
    if theirs is not None:
        assert kind == get_tags(theirs).estimator_type, name
    assert is_classifier(ours) == (kind == "classifier")
    assert is_regressor(ours) == (kind == "regressor")


@pytest.mark.parametrize("name", SHARED_NAMES)
def test_estimator_is_in_scikit_learns_module(name):
    module = SKLEARN[name].__module__.split(".")[1]
    found = getattr(importlib.import_module(mojolearn.__name__ + "." + module), name)
    assert found is getattr(mojolearn, name), (module, name)


@pytest.mark.parametrize("module", sorted(set(LAYOUT) | set(NEW_MODULES)))
def test_module_layout_names_resolve_to_the_package_objects(module):
    mod = importlib.import_module(mojolearn.__name__ + "." + module)
    for name in LAYOUT.get(module, ()) + NEW_MODULES.get(module, ()):
        assert getattr(mod, name) is getattr(mojolearn, name), (module, name)
    assert "__all__" not in vars(mod) or set(LAYOUT.get(module, ()) + NEW_MODULES.get(module, ())) <= set(mod.__all__)
    with pytest.raises(AttributeError):
        getattr(mod, "NotAnEstimator")


@pytest.mark.parametrize("name", ESTIMATOR_NAMES)
def test_pipeline_and_grid_search_construct(name):
    est = _make(name)
    params = est.get_params(deep=False)
    pipe = Pipeline([("est", est)])
    deep = pipe.get_params(deep=True)
    assert all(f"est__{k}" in deep for k in params), name
    assert is_classifier(pipe) == is_classifier(est)
    assert is_regressor(pipe) == is_regressor(est)
    key = sorted(params)[0] if params else None
    grid = GridSearchCV(pipe, {f"est__{key}": [params[key]]} if key else {})
    assert type(clone(grid).estimator.named_steps["est"]) is type(est)


# ------------------------------------------------- before fit (no binding)

#: scikit-learn's estimator checks that never fit: parameters are stored
#: verbatim by the constructor and checked at fit, and every predict,
#: transform and score called before fit raises NotFittedError.
NO_FIT_CHECKS = ("check_no_attributes_set_in_init", "check_do_not_raise_errors_in_init_or_set_params",
                 "check_parameters_default_constructible", "check_get_params_invariance", "check_set_params",
                 "check_estimators_unfitted", "check_transformers_unfitted")

#: The methods that need a fitted estimator.
NEEDS_FIT = ("predict", "predict_proba", "predict_log_proba", "decision_function", "transform",
             "inverse_transform", "score", "score_samples")


def check_do_not_raise_errors_in_init_or_set_params(name, estimator_orig):
    """scikit-learn's check of the same name (1.9: every constructor parameter
    set to each of -1, 3.0, "helloworld", an array, [1], {} and [], through
    the constructor and set_params, raises nothing), for every parameter but
    `device`. `device` is the one parameter Mojolearn checks where it is given:
    an unknown value is refused in words at construction and at set_params,
    before the estimator changes (core/device_route.mojo,
    bindings/device_route_boundary_door.mojo `device_admit_class`,
    af986f85ec; test_device_parameter.py `test_unknown_device_is_refused_in_words`
    and `test_set_params_checks_the_device_before_the_estimator_changes`).
    Every other parameter is stored verbatim and checked at fit."""
    import numpy as np
    estimator = type(estimator_orig)
    params = [key for key in inspect.signature(estimator).parameters if key != "device"]
    for value in (-1, 3.0, "helloworld", np.array([1.0, 4.0]), [1], {}, []):
        new_params = {key: value for key in params}
        estimator(**new_params).set_params(**new_params)


@pytest.mark.parametrize("check", NO_FIT_CHECKS)
@pytest.mark.parametrize("name", SHARED_NAMES)
def test_scikit_learn_checks_that_need_no_fit(name, check):
    from sklearn.utils import estimator_checks
    est = _make(name)
    if check == "check_transformers_unfitted" and not (
            callable(getattr(est, "transform", None)) and get_tags(est).requires_fit):
        pytest.skip("not a transformer that needs a fit")
    if check == "check_do_not_raise_errors_in_init_or_set_params":
        check_do_not_raise_errors_in_init_or_set_params(name, est)
        return
    getattr(estimator_checks, check)(name, est)


#: Not scikit-learn estimators, and their constructors set public attributes
#: ending in an underscore, which scikit-learn's fitted-state rule reads as
#: fitted. Each says which.
UNFITTED_EXEMPT = {
    # cuML's ARIMA: k_, n_exog_ and complexity_ resolve from order and trend in the constructor
    "ARIMA",
}


#: Methods documented as never available, whatever the fitted state: they
#: raise NotImplementedError before and after fit, so there is no fitted-state
#: error to check. Each says why.
ALWAYS_UNSUPPORTED = set()  # (KernelPCA.inverse_transform left: fit_inverse_transform is served, lane w7-core)


@pytest.mark.parametrize("name", sorted(set(ESTIMATOR_NAMES) - UNFITTED_EXEMPT))
def test_unfitted_calls_raise_not_fitted_error(name):
    from sklearn.exceptions import NotFittedError as SklearnNotFittedError
    from sklearn.utils.validation import check_is_fitted

    NotFittedError = mojolearn.exceptions.NotFittedError
    est = _make(name)
    if not get_tags(est).requires_fit:
        pytest.skip("stateless: usable without fit")
    with pytest.raises(SklearnNotFittedError):
        check_is_fitted(est)
    X = np.ones((4, 3), dtype=np.float32)
    y = np.zeros(4, dtype=np.float32)
    for method in NEEDS_FIT:
        if not callable(getattr(est, method, None)):
            continue
        args = (X, y) if method == "score" else (X,)
        if (name, method) in ALWAYS_UNSUPPORTED:
            with pytest.raises(NotImplementedError):
                getattr(est, method)(*args)
            continue
        with pytest.raises(NotFittedError) as caught:
            getattr(est, method)(*args)
        assert isinstance(caught.value, (SklearnNotFittedError, ValueError, AttributeError)), (name, method)


def test_not_fitted_error_needs_no_scikit_learn():
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(mojolearn.__file__))
    code = ("import sys; sys.path.insert(0, %r); import mojolearn_capi.exceptions as E; "
            "assert 'sklearn' not in sys.modules; "
            "assert issubclass(E.NotFittedError, ValueError) and issubclass(E.NotFittedError, AttributeError)" % root)
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------ fitting

def _small_problem():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 4)).astype(np.float32)
    y_class = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    y_reg = (X @ np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32)).astype(np.float32)
    return X, y_class, y_reg


@pytest.mark.skipif(not RUN_FITS, reason=FIT_REASON)
def test_grid_search_over_a_pipeline_fits():
    X, y, _ = _small_problem()
    pipe = Pipeline([("scale", mojolearn.StandardScaler()), ("clf", mojolearn.LogisticRegression())])
    search = GridSearchCV(pipe, {"clf__C": [0.1, 1.0]}, cv=3).fit(X, y)
    assert search.best_params_["clf__C"] in (0.1, 1.0)
    assert 0.0 <= search.best_score_ <= 1.0


@pytest.mark.skipif(not RUN_FITS, reason=FIT_REASON)
def test_scikit_learn_cross_val_score_runs_on_mojolearn_estimators():
    from sklearn.model_selection import cross_val_score
    X, y_class, y_reg = _small_problem()
    reg = cross_val_score(mojolearn.Ridge(), X, y_reg, cv=3)
    clf = cross_val_score(mojolearn.GaussianNB(), X, y_class, cv=3)
    assert len(reg) == 3 and len(clf) == 3
    assert all(0.0 <= s <= 1.0 for s in clf)


# scikit-learn's own estimator checks. They run on every estimator that
# carries a scikit-learn class name, except FLOAT32_ONLY.
#
#: Estimators whose documented input contract is float32 only (a float64
#: array raises TypeError), so scikit-learn's float64 checks cannot run.
#: Empty since 2026-11-27 (Andrew): every float32-computing estimator,
#: StandardScaler and MinMaxScaler included, converts a float64 input once
#: at its native boundary (round-to-nearest-even; values outside float32's
#: range refused).
FLOAT32_ONLY = set()

#: Checks that conflict with a documented mojolearn contract, for every
#: estimator. Kept short; each entry says which contract.
EXPECTED_FAILED_CHECKS = {
    # NUMPY-FREE INPUT CONTRACT (NUMPY_FREE_CONTRACT.md): X crosses into the
    # kernels through the buffer protocol or nested Python sequences of
    # numbers. scikit-learn's _NotAnArray exposes only __array__ (no buffer,
    # no len).
    # lane sgd-quality (2026-10-17): an object-dtype array of numbers is now
    # converted like scikit-learn's check_array (the native admission), and
    # a non-number leaf raises its TypeError; SGDClassifier, Perceptron,
    # SGDRegressor and PassiveAggressiveClassifier are checked against it
    # (tools/sgd_quality_check.py). The entry stays (non-strict) for the
    # estimators whose fit refuses another part of the check; drop it once a
    # full run shows XPASS everywhere.
    "check_dtype_object": "object-dtype X: kept non-strict until every estimator is shown to pass",
    "check_estimators_data_not_an_array": "an __array__-only object is not a buffer or a sequence "
                                          "(NumPy-free input contract)",
    # The same contract for sample_weight: the native OLS/Ridge fit admits a
    # buffer or a sequence, and refuses _NotAnArray (non-strict: estimators
    # whose weight path still converts it pass).
    "check_sample_weights_not_an_array": "an __array__-only sample_weight is not a buffer or a sequence "
                                         "(NumPy-free input contract)",
}

_WEQ = ("check_sample_weight_equivalence_on_dense_data", "check_sample_weight_equivalence_on_sparse_data")

#: scikit-learn's own expected failures of its weight-equivalence checks
#: (sklearn/utils/_test_common/instance_generator.py, PER_ESTIMATOR_XFAIL_CHECKS),
#: for the estimators of the same name, with scikit-learn's reason: bootstrap
#: or random row subsampling, random restarts and shuffled online updates make
#: a weight-w row differ from w repeated rows by design.
SKLEARN_WEIGHT_EQUIVALENCE_XFAIL = (
    "AdaBoostClassifier", "AdaBoostRegressor", "BaggingClassifier", "BaggingRegressor", "BisectingKMeans",
    "GradientBoostingClassifier", "GradientBoostingRegressor", "KMeans", "LinearSVC", "LinearSVR",
    "LogisticRegression", "MiniBatchKMeans", "OneClassSVM", "Perceptron", "RandomForestClassifier",
    "RandomForestRegressor", "SGDClassifier", "SGDOneClassSVM", "SGDRegressor", "SVC", "SVR",
    "NuSVC", "NuSVR",
)
_SKLEARN_WEQ_REASON = "sample_weight is not equivalent to removing/repeating samples."


#: Per estimator: the checks scikit-learn's own test suite expects to fail
#: for the same estimator (sklearn/utils/_test_common/instance_generator.py,
#: PER_ESTIMATOR_XFAIL_CHECKS), with scikit-learn's reason.
PER_ESTIMATOR_EXPECTED_FAILED_CHECKS = {
    # A direct Cholesky solve has no iteration count; scikit-learn's
    # RidgeClassifier reports n_iter_ = None for it and xfails the check.
    "RidgeClassifier": {"check_non_transformer_estimators_n_iter": "n_iter_ cannot be easily accessed "
                                                                   "(scikit-learn xfails it too)"},
    "NuSVC": {
        "check_class_weight_classifiers": "the nu problem has no C for a class weight to multiply: a class_weight is "
                                          "refused (scikit-learn ignores it and xfails the check)",
        "check_classifiers_one_label_sample_weights": "specified nu is infeasible for the fit (scikit-learn xfails it "
                                                      "too)",
    },
    # scikit-learn's MultiOutputClassifier refuses a 1-D y, predicts an
    # (n_samples, n_outputs) array and returns predict_proba as a list per
    # output, by design; these four checks assume a single-output classifier
    # and fail on scikit-learn's own MultiOutputClassifier, which its test
    # suite therefore skips (MultiOutputClassifier.__sklearn_tags__:
    # tags._skip_test = True). Ours follows the same contract.
    "MultiOutputClassifier": {
        "check_classifiers_classes": "fits a 1-D y; a 1-D y is refused by design "
                                     "(scikit-learn skips its own MultiOutputClassifier)",
        "check_classifiers_one_label_sample_weights": "fits a 1-D y; a 1-D y is refused by design "
                                                      "(scikit-learn skips its own MultiOutputClassifier)",
        "check_classifiers_train": "expects predict of shape (n_samples,); multi-output predict is "
                                   "(n_samples, n_outputs) (scikit-learn skips its own MultiOutputClassifier)",
        "check_methods_sample_order_invariance": "row-indexes predict_proba; it is a list per output "
                                                 "(scikit-learn skips its own MultiOutputClassifier)",
    },
}

#: Meta-estimators whose weight-equivalence check rests on a member that
#: scikit-learn itself xfails (SKLEARN_WEIGHT_EQUIVALENCE_XFAIL): sample_weight
#: goes to that member's fit, so the wrapper is equivalent exactly when the
#: member is.
WEIGHT_EQUIVALENCE_INHERITED = {
    # members LogisticRegression(C=1), one per output (_factories); scikit-learn
    # also skips every check of its own MultiOutputClassifier
    "MultiOutputClassifier": "its LogisticRegression members' sample_weight is not equivalent to "
                             "removing/repeating samples (scikit-learn xfails LogisticRegression too)",
    # final_estimator LogisticRegression() fits the stacked predictions with sample_weight
    "StackingClassifier": "its final LogisticRegression's sample_weight is not equivalent to "
                          "removing/repeating samples (scikit-learn xfails LogisticRegression too)",
}

#: FLOAT32 ARITHMETIC, per estimator: the weighted fit is scikit-learn's
#: weighted problem exactly (a weight-w row counts as w rows, a weight-0 row
#: as none: the same counts, the same structure), but it runs in float32
#: (float64 X is cast once) and the check compares the weighted and the
#: row-repeated fit at float64's default tolerance (assert_allclose,
#: rtol=1e-7, atol=1e-9). Each entry states the gap measured on NVIDIA
#: (scikit-learn's check data: 15 rows x 30 features, integer weights 0..4).
WEIGHT_EQUIVALENCE_FLOAT32 = {
    # weighted counts sum(w x) per class and feature (x_prep/blocked.mojo
    # csb1_part, w x per row) vs the repeated rows' x + x + ...; the float32
    # joint log-likelihood over 30 features is about -50, whose float32 ulp
    # (3.8e-6) sets the gap of the normalized probabilities
    "MultinomialNB": "float32 fit: predict_proba max relative gap 3.9e-6 (0.34514019 vs 0.34513885), "
                     "4 of 45 entries; same counts (float32 log-likelihood of magnitude ~50)",
    "ComplementNB": "float32 fit: predict_proba max relative gap 3.8e-6 (0.46678317 vs 0.46678495), "
                    "17 of 45 entries; same counts (float32 log-likelihood of magnitude ~50)",
    # weighted means over sum(w), centering, sqrt(w) row scaling, then the
    # solve (linear_model.py, x_linear/ridge.mojo, x_linear/bayes.mojo):
    # scikit-learn's _preprocess_data / _rescale_data construction. With 15
    # rows and 30 features the fits interpolate y in {0, 1, 2}, so entries
    # near 0 are decided by atol=1e-9.
    "LinearRegression": "float32 fit: predict gap 1.8e-7 relative at 1.0 (0.99999982 vs 1.0), "
                        "2.2e-6 absolute near 0 (-3.2e-6 vs -1.0e-6); same weighted problem",
    "Ridge": "float32 fit: predict max relative gap 4.3e-7 (0.27755547 vs 0.27755535); same weighted problem",
    "RidgeClassifier": "float32 fit: decision_function relative gap 2.6e-7 (0.68100601 vs 0.68100584); "
                       "same weighted problem and labels",
    "BayesianRidge": "float32 fit: predict gap 7.7e-7 at 1.0 (0.99999923 vs 1.0), 2.4e-7 absolute near 0; "
                     "same weighted problem (sum(w) in the alpha update)",
    # sqrt(w)-scaled kernel and targets, dual times sqrt(w) (scikit-learn's
    # _solve_cholesky_kernel); a float32 Cholesky of a weighted 15 x 15 kernel
    # with condition ~2e2 sets the gap
    "KernelRidge": "float32 fit: predict max relative gap 4.4e-6 (0.25874203 vs 0.25874317); "
                   "same weighted problem (float32 Cholesky, condition ~2e2)",
    # deviance divided by sum(w); one float32 ulp apart (x_linear/glm.mojo)
    "PoissonRegressor": "float32 fit: predict gap 1 ulp, 1.0e-7 relative (2.31454301 vs 2.31454277); "
                        "same weighted problem",
    "GammaRegressor": "float32 fit: predict gap 1 ulp, 1.0e-7 relative (2.34169173 vs 2.34169197); "
                      "same weighted problem",
    "TweedieRegressor": "float32 fit: predict gap 1 ulp, 1.6e-7 relative (1.50056839 vs 1.50056815); "
                        "same weighted problem",
    # one Ridge per output column (MultiOutputRegressor(Ridge()), _factories)
    "MultiOutputRegressor": "float32 fit of its Ridge members: the gap of Ridge's entry; same weighted problem",
    # weighted means, sqrt(w) row scaling and the weighted held-out errors
    # over the check's LeaveOneGroupOut splits (x_linear/ridgecv.mojo); the
    # same alpha on both fits
    "RidgeCV": "float32 fit: predict max absolute gap 7.2e-7 (3 float32 ulps at 2.0), relative 1.9e-4 only on "
               "an entry near 0; same weighted problem and alpha",
    # weighted coordinate descent over scikit-learn's check setting (max_iter=5,
    # cv=3); the same alpha on both fits (predictions agree to six digits)
    "LassoCV": "float32 fit: predict max absolute gap 1.3e-6 (about 10 float32 ulps at 1-2), relative "
               "1.8e-5 only on an entry near 0.04; same weighted problem and alpha (L40S, 0.8.47)",
    "ElasticNetCV": "float32 fit: the same coordinate descent and gap class as LassoCV's entry; predictions "
                    "agree to six digits, same alpha (L40S, 0.8.47)",
    # final_estimator RidgeCV() over the members' cross-validated predictions
    "StackingRegressor": "float32 fit of its final RidgeCV: predict gap 3.7e-8 absolute, 1.7e-6 relative "
                         "(0.02137140 vs 0.02137136), 3 of 15 entries; same weighted problem",
    # five L-BFGS steps (scikit-learn's max_iter=5 check setting) on the
    # weighted Huber loss (sum of w times the loss; x_linear/huber.mojo)
    "HuberRegressor": "float32 fit, max_iter=5: predict max relative gap 1.2e-5 (0.53079778 vs 0.53080392); "
                      "same weighted problem",
    # loss and penalty scaled by sum(w) of the training rows, held-out
    # accuracy weighted by the raw weights (x_linear/logcv.mojo); the
    # accuracies are exact integer ratios, so both fits pick the same C, and
    # float32 L-BFGS stopping at tol=1e-4 sets the gap
    "LogisticRegressionCV": "float32 L-BFGS fit (tol=1e-4): predict_proba max absolute gap 3.8e-5, max "
                            "relative 4.2e-4, every entry; same weighted problem and C",
}


#: set_output (lane frame-output-1) is the estimator's own setting: scikit-learn's process-wide
#: `set_config(transform_output=...)` would be a configuration read on every transform call, which a
#: default call does not pay, so it is not read. The two checks that set only the global configuration.
#: Lane set-output-names-1 gave every transformer of X get_feature_names_out, and so set_output.
#: (lane old-python-core r3: the old package's _verification_api_targets._NAMED_TRANSFORMERS plus the five classes
#: named here were the transformers with set_output; that set is now every public class whose set_output is callable.)
_NAMED_TRANSFORMERS = tuple(n for n, c in PUBLIC.items() if callable(getattr(c, "set_output", None)))
for _name in ("AdditiveChi2Sampler", "KNNImputer", "KernelPCA", "PolynomialCountSketch", "SkewedChi2Sampler",
              *_NAMED_TRANSFORMERS):
    PER_ESTIMATOR_EXPECTED_FAILED_CHECKS.setdefault(_name, {}).update(
        {check: "set_output is per estimator; the global transform_output configuration is not read"
         for check in ("check_global_output_transform_pandas", "check_global_set_output_transform_polars")})
for _name in SKLEARN_WEIGHT_EQUIVALENCE_XFAIL:
    PER_ESTIMATOR_EXPECTED_FAILED_CHECKS.setdefault(_name, {}).update(
        {check: _SKLEARN_WEQ_REASON + " (scikit-learn xfails it too)" for check in _WEQ})
for _name, _reason in WEIGHT_EQUIVALENCE_INHERITED.items():
    PER_ESTIMATOR_EXPECTED_FAILED_CHECKS.setdefault(_name, {}).update({check: _reason for check in _WEQ})
for _name, _reason in WEIGHT_EQUIVALENCE_FLOAT32.items():
    PER_ESTIMATOR_EXPECTED_FAILED_CHECKS.setdefault(_name, {}).update({check: _reason for check in _WEQ})


def _expected_failed_checks(estimator):
    out = dict(EXPECTED_FAILED_CHECKS)
    out.update(PER_ESTIMATOR_EXPECTED_FAILED_CHECKS.get(type(estimator).__name__, {}))
    return out


#: SparseCoder's dictionary is fixed, so the width of X is set by it. For a
#: check whose X has another width, scikit-learn checks its own SparseCoder
#: with a dictionary of that width (instance_generator.py,
#: PER_ESTIMATOR_CHECK_PARAMS[SparseCoder]: 5 atoms, these widths); these
#: are exactly its entries, no more.
SPARSE_CODER_CHECK_WIDTHS = {
    "check_array_api_input": 10,
    "check_estimators_dtypes": 5,
    "check_dtype_object": 10,
    "check_transformers_unfitted_stateless": 5,
    "check_fit_idempotent": 2,
    "check_transformer_preserve_dtypes": 3,
    "check_set_output_transform": 5,
    "check_global_output_transform_pandas": 5,
    "check_set_output_transform_pandas": 5,
    "check_set_output_transform_polars": 5,
    "check_global_set_output_transform_polars": 5,
    "check_dataframe_column_names_consistency": 8,
    "check_estimators_overwrite_params": 2,
    "check_estimators_fit_returns_self": 2,
    "check_readonly_memmap_input": 2,
    "check_n_features_in_after_fitting": 4,
    "check_fit_check_is_fitted": 2,
    "check_n_features_in": 2,
    "check_positive_only_tag_during_fit": 4,
    "check_fit2d_1sample": 10,
    "check_fit2d_1feature": 1,
}


def _check_function_name(check):
    while hasattr(check, "__wrapped__") or hasattr(check, "func"):
        check = getattr(check, "__wrapped__", None) or check.func
    return check.__name__


def _instance_for_check(estimator, check):
    """scikit-learn's `_yield_instances_for_check` for the estimators it
    gives per-check parameters (SparseCoder)."""
    if type(estimator).__name__ != "SparseCoder":
        return estimator
    width = SPARSE_CODER_CHECK_WIDTHS.get(_check_function_name(check))
    if width is None:
        return estimator
    est = clone(estimator)
    rng = np.random.default_rng(0)
    est.set_params(dictionary=rng.normal(size=(5, width)).astype(np.float32))
    return est


# scikit-learn's parametrize_with_checks over every twin of docs/api/sklearn_twins.json runs in
# tests/api/test_sklearn_estimator_checks.py, with the instances and expected failures above.
