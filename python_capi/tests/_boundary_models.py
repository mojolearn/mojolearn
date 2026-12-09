# SPDX-License-Identifier: Apache-2.0
"""The fitted models the boundary tests share (lane mrun-py, 2026-12-09): one row per estimator family the old
package's pickle / clone / copy / lifetime rows named (checks-a 19, 26, 41, 94, 96, 117, 125, 136, 138, 141, 157, 209,
239, 270, 271, 275; checks-b / checks-c pickle and clone rows), each a constructor, its fit data and the queries whose
answers a test compares with the same model's own answers. No expected value is computed here: the fixtures are data.

Not a test file (no `test_` prefix): test_boundary_pickle_clone.py and test_boundary_lifetime.py import it by name
(conftest.py puts this directory on sys.path)."""
import numpy as np

import mojolearn_capi as ml

#: 24 rows x 4 features, two well separated groups (a clustering finds them; a classifier separates them)
X = np.array([[((3 * i + j) % 11) / 10.0 + (4.0 if i >= 12 else 0.0) for j in range(4)] for i in range(24)],
             dtype=np.float32)
#: a regression target and class labels (data, not expectations)
Y = np.array([float((i * 7) % 5) + (2.0 if i >= 12 else 0.0) for i in range(24)], dtype=np.float32)
LABELS = np.array([1 if i >= 12 else 0 for i in range(24)], dtype=np.int64)
#: X with a missing value in every fourth row (an imputer's input)
X_MISSING = X.copy()
X_MISSING[::4, 1] = np.nan
#: X of small integers (LabelPropagation's targets inside an imputer are class codes)
X_CODES = np.array([[float((i + j) % 3) for j in range(3)] for i in range(24)], dtype=np.float32)
X_CODES_MISSING = X_CODES.copy()
X_CODES_MISSING[::5, 2] = np.nan


def _row(name, make, fit, queries):
    """(id, a maker of the unfitted estimator, the fit's arguments (None: no fit), [(method, arguments)])."""
    return (name, make, fit, queries)


MODELS = [
    _row("Ridge", lambda: ml.Ridge(alpha=1.0), (X, Y), [("predict", (X,))]),
    _row("LogisticRegression", lambda: ml.LogisticRegression(max_iter=50), (X, LABELS), [("predict_proba", (X,))]),
    _row("LinearSVR", lambda: ml.LinearSVR(max_iter=200, random_state=0), (X, Y), [("predict", (X,))]),
    _row("KernelRidge", lambda: ml.KernelRidge(alpha=1.0, kernel="rbf"), (X, Y), [("predict", (X,))]),
    _row("SVC", lambda: ml.SVC(), (X, LABELS), [("predict", (X,))]),
    _row("LinearDiscriminantAnalysis", lambda: ml.LinearDiscriminantAnalysis(), (X, LABELS),
         [("predict_proba", (X,))]),
    _row("NearestCentroid", lambda: ml.NearestCentroid(), (X, LABELS), [("predict", (X,))]),
    _row("GaussianProcessRegressor", lambda: ml.GaussianProcessRegressor(), (X, Y), [("predict", (X,))]),
    _row("RandomForestClassifier", lambda: ml.RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0),
         (X, LABELS), [("predict_proba", (X,))]),
    _row("RandomForestClassifier-parallel_groves",
         lambda: ml.RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0,
                                           inference_engine="parallel_groves"), (X, LABELS),
         [("predict_proba", (X,))]),
    _row("RandomForestRegressor", lambda: ml.RandomForestRegressor(n_estimators=3, max_depth=3, random_state=0),
         (X, Y), [("predict", (X,))]),
    _row("ExtraTreesClassifier", lambda: ml.ExtraTreesClassifier(n_estimators=3, max_depth=3, random_state=0),
         (X, LABELS), [("predict_proba", (X,))]),
    _row("GradientBoostingRegressor", lambda: ml.GradientBoostingRegressor(n_estimators=3), (X, Y),
         [("predict", (X,))]),
    _row("IsolationForest", lambda: ml.IsolationForest(n_estimators=8, max_samples=16, random_state=5), (X,),
         [("score_samples", (X,))]),
    _row("KernelDensity", lambda: ml.KernelDensity(bandwidth=0.75), (X,), [("score_samples", (X,))]),
    _row("KMeans", lambda: ml.KMeans(n_clusters=2, n_init=1, random_state=7), (X,),
         [("predict", (X,)), ("transform", (X,))]),
    _row("MeanShift", lambda: ml.MeanShift(), (X,), [("predict", (X,))]),
    _row("AffinityPropagation", lambda: ml.AffinityPropagation(random_state=0), (X,), [("predict", (X,))]),
    _row("AgglomerativeClustering", lambda: ml.AgglomerativeClustering(n_clusters=2, linkage="single",
                                                                       metric="euclidean", prediction_data=True),
         (X,), [("predict", (X,))]),
    _row("DBSCAN", lambda: ml.DBSCAN(eps=1.5, min_samples=2, algorithm="brute", prediction_data=True), (X,),
         [("predict", (X,))]),
    _row("HDBSCAN", lambda: ml.HDBSCAN(min_cluster_size=3, prediction_data=True), (X,),
         [("approximate_predict", (X[:4],))]),
    _row("PCA", lambda: ml.PCA(n_components=2), (X,), [("transform", (X,))]),
    _row("TruncatedSVD", lambda: ml.TruncatedSVD(n_components=2), (X,), [("transform", (X,))]),
    _row("KernelPCA", lambda: ml.KernelPCA(n_components=2, kernel="rbf"), (X,), [("transform", (X,))]),
    _row("MLPRegressor", lambda: ml.MLPRegressor(hidden_layer_sizes=(3,), max_iter=5, random_state=7), (X, Y),
         [("predict", (X,))]),
    _row("IterativeImputer-Ridge", lambda: ml.IterativeImputer(estimator=ml.Ridge(), max_iter=2), (X_MISSING,),
         [("transform", (X_MISSING,))]),
    _row("IterativeImputer-BayesianRidge", lambda: ml.IterativeImputer(estimator=ml.BayesianRidge(), max_iter=2),
         (X_MISSING,), [("transform", (X_MISSING,))]),
    _row("IterativeImputer-GaussianProcessRegressor",
         lambda: ml.IterativeImputer(estimator=ml.GaussianProcessRegressor(), max_iter=1), (X_MISSING,),
         [("transform", (X_MISSING,))]),
    _row("IterativeImputer-LabelPropagation",
         lambda: ml.IterativeImputer(estimator=ml.LabelPropagation(), max_iter=1), (X_CODES_MISSING,),
         [("transform", (X_CODES_MISSING,))]),
]

IDS = [m[0] for m in MODELS]


def fitted(row):
    """A new estimator of `row`, fitted on its data (or as made, for a row with no fit)."""
    _name, make, fit, _queries = row
    model = make()
    if fit is not None:
        assert model.fit(*fit) is model
    return model


def answers(model, row):
    """The bytes of every query of `row` on `model` (a tuple answer: each part's bytes), in order."""
    return [as_bytes(getattr(model, method)(*args)) for method, args in row[3]]


def as_bytes(value):
    """An answer as comparable bytes: an array its dtype, shape and bytes; a tuple / list each part's; a scalar its
    float64 bytes."""
    if isinstance(value, (tuple, list)):
        return tuple(as_bytes(v) for v in value)
    a = np.asarray(value)
    return (a.dtype.str, a.shape, a.tobytes())
