# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MultiOutputRegressor and MultiOutputClassifier (bindings/trees_public_meta_door.mojo).

Their public names are held by `_expansion_trees.py` (and `multioutput.py`),
which imports this module and registers them with the native owner;
`_trees_common.py` holds the meta-estimator bases and the owner.
"""
from ._trees_common import _TREES, _TREES_CONTEXT, _OP, _MetaRegressorScore, _TreesWrapperBase

# ------------------------------------------------------------- MultiOutput
# Reference: scikit-learn `sklearn/multioutput.py` (_MultiOutputEstimator.fit
# :200, one clone per column of Y; predict stacks the columns;
# MultiOutputClassifier.predict_proba :500 returns a list). Y is a numeric
# 2-D buffer; a classifier's labels per column are encoded to codes.
#: lane apple-fast-meta (FAST + Apple default):
#: MultiOutputRegressor(Ridge) fits every target in ONE ridge program
#: (glm/impl/ridge_multi.mojo) when the estimators binding publishes the
#: ridge multi table (core/linear_entry_table_multi.mojo); the native owner takes that route (trees_public_meta.mojo
#: `_multioutput_ridge_fit`), every other binding the per-target route.
class MultiOutputRegressor(_MetaRegressorScore, _TreesWrapperBase):
    """Fit one regressor per target column.

    Follows scikit-learn's ``MultiOutputRegressor``: ``fit`` clones
    ``estimator`` once per column of ``Y`` and fits each clone on that column;
    ``predict`` stacks their predictions.

    Parameters
    ----------
    estimator : estimator
        A mojolearn regressor; it is cloned, never fitted in place.
        Must be a mojolearn estimator; any other estimator raises ``NotImplementedError``.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its estimators are fitted and predict. None
        uses this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. Each
        estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list
        One fitted clone per column of ``Y``.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> Y = np.stack([X[:, 0] + X[:, 1], X[:, 2] - X[:, 3]], axis=1)
    >>> model = mojolearn.MultiOutputRegressor(mojolearn.Ridge()).fit(X, Y)
    >>> model.predict(X[:5]).shape
    (5, 2)
    """
    #: Lane vdf-meta4: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the members taking the fold's rows on the
    #: device (bindings/trees_public_meta_door.mojo `_multioutput_regressor_fit`).
    _mojolearn_device_rows = True
    # The multi-output META member kind (core/ensemble_member.mojo META_MULTI_REGRESSOR).
    _mojolearn_member = (39, 13)
    _estimator_type = "regressor"
    # scikit-learn's multi-output-only target tags: its checks pass a 2-D y.
    _sklearn_target_tags = {"single_output": False, "multi_output": True}

    def __init__(self, estimator, *, n_jobs=None):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimator = estimator
        self.n_jobs = n_jobs

    def fit(self, X, y, sample_weight=None):
        """Fit one clone of ``estimator`` per column of ``y``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples, n_outputs)
            Numeric targets, converted to float32. A row count that differs from
            ``X`` raises ``ValueError``.
        sample_weight : array of shape (n_samples,), default None
            Passed to every clone's ``fit`` when given.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Every target's prediction, one column per output.

        Returns
        -------
        array of shape (n_samples, n_outputs)
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)


class MultiOutputClassifier(_TreesWrapperBase):
    """Fit one classifier per label column.

    Follows scikit-learn's ``MultiOutputClassifier``: ``fit`` clones
    ``estimator`` once per column of ``Y``, encodes that column's labels and
    fits the clone on them; ``predict`` stacks the decoded predictions and
    ``predict_proba`` returns a list with one probability array per output.

    Parameters
    ----------
    estimator : estimator
        A mojolearn classifier; it is cloned, never fitted in place.
        Must be a mojolearn estimator; any other estimator raises ``NotImplementedError``.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its estimators are fitted and predict. None
        uses this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. Each
        estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list
        One fitted clone per column of ``Y`` (fitted on integer class codes).
    classes_ : list of arrays
        The sorted class labels of each output column.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> Y = np.stack([X[:, 0] > 0.5, X[:, 1] > 0.5], axis=1).astype(np.int64)
    >>> model = mojolearn.MultiOutputClassifier(mojolearn.DecisionTreeClassifier()).fit(X, Y)
    >>> model.predict(X[:5]).shape
    (5, 2)
    """
    #: Lane vdf-meta3: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the members taking the fold's rows on the
    #: device (bindings/trees_public_meta_door.mojo `_meta_x_fit`); the other
    #: methods admit its rows as any X.
    _mojolearn_device_rows = True
    # The multi-output META member kind (core/ensemble_member.mojo META_MULTI_CLASSIFIER).
    _mojolearn_member = (39, 12)
    _estimator_type = "classifier"
    # scikit-learn's multi-output-only target tags: its checks pass a 2-D y.
    _sklearn_target_tags = {"single_output": False, "multi_output": True}

    def __init__(self, estimator, *, n_jobs=None):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimator = estimator
        self.n_jobs = n_jobs

    def fit(self, X, y, sample_weight=None):
        """Fit one clone of ``estimator`` per label column of ``y``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples, n_outputs)
            Class labels, one column per output. A row count that differs from
            ``X`` raises ``ValueError``.
        sample_weight : array of shape (n_samples,), default None
            Passed to every clone's ``fit`` when given.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Predict every output's labels.

        Returns
        -------
        array of shape (n_samples, n_outputs)
            For numeric labels, int64 when every output's labels are integers,
            else float64.
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Every output's class probabilities.

        Returns
        -------
        list of arrays
            One float64 array of shape (n_samples, n_classes_j) per output, its
            columns in the order of ``classes_[j]``.
        """
        return _TREES(self, _OP.trees_public_meta_predict_proba, (X,), _TREES_CONTEXT)

    def score(self, X, y, sample_weight=None):
        """Subset accuracy: the fraction of rows whose every output is
        predicted correctly, as scikit-learn's ``MultiOutputClassifier.score``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples, n_outputs)
            True labels, numeric.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            Fraction of rows with all outputs correct (weighted when
            ``sample_weight`` is given).
        """
        return _TREES(self, _OP.trees_public_meta_score, (X, y, sample_weight), _TREES_CONTEXT)


# glue: once at import. The trees door holds these classes' public names,
# registers them with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The meta-estimators' native owner (bindings/trees_public_meta_door.mojo):
# each class's schema, once at import.
from . import _native_trees_bridge  # noqa: E402
_native_trees_bridge.register_meta(MultiOutputRegressor, "multioutput_regressor")
_native_trees_bridge.register_meta(MultiOutputClassifier, "multioutput_classifier")
# The default members this part's native owner reads
# (`native_estimator_defaults`: Ridge, LogisticRegression, LinearSVC), built by
# the estimator hub's pass after every constructor is connected
# (`_native_msel_prep.connect_estimator_defaults`, entered once per process).
# Entered here, by the part that reads them, not by the tree door (lane
# untangle-loads, 2026-12-02): through the door every tree lane reached the
# linear model and SVM modules.
from ._families import after_constructors as _after_constructors  # noqa: E402
from ._native_msel_prep import connect_estimator_defaults as _connect_estimator_defaults  # noqa: E402
_after_constructors(_connect_estimator_defaults)
del _after_constructors, _connect_estimator_defaults
from . import _expansion_trees  # noqa: E402,F401
