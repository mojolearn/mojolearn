# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""VotingClassifier and VotingRegressor (bindings/trees_public_meta_door.mojo).

Their public names are held by `_expansion_trees.py`, which imports this
module and registers them with the native owner; `_trees_common.py` holds
the meta-estimator bases and the owner.
"""
from ._mode import available_if
from ._feature_names import names_rule, VOTING
from ._trees_common import (_TREES, _TREES_CONTEXT, _OP, _FitTransformMixin, _MetaClassifierScore,
                            _MetaRegressorScore, _TreesWrapperBase)

# ------------------------------------------------------------------ Voting
# Reference: scikit-learn `sklearn/ensemble/_voting.py` (VotingClassifier
# :200 -- fit on the label-encoded y, 'hard' = weighted bincount argmax,
# 'soft' = weighted np.average of predict_proba --, VotingRegressor :500 --
# weighted np.average of predict). Members are cloned, never refitted in
# place; verbose is refused by name; n_jobs bounds the member fits.
class VotingClassifier(_MetaClassifierScore, _FitTransformMixin, _TreesWrapperBase):
    """Combine classifiers by a weighted majority vote or averaged probabilities.

    Follows scikit-learn's ``VotingClassifier``. ``fit`` clones every estimator
    and fits the clones on the label-encoded ``y``; the estimators you pass are
    never fitted in place. ``voting="hard"`` predicts the weighted majority of
    the members' predicted labels; ``voting="soft"`` predicts the argmax of the
    weighted average of their ``predict_proba``. The members fit one after
    another.

    Parameters
    ----------
    estimators : list of (str, estimator)
        Named mojolearn classifiers. Names must be unique; an entry whose
        estimator is the string ``"drop"`` is skipped. An empty list, duplicate
        names, or every entry ``"drop"`` raise ``ValueError``.
        A member that is not a mojolearn estimator raises ``NotImplementedError``.
    voting : {"hard", "soft"}, default "hard"
        Majority vote on predicted labels, or argmax of the averaged
        probabilities (every member then needs ``predict_proba``). Any other
        value raises ``ValueError``.
    weights : sequence of float, default None
        One weight per active estimator; None weighs them equally. A length
        that does not match the active estimators raises ``ValueError``.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    flatten_transform : bool, default True
        Kept for scikit-learn compatibility; ``transform`` always returns a 2-D
        array.
    verbose : bool, default False
        Only False is accepted; True raises ``NotImplementedError``.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its estimators are fitted and predict. None
        uses this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. Each
        estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list
        The fitted clones, in order (fitted on integer class codes).
    named_estimators_ : dict
        The fitted clones by name.
    classes_ : array
        The class labels seen in ``fit``, sorted.
    n_classes_ : int
        Number of classes.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int32)
    >>> model = mojolearn.VotingClassifier(
    ...     [("rf", mojolearn.RandomForestClassifier()),
    ...      ("dt", mojolearn.DecisionTreeClassifier())], voting="soft").fit(X, y)
    >>> model.predict(X[:5]).shape
    (5,)
    """
    #: Lane vdf-meta3: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the members taking the fold's rows on the
    #: device (bindings/trees_public_meta_door.mojo `_meta_x_fit`); the other
    #: methods admit its rows as any X.
    _mojolearn_device_rows = True

    # The META member kind (core/ensemble_member.mojo; lane mf-meta3): this class as a member of
    # another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 0)
    _estimator_type = "classifier"

    def __init__(self, estimators, *, voting="hard", weights=None, n_jobs=None, flatten_transform=True,
                 verbose=False):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimators = estimators
        self.voting = voting
        self.weights = weights
        self.n_jobs = n_jobs
        self.flatten_transform = flatten_transform
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None):
        """Fit a clone of every active estimator on ``X`` and ``y``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples,)
            Class labels.
        sample_weight : array of shape (n_samples,), default None
            Passed to every member's ``fit`` when given.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, sample_weight), _TREES_CONTEXT)

    @available_if(lambda self: self.voting != "hard")
    def predict_proba(self, X):
        """Weighted average of the members' class probabilities.

        Only available with ``voting="soft"``; with ``voting="hard"`` it raises
        ``AttributeError``.

        Returns
        -------
        array of shape (n_samples, n_classes), float64
        """
        return _TREES(self, _OP.trees_public_meta_predict_proba, (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Predict class labels by weighted vote (hard) or averaged probabilities (soft).

        Returns
        -------
        array of shape (n_samples,)
            Labels from ``classes_``.
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)

    #: Output names `votingclassifier_<name>` (or `..._<name><k>` per class for a soft vote), scikit-learn's
    #: (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(VOTING, None, 1)

    def transform(self, X):
        """The members' outputs side by side.

        Returns
        -------
        array, float64
            With ``voting="soft"``, every member's class probabilities, shape
            (n_samples, n_estimators * n_classes); with ``voting="hard"``, every
            member's predicted class code, shape (n_samples, n_estimators).
        """
        return _TREES(self, _OP.trees_public_meta_transform, (X,), _TREES_CONTEXT)


class VotingRegressor(_MetaRegressorScore, _FitTransformMixin, _TreesWrapperBase):
    """Average the predictions of several regressors.

    Follows scikit-learn's ``VotingRegressor``. ``fit`` clones every estimator
    and fits the clones; the estimators you pass are never fitted in place.
    ``predict`` is the weighted average of the members' predictions.

    Parameters
    ----------
    estimators : list of (str, estimator)
        Named mojolearn regressors. Names must be unique; an entry whose
        estimator is the string ``"drop"`` is skipped. An empty list, duplicate
        names, or every entry ``"drop"`` raise ``ValueError``.
        A member that is not a mojolearn estimator raises ``NotImplementedError``.
    weights : sequence of float, default None
        One weight per active estimator; None weighs them equally. A length
        that does not match the active estimators raises ``ValueError`` in
        ``predict``.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    verbose : bool, default False
        Only False is accepted; True raises ``NotImplementedError``.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its estimators are fitted and predict. None
        uses this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. Each
        estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list
        The fitted clones, in order.
    named_estimators_ : dict
        The fitted clones by name.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.VotingRegressor(
    ...     [("rf", mojolearn.RandomForestRegressor()),
    ...      ("dt", mojolearn.DecisionTreeRegressor())]).fit(X, y)
    >>> model.predict(X[:5]).shape
    (5,)
    """
    #: Lane vdf-meta3: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the members taking the fold's rows on the
    #: device (bindings/trees_public_meta_door.mojo `_meta_x_fit`); the other
    #: methods admit its rows as any X.
    _mojolearn_device_rows = True

    # The META member kind (core/ensemble_member.mojo; lane mf-meta3): this class as a member of
    # another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 1)
    _estimator_type = "regressor"

    def __init__(self, estimators, *, weights=None, n_jobs=None, verbose=False):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimators = estimators
        self.weights = weights
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None):
        """Fit a clone of every active estimator on ``X`` and ``y``.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples,)
            Targets.
        sample_weight : array of shape (n_samples,), default None
            Passed to every member's ``fit`` when given.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Weighted average of the members' predictions.

        Returns
        -------
        array of shape (n_samples,), float64
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)

    #: Output names `votingregressor_<name>`, scikit-learn's (bindings/feature_names_pack.mojo); with it the
    #: class has `set_output`.
    get_feature_names_out = names_rule(VOTING, None, 0)

    def transform(self, X):
        """Every member's prediction side by side.

        Returns
        -------
        array of shape (n_samples, n_estimators), float64
        """
        return _TREES(self, _OP.trees_public_meta_transform, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds these classes' public names,
# registers them with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The meta-estimators' native owner (bindings/trees_public_meta_door.mojo):
# each class's schema, once at import.
from . import _native_trees_bridge  # noqa: E402
_native_trees_bridge.register_meta(VotingClassifier, "voting_classifier")
_native_trees_bridge.register_meta(VotingRegressor, "voting_regressor")
from . import _expansion_trees  # noqa: E402,F401
