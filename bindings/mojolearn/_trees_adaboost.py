# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AdaBoostClassifier and AdaBoostRegressor (bindings/trees_public_boost_door.mojo).

Their public names are held by `_expansion_trees.py`, which imports this
module and registers them with the native owner; `_trees_common.py` holds
the bases and the owner.
"""
from . import _native_trees_bridge
from ._trees_common import (_TREES, _TREES_CONTEXT, _OP, _TreesEnsembleBase, _BoostClassifierScore,
                            _BoostRegressorScore)

# ----------------------------------------------------------------- AdaBoost
# Reference: scikit-learn `sklearn/ensemble/_weight_boosting.py`
# (BaseWeightBoosting.fit :118, AdaBoostClassifier._boost_discrete :560 --
# SAMME, the only algorithm sklearn 1.6+ keeps --, decision_function :660,
# _compute_proba_from_decision :740; AdaBoostRegressor._boost :1030 --
# AdaBoost.R2 --, _get_median_predict :1120). The weight update, the error,
# the estimator weight and the weighted median are `xtrees/ops.mojo`
# (`samme_step`, `r2_step`, `weighted_median`); R2's weighted bootstrap is the
# lane's counter RNG, not numpy's `choice`.
class _AdaBoostBase(_TreesEnsembleBase):
    #: Takes `device=`: every operation runs in the estimator's run context (its
    #: device route, bindings/trees_route_boundary_door.mojo) and the members
    #: follow the ensemble's device; the check builds the other side as the
    #: same estimator on the other device, in this process.
    _mojolearn_device = True
    vendor_used = _native_trees_bridge.device_vendor_used

    def __init__(self, estimator, n_estimators, learning_rate, random_state):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state

class AdaBoostClassifier(_AdaBoostBase):
    """An AdaBoost classifier (SAMME).

    Follows scikit-learn's ``AdaBoostClassifier`` with the SAMME algorithm:
    each member is fitted on every row, with the current boosting weights
    (scaled by the number of rows, float32) as its ``sample_weight``. Any
    mojolearn classifier that accepts ``sample_weight`` can be a member; the
    default is a decision stump, ``DecisionTreeClassifier(max_depth=1)``.

    Parameters
    ----------
    estimator : estimator or None, default=None
        The member to clone. None uses
        ``DecisionTreeClassifier(max_depth=1)``.
        Must be a mojolearn DecisionTree*, RandomForest* or ExtraTrees*
        estimator; any other estimator raises ``NotImplementedError``.
    n_estimators : int, default=50
        Maximum number of boosting rounds; must be at least 1. Boosting can
        stop earlier, as in scikit-learn.
    learning_rate : float, default=1.0
        Shrinks each member's weight; must be > 0.
    algorithm : {"SAMME"}, default="SAMME"
        Only SAMME is supported (scikit-learn 1.6 removed SAMME.R);
        ``"SAMME.R"`` raises ``NotImplementedError``.
    random_state : int or None, default=None
        Seed for the members' seeds. None means seed 0, so repeated fits
        are the same (unlike scikit-learn). A ``RandomState`` object raises
        ``ValueError``.
    numeric_mode : {"identical", "fast"} or None, default=None
        Numeric mode for this estimator. None uses the process default (see
        ``mojolearn.set_numeric_mode``). ``"fast"`` applies on Apple GPUs
        only.
    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its members are fitted and predict. None uses
        this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. A
        member estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list of estimators
        The fitted members.
    estimator_weights_ : list of float
        Weight of each member.
    estimator_errors_ : list of float
        Weighted training error of each member.
    classes_ : array of shape (n_classes,)
        Class labels seen in ``fit``.
    n_classes_ : int
        Number of classes.
    n_features_in_ : int
        Number of features seen in ``fit``.
    fit_loop_ : tuple of (int, float)
        The number of boosting rounds the last fit ran and the time in
        milliseconds its boosting loop took, from the start of the first
        round to the end of the last.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] + X[:, 1] > 1.0).astype(np.int32)
    >>> model = mojolearn.AdaBoostClassifier(n_estimators=50).fit(X, y)
    >>> proba = model.predict_proba(X)
    """
    score = _BoostClassifierScore.score
    _estimator_type = "classifier"
    # The META member kind (core/ensemble_member.mojo, THE ADABOOST KIND; lane mf-ada4): this class as a
    # member of another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 8)
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True

    def __init__(self, estimator=None, *, n_estimators=50, learning_rate=1.0, algorithm="SAMME",
                 random_state=None, numeric_mode=None):
        super().__init__(estimator, n_estimators, learning_rate, random_state)
        self.algorithm = algorithm
        self.numeric_mode = numeric_mode

    def fit(self, X, y, sample_weight=None):
        """Fit the boosted ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, read as float32. NaN or infinity raises
            ``ValueError``.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes are required.
        sample_weight : array-like of shape (n_samples,), default=None
            Initial row weights; must be finite, nonnegative and have a
            positive total. None weights every row equally.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If the first member is worse than random guessing.
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def decision_function(self, X):
        """Weighted member votes, float64.

        Returns shape (n_samples,) for two classes (positive favors
        ``classes_[1]``) and (n_samples, n_classes) otherwise.
        """
        return _TREES(self, _OP.trees_public_boost_decision_function, (X,), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities from the decision function (softmax), float64.

        Returns an array of shape (n_samples, n_classes), columns in the
        order of ``classes_``.
        """
        return _TREES(self, _OP.trees_public_boost_predict_proba, (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the class with the highest weighted vote."""
        return _TREES(self, _OP.trees_public_boost_predict, (X,), _TREES_CONTEXT)

class AdaBoostRegressor(_AdaBoostBase):
    """An AdaBoost regressor (AdaBoost.R2).

    Follows scikit-learn's ``AdaBoostRegressor``: each member is fitted on a
    weighted bootstrap draw of the rows, and ``predict`` is the weighted
    median of the members' predictions. Any mojolearn regressor can be a
    member; the default is ``DecisionTreeRegressor(max_depth=3)``. The
    bootstrap draws come from mojolearn's own random generator, so they
    differ from scikit-learn's for the same seed.

    Parameters
    ----------
    estimator : estimator or None, default=None
        The member to clone. None uses
        ``DecisionTreeRegressor(max_depth=3)``.
        Must be a mojolearn DecisionTree*, RandomForest* or ExtraTrees*
        estimator; any other estimator raises ``NotImplementedError``.
    n_estimators : int, default=50
        Maximum number of boosting rounds; must be at least 1. Boosting can
        stop earlier, as in scikit-learn.
    learning_rate : float, default=1.0
        Shrinks each member's weight; must be > 0.
    loss : {"linear", "square", "exponential"}, default="linear"
        Loss used to update the row weights after each round.
    random_state : int or None, default=None
        Seed for the members' seeds and the bootstrap draws. None means seed 0, so repeated fits
        are the same (unlike scikit-learn). A ``RandomState`` object raises
        ``ValueError``.
    numeric_mode : {"identical", "fast"} or None, default=None
        Numeric mode for this estimator. None uses the process default (see
        ``mojolearn.set_numeric_mode``). ``"fast"`` applies on Apple GPUs
        only.
    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its members are fitted and predict. None uses
        this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. A
        member estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list of estimators
        The fitted members.
    estimator_weights_ : list of float
        Weight of each member.
    estimator_errors_ : list of float
        Weighted average loss of each member.
    n_features_in_ : int
        Number of features seen in ``fit``.
    fit_loop_ : tuple of (int, float)
        The number of boosting rounds the last fit ran and the time in
        milliseconds its boosting loop took, from the start of the first
        round to the end of the last.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ rng.random(8, dtype=np.float32)
    >>> model = mojolearn.AdaBoostRegressor(n_estimators=50, random_state=0).fit(X, y)
    >>> pred = model.predict(X)
    """
    score = _BoostRegressorScore.score
    _estimator_type = "regressor"
    # The META member kind (core/ensemble_member.mojo, THE ADABOOST KIND; lane mf-ada4): this class as a
    # member of another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 9)
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True
    _LOSSES = {"linear": 0, "square": 1, "exponential": 2}

    def __init__(self, estimator=None, *, n_estimators=50, learning_rate=1.0, loss="linear",
                 random_state=None, numeric_mode=None):
        super().__init__(estimator, n_estimators, learning_rate, random_state)
        self.loss = loss
        self.numeric_mode = numeric_mode

    def fit(self, X, y, sample_weight=None):
        """Fit the boosted ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, read as float32.
        y : array-like of shape (n_samples,)
            Target values, read as float32.
        sample_weight : array-like of shape (n_samples,), default=None
            Initial row weights; must be finite, nonnegative and have a
            positive total. None weights every row equally.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Weighted median of the members' predictions."""
        return _TREES(self, _OP.trees_public_boost_predict, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds these classes' public names,
# registers them with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The boosted ensembles' native owner (bindings/trees_public_boost_door.mojo):
# each class's schema, and the regressor's loss table (read by its boost and
# meta-validation schemas), once at import.
_native_trees_bridge.register_boost(AdaBoostClassifier, "ada_classifier")
_native_trees_bridge.register_boost(AdaBoostRegressor, "ada_regressor", trees_ada_losses=AdaBoostRegressor._LOSSES)
from . import _expansion_trees  # noqa: E402,F401
