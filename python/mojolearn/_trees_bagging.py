# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BaggingClassifier and BaggingRegressor (bindings/trees_public_boost_door.mojo).

Their public names are held by `_expansion_trees.py`, which imports this
module and registers them with the native owner; `_trees_common.py` holds
the bases and the owner.
"""
from . import _native_trees_bridge
from ._trees_common import (_TREES, _TREES_CONTEXT, _OP, _TreesEnsembleBase, _BoostClassifierScore,
                            _BoostRegressorScore)

# ------------------------------------------------------------------ Bagging
# Reference: scikit-learn `sklearn/ensemble/_bagging.py` (BaseBagging.fit
# :330, _parallel_build_estimators :120, BaggingClassifier.predict_proba
# :960, BaggingRegressor.predict :1270). Deviations: rows are always drawn by
# INDEXING (sklearn turns bootstrap counts into sample weights when the base
# estimator takes them; the regressor tree here does not); draws come from
# the lane's counter RNG (xtrees/ops.mojo), so `random_state` is an int;
# warm_start is refused by name. oob_score (`_set_oob_score` :1000 / :1310)
# sums each member's output on the rows it never drew, in member order.
class _BaggingBase(_TreesEnsembleBase):
    #: Takes `device=`: every operation runs in the estimator's run context (its
    #: device route, bindings/trees_route_boundary_door.mojo) and the members
    #: follow the ensemble's device; the check builds the other side as the
    #: same estimator on the other device, in this process.
    _mojolearn_device = True
    vendor_used = _native_trees_bridge.device_vendor_used

    def __init__(self, estimator, n_estimators, max_samples, max_features, bootstrap,
                 bootstrap_features, oob_score, warm_start, n_jobs, random_state, verbose):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    # -- lane hr2-gbdt-host: the members as ONE forest fit -------------------
    # A bag of best-splitter decision trees over every feature, without row
    # weights or out-of-bag scoring, IS a random forest of `n_estimators`
    # trees with the member's tree parameters and the bag's bootstrap: the
    # forest builder grows every member on the device in one fit (one
    # staging of X, the trees batched) instead of a Python loop that draws,
    # gathers and stages X per member. The members' rows are drawn by the
    # forest's own bootstrap stream. `estimators_` slices the forest into
    # per-tree members when it is read.
    @property
    def estimators_(self):
        """The fitted members, as a list of estimators."""
        return _TREES(self, _OP.trees_bagging_members, (), _TREES_CONTEXT)

    @estimators_.setter
    def estimators_(self, value):
        return _TREES(self, _OP.trees_bagging_members_set, (value,), _TREES_CONTEXT)

class BaggingClassifier(_BaggingBase):
    """A bagging ensemble of classifiers.

    Follows scikit-learn's ``BaggingClassifier``: each member is fitted on a
    random draw of rows and features, and ``predict_proba`` averages the
    members' ``predict_proba`` (a member without ``predict_proba`` votes with
    ``predict``), returned as float64. Any mojolearn classifier can be a
    member; the default is ``DecisionTreeClassifier()``. When the members are
    best-splitter decision trees over every feature, without
    ``sample_weight``, ``oob_score`` or feature bootstrap, the whole bag is
    grown as one random forest fit.

    Parameters
    ----------
    estimator : estimator or None, default=None
        The member to clone. None uses ``DecisionTreeClassifier()``.
        Must be a mojolearn DecisionTree*, RandomForest* or ExtraTrees*
        estimator; any other estimator raises ``NotImplementedError``.
    n_estimators : int, default=10
        Number of members; must be at least 1.
    max_samples : int, float or None, default=None
        Rows drawn for each member: None draws as many rows as X has; an int
        is a count (more rows than X has only with ``bootstrap=True``); a
        float in (0, 1] is a fraction of the rows, or of the sum of
        ``sample_weight`` when it is given.
    max_features : int or float, default=1.0
        Features drawn for each member: an int count, or a fraction in (0, 1]
        of the features.
    bootstrap : bool, default=True
        Draw rows with replacement.
    bootstrap_features : bool, default=False
        Draw features with replacement.
    oob_score : bool, default=False
        Score the ensemble on the rows each member did not draw. Requires
        ``bootstrap=True`` (``ValueError`` otherwise).
    warm_start : bool, default=False
        Only False is accepted; True raises ``NotImplementedError``.
    n_jobs : int or None, default=None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    random_state : int or None, default=None
        Seed for the row and feature draws and the members' seeds. None means
        seed 0, so repeated fits are the same (unlike scikit-learn). A
        ``RandomState`` object raises ``ValueError``.
    verbose : int, default=0
        Only 0 is accepted.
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
    classes_ : array of shape (n_classes,)
        Class labels seen in ``fit``.
    n_classes_ : int
        Number of classes.
    estimators_ : list of estimators
        The fitted members.
    estimators_features_ : list of arrays
        The feature indices each member was fitted on.
    n_features_in_ : int
        Number of features seen in ``fit``.
    fit_loop_ : tuple of (int, float)
        The number of members the last fit built and the time in milliseconds
        its member loop took, from the start of the first member to the end
        of the last.
    oob_score_ : float
        Out-of-bag accuracy (with ``oob_score=True``).
    oob_decision_function_ : array of shape (n_samples, n_classes)
        Out-of-bag class scores, normalized per row (with ``oob_score=True``).
        A row that no member left out gets the uniform 1 / n_classes, where
        scikit-learn would divide 0 by 0.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] + X[:, 1] > 1.0).astype(np.int32)
    >>> model = mojolearn.BaggingClassifier(n_estimators=20, random_state=0).fit(X, y)
    >>> proba = model.predict_proba(X)
    """
    score = _BoostClassifierScore.score
    _estimator_type = "classifier"
    # The META member kind (core/ensemble_member.mojo, THE UNIT KINDS; lane mf-meta3b): this class as a member
    # of another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 6)
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True

    def __init__(self, estimator=None, n_estimators=10, *, max_samples=None, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, oob_score=False, warm_start=False,
                 n_jobs=None, random_state=None, verbose=0, numeric_mode=None):
        super().__init__(estimator, n_estimators, max_samples, max_features, bootstrap,
                         bootstrap_features, oob_score, warm_start, n_jobs, random_state, verbose)
        self.numeric_mode = numeric_mode

    def fit(self, X, y, sample_weight=None):
        """Fit the bag.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, read as float32.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes are required.
        sample_weight : array-like of shape (n_samples,), default=None
            Per-row weights. Rows are drawn with probability proportional to
            their weight. A member that accepts ``sample_weight`` is fitted on
            every row, weighted by how many times its draw holds it; any other
            member is fitted on the rows it drew.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Mean of the members' class probabilities, float64.

        Returns an array of shape (n_samples, n_classes), columns in the
        order of ``classes_``.
        """
        return _TREES(self, _OP.trees_public_boost_predict_proba, (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the class with the highest mean probability."""
        return _TREES(self, _OP.trees_public_boost_predict, (X,), _TREES_CONTEXT)

class BaggingRegressor(_BaggingBase):
    """A bagging ensemble of regressors.

    Follows scikit-learn's ``BaggingRegressor``: each member is fitted on a
    random draw of rows and features, and ``predict`` is the members' mean,
    returned as float64. Any mojolearn regressor can be a member; the default
    is ``DecisionTreeRegressor()``. When the members are best-splitter
    decision trees over every feature, without ``sample_weight``,
    ``oob_score`` or feature bootstrap, the whole bag is grown as one random
    forest fit.

    Parameters
    ----------
    estimator : estimator or None, default=None
        The member to clone. None uses ``DecisionTreeRegressor()``.
        Must be a mojolearn DecisionTree*, RandomForest* or ExtraTrees*
        estimator; any other estimator raises ``NotImplementedError``.
    n_estimators : int, default=10
        Number of members; must be at least 1.
    max_samples : int, float or None, default=None
        Rows drawn for each member: None draws as many rows as X has; an int
        is a count (more rows than X has only with ``bootstrap=True``); a
        float in (0, 1] is a fraction of the rows, or of the sum of
        ``sample_weight`` when it is given.
    max_features : int or float, default=1.0
        Features drawn for each member: an int count, or a fraction in (0, 1]
        of the features.
    bootstrap : bool, default=True
        Draw rows with replacement.
    bootstrap_features : bool, default=False
        Draw features with replacement.
    oob_score : bool, default=False
        Score the ensemble on the rows each member did not draw. Requires
        ``bootstrap=True`` (``ValueError`` otherwise).
    warm_start : bool, default=False
        Only False is accepted; True raises ``NotImplementedError``.
    n_jobs : int or None, default=None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    random_state : int or None, default=None
        Seed for the row and feature draws and the members' seeds. None means
        seed 0, so repeated fits are the same (unlike scikit-learn). A
        ``RandomState`` object raises ``ValueError``.
    verbose : int, default=0
        Only 0 is accepted.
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
    estimators_features_ : list of arrays
        The feature indices each member was fitted on.
    n_features_in_ : int
        Number of features seen in ``fit``.
    fit_loop_ : tuple of (int, float)
        The number of members the last fit built and the time in milliseconds
        its member loop took, from the start of the first member to the end
        of the last.
    oob_score_ : float
        Out-of-bag R^2 (with ``oob_score=True``).
    oob_prediction_ : array of shape (n_samples,)
        Out-of-bag prediction of each row (with ``oob_score=True``).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ rng.random(8, dtype=np.float32)
    >>> model = mojolearn.BaggingRegressor(n_estimators=20, random_state=0).fit(X, y)
    >>> pred = model.predict(X)
    """
    score = _BoostRegressorScore.score
    _estimator_type = "regressor"
    # The META member kind (core/ensemble_member.mojo, THE UNIT KINDS; lane mf-meta3b): this class as a member
    # of another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 7)
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True

    def __init__(self, estimator=None, n_estimators=10, *, max_samples=None, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, oob_score=False, warm_start=False,
                 n_jobs=None, random_state=None, verbose=0, numeric_mode=None):
        super().__init__(estimator, n_estimators, max_samples, max_features, bootstrap,
                         bootstrap_features, oob_score, warm_start, n_jobs, random_state, verbose)
        self.numeric_mode = numeric_mode

    def fit(self, X, y, sample_weight=None):
        """Fit the bag.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, read as float32.
        y : array-like of shape (n_samples,)
            Target values, read as float32.
        sample_weight : array-like of shape (n_samples,), default=None
            Per-row weights. Rows are drawn with probability proportional to
            their weight. A member that accepts ``sample_weight`` is fitted on
            every row, weighted by how many times its draw holds it; any other
            member is fitted on the rows it drew.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Mean of the members' predictions, float64."""
        return _TREES(self, _OP.trees_public_boost_predict, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds these classes' public names,
# registers them with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The bagged ensembles' native owner (bindings/trees_public_boost_door.mojo):
# each class's schema and the member classes it assembles (the trees' and the
# forests' classes, the fixed tables every boost schema reads), once at import.
from ._trees_decision_tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402
from ._trees_common import RandomForestClassifier, RandomForestRegressor  # noqa: E402
_native_trees_bridge.register_boost(BaggingClassifier, "bagging_classifier",
                                    trees_dt_classifier=DecisionTreeClassifier,
                                    trees_dt_regressor=DecisionTreeRegressor,
                                    trees_rf_classifier=RandomForestClassifier,
                                    trees_rf_regressor=RandomForestRegressor)
_native_trees_bridge.register_boost(BaggingRegressor, "bagging_regressor")
from . import _expansion_trees  # noqa: E402,F401

