# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""StackingClassifier and StackingRegressor (bindings/trees_public_meta_door.mojo).

Their public names are held by `_expansion_trees.py`, which imports this
module and registers them with the native owner; `_trees_common.py` holds
the meta-estimator bases and the owner.
"""
from ._trees_common import (_TREES, _TREES_CONTEXT, _OP, _FitTransformMixin, _MetaClassifierScore,
                            _MetaRegressorScore, _TreesWrapperBase)
from ._feature_names import names_rule, STACKING

# ---------------------------------------------------------------- Stacking
# Reference: scikit-learn `sklearn/ensemble/_stacking.py` (_BaseStacking.fit
# :150 -- every member refitted on all rows, the meta features from
# cross_val_predict --, _concatenate_predictions :80 -- a binary
# predict_proba keeps only its second column --, stack_method 'auto' =
# predict_proba, decision_function, predict). cv is an int of unshuffled
# folds (StratifiedKFold for the classifier, KFold for the regressor), a
# splitter object or an iterable of (train, test) pairs whose test sets
# partition the rows (`_trees_splits`).
# DEVIATION: the default final estimators are this library's
# LogisticRegression and Ridge (sklearn: LogisticRegression, RidgeCV).
class _StackingBase(_FitTransformMixin, _TreesWrapperBase):

    def __init__(self, estimators, final_estimator, cv, stack_method, n_jobs, passthrough, verbose):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.stack_method = stack_method
        self.n_jobs = n_jobs
        self.passthrough = passthrough
        self.verbose = verbose

    #: Output names `<class name lowercased>_<name>` per member output column, then the input names with
    #: `passthrough`, scikit-learn's (bindings/feature_names_pack.mojo); with it both stacking ensembles have
    #: `set_output`.
    get_feature_names_out = names_rule(STACKING)

    def transform(self, X):
        """The meta features the final estimator reads.

        Each member's output (per ``stack_method_``) side by side, followed by
        ``X`` itself when ``passthrough=True``. For a binary classifier,
        ``predict_proba`` contributes only its second column.

        Returns
        -------
        array of shape (n_samples, n_meta_features), float64
        """
        return _TREES(self, _OP.trees_public_meta_transform, (X,), _TREES_CONTEXT)


class StackingClassifier(_MetaClassifierScore, _StackingBase):
    """Stack classifiers and train a final classifier on their cross-validated outputs.

    Follows scikit-learn's ``StackingClassifier``. ``fit`` refits every member on
    all rows, and trains ``final_estimator`` on the members' out-of-fold
    outputs (``cross_val_predict``). The members and folds fit one after
    another.

    Differs from scikit-learn: the default ``final_estimator`` is
    mojolearn's ``LogisticRegression``.

    Parameters
    ----------
    estimators : list of (str, estimator)
        Named mojolearn classifiers. Names must be unique; an entry whose
        estimator is the string ``"drop"`` is skipped.
        A member that is not a mojolearn estimator raises ``NotImplementedError``.
    final_estimator : estimator, default None
        The classifier fitted on the meta features; None uses
        ``LogisticRegression()``.
        Must be a mojolearn estimator; any other estimator raises ``NotImplementedError``.
    cv : int, splitter or iterable of (train, test), default None
        An int is the number of unshuffled stratified folds (``>= 2``); None
        means 5. A splitter from ``mojolearn.model_selection`` or a list of
        (train, test) index pairs is used as given, but its test sets must cover every row exactly
        once, else ``ValueError``.
    stack_method : {"auto", "predict_proba", "decision_function", "predict"}, default "auto"
        The member method whose output is stacked. ``"auto"`` takes the first
        of ``predict_proba``, ``decision_function``, ``predict`` the member has.
        For a binary problem ``predict_proba`` contributes only its second
        column.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    passthrough : bool, default False
        Also give the final estimator the original features.
    verbose : int, default 0
        Only 0 is accepted; any other value raises ``NotImplementedError``.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble, its estimators and the final estimator are fitted
        and predict. None uses this installation's device, ``"cpu"`` runs on
        the CPU and ``"gpu"`` requires a GPU installation. Other values raise
        ``ValueError``. Each estimator's own ``device`` must be None or the
        same value.

    Attributes
    ----------
    estimators_ : list
        The members refitted on all rows (fitted on integer class codes).
    named_estimators_ : dict
        The fitted members by name.
    stack_method_ : list of str
        The method stacked for each member.
    final_estimator_ : estimator
        The fitted final classifier.
    classes_ : array
        The class labels seen in ``fit``, sorted.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] + X[:, 1] > 1.0).astype(np.int32)
    >>> model = mojolearn.StackingClassifier(
    ...     [("rf", mojolearn.RandomForestClassifier()),
    ...      ("dt", mojolearn.DecisionTreeClassifier())]).fit(X, y)
    >>> model.predict_proba(X[:5]).shape
    (5, 2)
    """
    #: Lane vdf-meta3: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the members taking the fold's rows on the
    #: device (bindings/trees_public_meta_door.mojo `_meta_x_fit`); the other
    #: methods admit its rows as any X.
    _mojolearn_device_rows = True

    # The META member kind (core/ensemble_member.mojo; lane mf-meta3): this class as a member of
    # another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 2)
    _estimator_type = "classifier"

    def __init__(self, estimators, final_estimator=None, *, cv=None, stack_method="auto", n_jobs=None,
                 passthrough=False, verbose=0):
        super().__init__(estimators, final_estimator, cv, stack_method, n_jobs, passthrough, verbose)

    def fit(self, X, y, sample_weight=None):
        """Fit the members, their out-of-fold outputs, and the final estimator.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples,)
            Class labels.
        sample_weight : array of shape (n_samples,), default None
            Passed to every member's ``fit`` (each fold's rows) and to the
            final estimator's; every one of them must accept it.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            When a member's output width differs between folds (a class missing
            from a fold's training rows).
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Predict class labels with the final estimator on the stacked outputs.

        Returns
        -------
        array of shape (n_samples,)
            Labels from ``classes_``.
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)

    def predict_proba(self, X):
        """The final estimator's class probabilities on the stacked outputs.

        Returns
        -------
        array of shape (n_samples, n_classes), float64
        """
        return _TREES(self, _OP.trees_public_meta_predict_proba, (X,), _TREES_CONTEXT)


class StackingRegressor(_MetaRegressorScore, _StackingBase):
    """Stack regressors and train a final regressor on their cross-validated outputs.

    Follows scikit-learn's ``StackingRegressor``. ``fit`` refits every member on
    all rows, and trains ``final_estimator`` on the members' out-of-fold
    ``predict`` outputs (``cross_val_predict``). The members and folds fit one
    after another.

    Differs from scikit-learn: the default ``final_estimator`` is mojolearn's
    ``Ridge`` (scikit-learn uses ``RidgeCV``).

    Parameters
    ----------
    estimators : list of (str, estimator)
        Named mojolearn regressors. Names must be unique; an entry whose
        estimator is the string ``"drop"`` is skipped.
        A member that is not a mojolearn estimator raises ``NotImplementedError``.
    final_estimator : estimator, default None
        The regressor fitted on the meta features; None uses ``Ridge()``.
        Must be a mojolearn estimator; any other estimator raises ``NotImplementedError``.
    cv : int, splitter or iterable of (train, test), default None
        An int is the number of unshuffled ``KFold`` folds (``>= 2``); None
        means 5. A splitter from ``mojolearn.model_selection`` or a list of
        (train, test) index pairs is used as given, but its test sets must cover every row exactly
        once, else ``ValueError``.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    passthrough : bool, default False
        Also give the final estimator the original features.
    verbose : int, default 0
        Only 0 is accepted; any other value raises ``NotImplementedError``.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble, its estimators and the final estimator are fitted
        and predict. None uses this installation's device, ``"cpu"`` runs on
        the CPU and ``"gpu"`` requires a GPU installation. Other values raise
        ``ValueError``. Each estimator's own ``device`` must be None or the
        same value.

    Attributes
    ----------
    estimators_ : list
        The members refitted on all rows.
    named_estimators_ : dict
        The fitted members by name.
    stack_method_ : list of str
        The method stacked for each member (``"predict"``).
    final_estimator_ : estimator
        The fitted final regressor.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.StackingRegressor(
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
    _mojolearn_member = (39, 3)
    _estimator_type = "regressor"
    _binary = False

    def __init__(self, estimators, final_estimator=None, *, cv=None, n_jobs=None, passthrough=False, verbose=0):
        super().__init__(estimators, final_estimator, cv, "auto", n_jobs, passthrough, verbose)

    def fit(self, X, y, sample_weight=None):
        """Fit the members, their out-of-fold predictions, and the final estimator.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples,)
            Targets, converted to float32.
        sample_weight : array of shape (n_samples,), default None
            Passed to every member's ``fit`` (each fold's rows) and to the
            final estimator's; every one of them must accept it.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, sample_weight), _TREES_CONTEXT)

    def predict(self, X):
        """Predict with the final estimator on the stacked member predictions.

        Returns
        -------
        array of shape (n_samples,)
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds these classes' public names,
# registers them with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The meta-estimators' native owner (bindings/trees_public_meta_door.mojo):
# each class's schema, once at import.
from . import _native_trees_bridge  # noqa: E402
_native_trees_bridge.register_meta(StackingClassifier, "stacking_classifier")
_native_trees_bridge.register_meta(StackingRegressor, "stacking_regressor")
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
