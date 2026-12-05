# SPDX-License-Identifier: Apache-2.0
"""Bounded sklearn adapters around the existing GPU GBDT learner.

Legacy GradientBoosting.predict remains raw prediction. These adapters support
binary Logloss classification and RMSE regression, numeric features, and pickle
state. Evaluation features must already have the same preprocessing as X;
sklearn Pipeline does not automatically transform a supplied eval_set.
"""
import inspect


from . import _native_trees_bridge
from .ensemble import GradientBoosting
from ._mode import PublicOutputsMixin, _PARAMS_METADATA, _PARAMS_METADATA_CONTEXT, _connect_application_params
from . import _digest_rows_trees  # noqa: F401 - the tree family's digest rows (lane py-tables-1)


# One NotFittedError for the package; an instance of scikit-learn's too when
# scikit-learn is imported (see mojolearn.exceptions).
from .exceptions import NotFittedError, _not_fitted_error  # noqa: F401

# The compiled tree-ensemble owner: `decision_function`, `predict` and
# `predict_proba` are one native call each (bindings/trees_public_gbdt_door.mojo).
_TREES, _TREES_CONTEXT = _native_trees_bridge.connect()


class _GBDTAdapter(PublicOutputsMixin):
    _loss = None
    #: Takes `device=`: every operation runs in the estimator's run context (its
    #: device route, bindings/trees_route_boundary_door.mojo) and the learner a
    #: fit builds stores the adapter's device; the check builds the other side
    #: as the same estimator on the other device, in this process.
    _mojolearn_device = True
    vendor_used = _native_trees_bridge.device_vendor_used
    numeric_mode_used = _native_trees_bridge.gbdt_adapter_numeric_mode_used
    # NaN in X takes the learner's nan_mode branch ('Min' by default)
    _sklearn_input_tags = {"allow_nan": True}

    def __init_subclass__(cls, **kw):
        # The built-in adapters' public operations are owned natively
        # (trees_gbdt_adapter_lifecycle, connected by
        # _native_trees_bridge.connect_gbdt_parameters); only an application
        # subclass's own overrides get scikit-learn's validation and
        # NotFittedError (`_mode.install_fit_tracking`, own methods only).
        super().__init_subclass__(**kw)
        from ._mode import _application_subclass, install_fit_tracking
        if _application_subclass(cls):
            install_fit_tracking(cls, own_only=True)
        _connect_application_params(cls)

    # Every default is GradientBoosting's own, so a default adapter is the
    # default learner: None defers to CatBoost's GPU defaults under
    # SymmetricTree (n_estimators 1000, the auto learning rate, l2 3.0,
    # random_strength 1.0, the Bayesian bootstrap) and to the earlier ones
    # under Depthwise and Lossguide (lane/catboost-parity, 2026-09-19; see
    # GradientBoosting). l2_leaf_reg is None rather than 3.0 because an
    # explicit l2 turns CatBoost's learning-rate auto-selection off.
    def __init__(self, *, n_estimators=None, max_depth=6, learning_rate=None,
                 l2_leaf_reg=None, border_count=128, random_state=0,
                 leaf_estimation_method=None, leaf_estimation_iterations=None,
                 bootstrap_type=None, bagging_temperature=1.0, subsample=None,
                 od_type=None, od_pvalue=None, od_wait=None, use_best_model=None,
                 best_model_min_trees=1, score_function=None, nan_mode='Min',
                 random_strength=None, use_pointwise_searcher=False,
                 boost_from_average=None, border_build_max_samples=200000,
                 class_weights=None, grow_policy=None, max_leaves=None,
                 min_data_in_leaf=1, min_split_gain=None, min_child_hessian=None,
                 feature_fraction=1.0, feature_border_type='GreedyLogSum',
                 boosting_type=None, fold_len_multiplier=2.0,
                 fold_permutation_block=None, monotone_constraints=None,
                 interaction_constraints=None, reg_alpha=None, max_delta_step=None,
                 scale_pos_weight=None, monotone_constraints_method='basic',
                 monotone_penalty=0.0, numeric_mode=None, device=None):
        values = locals().copy()
        values.pop('self')
        for name, value in values.items():  # glue: stores constructor keyword arguments
            setattr(self, name, value)

    def _validate_params(self):
        """The parameter checks, run at fit (scikit-learn's convention): the
        learner's constructor refuses what it does not accept."""
        return _TREES(self, "trees_public_gbdt_adapter_validate_params", (), _TREES_CONTEXT)

    def _new_learner(self, mode):
        return _TREES(self, "trees_public_gbdt_adapter_new_learner", (mode,), _TREES_CONTEXT)

    def get_params(self, deep=True):
        """Return the constructor parameters as a dict."""
        return _PARAMS_METADATA(self, False, _PARAMS_METADATA_CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters and return ``self``; unknown names raise ``ValueError``."""
        return _TREES(self, "trees_gbdt_adapter_public_set_params", (params,), _TREES_CONTEXT)

    def _check_fitted(self):
        if not self.__sklearn_is_fitted__():
            raise _not_fitted_error(f'{type(self).__name__} is not fitted')

    def __sklearn_is_fitted__(self):
        return _TREES(self, "trees_public_gbdt_adapter_is_fitted", (), _TREES_CONTEXT)

    @property
    def feature_importances_(self):
        """The impurity-based feature importances of the fitted model.

        Each split of each tree is credited with how much it separates the
        tree's leaf values, weighted by the training rows (and sample weights)
        on each side; the credits are summed per feature over all trees and
        normalised to sum to 1, as in scikit-learn's gradient boosting. A
        model with no effective split returns zeros. The values are computed
        when the model is fitted.

        Returns
        -------
        ndarray of shape (n_features_in_,)
            float64, non-negative, summing to 1.

        Raises
        ------
        NotFittedError
            Before ``fit``.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> X = np.random.default_rng(0).random((500, 4), dtype=np.float32)
        >>> y = (X[:, 0] > 0.5).astype(int)
        >>> clf = mojolearn.GradientBoostingClassifier(n_estimators=20).fit(X, y)
        >>> clf.feature_importances_.shape
        (4,)
        """
        return _TREES(self, "trees_gbdt_feature_importances", (), _TREES_CONTEXT)

    def __sklearn_tags__(self):
        """scikit-learn's tag protocol, read only by scikit-learn: the shared
        `_mode.ParamsMixin` answer, with the classifier marked binary-only
        (these adapters fit binary Logloss)."""
        from ._mode import ParamsMixin
        tags = ParamsMixin.__sklearn_tags__(self)
        if tags.classifier_tags is not None:
            tags.classifier_tags.multi_class = False
        return tags

    # save / load always refuse (bindings/trees_gbdt_adapter_lifecycle_door.mojo:
    # no adapter archive format; pickle keeps the adapter state). They are left
    # out of the public docs (docs-site/api_exclude.txt), never documented as a caveat.
    def save(self, path):
        return _TREES(self, "trees_public_gbdt_adapter_save", (path,), _TREES_CONTEXT)

    @classmethod
    def load(cls, path):
        return _TREES(cls, "trees_public_gbdt_adapter_load", (path,), _TREES_CONTEXT)


class GradientBoostingClassifier(_GBDTAdapter):
    """Binary gradient-boosted tree classifier with a scikit-learn interface.

    Fits :class:`GradientBoosting` with ``loss='Logloss'`` on numeric
    features and keeps the original class labels. Exactly two classes are
    required; the positive class is the larger of the two sorted labels.
    Supports sample weights in ``fit`` and ``score``, and pickling.

    Parameters
    ----------
    n_estimators, max_depth, learning_rate, l2_leaf_reg, border_count, random_state
        As in :class:`GradientBoosting`; every default is that class's
        default, so ``n_estimators=None`` means 1000 iterations and an
        automatically chosen learning rate under ``grow_policy='SymmetricTree'``.
    leaf_estimation_method, leaf_estimation_iterations, bootstrap_type, bagging_temperature, subsample
        As in :class:`GradientBoosting`.
    od_type, od_pvalue, od_wait, use_best_model, best_model_min_trees
        Overfitting detector and best-model truncation, as in
        :class:`GradientBoosting`; they need ``eval_set`` in ``fit``.
    score_function, nan_mode, random_strength, use_pointwise_searcher
        As in :class:`GradientBoosting`.
    boost_from_average, border_build_max_samples, class_weights
        As in :class:`GradientBoosting`.
    grow_policy, max_leaves, min_data_in_leaf, min_split_gain, min_child_hessian
        As in :class:`GradientBoosting`.
    feature_fraction, feature_border_type, boosting_type, fold_len_multiplier, fold_permutation_block
        As in :class:`GradientBoosting`.
    monotone_constraints, interaction_constraints, reg_alpha, max_delta_step, monotone_constraints_method, monotone_penalty
        As in :class:`GradientBoosting`: with ``grow_policy`` left at None
        the fit grows ``'Depthwise'`` trees when one of them is set; an
        explicit ``'SymmetricTree'`` raises. Constraints may name features
        by the column names of the DataFrame passed to ``fit``.
    scale_pos_weight
        As in :class:`GradientBoosting` (the classifier only).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator (``'fast'`` on Apple GPUs); None uses
        the process default. Any other value raises ``ValueError``.
    device : {None, "gpu", "cpu"}, default=None
        Where the model is fitted and predicts. None uses this
        installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``.

    All parameters are keyword-only.

    The constructor also takes CatBoost, XGBoost and LightGBM names for
    these parameters wherever the name means the same thing: for example
    ``iterations``, ``num_boost_round`` or ``num_trees`` for
    ``n_estimators``, ``eta`` for ``learning_rate``, ``depth`` for
    ``max_depth``, ``reg_lambda`` or ``lambda_l2`` for ``l2_leaf_reg``,
    ``random_seed`` or ``seed`` for ``random_state`` and
    ``colsample_bytree`` for ``feature_fraction``. The value is stored under
    Mojolearn's name, which ``get_params`` reports. Giving both names with
    different values raises ``ValueError``, and so does a name whose meaning
    differs in the other library (such as ``max_bin``,
    ``early_stopping_rounds`` or ``gamma``); the message names the parameter
    to use. The same names work in ``set_params``.

    Attributes
    ----------
    classes_ : list
        The two class labels, sorted.
    n_classes_ : int
        Always 2.
    n_features_in_ : int
    model_ : str
        The fitted model text.
    loss_curve_, test_loss_curve_, best_iteration_, stopped_early_, learning_rate_, fit_loop_
        As on :class:`GradientBoosting`.
    numeric_mode_ : str
        The numeric mode the fit used.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = np.where(X[:, 0] > 0.5, "yes", "no")
    >>> clf = mojolearn.GradientBoostingClassifier(n_estimators=100).fit(X, y)
    >>> labels = clf.predict(X)
    """
    _loss = 'Logloss'
    _estimator_type = 'classifier'
    # The native member (family 16 Gbdt, kind 0; gbdt/gbdt_member.mojo): the
    # learner's typed fit and the binary transform, for callers that run members.
    _mojolearn_member = (16, 0)

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """Fit the classifier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Numeric features.
        y : array-like of shape (n_samples,)
            Labels with exactly two distinct values; otherwise ``ValueError``.
        sample_weight : array-like of shape (n_samples,), optional
        eval_set : tuple (X_eval, y_eval) or list of one such tuple, optional
            Held-out data for the overfitting detector and ``use_best_model``. Its
            labels must be among the training labels, and ``X_eval`` must already
            have the same preprocessing as ``X`` (a scikit-learn ``Pipeline`` does
            not transform it for you).

        Returns
        -------
        self
        """
        return _TREES(self, "trees_public_gbdt_adapter_classifier_fit", (X, y, sample_weight, eval_set), _TREES_CONTEXT)

    def decision_function(self, X):
        """Return the raw float32 margin for each row.

        A positive margin favors the positive (larger) class; a zero margin
        predicts the negative class.
        """
        return _TREES(self, "trees_public_gbdt_adapter_decision", (X,), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Return float32 probabilities of shape ``(n_samples, 2)``.

        Columns are ``[negative, positive]`` in ``classes_`` order.
        """
        return _TREES(self, "trees_public_gbdt_adapter_proba", (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Return the predicted class labels, using the original label values."""
        return _TREES(self, "trees_public_gbdt_adapter_predict", (X,), _TREES_CONTEXT)

    # The accuracy is metrics.accuracy_score on the pinned-sum path.
    def score(self, X, y, sample_weight=None):
        """Return the accuracy on ``X`` and ``y``, weighted by ``sample_weight`` when given.

        Follows scikit-learn's weighted accuracy. ``y`` must have the same label
        type as the training labels; otherwise ``TypeError``.
        """
        return _TREES(self, "trees_public_gbdt_adapter_score", (X, y, sample_weight), _TREES_CONTEXT)

class GradientBoostingRegressor(_GBDTAdapter):
    """Gradient-boosted tree regressor with a scikit-learn interface.

    Fits :class:`GradientBoosting` with ``loss='RMSE'`` on numeric features.
    Predictions are float32. Supports sample weights in ``fit`` and
    ``score``, and pickling. ``class_weights`` raises
    ``NotImplementedError``.

    Parameters
    ----------
    n_estimators, max_depth, learning_rate, l2_leaf_reg, border_count, random_state
        As in :class:`GradientBoosting`; every default is that class's
        default, so ``n_estimators=None`` means 1000 iterations and an
        automatically chosen learning rate under ``grow_policy='SymmetricTree'``.
    leaf_estimation_method, leaf_estimation_iterations, bootstrap_type, bagging_temperature, subsample
        As in :class:`GradientBoosting`.
    od_type, od_pvalue, od_wait, use_best_model, best_model_min_trees
        Overfitting detector and best-model truncation, as in
        :class:`GradientBoosting`; they need ``eval_set`` in ``fit``.
    score_function, nan_mode, random_strength, use_pointwise_searcher
        As in :class:`GradientBoosting`.
    boost_from_average, border_build_max_samples, class_weights
        As in :class:`GradientBoosting`.
    grow_policy, max_leaves, min_data_in_leaf, min_split_gain, min_child_hessian
        As in :class:`GradientBoosting`.
    feature_fraction, feature_border_type, boosting_type, fold_len_multiplier, fold_permutation_block
        As in :class:`GradientBoosting`.
    monotone_constraints, interaction_constraints, reg_alpha, max_delta_step, monotone_constraints_method, monotone_penalty
        As in :class:`GradientBoosting`: with ``grow_policy`` left at None
        the fit grows ``'Depthwise'`` trees when one of them is set; an
        explicit ``'SymmetricTree'`` raises. Constraints may name features
        by the column names of the DataFrame passed to ``fit``.
    scale_pos_weight
        As in :class:`GradientBoosting` (the classifier only).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator (``'fast'`` on Apple GPUs); None uses
        the process default. Any other value raises ``ValueError``.
    device : {None, "gpu", "cpu"}, default=None
        Where the model is fitted and predicts. None uses this
        installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``.

    All parameters are keyword-only.

    The constructor also takes CatBoost, XGBoost and LightGBM names for
    these parameters wherever the name means the same thing: for example
    ``iterations``, ``num_boost_round`` or ``num_trees`` for
    ``n_estimators``, ``eta`` for ``learning_rate``, ``depth`` for
    ``max_depth``, ``reg_lambda`` or ``lambda_l2`` for ``l2_leaf_reg``,
    ``random_seed`` or ``seed`` for ``random_state`` and
    ``colsample_bytree`` for ``feature_fraction``. The value is stored under
    Mojolearn's name, which ``get_params`` reports. Giving both names with
    different values raises ``ValueError``, and so does a name whose meaning
    differs in the other library (such as ``max_bin``,
    ``early_stopping_rounds`` or ``gamma``); the message names the parameter
    to use. The same names work in ``set_params``.

    Attributes
    ----------
    n_features_in_ : int
    model_ : str
        The fitted model text.
    loss_curve_, test_loss_curve_, best_iteration_, stopped_early_, learning_rate_, fit_loop_
        As on :class:`GradientBoosting`.
    numeric_mode_ : str
        The numeric mode the fit used.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] * 2 + X[:, 1]).astype(np.float32)
    >>> reg = mojolearn.GradientBoostingRegressor(n_estimators=100).fit(X, y)
    >>> r2 = reg.score(X, y)
    """
    _loss = 'RMSE'
    _estimator_type = 'regressor'
    # The native member (family 16 Gbdt, kind 2; gbdt/gbdt_member.mojo).
    _mojolearn_member = (16, 2)

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """Fit the regressor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Numeric features.
        y : array-like of shape (n_samples,)
            Finite, nonempty float32 targets.
        sample_weight : array-like of shape (n_samples,), optional
        eval_set : tuple (X_eval, y_eval) or list of one such tuple, optional
            Held-out data for the overfitting detector and ``use_best_model``.
            ``X_eval`` must already have the same preprocessing as ``X``.

        Returns
        -------
        self
        """
        return _TREES(self, "trees_public_gbdt_adapter_regressor_fit", (X, y, sample_weight, eval_set), _TREES_CONTEXT)

    def predict(self, X):
        """Return float32 predictions of shape ``(n_samples,)``."""
        return _TREES(self, "trees_public_gbdt_adapter_regression_predict", (X,), _TREES_CONTEXT)

    # R2 is metrics.r2_score on the pinned-sum path.
    def score(self, X, y, sample_weight=None):
        """Return the R² score on ``X`` and ``y``, weighted by ``sample_weight`` when given.

        Follows scikit-learn's weighted ``r2_score``.
        """
        return _TREES(self, "trees_public_gbdt_adapter_score", (X, y, sample_weight), _TREES_CONTEXT)

# The adapters' native fit (bindings/trees_public_gbdt_fit_door.mojo) reads the
# constructor protocol it checks (`get_params`) and builds the learner class.
_native_trees_bridge.register(GradientBoostingClassifier, "gbdt_adapter", trees_gbdt_adapter_tables=dict(
    base=_GBDTAdapter, learner=GradientBoosting,
    names=tuple(name for name in inspect.signature(_GBDTAdapter.__init__).parameters if name != "self"),  # glue: the adapter's constructor parameter names, once at import
))
_native_trees_bridge.register(GradientBoostingRegressor, "gbdt_adapter")

# CatBoost / XGBoost / LightGBM parameter names (bindings/mojolearn/_boosting_param_names.py),
# one table for both adapters, built once here. The native constructor and
# set_params read it only for a keyword that is not a parameter
# (bindings/trees_gbdt_parameters_pack.mojo).
from ._boosting_param_names import parameter_name_table as _parameter_name_table
_TREES_CONTEXT['trees_gbdt_adapter_parameter_names'] = _parameter_name_table(
    tuple(name for name in inspect.signature(_GBDTAdapter.__init__).parameters if name != "self"))  # glue: the adapter's constructor parameter names, once at import

# Capture the explicit signature once; installed constructor execution is one
# native call through the shared tree signature binder.
_native_trees_bridge.connect_gbdt_parameters(
    _GBDTAdapter, (GradientBoostingClassifier, GradientBoostingRegressor), _PARAMS_METADATA_CONTEXT)
