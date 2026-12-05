# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DARTRegressor and DARTClassifier (bindings/trees_public_dart_door.mojo).

Their public names are held by `_expansion_trees.py`, which imports this
module, registers them with the native owner and connects their native
constructors; `_trees_common.py` holds the bases and the owner.
"""
from . import _native_trees_bridge
from ._trees_common import (_TREES, _TREES_CONTEXT, _OP, _TreesEnsembleBase, _BoostClassifierScore,
                            _BoostRegressorScore)

# --------------------------------------------------------------------- DART
# Reference: LightGBM `src/boosting/dart.hpp` (DART::DroppingTrees,
# ::Normalize, ::TrainOneIter) over `gbdt.cpp`'s boosting loop, with
# `regression_objective.hpp` (L2), `binary_objective.hpp` (logloss, sigmoid
# 1) and `multiclass_objective.hpp` (MulticlassSoftmax: one tree per class
# per iteration, h = K / (K - 1) p (1 - p), start log(class prior)) for the
# gradients. Carried: drop_rate, max_drop, skip_drop, uniform_drop,
# xgboost_dart_mode, drop_seed, the tree weights and their normalisation
# (per iteration: a dropped iteration drops all of its K trees), the leaf
# values of `CalculateSplittedLeafOutput` -ThresholdL1(sum g, reg_alpha) /
# (sum h + reg_lambda) clipped to max_delta_step, per-tree feature sampling
# (colsample_bytree, `col_sampler.hpp` GetCnt: round(d * fraction), at least
# 1) and row bagging (subsample every subsample_freq iterations; the tree and
# its leaf values see the bag, every row's score moves, `bagging.hpp`).
# DEVIATIONS: each tree is the forest builder's (level-order, quantile bins,
# `num_leaves` as cuML's `max_leaves` cap) fitted by squared error to -g,
# where LightGBM grows leaf-wise on the g/h histogram gain (so
# min_child_weight, LightGBM's min_sum_hessian_in_leaf, is refused); the leaf
# VALUES are LightGBM's. Every draw comes from the lane's counter RNG (drops
# seeded by drop_seed; the bag, one Bernoulli(subsample) per row in row order,
# by bagging_seed; the feature subset, a sorted draw without replacement, by
# feature_fraction_seed), not LightGBM's LCG; the average / log-odds /
# log-prior start is a constant outside the trees (never dropped), where
# LightGBM folds it into tree 0's bias.
class _DARTBase(_TreesEnsembleBase):
    #: Takes `device=`: every operation runs in the estimator's run context (its
    #: device route, bindings/trees_route_boundary_door.mojo); the check builds
    #: the other side as the same estimator on the other device, in this process.
    _mojolearn_device = True
    vendor_used = _native_trees_bridge.device_vendor_used
    _KIND = 0
    #: DART's own binding (the DART entry and the DART member entry,
    #: bindings/_mojolearn_dart.mojo; the x_trees binding's until lane
    #: binding-split-e-1, 2026-11-28): `numeric_mode_used` reads its tier. The
    #: glue steps of the round still run on the x_trees image (the door's `_xt`).
    _BINDING = "_mojolearn_dart"

    # -------------------------------------------- lane/apple-fast-dart
    # The boosting round on the device (xtrees/dart_device.mojo): FAST on
    # every GPU vendor (Apple since lane/apple-fast-dart, NVIDIA and AMD since
    # lane cpu2-l5-trees) and, since lane fam2-forests, every IDENTICAL build
    # (GPU kernels and the host twin xtrees/dart_host.mojo);
    # the only builds that register x_trees_dart_open; lane py-runtime-b deleted
    # main's host loop `_boost_loop`, so the round is required). The score, gradients and leaf values are
    # float32 on the device and the dropped trees come off and go back as
    # one gathered sum per row (the docstring of dart_device.mojo).
    _DART_VALUES_CAP = 1 << 26

class DARTRegressor(_DARTBase):
    """Gradient boosting with DART dropout, squared-error loss.

    Follows LightGBM's ``boosting="dart"`` with the L2 objective: in each
    iteration a random subset of the earlier trees is dropped while the new
    tree is fitted, and the trees are then renormalized. ``predict`` returns
    the raw score as float64. ``X`` and ``y`` are read as float32.

    Each tree is grown by the forest builder (level-order, quantile bins) on
    the negative gradient; leaf values follow LightGBM (the L1/L2-regularized
    Newton step, clipped by ``max_delta_step``). The draws (dropout, bagging,
    feature sampling) come from mojolearn's own random generator, not
    LightGBM's, and the starting score is a constant kept outside the trees.
    A fit with ``n_estimators * n_classes * (2 * num_leaves - 1)`` above
    2**26, or ``num_leaves`` above 32768, raises ``NotImplementedError``.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting iterations; must be at least 1.
    learning_rate : float, default=0.1
        Shrinkage; must be > 0.
    num_leaves : int, default=31
        Maximum leaves per tree, applied as a cap on level-order growth
        (LightGBM grows leaf-wise), so trees can differ from LightGBM's.
    max_depth : int, default=-1
        Maximum tree depth; -1 or any value <= 0 means no limit.
    min_child_samples : int, default=20
        Minimum number of rows in each leaf.
    reg_lambda : float, default=0.0
        L2 regularization on leaf values; must be >= 0.
    max_bin : int, default=255
        Number of quantile bins per feature used for the split search.
    drop_rate : float, default=0.1
        Fraction of earlier trees dropped each iteration, in [0, 1].
    max_drop : int, default=50
        Maximum number of trees dropped per iteration.
    skip_drop : float, default=0.5
        Probability of skipping the dropout in an iteration, in [0, 1].
    xgboost_dart_mode : bool, default=False
        Use XGBoost's DART normalization.
    uniform_drop : bool, default=False
        Drop trees uniformly instead of in proportion to their weights.
    drop_seed : int, default=4
        Seed for the dropout draws.
    random_state : int or None, default=None
        Seed for the trees. None means seed 0.
    reg_alpha : float, default=0.0
        L1 regularization on leaf values; must be >= 0.
    max_delta_step : float, default=0.0
        Clip on each leaf value; 0 means no clip.
    colsample_bytree : float, default=1.0
        Fraction of features sampled for each tree, in (0, 1].
    subsample : float, default=1.0
        Fraction of rows bagged, in (0, 1]; used when ``subsample_freq > 0``.
    subsample_freq : int, default=0
        Re-draw the row bag every this many iterations; 0 disables bagging.
    feature_fraction_seed : int, default=2
        Seed for the per-tree feature sampling.
    bagging_seed : int, default=3
        Seed for the row bagging.
    numeric_mode : {"identical", "fast"} or None, default=None
        Numeric mode for this estimator. None uses the process default (see
        ``mojolearn.set_numeric_mode``). ``"fast"`` applies on Apple GPUs
        only.
    device : {None, "gpu", "cpu"}, default=None
        Where the model is fitted and predicts. None uses this
        installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``.

    Attributes
    ----------
    init_score_ : float or list of float
        Starting score (one per class for more than two classes).
    tree_weights_ : list of float
        Final weight of each tree after DART normalization.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ rng.random(8, dtype=np.float32)
    >>> model = mojolearn.DARTRegressor(n_estimators=50).fit(X, y)
    >>> pred = model.predict(X)
    """
    score = _BoostRegressorScore.score
    _estimator_type = "regressor"
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True
    _KIND = 0
    # The member ABI mark (core/member_abi.mojo, family 17 MEMBER_FAMILY_DART): fit and predict run native
    # inside a meta-estimator (gbdt/dart_member.mojo).
    _mojolearn_member = (17, 1)

    def __init__(self, *, n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1,
                 min_child_samples=20, reg_lambda=0.0, max_bin=255, drop_rate=0.1, max_drop=50,
                 skip_drop=0.5, xgboost_dart_mode=False, uniform_drop=False, drop_seed=4, random_state=None,
                 reg_alpha=0.0, max_delta_step=0.0, colsample_bytree=1.0, subsample=1.0, subsample_freq=0,
                 feature_fraction_seed=2, bagging_seed=3, numeric_mode=None, device=None):
        # The checks and the stored parameters are the native owner's
        # (bindings/trees_boost_constructor_native_pack.mojo `dart_construct`).
        _TREES(self, _OP.trees_dart_construct, (
            n_estimators, learning_rate, num_leaves, max_depth, min_child_samples, reg_lambda, max_bin,
            drop_rate, max_drop, skip_drop, xgboost_dart_mode, uniform_drop, drop_seed, random_state,
            reg_alpha, max_delta_step, colsample_bytree, subsample, subsample_freq, feature_fraction_seed,
            bagging_seed, numeric_mode, device), _TREES_CONTEXT)

    def fit(self, X, y):
        """Fit the boosted trees on ``X`` (n_samples, n_features) and target ``y``.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y, None), _TREES_CONTEXT)

    def predict(self, X):
        """Raw boosted score of each row, float64."""
        return _TREES(self, _OP.trees_public_boost_predict, (X,), _TREES_CONTEXT)

class DARTClassifier(_DARTBase):
    """Gradient boosting with DART dropout, classification.

    Follows LightGBM's ``boosting="dart"``: binary log loss for two classes,
    multiclass softmax (one tree per class per iteration) for more. In each
    iteration a random subset of the earlier iterations is dropped while the
    new trees are fitted, and the trees are then renormalized. ``X`` is read
    as float32.

    Each tree is grown by the forest builder (level-order, quantile bins) on
    the negative gradient; leaf values follow LightGBM (the L1/L2-regularized
    Newton step, clipped by ``max_delta_step``). The draws (dropout, bagging,
    feature sampling) come from mojolearn's own random generator, not
    LightGBM's, and the starting score is a constant kept outside the trees.
    A fit with ``n_estimators * n_classes * (2 * num_leaves - 1)`` above
    2**26, or ``num_leaves`` above 32768, raises ``NotImplementedError``.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting iterations; must be at least 1.
    learning_rate : float, default=0.1
        Shrinkage; must be > 0.
    num_leaves : int, default=31
        Maximum leaves per tree, applied as a cap on level-order growth
        (LightGBM grows leaf-wise), so trees can differ from LightGBM's.
    max_depth : int, default=-1
        Maximum tree depth; -1 or any value <= 0 means no limit.
    min_child_samples : int, default=20
        Minimum number of rows in each leaf.
    reg_lambda : float, default=0.0
        L2 regularization on leaf values; must be >= 0.
    max_bin : int, default=255
        Number of quantile bins per feature used for the split search.
    drop_rate : float, default=0.1
        Fraction of earlier trees dropped each iteration, in [0, 1].
    max_drop : int, default=50
        Maximum number of trees dropped per iteration.
    skip_drop : float, default=0.5
        Probability of skipping the dropout in an iteration, in [0, 1].
    xgboost_dart_mode : bool, default=False
        Use XGBoost's DART normalization.
    uniform_drop : bool, default=False
        Drop trees uniformly instead of in proportion to their weights.
    drop_seed : int, default=4
        Seed for the dropout draws.
    random_state : int or None, default=None
        Seed for the trees. None means seed 0.
    reg_alpha : float, default=0.0
        L1 regularization on leaf values; must be >= 0.
    max_delta_step : float, default=0.0
        Clip on each leaf value; 0 means no clip.
    colsample_bytree : float, default=1.0
        Fraction of features sampled for each tree, in (0, 1].
    subsample : float, default=1.0
        Fraction of rows bagged, in (0, 1]; used when ``subsample_freq > 0``.
    subsample_freq : int, default=0
        Re-draw the row bag every this many iterations; 0 disables bagging.
    feature_fraction_seed : int, default=2
        Seed for the per-tree feature sampling.
    bagging_seed : int, default=3
        Seed for the row bagging.
    numeric_mode : {"identical", "fast"} or None, default=None
        Numeric mode for this estimator. None uses the process default (see
        ``mojolearn.set_numeric_mode``). ``"fast"`` applies on Apple GPUs
        only.
    device : {None, "gpu", "cpu"}, default=None
        Where the model is fitted and predicts. None uses this
        installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels seen in ``fit``.
    init_score_ : float or list of float
        Starting score (one per class for more than two classes).
    tree_weights_ : list of float
        Final weight of each tree after DART normalization.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] + X[:, 1] > 1.0).astype(np.int32)
    >>> model = mojolearn.DARTClassifier(n_estimators=50).fit(X, y)
    >>> proba = model.predict_proba(X)
    """
    score = _BoostClassifierScore.score
    _estimator_type = "classifier"
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True
    _KIND = 1
    # The member ABI mark (core/member_abi.mojo, family 17 MEMBER_FAMILY_DART): fit and predict run native
    # inside a meta-estimator (gbdt/dart_member.mojo).
    _mojolearn_member = (17, 0)

    def __init__(self, *, n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1,
                 min_child_samples=20, reg_lambda=0.0, max_bin=255, drop_rate=0.1, max_drop=50,
                 skip_drop=0.5, xgboost_dart_mode=False, uniform_drop=False, drop_seed=4, random_state=None,
                 reg_alpha=0.0, max_delta_step=0.0, colsample_bytree=1.0, subsample=1.0, subsample_freq=0,
                 feature_fraction_seed=2, bagging_seed=3, numeric_mode=None, device=None):
        # The checks and the stored parameters are the native owner's
        # (bindings/trees_boost_constructor_native_pack.mojo `dart_construct`).
        _TREES(self, _OP.trees_dart_construct, (
            n_estimators, learning_rate, num_leaves, max_depth, min_child_samples, reg_lambda, max_bin,
            drop_rate, max_drop, skip_drop, xgboost_dart_mode, uniform_drop, drop_seed, random_state,
            reg_alpha, max_delta_step, colsample_bytree, subsample, subsample_freq, feature_fraction_seed,
            bagging_seed, numeric_mode, device), _TREES_CONTEXT)

    def fit(self, X, y):
        """Fit the boosted trees on ``X`` (n_samples, n_features) and labels ``y``.

        At least two classes are required.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y, None), _TREES_CONTEXT)

    def decision_function(self, X):
        """Raw boosted scores, float64.

        Shape (n_samples,) for two classes (the log-odds of ``classes_[1]``),
        (n_samples, n_classes) otherwise.
        """
        return _TREES(self, _OP.trees_public_boost_decision_function, (X,), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities, float64, shape (n_samples, n_classes).

        For two classes the columns are ``[1 - p, p]`` with ``p`` the sigmoid
        of the raw score; for more, the softmax of the per-class raw scores.
        """
        return _TREES(self, _OP.trees_public_boost_predict_proba, (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the class with the highest score."""
        return _TREES(self, _OP.trees_public_boost_predict, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds these classes' public names,
# registers them with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The boosted ensembles' native owner (bindings/trees_public_boost_door.mojo):
# each class's schema, once at import.
_native_trees_bridge.register_boost(DARTClassifier, "dart_classifier")
_native_trees_bridge.register_boost(DARTRegressor, "dart_regressor")
# glue: set_params rebuilds these through their native constructors with no
# Python __init__ frame (bindings/mojolearn/_mode.py `_connect_native_init`);
# the argument tuple mirrors the __init__ body of the classes above.
from ._mode import _connect_native_init  # noqa: E402
_DART_INIT_ARGS = (
    "n_estimators", "learning_rate", "num_leaves", "max_depth", "min_child_samples", "reg_lambda", "max_bin",
    "drop_rate", "max_drop", "skip_drop", "xgboost_dart_mode", "uniform_drop", "drop_seed", "random_state",
    "reg_alpha", "max_delta_step", "colsample_bytree", "subsample", "subsample_freq", "feature_fraction_seed",
    "bagging_seed", "numeric_mode", "device")
_connect_native_init(DARTRegressor, _TREES, _OP.trees_dart_construct, _DART_INIT_ARGS, _TREES_CONTEXT)
_connect_native_init(DARTClassifier, _TREES, _OP.trees_dart_construct, _DART_INIT_ARGS, _TREES_CONTEXT)
from . import _expansion_trees  # noqa: E402,F401
