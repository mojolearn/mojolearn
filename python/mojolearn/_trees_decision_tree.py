# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DecisionTreeClassifier and DecisionTreeRegressor: one tree of the random
forest builder, their save and digest schemas and their native registration.

Their public names are held by `_expansion_trees.py` (and `tree.py`), which
imports this module; `_trees_common.py` holds the native owners.
"""
# glue: once at import: the classes keep `mojolearn._expansion_trees` as their
# module (`_trees_common`).
globals()["__name__"] = __package__ + "._expansion_trees"
from .randomforest import (
    RandomForestClassifier, RandomForestRegressor,
    _MODEL_FORMATS as _RF_MODEL_FORMATS, _SAVE_SCHEMA as _RF_SAVE_SCHEMA,
)
from ._forest_protocol import forest_estimator
from . import _digest_fields, _native_archive_bridge, _native_trees_bridge
from ._trees_common import _ARCHIVE, _ARCHIVE_CONTEXT, _TREES, _TREES_CONTEXT, _OP

# ----------------------------------------------------------------- helpers
# ----------------------------------------------------------- decision trees
# Reference: scikit-learn `sklearn/tree/_classes.py` (DecisionTreeClassifier
# :716, DecisionTreeRegressor :1100, BaseDecisionTree.fit :230). The learner
# is the RF builder (`ensemble/`, cuML's batched level algorithm) run as ONE
# tree, no bootstrap, every feature: sklearn's CART, with two differences said
# out loud: splits are searched over `n_bins` per-feature quantiles (cuML's
# rule, default 128), not every midpoint; and `splitter='random'` and
# `max_leaf_nodes` (best-first growth) are refused by name.


# `_dt_common` (the splitter and best-first refusals) is the native owner's
# `_rf_arguments` (bindings/trees_public_forest_door.mojo), run at fit on
# the stored parameters; lane py-trees (2026-11-14) deleted its Python copy.


class _TreeSave:
    """The single trees' `save` (one native call), shared by both.
    Each owner binds these functions into its own namespace (`name = Holder.name`)
    instead of inheriting them: the native integrity checks walk every class's
    ancestry on each call, so an extra base would add work to every call."""

    def save(self, path):
        """Save the fitted tree to ``path``.

        Raises ``NotImplementedError`` for a tree fitted with
        ``splitter="random"``.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)


# sample_weight goes through the weighted RF fit entry (the weighted
# objective; its CPU restatement is ensemble/host/rf_oracle.mojo).
@forest_estimator("classifier")
class DecisionTreeClassifier(RandomForestClassifier):
    """A single classification tree (CART).

    Follows scikit-learn's ``DecisionTreeClassifier``: one tree grown on every
    row (no bootstrap) and, by default, every feature. Split thresholds are
    searched over ``n_bins`` per-feature quantile bins (cuML's rule) rather
    than every midpoint, so thresholds can differ from scikit-learn's.
    ``X`` is read as float32; NaN or infinity in ``X`` raises ``ValueError``.

    Parameters
    ----------
    criterion : {"gini", "entropy", "log_loss"}, default="gini"
        Split quality measure. ``"log_loss"`` is the same as ``"entropy"``.
    splitter : {"best", "random"}, default="best"
        ``"best"`` searches the quantile bins of every candidate feature.
        ``"random"`` grows one extremely randomized tree (one random threshold
        per candidate feature), the builder of ``ExtraTreesClassifier``.
    max_depth : int or None, default=None
        Maximum depth of the tree. None grows until the other stopping rules
        apply.
    min_samples_split : int, default=2
        Minimum number of rows a node needs before it can be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight (of all rows when no
        ``sample_weight`` is given) required in each leaf, in [0.0, 0.5].
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features considered per split: an int count, a fraction in
        (0, 1], ``"sqrt"``, ``"log2"``, or None for every feature.
    random_state : int or None, default=None
        Seed for the random draws. None means seed 0, so repeated fits give
        the same tree (unlike scikit-learn, where None draws a fresh seed).
    max_leaf_nodes : int or None, default=None
        Grow best-first to at most this many leaves. Supported only with
        ``splitter="random"``; with ``splitter="best"`` it raises
        ``NotImplementedError``.
    min_impurity_decrease : float, default=0.0
        A node is split only if the split decreases impurity by at least this
        much.
    class_weight : dict, "balanced" or None, default=None
        Per-class weights, multiplied into ``sample_weight``.
        ``"balanced_subsample"`` is not supported.
    ccp_alpha : float, default=0.0
        Only 0.0 is accepted; cost-complexity pruning is not implemented and
        any other value raises ``NotImplementedError``.
    monotonic_cst : None, default=None
        Only None is accepted; monotonic constraints raise
        ``NotImplementedError``.
    n_bins : int, default=128
        Number of quantile bins per feature used for the split search.
    device : {None, "gpu", "cpu"}, default=None
        Where the tree is fitted and predicts. None uses this installation's
        device, ``"cpu"`` runs on the CPU and ``"gpu"`` requires a GPU
        installation. Other values raise ``ValueError``.
    inference_engine : {"auto", "sequential", "parallel_groves"}, default="auto"
        Prediction kernel. ``"auto"`` lets the library choose; in identical
        mode it predicts as ``"sequential"``.
    numeric_mode : {"identical", "fast"} or None, default=None
        Numeric mode for this estimator. None uses the process default (see
        ``mojolearn.set_numeric_mode``). ``"fast"`` applies on Apple GPUs
        only.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels seen in ``fit``.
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
    >>> model = mojolearn.DecisionTreeClassifier(max_depth=4).fit(X, y)
    >>> proba = model.predict_proba(X)
    """
    # The member ABI mark (core/member_abi.mojo, family 13 MEMBER_FAMILY_TREE): fit and predict run native
    # inside a meta-estimator (xtrees/tree_member.mojo).
    _mojolearn_member = (13, 0)
    save = _TreeSave.save

    def __init__(
        self,
        *,
        criterion="gini",
        splitter="best",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=None,
        random_state=None,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        class_weight=None,
        ccp_alpha=0.0,
        monotonic_cst=None,
        n_bins=128,
        device=None,
        inference_engine="auto",
        numeric_mode=None,
    ):
        # Signature only: `forest_estimator` installs the native constructor
        # (parameters stored as given), and the checks run at fit.
        pass

    def fit(self, X, y, sample_weight=None):
        """Fit the tree.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, read as float32.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes are required.
        sample_weight : array-like of shape (n_samples,), default=None
            Per-row weights, multiplied into the ``class_weight`` row weights.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_forest_fit, (X, y, sample_weight, False, None), _TREES_CONTEXT)

    def get_depth(self):
        """Return the depth of the fitted tree."""
        return _TREES(self, _OP.trees_public_forest_depth, (), _TREES_CONTEXT)

    def get_n_leaves(self):
        """Return the number of leaves of the fitted tree."""
        return _TREES(self, _OP.trees_public_forest_n_leaves, (), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities: the class distribution of each row's leaf.

        Returns an array of shape (n_samples, n_classes), columns in the
        order of ``classes_``.
        """
        return _TREES(self, _OP.trees_public_forest_proba, (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the class label of each row of ``X``."""
        return _TREES(self, _OP.trees_public_forest_predict, (X,), _TREES_CONTEXT)


# sample_weight goes through the weighted regressor entry
# (rf_regressor_fit_weighted). n_bins=None resolves at fit through `_dt_tier_bins`.
@forest_estimator("regressor")
class DecisionTreeRegressor(RandomForestRegressor):
    """A single regression tree (CART).

    Follows scikit-learn's ``DecisionTreeRegressor``: one tree grown on every
    row (no bootstrap) and, by default, every feature. Split thresholds are
    searched over per-feature quantile bins (cuML's rule) rather than every
    midpoint, so thresholds can differ from scikit-learn's. ``X`` and ``y``
    are read as float32.

    Parameters
    ----------
    criterion : {"squared_error", "mse", "poisson", "gamma", "inverse_gaussian"}, default="squared_error"
        Split quality measure. ``"mse"`` is the same as ``"squared_error"``.
        ``"absolute_error"`` and ``"friedman_mse"`` raise
        ``NotImplementedError``.
    splitter : {"best", "random"}, default="best"
        ``"best"`` searches the quantile bins of every candidate feature.
        ``"random"`` grows one extremely randomized tree (one random threshold
        per candidate feature), the builder of ``ExtraTreesRegressor``.
    max_depth : int or None, default=None
        Maximum depth of the tree. None grows until the other stopping rules
        apply.
    min_samples_split : int, default=2
        Minimum number of rows a node needs before it can be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Minimum fraction of the total sample weight (of all rows when no
        ``sample_weight`` is given) required in each leaf, in [0.0, 0.5].
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features considered per split: an int count, a fraction in
        (0, 1], ``"sqrt"``, ``"log2"``, or None for every feature.
    random_state : int or None, default=None
        Seed for the random draws. None means seed 0, so repeated fits give
        the same tree (unlike scikit-learn, where None draws a fresh seed).
    max_leaf_nodes : int or None, default=None
        Grow best-first to at most this many leaves. Supported only with
        ``splitter="random"``; with ``splitter="best"`` it raises
        ``NotImplementedError``.
    min_impurity_decrease : float, default=0.0
        A node is split only if the split decreases impurity by at least this
        much.
    ccp_alpha : float, default=0.0
        Only 0.0 is accepted; cost-complexity pruning is not implemented and
        any other value raises ``NotImplementedError``.
    monotonic_cst : None, default=None
        Only None is accepted; monotonic constraints raise
        ``NotImplementedError``.
    n_bins : int or None, default=None
        Number of quantile bins per feature used for the split search. None
        uses the numeric mode's default: 128, or 256 in fast mode.
    device : {None, "gpu", "cpu"}, default=None
        Where the tree is fitted and predicts. None uses this installation's
        device, ``"cpu"`` runs on the CPU and ``"gpu"`` requires a GPU
        installation. Other values raise ``ValueError``.
    inference_engine : {"auto", "sequential", "parallel_groves"}, default="auto"
        Prediction kernel. ``"auto"`` lets the library choose; in identical
        mode it predicts as ``"sequential"``.
    numeric_mode : {"identical", "fast"} or None, default=None
        Numeric mode for this estimator. None uses the process default (see
        ``mojolearn.set_numeric_mode``). ``"fast"`` applies on Apple GPUs
        only.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ rng.random(8, dtype=np.float32)
    >>> model = mojolearn.DecisionTreeRegressor(max_depth=6).fit(X, y)
    >>> pred = model.predict(X)
    """
    # The member ABI mark (core/member_abi.mojo, family 13 MEMBER_FAMILY_TREE): fit and predict run native
    # inside a meta-estimator (xtrees/tree_member.mojo).
    _mojolearn_member = (13, 1)
    save = _TreeSave.save

    def __init__(
        self,
        *,
        criterion="squared_error",
        splitter="best",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=None,
        random_state=None,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        ccp_alpha=0.0,
        monotonic_cst=None,
        n_bins=None,
        device=None,
        inference_engine="auto",
        numeric_mode=None,
    ):
        # Signature only: `forest_estimator` installs the native constructor
        # (parameters stored as given), and the checks run at fit.
        pass

    def fit(self, X, y, sample_weight=None):
        """Fit the tree.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, read as float32.
        y : array-like of shape (n_samples,)
            Target values.
        sample_weight : array-like of shape (n_samples,), default=None
            Per-row weights.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_forest_fit, (X, y, sample_weight, False, None), _TREES_CONTEXT)

    def get_depth(self):
        """Return the depth of the fitted tree."""
        return _TREES(self, _OP.trees_public_forest_depth, (), _TREES_CONTEXT)

    def get_n_leaves(self):
        """Return the number of leaves of the fitted tree."""
        return _TREES(self, _OP.trees_public_forest_n_leaves, (), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the target of each row of ``X``."""
        return _TREES(self, _OP.trees_public_forest_predict, (X,), _TREES_CONTEXT)


# A tree saves in the random forest format, refusing a splitter='random'
# tree first (bindings/archive_schema_native_door.mojo runs the schema); `load`
# is the random forest's one native call.
_TREE_SAVE_SCHEMA = (
    ("refuse_set", "_random_inner", "NotImplementedError",
     "a splitter='random' tree saves through ExtraTrees; not carried yet"),
    *_RF_SAVE_SCHEMA,
)
_native_archive_bridge.register(DecisionTreeClassifier, _RF_MODEL_FORMATS, _TREE_SAVE_SCHEMA)
_native_archive_bridge.register(DecisionTreeRegressor, _RF_MODEL_FORMATS, _TREE_SAVE_SCHEMA)
# `digest_` of a tree is hashed from its fitted tree arrays, which a
# splitter='random' tree holds like any other (its inner forest's flat model
# is the tree's own): the same members as the file, without the save refusal.
# A random-splitter tree answers through the extra-trees engine, so it carries
# one more member that says so.
_TREE_DIGEST_SCHEMA = (
    *_RF_SAVE_SCHEMA,
    ("when_set", "_random_inner", (("format", "splitter", "random"),)),
)
_digest_fields.schema(DecisionTreeClassifier, _TREE_DIGEST_SCHEMA)
_digest_fields.schema(DecisionTreeRegressor, _TREE_DIGEST_SCHEMA)
_native_trees_bridge.register(DecisionTreeClassifier, "dt_classifier")
_native_trees_bridge.register(DecisionTreeRegressor, "dt_regressor")


# glue: once at import. The trees door holds these classes' public names,
# registers the ensembles with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_trees")
