# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RandomTreesEmbedding (bindings/trees_public_boost_door.mojo).

Its public name is held by `_expansion_trees.py`, which imports this module
and registers it with the native owner; `_trees_common.py` holds the base
and the owner.
"""
from . import _native_trees_bridge
from ._trees_common import _TREES, _TREES_CONTEXT, _OP, _TreesEnsembleBase
from ._feature_names import names_rule, TREES_EMBEDDING

# ----------------------------------------------------- RandomTreesEmbedding
# Reference: scikit-learn `sklearn/ensemble/_forest.py` RandomTreesEmbedding
# (:2700; fit :2870 draws y ~ U(0, 1) and fits ExtraTreeRegressor members
# with max_features=1; transform :2960 one-hot encodes `apply`, the leaves
# of each tree in node order). The members are this library's
# ExtraTreesRegressor (one fit of n_estimators trees); y is drawn from the
# lane's counter RNG. DEVIATION: the output is a dense float64 Array;
# `sparse_output=True` (sklearn's default) is refused by name, there being no
# sparse container in the NumPy-free layer.
class RandomTreesEmbedding(_TreesEnsembleBase):
    """An unsupervised embedding by totally random trees.

    Follows scikit-learn's ``RandomTreesEmbedding``: a forest of extremely
    randomized trees (one random feature per split) is fitted to uniform
    random targets, and ``transform`` one-hot encodes the leaf each row
    reaches in every tree. Unlike scikit-learn, the output is a dense float64
    array; ``sparse_output=True`` raises ``NotImplementedError``.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_depth : int, default=5
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum number of rows a node needs before it can be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each leaf.
    min_weight_fraction_leaf : float, default=0.0
        Stored for scikit-learn compatibility; not used by the fit.
    max_leaf_nodes : int or None, default=None
        Grow each tree best-first to at most this many leaves.
    min_impurity_decrease : float, default=0.0
        A node is split only if the split decreases impurity by at least this
        much.
    sparse_output : bool, default=False
        Only False is accepted.
    n_jobs : None, default=None
        Only None is accepted.
    random_state : int or None, default=None
        Seed for the random targets and the trees. None means seed 0. A
        ``RandomState`` object raises ``ValueError``.
    verbose : int, default=0
        Only 0 is accepted.
    warm_start : bool, default=False
        Only False is accepted.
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
    forest_ : ExtraTreesRegressor
        The fitted forest.
    n_trees_ : int
        Number of trees.
    ``n_output_features_`` : int
        Width of the embedding: the total number of leaves.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> emb = mojolearn.RandomTreesEmbedding(n_estimators=10, random_state=0).fit_transform(X)
    """

    #: Takes `device=`: every operation runs in the estimator's run context (its
    #: device route, bindings/trees_route_boundary_door.mojo) and its forest
    #: stores the same device.
    _mojolearn_device = True
    vendor_used = _native_trees_bridge.device_vendor_used
    #: the native lifecycle owner (trees_public_boost_*) tracks fits and validates inputs;
    #: no Python fit-tracking or output wrappers are installed
    _mojolearn_native_public = True

    def __init__(self, n_estimators=100, *, max_depth=5, min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_leaf_nodes=None, min_impurity_decrease=0.0,
                 sparse_output=False, n_jobs=None, random_state=None, verbose=0, warm_start=False,
                 numeric_mode=None):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.sparse_output = sparse_output
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.numeric_mode = numeric_mode

    # sk-edges: no `sample_weight` parameter. The totally random trees here
    # take no row weights (scikit-learn drops zero-weight rows from every node
    # and weighs the leaf limits), so an advertised parameter could only
    # refuse; it is left out until the builder takes weights.
    def fit(self, X, y=None):
        """Fit the random trees on ``X`` (n_samples, n_features).

        ``y`` is ignored.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_boost_fit, (X, y), _TREES_CONTEXT)

    def apply(self, X):
        """Leaf reached by each row in each tree.

        Returns an int32 array of shape (n_samples, n_trees) of node ids,
        numbered within each tree.
        """
        return _TREES(self, _OP.trees_public_boost_apply, (X,), _TREES_CONTEXT)

    #: Output names `randomtreesembedding_<tree>_<leaf>`, scikit-learn's (bindings/feature_names_pack.mojo);
    #: with it the class has `set_output`.
    get_feature_names_out = names_rule(TREES_EMBEDDING)

    def transform(self, X):
        """One-hot encode the leaves of ``X``.

        Returns a dense float64 array of shape
        (n_samples, ``n_output_features_``).
        """
        return _TREES(self, _OP.trees_public_boost_transform, (X,), _TREES_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit on ``X``, then return ``transform(X)``."""
        return _TREES(self, _OP.trees_public_boost_fit_transform, (X, y), _TREES_CONTEXT)


# glue: once at import. The trees door holds this class's public name,
# registers it with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The ensemble's native owner (bindings/trees_public_boost_door.mojo): its
# schema, once at import.
_native_trees_bridge.register_boost(RandomTreesEmbedding, "rte")
from . import _expansion_trees  # noqa: E402,F401
