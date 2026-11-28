# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NearestCentroid (bindings/neighbors_local_native_door.mojo).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors, _native_local_method

# ====================================================================== NearestCentroid
# Reference: scikit-learn `neighbors/_nearest_centroid.py` (1.9.0): per-class
# mean (euclidean) or per-class median (manhattan) centroids,
# `within_class_std_dev_`, the shrunken centroids (`shrink_threshold`),
# `class_prior_` ('uniform', 'empirical' or given), `predict` (the nearest
# centroid when the priors are uniform, else the discriminant),
# `decision_function` and `predict_proba` (euclidean only, as theirs).
# `deviations_`, `predict_log_proba` (their log-softmax of the
# discriminant) and `score`. DEVIATION 5201: a feature whose shrink
# scale m*s is zero gets deviation 0 where theirs divides by zero.
class NearestCentroid(_XNeighbors):
    """Nearest centroid classifier.

    Represents each class by its centroid (the per-class mean for
    ``metric='euclidean'``, the per-class median for ``'manhattan'``) and
    assigns each sample to the nearest one, following scikit-learn's
    ``NearestCentroid``, including shrunken centroids and class priors. With
    non-uniform priors, ``predict`` uses the discriminant of
    :meth:`decision_function`. Sparse input is densified. Computation is
    float32 (scikit-learn uses float64). A feature whose shrink scale is zero
    gets deviation 0 (scikit-learn divides by zero there).

    Parameters
    ----------
    metric : {'euclidean', 'manhattan'}, default 'euclidean'
        Distance used for centroids and prediction; anything else raises
        ``ValueError``.
    shrink_threshold : float or None, default None
        Threshold for shrinking centroids toward the overall centroid; None
        disables shrinking.
    priors : {'uniform', 'empirical'} or array-like of shape (n_classes,), default 'uniform'
        Class priors. ``'empirical'`` uses the class frequencies. Given priors
        must be non-negative, one per class, and are rescaled to sum to one.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    centroids_ : Array of shape (n_classes, n_features)
        Class centroids, after shrinking.
    deviations_ : Array of shape (n_classes, n_features)
        Shrunken deviations of each class centroid from the overall centroid.
    within_class_std_dev_ : Array of shape (n_features,)
        Pooled within-class standard deviation of each feature.
    class_prior_ : Array of shape (n_classes,), float64
        Class priors.
    classes_ : list
        Class labels.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int64)
    >>> clf = mojolearn.NearestCentroid().fit(X, y)
    >>> pred = clf.predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "classifier"

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 0)

    def __init__(self, metric="euclidean", *, shrink_threshold=None, priors="uniform", device=None):
        self.metric = metric
        self.shrink_threshold = shrink_threshold
        self.priors = priors
        self.device = device

    @_native_local_method
    def fit(self, X, y):
        """Fit the class centroids.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes.

        Returns
        -------
        self : NearestCentroid
            The fitted estimator.

        Raises
        ------
        ValueError
            If there are fewer than two classes, the priors are invalid, or
            every feature has zero variance.
        """
        return _NATIVE(self, _OP.family_xn_loc_nc_fit, (None, X, y), _NATIVE_CONTEXT)

    @_native_local_method
    def predict(self, X):
        """Predict the class of each sample.

        With uniform priors this is the class of the nearest centroid;
        otherwise the class with the largest :meth:`decision_function` value.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples to classify.

        Returns
        -------
        labels : Array or list of shape (n_queries,)
            Predicted class labels.
        """
        return _NATIVE(self, _OP.family_xn_loc_nc_predict, (None, X), _NATIVE_CONTEXT)

    @_native_local_method
    def decision_function(self, X):
        """Discriminant score of each sample for each class.

        Available for ``metric='euclidean'`` only; otherwise raises
        ``AttributeError``.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples to score.

        Returns
        -------
        scores : Array of shape (n_queries, n_classes), float32
            For two classes, shape (n_queries,): the second class's score
            minus the first's, positive for ``classes_[1]``.
        """
        return _NATIVE(self, _OP.family_xn_loc_nc_decision_function, (None, X), _NATIVE_CONTEXT)

    @_native_local_method
    def predict_proba(self, X):
        """Class probabilities: the softmax of :meth:`decision_function`.

        Available for ``metric='euclidean'`` only.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples to score.

        Returns
        -------
        proba : Array of shape (n_queries, n_classes)
            Probabilities, columns in the order of ``classes_``.
        """
        return _NATIVE(self, _OP.family_xn_loc_nc_predict_proba, (None, X), _NATIVE_CONTEXT)

    @_native_local_method
    def predict_log_proba(self, X):
        """Log class probabilities: the log-softmax of :meth:`decision_function`.

        Available for ``metric='euclidean'`` only.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples to score.

        Returns
        -------
        log_proba : Array of shape (n_queries, n_classes), float32
        """
        return _NATIVE(self, _OP.family_xn_loc_nc_predict_log_proba, (None, X), _NATIVE_CONTEXT)

    @_native_local_method
    def score(self, X, y, sample_weight=None):
        """Mean accuracy of :meth:`predict` on the given data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
        sample_weight : array-like of shape (n_samples,) or None, default None
            Sample weights.

        Returns
        -------
        score : float
            (Weighted) fraction of correct predictions.
        """
        return _NATIVE(self, _OP.family_xn_loc_nc_score, (None, X, y, sample_weight), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


