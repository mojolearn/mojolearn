# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cluster expansion's shared part: the family owner connection
(`_NATIVE`, `_NATIVE_CONTEXT`), the `x_cluster` entry numbers, and the
`_XCluster` base and `_CentersMixin` every cluster algorithm module builds on.

`_expansion_cluster.py` is the door that holds the public names and the
family's fixed tables; each algorithm's class lives in its own module
(`_cluster_<algorithm>.py`).
"""
from . import _backend, _buffer
from ._array import Array
from ._mode import NumericModeMixin
from . import _native_family_bridge
from . import _digest_rows_cluster  # noqa: F401 - the cluster expansion's digest rows, before any class

# The compiled family owners, connected once at import: the centers'
# predict/transform/score, MeanShift and AffinityPropagation predict and
# BisectingKMeans' tree predict (bindings/cluster_public_native_pack.mojo), and the fits,
# partial_fit, fit_predict and fit_transform of MiniBatchKMeans,
# BisectingKMeans, MeanShift, OPTICS and AffinityPropagation
# (bindings/cluster_fit_public_native_pack.mojo) are one native call each, handed the
# binding selected by the shared native provider after admission.
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("cluster")

# x_cluster/entries.mojo: the entry numbers of `x_cluster_call`
_E_NEAREST, _E_DISTANCES, _E_MINIBATCH, _E_BISECT, _E_BISECT_PREDICT, _E_MEANSHIFT, _E_OPTICS, _E_AFFINITY, _E_BGMM, _E_BGMM_SCORE, _E_MINIBATCH_PARTIAL = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10


# The input, aux-block, weight and seed admission and the shared call
# (`_f32`, `_aux`, `_weights`, `_seed`, `_XCluster._call`) are native:
# bindings/mixture_public_native_pack.mojo and bindings/cluster_fit_public_native_pack.mojo
# (lane pyout-small-families deleted the uncalled Python copies).


class _XCluster(NumericModeMixin):
    """The lane's shared call: `x_cluster_call` on `_mojolearn_x_cluster`
    (the CPU host binding `_mojolearn_x_cluster_host` on a CPU-only install)."""
    _mojolearn_native_public = True
    _BINDING = "_mojolearn_x_cluster"


class _CentersMixin:
    """predict / transform / score against `cluster_centers_` (squared
    euclidean nearest, the lowest index on a tie)."""

    def predict(self, X):
        """Assign each row of `X` to its nearest cluster center.

        The nearest center is by squared euclidean distance; a tie goes to
        the lowest center index.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to label, converted to float32. Must have the number of
            features seen in `fit` and contain no NaN or infinity.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Index of the nearest center for each row.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If `X` is empty, has the wrong number of features, or contains
            NaN or infinity.
        """
        return _NATIVE(self, "family_xc_variants_predict", (None, X), _NATIVE_CONTEXT)

    def transform(self, X):
        """Distance from each row of `X` to every cluster center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to transform, converted to float32.

        Returns
        -------
        distances : Array of shape (n_samples, n_clusters), float32
            Euclidean distance from each row to each center.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_xc_variants_transform", (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None, sample_weight=None):
        """Fit the model on `X` and return the training labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.
        sample_weight : ignored
            Accepted for scikit-learn compatibility but not passed to the
            fit. Call ``fit(X, sample_weight=...)`` and read `labels_` to
            fit with weights.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            The fitted `labels_`.
        """
        return _NATIVE(self, "family_cfa_fit_predict", (None, X, y), _NATIVE_CONTEXT)

    def fit_transform(self, X, y=None, sample_weight=None):
        """Fit the model on `X` and return the distances to the centers.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.
        sample_weight : ignored
            Accepted for scikit-learn compatibility but not passed to the
            fit.

        Returns
        -------
        distances : Array of shape (n_samples, n_clusters), float32
            Euclidean distance from each training row to each center.
        """
        return _NATIVE(self, "family_cfa_fit_transform", (None, X, y), _NATIVE_CONTEXT)

    def score(self, X, y=None, sample_weight=None):
        """Opposite of the inertia of `X` under the fitted centers.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to score, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.
        sample_weight : ignored
            Accepted for scikit-learn compatibility; every row counts once.

        Returns
        -------
        score : float
            Minus the sum of squared distances from each row to its nearest
            center (larger is better).

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_xc_variants_score", (None, X), _NATIVE_CONTEXT)


# Fixed binding connections belong to package setup, never a model operation.
# (These ran in the cluster door after BayesianGaussianMixture's class
# statement; they read no class, so they run here, once, before any algorithm
# module's classes, with the same result.)
_native_family_bridge.connect_bindings("_mojolearn_x_cluster")
from ._native_owner_lifetime import connect_owner_context as _connect_cluster_owner_context  # noqa: E402
_connect_cluster_owner_context(_NATIVE_CONTEXT)
# Import-time schema only; runtime reads each admitted parameter natively.
# The parameters that may hold a list or array (each element still admitted
# natively): a frozenset, so the per-parameter membership test of the
# admission is one hash probe whatever the number of entries. Harmony's
# `theta` and `lamb` take one number per batch covariate.
_native_family_bridge.tables(
    cluster_public_array_parameters=frozenset(("init", "seeds", "preference", "mean_prior", "covariance_prior",
                                               "metric_params", "theta", "lamb",
                                               # FlowSOM and SelfOrganizingMap (lane flowsom-1): pairs and arrays
                                               "alpha", "radius", "codes", "importance",
                                               # Harmony's reference_values (lane flowsom-1): a label or a list
                                               "reference_values")),
)


def _enter_cluster_class(cls, replaced):
    """Enter one cluster class in the family's fixed tables, once, at the end of
    the module that defines it: its constructor's parameter names
    (`cluster_public_parameters`, read by
    providers/python/cluster_constructor_pyapi_pack.mojo and the lifecycle
    unpack through the class's ancestry) and the fields its native fit owner
    replaces (`cluster_public_replaced_fields`, for callback-free release).
    Both tables are keyed by the class; the cluster door built them whole,
    after every class, with the same entries."""
    # glue: import-time schema only, once per class; runtime reads each admitted parameter natively
    from inspect import signature
    context = _native_family_bridge.shared_context()
    context.setdefault("cluster_public_parameters", {})[cls] = tuple(
        name for name in signature(cls.__init__).parameters if name != "self")
    context.setdefault("cluster_public_replaced_fields", {})[cls] = replaced

