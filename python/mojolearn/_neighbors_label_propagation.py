# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LabelPropagation and LabelSpreading (bindings/neighbors_semi_native_door.mojo).

Their public names are held by `_expansion_neighbors.py` (and
`semi_supervised.py`), which imports this module; `_neighbors_common.py`
holds the base, the family owner and the k-NN A/B arm.
"""
# glue: once at import: the classes keep `mojolearn._expansion_neighbors` as
# their module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from . import _native_family_bridge
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _UNFUSED_KNN, _XNeighbors

# ====================================================================== LabelPropagation
# scikit-learn `semi_supervised/_label_propagation.py` (1.9.0): the dense
# RBF graph or compact kNN connectivity graph (including each row's own
# point as its first neighbor), the product / clamp iteration with their stopping
# rule (sum |L - L_prev| < tol, checked before each step), the final row
# normalization and `transduction_`. Callable kernels are refused. Float32
# where theirs is float64; the neighbor ties go to the lower index.
class _LabelPropagationBase(_XNeighbors):
    """Shared implementation of LabelPropagation and LabelSpreading."""
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "classifier"

    _variant = None

    def fit(self, X, y):
        """Fit the model and propagate labels to the unlabeled samples.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data. Sparse input is densified.
        y : array-like of shape (n_samples,)
            Labels; -1 marks an unlabeled sample.

        Returns
        -------
        self
            The fitted estimator.
        """
        return _NATIVE(self, _OP.family_xn_semi_lp_fit, (None, X, y), _NATIVE_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities of new samples from the fitted label distributions.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples.

        Returns
        -------
        proba : Array of shape (n_queries, n_classes), float32
            Columns in the order of ``classes_``.
        """
        return _NATIVE(self, _OP.family_xn_semi_lp_predict_proba, (None, X), _NATIVE_CONTEXT)

    def predict(self, X):
        """Predict the class of new samples.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples.

        Returns
        -------
        labels : Array or list of shape (n_queries,)
            The most probable class of each sample.
        """
        return _NATIVE(self, _OP.family_xn_semi_lp_predict, (None, X), _NATIVE_CONTEXT)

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
        return _NATIVE(self, _OP.family_xn_semi_lp_score, (None, X, y, sample_weight), _NATIVE_CONTEXT)


class LabelPropagation(_LabelPropagationBase):
    """Semi-supervised classification by label propagation.

    Spreads the known labels over a similarity graph of all samples, keeping
    the labeled samples fixed (hard clamping), following scikit-learn's
    ``LabelPropagation``. Mark unlabeled samples with -1 in ``y``. The graph
    is a dense RBF affinity matrix or a k-nearest-neighbor connectivity
    graph (each sample is its own first neighbor; distance ties go to the
    lower index). Iteration stops when the summed absolute change of the
    label distributions falls below ``tol`` or after ``max_iter`` steps.
    Computation is float32 (scikit-learn uses float64).

    Parameters
    ----------
    kernel : {'rbf', 'knn'}, default 'rbf'
        Graph kernel. Other values, including callables, raise
        ``NotImplementedError``.
    gamma : float, default 20
        Coefficient of the ``'rbf'`` kernel.
    n_neighbors : int, default 7
        Number of neighbors of the ``'knn'`` kernel.
    max_iter : int, default 1000
        Maximum number of iterations.
    tol : float, default 1e-3
        Convergence tolerance.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; unused.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    X_ : Array of shape (n_samples, n_features)
        Training data.
    classes_ : list
        Class labels (without the -1 marker).
    label_distributions_ : Array of shape (n_samples, n_classes)
        Label distribution of each training sample.
    transduction_ : Array or list of shape (n_samples,)
        Label assigned to each training sample.
    n_iter_ : int
        Number of iterations run.
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (propagation steps,
        ``n_iter_``) and the time in milliseconds its iteration loop took,
        from the start of the first iteration to the end of the last.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int64)
    >>> y[100:] = -1
    >>> model = mojolearn.LabelPropagation(kernel="knn").fit(X, y)
    >>> labels = model.transduction_
    """

    _variant = "propagation"
    # The member ABI mark (core/member_abi.mojo, family 12 MEMBER_FAMILY_XNEIGHBORS): fit and predict run native
    # inside a meta-estimator when the labels its fit sees are class codes without the -1 marker
    # (core/xneighbors_member.mojo kind 7); otherwise the meta-estimator calls this class's own fit.
    _mojolearn_member = (12, 7)
    #: Kernel and Permutation SHAP explain this exact class's predict_proba natively (its typed predict body,
    #: bindings/neighbors_lp_query_unpack.mojo); read from the class's own namespace, so a subclass is not admitted.
    _mojolearn_explained = "label_propagation"

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, kernel="rbf", *, gamma=20, n_neighbors=7, max_iter=1000, tol=1e-3, n_jobs=None,
                 numeric_mode=None, device=None):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.numeric_mode = numeric_mode
        self.device = device


class LabelSpreading(_LabelPropagationBase):
    """Semi-supervised classification by label spreading.

    Spreads the known labels over the normalized graph Laplacian of a
    similarity graph, letting labeled samples change by a fraction ``alpha``
    (soft clamping), following scikit-learn's ``LabelSpreading``. Mark
    unlabeled samples with -1 in ``y``. The graph is a dense RBF affinity
    matrix or a k-nearest-neighbor graph (each sample is its own first
    neighbor; distance ties go to the lower index). Iteration stops when the
    summed absolute change of the label distributions falls below ``tol`` or
    after ``max_iter`` steps. Computation is float32 (scikit-learn uses
    float64).

    Parameters
    ----------
    kernel : {'rbf', 'knn'}, default 'rbf'
        Graph kernel. Other values, including callables, raise
        ``NotImplementedError``.
    gamma : float, default 20
        Coefficient of the ``'rbf'`` kernel.
    n_neighbors : int, default 7
        Number of neighbors of the ``'knn'`` kernel.
    alpha : float, default 0.2
        Clamping factor in (0, 1): the fraction of a sample's label taken
        from its neighbors each step. Other values raise ``ValueError``.
    max_iter : int, default 30
        Maximum number of iterations.
    tol : float, default 1e-3
        Convergence tolerance.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; unused.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    X_ : Array of shape (n_samples, n_features)
        Training data.
    classes_ : list
        Class labels (without the -1 marker).
    label_distributions_ : Array of shape (n_samples, n_classes)
        Label distribution of each training sample.
    transduction_ : Array or list of shape (n_samples,)
        Label assigned to each training sample.
    n_iter_ : int
        Number of iterations run.
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (propagation steps,
        ``n_iter_``) and the time in milliseconds its iteration loop took,
        from the start of the first iteration to the end of the last.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int64)
    >>> y[100:] = -1
    >>> model = mojolearn.LabelSpreading(kernel="knn", alpha=0.2).fit(X, y)
    >>> labels = model.transduction_
    """

    _variant = "spreading"
    # The member ABI mark (core/member_abi.mojo, family 12 MEMBER_FAMILY_XNEIGHBORS): fit and predict run native
    # inside a meta-estimator when the labels its fit sees are class codes without the -1 marker
    # (core/xneighbors_member.mojo kind 8); otherwise the meta-estimator calls this class's own fit.
    _mojolearn_member = (12, 8)
    #: Kernel and Permutation SHAP explain this exact class's predict_proba natively (its typed predict body,
    #: bindings/neighbors_lp_query_unpack.mojo); read from the class's own namespace, so a subclass is not admitted.
    _mojolearn_explained = "label_propagation"

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, kernel="rbf", *, gamma=20, n_neighbors=7, alpha=0.2, max_iter=30, tol=1e-3, n_jobs=None,
                 numeric_mode=None, device=None):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the model and spread labels to the unlabeled samples.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data. Sparse input is densified.
        y : array-like of shape (n_samples,)
            Labels; -1 marks an unlabeled sample.

        Returns
        -------
        self : LabelSpreading
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``alpha`` is not in (0, 1).
        """
        return _NATIVE(self, _OP.family_xn_semi_lp_fit, (None, X, y), _NATIVE_CONTEXT)


# The label propagation / chi2 sampler doors (bindings/neighbors_semi_native_door.mojo)
# read the import-time k-NN A/B arm from the shared context.
_native_family_bridge.tables(family_xn_semi_unfused_knn=_UNFUSED_KNN)


# glue: once at import. The neighbors door holds these classes' public names;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


