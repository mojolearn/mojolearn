# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BayesianGaussianMixture (bindings/mixture_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the base and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _enter_cluster_class

# Reference: scikit-learn `mixture/_bayesian_mixture.py` with `_base.py`'s EM
# loop. The n-sized work (the Mahalanobis squares, the E-step log-sum-exp, the
# M-step moments) runs on the device in float32; the Wishart and
# Dirichlet(-process) updates, the d x d Cholesky, digamma and log-gamma and
# the lower bound run on the device too, in float-float (about 48 bits;
# x_cluster/bgmm_device.mojo), as do the default priors. Every covariance type
# runs through full d x d factors (the zeros add nothing).
class BayesianGaussianMixture(_XCluster):
    """Variational Bayesian Gaussian mixture.

    Follows scikit-learn's ``BayesianGaussianMixture``: variational
    inference with a Dirichlet process or Dirichlet distribution prior on
    the weights, for every covariance type. The per-row work runs in
    float32 and the parameter updates and lower bound in higher precision.
    Initialization draws from this library's own seeded random stream, so
    results agree with scikit-learn's within a tolerance. Input is
    converted to float32.

    Parameters
    ----------
    n_components : int, default 1
        Maximum number of mixture components. Must not exceed the number of
        samples.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}, default 'full'
        Form of the component covariances.
    tol : float, default 1e-3
        Convergence threshold on the lower bound gain.
    reg_covar : float, default 1e-6
        Non-negative value added to the covariance diagonals.
    max_iter : int, default 100
        Maximum EM iterations per initialization; must be at least 1.
    n_init : int, default 1
        Number of initializations; the one with the best lower bound is
        kept. Must be at least 1.
    init_params : {'kmeans', 'random', 'k-means++', 'random_from_data'}, default 'kmeans'
        How the responsibilities start. 'kmeans' uses this library's
        ``KMeans``.
    weight_concentration_prior_type : {'dirichlet_process', 'dirichlet_distribution'}, default 'dirichlet_process'
        Prior on the weights.
    weight_concentration_prior : float or None, default None
        Weight concentration prior; None means 1 / n_components.
    mean_precision_prior : float or None, default None
        Precision prior on the means; None means 1.
    mean_prior : array-like of shape (n_features,) or None, default None
        Prior on the means; None means the mean of `X`.
    degrees_of_freedom_prior : float or None, default None
        Degrees-of-freedom prior; None means n_features.
    covariance_prior : float, array-like or None, default None
        Covariance prior: shape (n_features, n_features) for 'full' and
        'tied', (n_features,) for 'diag', a float for 'spherical'. None
        uses the covariance of `X`, as in scikit-learn.
    random_state : int or None, default None
        Non-negative seed. None means 0, so repeated fits give the same
        result. A NumPy ``RandomState`` is not accepted.
    warm_start : bool, default False
        If True, a refit with the same `n_components`, number of features
        and `covariance_type` resumes from the previous fit's parameters
        (one run, the lower bound continuing).
    verbose : int, default 0
        Accepted for scikit-learn compatibility; nothing is printed.
    verbose_interval : int, default 10
        Accepted for scikit-learn compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this estimator. None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    weights_ : Array of shape (n_components,), float32
        Component weights.
    means_ : Array of shape (n_components, n_features), float32
        Component means.
    covariances_ : Array, float32
        Component covariances, shaped by `covariance_type` as in
        scikit-learn.
    precisions_cholesky_ : Array, float32
        Cholesky factors of the precision matrices, shaped by
        `covariance_type`.
    weight_concentration_ : Array or tuple of two Arrays, float32
        Dirichlet parameters of the weights (a pair for the Dirichlet
        process).
    weight_concentration_prior_ : float
        Weight concentration prior used.
    mean_precision_ : Array of shape (n_components,), float32
        Precision of each mean.
    mean_precision_prior_ : float
        Mean precision prior used.
    mean_prior_ : Array of shape (n_features,), float32
        Prior on the means used.
    degrees_of_freedom_ : Array of shape (n_components,) or float
        Degrees of freedom of each component (a float for 'tied').
    degrees_of_freedom_prior_ : float
        Degrees-of-freedom prior used.
    covariance_prior_ : Array or float
        Covariance prior used, shaped by `covariance_type`.
    lower_bound_ : float
        Lower bound of the best fit.
    n_iter_ : int
        EM iterations of the best fit.
    converged_ : bool
        Whether the best fit converged.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 4), dtype=np.float32)
    >>> model = mojolearn.BayesianGaussianMixture(n_components=5, random_state=0).fit(X)
    >>> proba = model.predict_proba(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "density_estimator"
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: Member ABI family 25 (XCluster), kind 5 (x_cluster/xcluster_member.mojo).
    _mojolearn_member = (25, 5)

    def __init__(self, *, n_components=1, covariance_type="full", tol=1e-3, reg_covar=1e-6,
                 max_iter=100, n_init=1, init_params="kmeans",
                 weight_concentration_prior_type="dirichlet_process", weight_concentration_prior=None,
                 mean_precision_prior=None, mean_prior=None, degrees_of_freedom_prior=None,
                 covariance_prior=None, random_state=None, warm_start=False, verbose=0,
                 verbose_interval=10, numeric_mode=None, device=None):
        return _NATIVE(self, "family_xc_initialize", (None, (n_components, covariance_type, tol, reg_covar, max_iter, n_init, init_params, weight_concentration_prior_type, weight_concentration_prior, mean_precision_prior, mean_prior, degrees_of_freedom_prior, covariance_prior, random_state, warm_start, verbose, verbose_interval, numeric_mode, device,)), _NATIVE_CONTEXT)

    def fit(self, X, y=None):
        """Fit the mixture on `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32. NaN or infinity raises
            ValueError.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        self : BayesianGaussianMixture
            The fitted estimator.

        Raises
        ------
        ValueError
            If `covariance_type`, `init_params` or
            `weight_concentration_prior_type` is unknown, `n_components`
            exceeds the number of samples, `n_init` or `max_iter` is below
            1, or a prior has the wrong shape.
        """
        return _NATIVE(self, "family_mix_bgmm_fit", (None, X, y), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit the mixture on `X` and return the component of each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Most likely component of each training row.
        """
        return _NATIVE(self, "family_mix_bgmm_fit_predict", (None, X, y), _NATIVE_CONTEXT)

    def predict(self, X):
        """Most likely component of each row of `X`.

        A tie goes to the lowest component index.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to label, converted to float32.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Component with the largest responsibility for each row.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_mix_bgmm_predict", (None, X), _NATIVE_CONTEXT)

    def predict_proba(self, X):
        """Responsibility of each component for each row of `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to evaluate, converted to float32.

        Returns
        -------
        proba : Array of shape (n_samples, n_components), float32
            Posterior probability of each component.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_mix_bgmm_predict_proba", (None, X), _NATIVE_CONTEXT)

    def score_samples(self, X):
        """Log-likelihood of each row of `X` under the mixture.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to evaluate, converted to float32.

        Returns
        -------
        log_prob : Array of shape (n_samples,), float32
            Weighted log probability of each row.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_mix_bgmm_score_samples", (None, X), _NATIVE_CONTEXT)

    def score(self, X, y=None):
        """Mean log-likelihood of the rows of `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to evaluate, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        score : float
            Average of `score_samples` over the rows.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_mix_bgmm_score", (None, X), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
# Fixed fields replaced by the existing native fit owners, for callback-free release.
_enter_cluster_class(BayesianGaussianMixture, ('_full_pchol', '_log_consts', '_score_words', '_warm', 'converged_', 'covariance_prior_', 'covariances_', 'degrees_of_freedom_', 'degrees_of_freedom_prior_', 'lower_bound_', 'mean_precision_', 'mean_precision_prior_', 'mean_prior_', 'means_', 'n_features_in_', 'n_iter_', 'precisions_cholesky_', 'weight_concentration_', 'weight_concentration_prior_', 'weights_'))
from . import _expansion_cluster  # noqa: E402,F401
