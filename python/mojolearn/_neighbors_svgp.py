# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SVGP (x_neighbors/svgp_ff.mojo through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors

# ====================================================================== SVGP
# Reference: GPflow `gpflow/models/svgp.py` (SVGP with a Gaussian
# likelihood, a squared-exponential kernel, zero mean). q(u) is set to its
# optimum for the given hyperparameters (Titsias 2009), where GPflow's `elbo`
# equals the collapsed bound reported as `elbo_` (DEVIATION 5205: GPflow
# trains the hyperparameters and q by gradient steps). The m x m system runs
# as staged items (x_neighbors/items.mojo `svgp_*_item`: a Cholesky column
# per launch, one triangular solve per right-hand side); the fit is the
# float-float resident chain `xn_svgp_fit_ff` (x_neighbors/svgp_ff.mojo).
class SVGP(_XNeighbors):
    """Sparse variational Gaussian process regression with inducing points.

    A Gaussian process regressor with a Gaussian likelihood, a
    squared-exponential kernel and zero mean, in the form of GPflow's
    ``SVGP``. The variational distribution q(u) = N(q_mu, q_sqrt q_sqrt^T)
    is set to its optimum for the given hyperparameters (Titsias 2009), and
    ``elbo_`` is the resulting bound. The hyperparameters are used as given
    and are not optimized (GPflow trains them by gradient steps). Inputs and
    outputs are float32; the fit solves the inducing-point system in
    extended (float-float) precision.

    Parameters
    ----------
    n_inducing : int, default 32
        Number of inducing points when ``inducing_points`` is None: that
        many training rows, evenly spaced (row ``i * n // M``), at most n.
    inducing_points : array-like of shape (M, n_features) or None, default None
        Inducing point locations.
    kernel_variance : float, default 1.0
        Signal variance of the kernel.
    lengthscale : float, default 1.0
        Kernel lengthscale.
    noise_variance : float, default 1.0
        Variance of the Gaussian likelihood.
    jitter : float, default 1e-6
        Diagonal jitter added to the inducing-point kernel matrix.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    Z_ : Array of shape (M, n_features)
        Inducing points.
    q_mu_ : Array of shape (M,)
        Mean of q(u) (non-whitened).
    q_sqrt_ : Array of shape (M, M)
        Square root of the covariance of q(u) (non-whitened).
    elbo_ : float
        Evidence lower bound at the optimal q(u).
    precision_ : str
        Precision of the fit's linear algebra, ``'float-float'``.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 4), dtype=np.float32)
    >>> y = np.sin(6 * X[:, 0]).astype(np.float32)
    >>> model = mojolearn.SVGP(n_inducing=32, lengthscale=0.3, noise_variance=0.01).fit(X, y)
    >>> mean, var = model.predict_y(X)
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True
    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 10)
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "regressor"

    def __init__(self, n_inducing=32, *, inducing_points=None, kernel_variance=1.0, lengthscale=1.0,
                 noise_variance=1.0, jitter=1e-6, numeric_mode=None, device=None):
        self.n_inducing = n_inducing
        self.inducing_points = inducing_points
        self.kernel_variance = kernel_variance
        self.lengthscale = lengthscale
        self.noise_variance = noise_variance
        self.jitter = jitter
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the variational distribution for the given hyperparameters.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training inputs.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        self : SVGP
            The fitted model.

        Raises
        ------
        ValueError
            If X and y have different numbers of rows, or the inducing-point
            system is not positive definite (raise ``jitter`` or
            ``noise_variance``).
        """
        return _NATIVE(self, _OP.family_xn_graph_svgp_fit, (None, X, y), _NATIVE_CONTEXT)

    def predict_f(self, X):
        """Mean and variance of the latent function at X.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query inputs.

        Returns
        -------
        mean : Array of shape (n_queries,), float32
        var : Array of shape (n_queries,), float32
        """
        return _NATIVE(self, _OP.family_xn_graph_svgp_predict_f, (None, X), _NATIVE_CONTEXT)

    def predict_y(self, X):
        """Mean and variance of the observations at X (latent variance plus
        ``noise_variance``).

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query inputs.

        Returns
        -------
        mean : Array of shape (n_queries,), float32
        var : Array of shape (n_queries,), float32
        """
        return _NATIVE(self, _OP.family_xn_graph_svgp_predict_y, (None, X), _NATIVE_CONTEXT)

    def predict(self, X):
        """Predictive mean at X (the mean of :meth:`predict_f`).

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query inputs.

        Returns
        -------
        mean : ndarray of shape (n_queries,)
            float64 when NumPy is installed (scikit-learn's regressor dtype),
            otherwise a float32 Array.
        """
        return _NATIVE(self, _OP.family_xn_graph_svgp_predict, (None, X), _NATIVE_CONTEXT)

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            R^2, averaged uniformly over outputs; 1.0 is a perfect fit.
        """
        return _NATIVE(self, _OP.family_xn_graph_svgp_score, (None, X, y, sample_weight), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")
