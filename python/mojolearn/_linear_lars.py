# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Lars and LassoLars (x_linear/lars.mojo).

Their public names are held by `_expansion_linear.py`, which imports this
module; `_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_linear` as their
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# --------------------------------------------------------------------- LARS
# Reference: scikit-learn sklearn/linear_model/_least_angle.py; kernel
# x_linear/lars.mojo (the Gram form of _lars_path_solver).


class Lars(_LinearRegressorMixin, NumericModeMixin):
    """Least angle regression (LARS).

    Follows scikit-learn's Lars: adds features to the active set one at a
    time, up to ``n_nonzero_coefs`` of them. ``jitter`` must be None
    (any other value raises ValueError).

    Parameters
    ----------
    fit_intercept : bool, default True
        Whether to fit an intercept.
    verbose : bool, default False
        Accepted for compatibility; ignored.
    precompute : bool, 'auto' or array, default 'auto'
        Accepted for compatibility; the fit always uses the Gram matrix.
    n_nonzero_coefs : int, default 500
        Maximum number of active features.
    eps : float, default 2.220446049250313e-16
        Accepted for compatibility; ignored.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    fit_path : bool, default True
        Accepted for compatibility; the path is not stored.
    jitter : None, default None
        Not supported: any value other than None raises ValueError.
    random_state : int or None, default None
        Accepted for compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Weights at the end of the path.
    intercept_ : float
        Intercept.
    alpha_ : float
        Regularization value at the end of the path.
    active_ : list of int
        Indices of the active features.
    n_iter_ : int
        Number of steps run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = 3 * X[:, 0] - 2 * X[:, 1]
    >>> model = mojolearn.Lars(n_nonzero_coefs=2).fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 6)

    def __init__(self, *, fit_intercept=True, verbose=False, precompute="auto", n_nonzero_coefs=500,
                 eps=2.220446049250313e-16, copy_X=True, fit_path=True, jitter=None, random_state=None, numeric_mode=None, device=None):
        self.fit_intercept, self.verbose, self.precompute = fit_intercept, verbose, precompute
        self.n_nonzero_coefs, self.eps, self.copy_X = n_nonzero_coefs, eps, copy_X
        self.fit_path, self.jitter, self.random_state = fit_path, jitter, random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.

        Returns
        -------
        self : Lars
            The fitted model.
        """
        return _XL_CALL(self, "fit_lars", (X, y), _XL_CONTEXT)


class LassoLars(_LinearRegressorMixin, NumericModeMixin):
    """Lasso fitted by least angle regression.

    Follows scikit-learn's LassoLars: the LARS path with the lasso
    modification, stopped at ``alpha``. ``jitter`` must be None (any other
    value raises ValueError).

    Parameters
    ----------
    alpha : float, default 1.0
        L1 regularization strength (>= 0); 0 runs the full path.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    verbose : bool, default False
        Accepted for compatibility; ignored.
    precompute : bool, 'auto' or array, default 'auto'
        Accepted for compatibility; the fit always uses the Gram matrix.
    max_iter : int, default 500
        Maximum number of path steps.
    eps : float, default 2.220446049250313e-16
        Accepted for compatibility; ignored.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    fit_path : bool, default True
        Accepted for compatibility; the path is not stored.
    positive : bool, default False
        Restrict the weights to be non-negative.
    jitter : None, default None
        Not supported: any value other than None raises ValueError.
    random_state : int or None, default None
        Accepted for compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Weights.
    intercept_ : float
        Intercept.
    alpha_ : float
        Regularization value where the path stopped.
    active_ : list of int
        Indices of the active features.
    n_iter_ : int
        Number of steps run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = 3 * X[:, 0] - 2 * X[:, 1]
    >>> model = mojolearn.LassoLars(alpha=0.01).fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 7)

    def __init__(self, alpha=1.0, *, fit_intercept=True, verbose=False, precompute="auto", max_iter=500,
                 eps=2.220446049250313e-16, copy_X=True, fit_path=True, positive=False, jitter=None,
                 random_state=None, numeric_mode=None, device=None):
        self.alpha, self.fit_intercept, self.verbose, self.precompute = alpha, fit_intercept, verbose, precompute
        self.max_iter, self.eps, self.copy_X, self.fit_path = max_iter, eps, copy_X, fit_path
        self.positive, self.jitter, self.random_state = positive, jitter, random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.

        Returns
        -------
        self : LassoLars
            The fitted model.

        Raises
        ------
        ValueError
            If ``alpha`` is negative or ``jitter`` is not None.
        """
        return _XL_CALL(self, "fit_lasso_lars", (X, y), _XL_CONTEXT)


# glue: once at import. The linear door holds these classes' public names and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
