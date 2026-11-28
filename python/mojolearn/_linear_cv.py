# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LassoCV and ElasticNetCV: coordinate descent along a path with the
penalty chosen by cross-validation (x_linear/cd.mojo).

Their public names are held by `_expansion_linear.py`, which imports this
module; `_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_linear` as their
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# ------------------------------------------------------ LassoCV / ElasticNetCV
# Reference: scikit-learn sklearn/linear_model/_coordinate_descent.py
# (LinearModelCV.fit, _alpha_grid, _path_residuals) and _cd_fast.pyx
# (enet_coordinate_descent_gram); kernel x_linear/cd.mojo.


class LassoCV(_LinearRegressorMixin, NumericModeMixin):
    """Lasso with ``alpha`` chosen by K-fold cross-validation along a path.

    Follows scikit-learn's LassoCV, solved by coordinate descent: each fold
    fits the regularization path, the alpha with the lowest mean squared
    error across folds is chosen, and the model is refit on all rows.
    ``selection='random'`` raises ValueError.

    Parameters
    ----------
    eps : float, default 1e-3
        Path length: ``alpha_min / alpha_max`` for a generated grid.
    n_alphas : int or 'deprecated', default 'deprecated'
        Grid size, used only when ``alphas`` is None; prefer an int ``alphas``.
    alphas : int or sequence of float, default 100
        Number of alphas on a generated grid, or the alphas to try.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    precompute : bool, 'auto' or array, default 'auto'
        Accepted for compatibility; ignored.
    max_iter : int, default 1000
        Maximum number of coordinate-descent passes per alpha.
    tol : float, default 1e-4
        Coordinate-descent stopping tolerance.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    cv : int, splitter, list, tuple or None, default None
        None means 5 folds; an int is the number of unshuffled K-fold folds;
        a splitter from ``mojolearn.model_selection`` (for example
        ``ShuffleSplit`` or ``RepeatedKFold``) or a list or tuple of
        ``(train, test)`` index arrays gives the splits. Any other object,
        such as a custom splitter or a generator, raises ``TypeError``
        before any of its methods is called.
    verbose : bool, default False
        Accepted for compatibility; ignored.
    n_jobs : int or None, default None
        Accepted for compatibility; ignored.
    positive : bool, default False
        Restrict the weights to be non-negative.
    random_state : int or None, default None
        Accepted for compatibility; ignored.
    selection : {'cyclic'}, default 'cyclic'
        Only 'cyclic' is supported.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    alpha_ : float
        Selected alpha.
    alphas_ : float32 array of shape (n_alphas,)
        Alphas tried, in decreasing order.
    mse_path_ : float32 array of shape (n_alphas, n_folds)
        Mean squared error of each alpha on each fold.
    coef_ : float32 array of shape (n_features,)
        Weights of the refit model.
    intercept_ : float
        Intercept.
    n_iter_ : int
        Coordinate-descent passes of the refit.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = 3 * X[:, 0] - 2 * X[:, 1]
    >>> model = mojolearn.LassoCV(cv=5).fit(X, y)
    >>> model.alpha_
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 11)

    def __init__(self, *, eps=1e-3, n_alphas="deprecated", alphas=100, fit_intercept=True,
                 precompute="auto", max_iter=1000, tol=1e-4, copy_X=True, cv=None, verbose=False,
                 n_jobs=None, positive=False, random_state=None, selection="cyclic", numeric_mode=None, device=None):
        self.eps, self.n_alphas, self.alphas, self.fit_intercept = eps, n_alphas, alphas, fit_intercept
        self.precompute, self.max_iter, self.tol, self.copy_X = precompute, max_iter, tol, copy_X
        self.cv, self.verbose, self.n_jobs, self.positive = cv, verbose, n_jobs, positive
        self.random_state, self.selection = random_state, selection
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model and select ``alpha``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : float or array-like of shape (n_samples,), default None
            Per-sample weights, as scikit-learn's: each fit rescales its
            weights to sum to its number of rows, and each held-out score is
            the weighted mean squared error. A single number means no
            weighting.

        Returns
        -------
        self : LassoCV
            The fitted model.

        Raises
        ------
        ValueError
            If ``selection`` is not 'cyclic', an int ``cv`` is outside
            [2, n_samples], or no alpha is given.
        """
        return _XL_CALL(self, "fit_lasso_cv", (X, y, sample_weight), _XL_CONTEXT)


class ElasticNetCV(_LinearRegressorMixin, NumericModeMixin):
    """Elastic net with ``l1_ratio`` and ``alpha`` chosen by K-fold cross-validation.

    Follows scikit-learn's ElasticNetCV, solved by coordinate descent: for
    each ``l1_ratio`` every fold fits the regularization path, the pair with
    the lowest mean squared error across folds is chosen, and the model is
    refit on all rows. ``selection='random'`` raises ValueError.

    Parameters
    ----------
    l1_ratio : float or sequence of float, default 0.5
        L1 share of the penalty, each in (0, 1]; a sequence is searched.
    eps : float, default 1e-3
        Path length: ``alpha_min / alpha_max`` for a generated grid.
    n_alphas : int or 'deprecated', default 'deprecated'
        Grid size, used only when ``alphas`` is None; prefer an int ``alphas``.
    alphas : int or sequence of float, default 100
        Number of alphas on a generated grid, or the alphas to try.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    precompute : bool, 'auto' or array, default 'auto'
        Accepted for compatibility; ignored.
    max_iter : int, default 1000
        Maximum number of coordinate-descent passes per alpha.
    tol : float, default 1e-4
        Coordinate-descent stopping tolerance.
    cv : int, splitter, list, tuple or None, default None
        None means 5 folds; an int is the number of unshuffled K-fold folds;
        a splitter from ``mojolearn.model_selection`` (for example
        ``ShuffleSplit`` or ``RepeatedKFold``) or a list or tuple of
        ``(train, test)`` index arrays gives the splits. Any other object,
        such as a custom splitter or a generator, raises ``TypeError``
        before any of its methods is called.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    verbose : int, default 0
        Accepted for compatibility; ignored.
    n_jobs : int or None, default None
        Accepted for compatibility; ignored.
    positive : bool, default False
        Restrict the weights to be non-negative.
    random_state : int or None, default None
        Accepted for compatibility; ignored.
    selection : {'cyclic'}, default 'cyclic'
        Only 'cyclic' is supported.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    alpha_ : float
        Selected alpha.
    l1_ratio_ : float
        Selected l1_ratio (one of the values given).
    alphas_ : float32 array of shape (n_alphas,) or (n_l1_ratio, n_alphas)
        Alphas tried, in decreasing order; one row per l1_ratio when several.
    mse_path_ : float32 array of shape (n_alphas, n_folds) or (n_l1_ratio, n_alphas, n_folds)
        Mean squared error of each alpha on each fold.
    coef_ : float32 array of shape (n_features,)
        Weights of the refit model.
    intercept_ : float
        Intercept.
    n_iter_ : int
        Coordinate-descent passes of the refit.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = 3 * X[:, 0] - 2 * X[:, 1]
    >>> model = mojolearn.ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9]).fit(X, y)
    >>> model.l1_ratio_, model.alpha_
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 12)

    def __init__(self, *, l1_ratio=0.5, eps=1e-3, n_alphas="deprecated", alphas=100, fit_intercept=True,
                 precompute="auto", max_iter=1000, tol=1e-4, cv=None, copy_X=True, verbose=0,
                 n_jobs=None, positive=False, random_state=None, selection="cyclic", numeric_mode=None, device=None):
        self.l1_ratio, self.eps, self.n_alphas, self.alphas = l1_ratio, eps, n_alphas, alphas
        self.fit_intercept, self.precompute, self.max_iter, self.tol = fit_intercept, precompute, max_iter, tol
        self.cv, self.copy_X, self.verbose, self.n_jobs = cv, copy_X, verbose, n_jobs
        self.positive, self.random_state, self.selection = positive, random_state, selection
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model and select ``l1_ratio`` and ``alpha``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : float or array-like of shape (n_samples,), default None
            Per-sample weights, as scikit-learn's: each fit rescales its
            weights to sum to its number of rows, and each held-out score is
            the weighted mean squared error. A single number means no
            weighting.

        Returns
        -------
        self : ElasticNetCV
            The fitted model.

        Raises
        ------
        ValueError
            If an ``l1_ratio`` is outside (0, 1], ``selection`` is not
            'cyclic', an int ``cv`` is outside [2, n_samples], or no alpha
            is given.
        """
        return _XL_CALL(self, "fit_elastic_net_cv", (X, y, sample_weight), _XL_CONTEXT)


# glue: once at import. The linear door holds these classes' public names and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
