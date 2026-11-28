# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RidgeClassifier and RidgeCV (x_linear/ridge.mojo). Ridge itself is the
classical linear estimator of `linear_model.py`.

Their public names are held by `_expansion_linear.py`, which imports this
module; `_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_linear` as their
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearClassifierMixin, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# ------------------------------------------------------------------- Ridge
# Reference: scikit-learn sklearn/linear_model/_ridge.py (`_solve_cholesky`,
# `_RidgeGCV`); kernel x_linear/ridge.mojo.


class RidgeClassifier(_LinearClassifierMixin, NumericModeMixin):
    """Classifier using ridge regression on -1/+1 targets.

    Follows scikit-learn's RidgeClassifier: each class becomes a -1/+1
    target column (one column for a binary problem), fitted by ridge
    regression with a Cholesky solve. Only ``solver='auto'`` or
    ``'cholesky'`` is accepted, and ``positive=True`` raises ValueError.

    Parameters
    ----------
    alpha : float, default 1.0
        L2 regularization strength (>= 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    max_iter : int or None, default None
        Accepted for compatibility; ignored by the direct solver.
    tol : float, default 1e-4
        Accepted for compatibility; ignored by the direct solver.
    class_weight : dict, 'balanced' or None, default None
        Per-class weights, multiplied into ``sample_weight``; 'balanced'
        weighs classes inversely to their frequency.
    solver : {'auto', 'cholesky'}, default 'auto'
        Both run the Cholesky solver.
    positive : bool, default False
        Not supported: True raises ValueError.
    random_state : int or None, default None
        Accepted for compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    coef_ : float32 array of shape (1, n_features) or (n_classes, n_features)
        Weights; one row for a binary problem.
    intercept_ : float32 array of shape (1,) or (n_classes,)
        Intercepts.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > X[:, 1]).astype(np.int32)
    >>> model = mojolearn.RidgeClassifier(alpha=1.0).fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 9)

    def __init__(self, alpha=1.0, *, fit_intercept=True, copy_X=True, max_iter=None, tol=1e-4,
                 class_weight=None, solver="auto", positive=False, random_state=None, numeric_mode=None, device=None):
        self.alpha, self.fit_intercept, self.copy_X, self.max_iter = alpha, fit_intercept, copy_X, max_iter
        self.tol, self.class_weight, self.solver, self.positive = tol, class_weight, solver, positive
        self.random_state = random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : RidgeClassifier
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported ``solver`` or ``positive=True``, a negative
            ``alpha``, a single class, invalid weights, or when
            ``X'X + alpha I`` cannot be factored (rescale ``X`` or raise
            ``alpha``).
        """
        return _XL_CALL(self, "fit_ridge_classifier", (X, y, sample_weight), _XL_CONTEXT)


# Refused options are listed in x_linear/NOT_IMPLEMENTED.tsv.
class RidgeCV(_LinearRegressorMixin, NumericModeMixin):
    """Ridge regression with built-in selection of ``alpha``.

    Follows scikit-learn's RidgeCV. With ``cv=None`` the alpha is chosen by
    efficient leave-one-out cross-validation; otherwise by cross-validation
    over ``cv`` scored by R^2 (weighted by ``sample_weight`` when given),
    after which the model is refit on all rows with the best alpha (the
    first one on a tie). ``scoring``, ``alpha_per_target`` and a 2-D ``y``
    are not supported.

    Parameters
    ----------
    alphas : sequence of float, default (0.1, 1.0, 10.0)
        Candidate regularization strengths; all must be > 0.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    scoring : None, default None
        Only None is supported; anything else raises ValueError.
    cv : int, splitter, list, tuple or None, default None
        None for leave-one-out; an int for that many unshuffled K-fold folds
        (2 to n_samples); a splitter from ``mojolearn.model_selection`` or a
        list or tuple of ``(train, test)`` index arrays for those splits.
        Any other object, such as a custom splitter or a generator, raises
        ``TypeError`` before any of its methods is called.
    gcv_mode : str or None, default None
        Accepted for compatibility; ignored.
    store_cv_results : bool, default False
        Store ``cv_results_``; only with ``cv=None``.
    alpha_per_target : bool, default False
        Only False is supported; True raises ValueError.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    alpha_ : float
        Selected alpha.
    best_score_ : float
        Score of the selected alpha: minus its mean squared leave-one-out
        error with ``cv=None``, otherwise its mean R^2 over the splits.
    coef_ : float32 array of shape (n_features,)
        Weights.
    intercept_ : float
        Intercept.
    cv_results_ : float32 array of shape (n_alphas,)
        Mean squared leave-one-out error of each alpha, when
        ``store_cv_results=True`` (scikit-learn stores the per-sample errors).
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.RidgeCV(alphas=(0.01, 0.1, 1.0)).fit(X, y)
    >>> model.alpha_
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 10)

    def __init__(self, alphas=(0.1, 1.0, 10.0), *, fit_intercept=True, scoring=None, cv=None,
                 gcv_mode=None, store_cv_results=False, alpha_per_target=False, numeric_mode=None, device=None):
        self.alphas, self.fit_intercept, self.scoring, self.cv = alphas, fit_intercept, scoring, cv
        self.gcv_mode, self.store_cv_results, self.alpha_per_target = gcv_mode, store_cv_results, alpha_per_target
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model and select ``alpha``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets (1-D).
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum. With ``cv`` set, each
            split's fit uses its training rows' weights and its R^2 its test
            rows' weights.

        Returns
        -------
        self : RidgeCV
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option, a non-positive alpha, an invalid
            ``cv``, ``store_cv_results`` with ``cv`` set, or when
            ``X'X + alpha I`` cannot be factored.
        """
        return _XL_CALL(self, "fit_ridge_cv", (X, y, sample_weight), _XL_CONTEXT)


# glue: once at import. The linear door holds these classes' public names and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
