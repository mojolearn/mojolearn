# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QuantileRegressor (x_linear/quantile.mojo).

Its public name is held by `_expansion_linear.py`, which imports this module;
`_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_linear` as its
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# ----------------------------------------------------------------- Quantile
# Reference problem: scikit-learn sklearn/linear_model/_quantile.py; the
# solver is ADMM (x_linear/quantile.mojo), not their linear program.

class QuantileRegressor(_LinearRegressorMixin, NumericModeMixin):
    """Linear regression that predicts a conditional quantile.

    Solves scikit-learn's QuantileRegressor problem (the pinball loss plus
    an L1 penalty) with ADMM instead of a linear program, then moves the
    answer onto the linear program's vertex (the rows the fit passes through
    solved exactly) whenever that does not raise the objective, so results
    agree with scikit-learn's exact solution. ``solver`` accepts
    scikit-learn's names but always runs ADMM; ``max_iter`` and ``tol`` are
    mojolearn's own keywords.

    Parameters
    ----------
    quantile : float, default 0.5
        Quantile to predict, strictly between 0 and 1.
    alpha : float, default 1.0
        L1 regularization strength (>= 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    solver : str, default 'highs'
        Accepted for compatibility; the fit always runs ADMM.
    solver_options : dict or None, default None
        Accepted for compatibility; ignored.
    max_iter : int, default 5000
        Maximum number of ADMM iterations.
    tol : float, default 1e-4
        ADMM relative tolerance; the absolute tolerance is ``tol / 100``.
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
    n_iter_ : int
        Number of ADMM iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X[:, 0] + rng.standard_normal(1000).astype(np.float32)
    >>> model = mojolearn.QuantileRegressor(quantile=0.9, alpha=0.0).fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 8)

    def __init__(self, *, quantile=0.5, alpha=1.0, fit_intercept=True, solver="highs",
                 solver_options=None, max_iter=5000, tol=1e-4, numeric_mode=None, device=None):
        self.quantile, self.alpha, self.fit_intercept = quantile, alpha, fit_intercept
        self.solver, self.solver_options, self.max_iter, self.tol = solver, solver_options, max_iter, tol
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : QuantileRegressor
            The fitted model.

        Raises
        ------
        ValueError
            If ``quantile`` is not in (0, 1), ``alpha`` is negative or the
            weights are invalid.
        """
        return _XL_CALL(self, "fit_quantile", (X, y, sample_weight), _XL_CONTEXT)


# glue: once at import. The linear door holds this class's public name and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
