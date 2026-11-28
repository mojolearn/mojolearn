# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The generalized linear models: PoissonRegressor, GammaRegressor and
TweedieRegressor (x_linear/glm.mojo).

Their public names are held by `_expansion_linear.py`, which imports this
module; `_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_linear` as their
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# ---------------------------------------------------------------------- GLMs
# Reference: scikit-learn sklearn/linear_model/_glm/glm.py; kernel
# x_linear/glm.mojo (Newton-Cholesky with an Armijo line search).

class _GLMBase(_LinearRegressorMixin, NumericModeMixin):
    _BINDING = _BINDING
    _power = 0.0

    #: the loss name in the out-of-range ValueError; None: every target is valid
    _loss_name = None


    def fit(self, X, y, sample_weight=None):
        """Fit the generalized linear model.

        Both accepted ``solver`` names run the same Newton-Cholesky solver
        with a line search.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets, inside the valid range of the model's distribution.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : object
            The fitted model.

        Raises
        ------
        ValueError
            If ``solver`` is not 'lbfgs' or 'newton-cholesky', ``warm_start``
            is True, ``alpha`` is negative, or a value of ``y`` is outside
            the valid range of the loss.
        """
        return _XL_CALL(self, "fit_glm", (X, y, sample_weight), _XL_CONTEXT)


def _glm_init(self, alpha, fit_intercept, solver, max_iter, tol, warm_start, verbose):
    self.alpha, self.fit_intercept, self.solver = alpha, fit_intercept, solver
    self.max_iter, self.tol, self.warm_start, self.verbose = max_iter, tol, warm_start, verbose


class PoissonRegressor(_GLMBase):
    """Generalized linear model with a Poisson distribution and a log link.

    Follows scikit-learn's PoissonRegressor; targets must be non-negative.
    ``predict`` returns ``exp(X @ coef_ + intercept_)``. Unlike scikit-learn,
    ``score`` returns R^2, not the deviance-based D^2.

    Parameters
    ----------
    alpha : float, default 1.0
        L2 regularization strength (>= 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    solver : {'lbfgs', 'newton-cholesky'}, default 'lbfgs'
        Accepted for compatibility; both run a Newton-Cholesky solver.
    max_iter : int, default 100
        Maximum number of solver iterations.
    tol : float, default 1e-4
        Stopping tolerance.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    verbose : int, default 0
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
    n_iter_ : int
        Number of solver iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.poisson(np.exp(X[:, 0])).astype(np.float32)
    >>> model = mojolearn.PoissonRegressor(alpha=0.01).fit(X, y)
    """
    _power = 1.0
    # y >= 0 (scikit-learn's positive_only target tag)
    _sklearn_target_tags = {"positive_only": True}

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 0)

    def __init__(self, *, alpha=1.0, fit_intercept=True, solver="lbfgs", max_iter=100, tol=1e-4,
                 warm_start=False, verbose=0, numeric_mode=None, device=None):
        _glm_init(self, alpha, fit_intercept, solver, max_iter, tol, warm_start, verbose)
        self.numeric_mode = numeric_mode
        self.device = device

    _loss_name = "HalfPoissonLoss"


class GammaRegressor(_GLMBase):
    """Generalized linear model with a Gamma distribution and a log link.

    Follows scikit-learn's GammaRegressor; targets must be positive.
    ``predict`` returns ``exp(X @ coef_ + intercept_)``. Unlike scikit-learn,
    ``score`` returns R^2, not the deviance-based D^2.

    Parameters
    ----------
    alpha : float, default 1.0
        L2 regularization strength (>= 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    solver : {'lbfgs', 'newton-cholesky'}, default 'lbfgs'
        Accepted for compatibility; both run a Newton-Cholesky solver.
    max_iter : int, default 100
        Maximum number of solver iterations.
    tol : float, default 1e-4
        Stopping tolerance.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    verbose : int, default 0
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
    n_iter_ : int
        Number of solver iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.gamma(2.0, np.exp(X[:, 0])).astype(np.float32)
    >>> model = mojolearn.GammaRegressor(alpha=0.01).fit(X, y)
    """
    _power = 2.0
    # y > 0 (scikit-learn's positive_only target tag)
    _sklearn_target_tags = {"positive_only": True}

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 1)

    def __init__(self, *, alpha=1.0, fit_intercept=True, solver="lbfgs", max_iter=100, tol=1e-4,
                 warm_start=False, verbose=0, numeric_mode=None, device=None):
        _glm_init(self, alpha, fit_intercept, solver, max_iter, tol, warm_start, verbose)
        self.numeric_mode = numeric_mode
        self.device = device

    _loss_name = "HalfGammaLoss"


# Refused powers and links are listed in x_linear/NOT_IMPLEMENTED.tsv.
class TweedieRegressor(_GLMBase):
    """Generalized linear model with a Tweedie distribution.

    Follows scikit-learn's TweedieRegressor. Supported powers are 0 (normal),
    1 (Poisson), between 1 and 2 (compound Poisson-Gamma), 2 (Gamma) and
    above 2. ``power < 0`` and
    ``0 < power < 1`` raise ValueError, as does the identity link with
    ``power > 0``. Unlike scikit-learn, ``score`` returns R^2, not the
    deviance-based D^2.

    Parameters
    ----------
    power : float, default 0.0
        Tweedie power; sets the distribution and the valid range of ``y``.
    alpha : float, default 1.0
        L2 regularization strength (>= 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    link : {'auto', 'identity', 'log'}, default 'auto'
        Link function; 'auto' is identity for ``power=0`` and log otherwise.
    solver : {'lbfgs', 'newton-cholesky'}, default 'lbfgs'
        Accepted for compatibility; both run a Newton-Cholesky solver.
    max_iter : int, default 100
        Maximum number of solver iterations.
    tol : float, default 1e-4
        Stopping tolerance.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    verbose : int, default 0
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
    n_iter_ : int
        Number of solver iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.poisson(np.exp(X[:, 0])).astype(np.float32)
    >>> model = mojolearn.TweedieRegressor(power=1.5, alpha=0.01).fit(X, y)
    """

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 2)

    def __init__(self, *, power=0.0, alpha=1.0, fit_intercept=True, link="auto", solver="lbfgs",
                 max_iter=100, tol=1e-4, warm_start=False, verbose=0, numeric_mode=None, device=None):
        self.power, self.link = power, link
        _glm_init(self, alpha, fit_intercept, solver, max_iter, tol, warm_start, verbose)
        self.numeric_mode = numeric_mode
        self.device = device


    def _sklearn_instance_target_tags(self):
        # power > 0 needs y >= 0 (power >= 1) or y > 0 (power >= 2), as
        # scikit-learn's TweedieRegressor tags it; power 0 takes any y
        try:
            return {"positive_only": float(self.power) > 0}
        except (TypeError, ValueError):
            return {}


    _loss_name = "HalfTweedieLoss"


# glue: once at import. The linear door holds these classes' public names and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
