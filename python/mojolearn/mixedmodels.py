# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Models for repeated measures and clustered data (lane nf-mixed, 2026-12-01).

Every public method is one native call of the family's entry (`_mixedmodels_door.py`,
bindings/mixedmodels_family_door.mojo), which reads the inputs, runs mixedmodels/*.mojo on the host cores and
publishes the results. The classes below only hold what they were given.
"""
from ._mixedmodels_door import CALL as _CALL, CONTEXT as _CONTEXT, GEE_FIT, CONF_INT, PREDICT

__all__ = ["GEE", "GEEResults", "families", "cov_struct", "Gaussian", "Binomial", "Poisson", "Independence",
           "Exchangeable", "Autoregressive"]


class Gaussian:
    """The Gaussian family with the identity link.

    Parameters
    ----------
    link : None or 'identity', default None
        The link function; only the canonical identity link is available.
    """

    def __init__(self, link=None):
        self.link = link


class Binomial:
    """The binomial family with the logit link.

    Parameters
    ----------
    link : None or 'logit', default None
        The link function; only the canonical logit link is available.
    """

    def __init__(self, link=None):
        self.link = link


class Poisson:
    """The Poisson family with the log link.

    Parameters
    ----------
    link : None or 'log', default None
        The link function; only the canonical log link is available.
    """

    def __init__(self, link=None):
        self.link = link


class Independence:
    """Independence working correlation: the observations of a group are treated as uncorrelated."""


class Exchangeable:
    """Exchangeable working correlation: every pair of observations in a group has the same correlation."""


class Autoregressive:
    """First-order autoregressive working correlation: observations k steps apart in a group's time order have
    correlation ``alpha ** k``.

    Parameters
    ----------
    grid : bool, default False
        Must be False: the autoregressive parameter is estimated by the method of moments from the products of
        consecutive Pearson residuals. statsmodels' grid search (``grid=True``) is not available.
    """

    def __init__(self, grid=False):
        self.grid = grid


class families:
    """The distribution families, as ``statsmodels.genmod.families``."""
    Gaussian = Gaussian
    Binomial = Binomial
    Poisson = Poisson


class cov_struct:
    """The working correlation structures, as ``statsmodels.genmod.cov_struct``."""
    Independence = Independence
    Exchangeable = Exchangeable
    Autoregressive = Autoregressive


class _Results:
    """What every result of this module shares: the coefficient table and its reads."""

    def cov_params(self):
        """The covariance matrix of the coefficients.

        Returns
        -------
        Array of shape (n_params, n_params), float64
        """
        return self.cov_params_default

    def conf_int(self, alpha=0.05):
        """Confidence intervals of the coefficients, ``params -/+ z * bse`` with the normal quantile z.

        Parameters
        ----------
        alpha : float, default 0.05
            The intervals cover each coefficient with level ``1 - alpha``.

        Returns
        -------
        Array of shape (n_params, 2), float64
            Lower and upper bounds.
        """
        return _CALL(CONF_INT, (self, alpha), _CONTEXT)

    def predict(self, exog=None, offset=None, exposure=None):
        """The mean of each row from the fixed effects, ``g^-1(exog @ params + offset + log(exposure))``.

        Parameters
        ----------
        exog : array-like of shape (n_samples, n_params) or None, default None
            The rows to predict; None uses the model's own rows (with its offset and exposure).
        offset, exposure : array-like of shape (n_samples,) or None, default None
            Added to the linear predictor (the exposure through its logarithm).

        Returns
        -------
        Array of shape (n_samples,), float64
        """
        return _CALL(PREDICT, (self, exog, offset, exposure), _CONTEXT)


class GEEResults(_Results):
    """The result of `GEE.fit`.

    Attributes
    ----------
    params : Array of shape (n_params,), float64
        The coefficients.
    bse, tvalues, pvalues : Array of shape (n_params,), float64
        Standard errors (from the covariance chosen by ``cov_type``), z statistics and two-sided normal p-values.
    cov_params_default : Array of shape (n_params, n_params), float64
        The covariance chosen by ``cov_type``.
    cov_robust, cov_naive : Array of shape (n_params, n_params), float64
        The robust (sandwich) and the naive (model-based) covariance.
    cov_type : str
        'robust' or 'naive'.
    scale : float
        The scale: the Pearson estimate for the Gaussian family, 1 for the binomial and Poisson families.
    dep_params : float
        The working correlation's parameter (0 for independence).
    fittedvalues, resid : Array of shape (n_samples,), float64
        The fitted means and ``endog - fittedvalues``.
    converged : bool
        Whether the score norm fell below ``ctol``.
    n_iter : int
        Iterations run.
    score_norm : float
        The norm of the estimating function at the start of the last iteration.
    nobs, n_groups : int
        Observations and groups.
    groups_ : list
        The group labels, sorted.
    model : GEE
        The model that was fitted.
    """


class GEE:
    """Generalized estimating equations for clustered and repeated-measures data.

    Follows statsmodels' ``GEE`` with design matrices in place of a formula: the coefficients solve the
    estimating equations of the family's mean model with a working correlation inside each group, and their
    robust (sandwich) covariance stays valid when the working correlation is wrong. Computation is float64 on the
    CPU, with the same result on every machine.

    Parameters
    ----------
    endog : array-like of shape (n_samples,)
        The response.
    exog : array-like of shape (n_samples, n_params)
        The design matrix (include a column of ones for an intercept).
    groups : array-like of shape (n_samples,)
        The group (cluster) label of each row.
    time : array-like of shape (n_samples,) or None, default None
        Orders the rows of each group for the autoregressive working correlation (ties keep the input order);
        None uses the input order.
    family : Gaussian, Binomial, Poisson or None, default None
        The distribution family with its canonical link (identity, logit, log); None is Gaussian. A
        statsmodels family object or the names 'gaussian', 'binomial' and 'poisson' are accepted too.
    cov_struct : Independence, Exchangeable, Autoregressive or None, default None
        The working correlation; None is Independence. The names 'independence', 'exchangeable' and
        'autoregressive' are accepted too.
    missing : {'none'}, default 'none'
        Rows with missing values are refused.
    offset : array-like of shape (n_samples,) or None, default None
        Added to the linear predictor.
    exposure : array-like of shape (n_samples,) or None, default None
        Positive; its logarithm is added to the linear predictor.
    dep_data, constraint, weights : None, default None
        Must be None (extra dependence data, linear constraints and observation weights are not available).
    update_dep : bool, default True
        Whether the working correlation's parameter is estimated; False keeps it at 0.
    device : {None, 'cpu'}, default None
        Where the computation runs: the CPU (``'gpu'`` raises ValueError).

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.mixedmodels import GEE, Exchangeable
    >>> x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    >>> exog = np.column_stack([np.ones(9), x])
    >>> endog = np.array([1.0, 2.9, 5.2, 0.8, 3.1, 4.9, 1.2, 3.0, 5.1])
    >>> groups = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    >>> res = GEE(endog, exog, groups, cov_struct=Exchangeable()).fit()
    >>> res.params.shape
    (2,)
    """

    def __init__(self, endog, exog, groups, time=None, family=None, cov_struct=None, missing="none", offset=None,
                 exposure=None, dep_data=None, constraint=None, update_dep=True, weights=None, *, device=None):
        self.endog = endog
        self.exog = exog
        self.groups = groups
        self.time = time
        self.family = family
        self.cov_struct = cov_struct
        self.missing = missing
        self.offset = offset
        self.exposure = exposure
        self.dep_data = dep_data
        self.constraint = constraint
        self.update_dep = update_dep
        self.weights = weights
        self.device = device

    def fit(self, maxiter=60, ctol=1e-06, start_params=None, params_niter=1, first_dep_update=0,
            cov_type="robust", ddof_scale=None, scaling_factor=1.0, scale=None):
        """Fit the model.

        Parameters
        ----------
        maxiter : int, default 60
            Most iterations; each updates the working correlation's parameter, then takes one Gauss-Newton step.
        ctol : float, default 1e-6
            The fit stops when the norm of the estimating function falls below ctol.
        start_params : array-like of shape (n_params,) or None, default None
            Starting coefficients (zeros when None; statsmodels starts from a GLM fit, which reaches the same
            solution).
        params_niter : int, default 1
            Must be 1.
        first_dep_update : int, default 0
            Must be 0: the working correlation is updated from the first iteration.
        cov_type : {'robust', 'naive'}, default 'robust'
            The covariance behind ``bse`` (``'bias_reduced'`` raises ValueError).
        ddof_scale : int or None, default None
            Degrees of freedom removed in the scale and correlation estimates; None is the number of coefficients.
        scaling_factor : float, default 1.0
            Multiplies both covariances.
        scale : None, default None
            Must be None: the scale is estimated.

        Returns
        -------
        GEEResults
        """
        return _CALL(GEE_FIT, (self, GEEResults(), maxiter, ctol, start_params, cov_type, ddof_scale, scaling_factor,
                               params_niter, first_dep_update, scale), _CONTEXT)
