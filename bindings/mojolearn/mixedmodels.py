# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Models for repeated measures and clustered data (lane nf-mixed, 2026-12-01).

Every public method is one native call of the family's entry (`_mixedmodels_door.py`,
bindings/mixedmodels_family_door.mojo), which reads the inputs, runs mixedmodels/*.mojo and publishes the results.
Every fit and read runs on the installation's device or, with device="cpu", on the host cores (the one word body
of each, mixedmodels/*_words.mojo, on both; GPU-gap round, lane cov-nf-b, 2026-12-01). The classes below only hold what they were given.
"""
from ._mixedmodels_door import CALL as _CALL, CONTEXT as _CONTEXT, GEE_FIT, LMM_FIT, GLMM_FIT, CONF_INT, PREDICT
from ._mode import CheckMixin as _CheckMixin
from . import _digest_rows_mixedmodels  # noqa: F401 - this family's digest rows, before its classes (lane cov-nf-b)

__all__ = ["GEE", "GEEResults", "MixedLM", "MixedLMResults", "MixedGLM", "MixedGLMResults", "families", "cov_struct",
           "Gaussian", "Binomial", "Poisson", "Independence", "Exchangeable", "Autoregressive"]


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
    grid : bool, default True
        Must be True: the autoregressive parameter is the ratio of the lag-one to the lag-zero products of the
        Pearson residuals, each averaged within its group (statsmodels' ``grid=True`` estimator). statsmodels'
        least-squares fit over all lags (``grid=False``) is not available.
    """

    def __init__(self, grid=True):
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


class _Results(_CheckMixin):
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
    digest_ : str
        The hash of the fitted state that decides this result's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (convergence, iterations and the score norm).
    """


class GEE:
    """Generalized estimating equations for clustered and repeated-measures data.

    Follows statsmodels' ``GEE`` with design matrices in place of a formula: the coefficients solve the
    estimating equations of the family's mean model with a working correlation inside each group, and their
    robust (sandwich) covariance stays valid when the working correlation is wrong. Computation is float64, on the
    GPU or on the CPU. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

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
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None or ``'gpu'``) or the CPU (``'cpu'``).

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


class MixedLMResults(_Results):
    """The result of `MixedLM.fit`.

    Attributes
    ----------
    fe_params, params : Array of shape (n_fixed,), float64
        The fixed-effect coefficients (statsmodels' ``params`` also lists the variance parameters; here ``params``
        is the fixed effects, and the variance parameters are ``cov_re`` and ``scale``).
    bse_fe, bse, tvalues, pvalues : Array of shape (n_fixed,), float64
        Standard errors of the fixed effects, z statistics and two-sided normal p-values.
    cov_params_default : Array of shape (n_fixed, n_fixed), float64
        ``scale * (X' V^-1 X)^-1``.
    cov_re : Array of shape (n_random, n_random), float64
        The covariance of the random effects.
    scale : float
        The residual variance.
    random_effects : Array of shape (n_groups, n_random), float64
        The best linear unbiased predictions of each group's random effects, rows in the order of ``groups_``
        (statsmodels returns a dict keyed by group).
    groups_ : list
        The group labels, sorted.
    fittedvalues, resid : Array of shape (n_samples,), float64
        ``exog @ fe_params + exog_re @ random_effects[group]`` and ``endog - fittedvalues``.
    llf : float
        The maximized log-likelihood (the restricted one for REML).
    aic, bic : float
        Information criteria of an ML fit (NaN for REML, as statsmodels).
    method : str
        'REML' or 'ML'.
    converged : bool
        Whether the optimizer's tolerances stopped it (False: ``maxiter``).
    n_iter, n_eval : int
        Optimizer iterations and objective evaluations.
    theta_ : Array, float64
        The lower-triangular factor L of ``cov_re / scale = L L'``, row by row.
    k_fe, k_re, nobs, n_groups : int
        Fixed effects, random effects per group, observations and groups.
    model : MixedLM
        The model that was fitted.
    digest_ : str
        The hash of the fitted state that decides this result's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (log-likelihood, criteria, convergence and
        the optimizer's counts).
    """


class MixedLM:
    """Linear mixed model for grouped data: random intercepts and slopes per group.

    Follows statsmodels' ``MixedLM`` with design matrices in place of a formula. The variance parameters maximize
    the profiled likelihood (REML or ML) by Nelder-Mead; the fixed effects and the residual variance are profiled
    out exactly. Computation is float64, on the GPU or on the CPU. In ``identical`` mode, Mojolearn returns the same
    bits on Apple, NVIDIA and AMD GPUs.

    Parameters
    ----------
    endog : array-like of shape (n_samples,)
        The response.
    exog : array-like of shape (n_samples, n_fixed)
        The fixed-effects design (include a column of ones for an intercept).
    groups : array-like of shape (n_samples,)
        The group label of each row.
    exog_re : array-like of shape (n_samples, n_random) or None, default None
        The random-effects design; None is a random intercept.
    exog_vc : None, default None
        Must be None (variance components beyond ``exog_re`` are not available).
    use_sqrt : bool, default True
        Fixed: the covariance is always optimized through its Cholesky factor; both values give the same fit.
    missing : {'none'}, default 'none'
        Rows with missing values are refused.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None or ``'gpu'``) or the CPU (``'cpu'``).

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.mixedmodels import MixedLM
    >>> x = np.tile([0.0, 1.0, 2.0, 3.0], 4)
    >>> groups = np.repeat([0, 1, 2, 3], 4)
    >>> endog = 1.0 + 0.5 * x + np.repeat([0.3, -0.2, 0.1, -0.4], 4) + np.tile([0.05, -0.05, 0.02, -0.02], 4)
    >>> res = MixedLM(endog, np.column_stack([np.ones(16), x]), groups).fit()
    >>> res.random_effects.shape
    (4, 1)
    """

    def __init__(self, endog, exog, groups, exog_re=None, exog_vc=None, use_sqrt=True, missing="none", *,
                 device=None):
        self.endog = endog
        self.exog = exog
        self.groups = groups
        self.exog_re = exog_re
        self.exog_vc = exog_vc
        self.use_sqrt = use_sqrt
        self.missing = missing
        self.device = device

    def fit(self, start_params=None, reml=True, niter_sa=0, do_cg=True, fe_pen=None, cov_pen=None, free=None,
            full_output=False, method=None, *, maxiter=1000, xatol=1e-6, fatol=1e-8):
        """Fit the model.

        Parameters
        ----------
        start_params : None, default None
            Must be None: the optimizer starts at ``cov_re = scale * I``.
        reml : bool, default True
            Restricted maximum likelihood (True) or maximum likelihood (False).
        niter_sa : int, default 0
            Must be 0.
        do_cg : bool, default True
            Fixed: accepted for statsmodels compatibility, every value gives the same fit.
        fe_pen, cov_pen, free : None, default None
            Must be None (penalized and partially fixed fits are not available).
        full_output : bool, default False
            Fixed: accepted for statsmodels compatibility.
        method : {None, 'nm'}, default None
            The optimizer: Nelder-Mead (statsmodels' default is BFGS; the optimum is the same).
        maxiter : int, default 1000
            Most Nelder-Mead iterations.
        xatol, fatol : float, default 1e-6 and 1e-8
            Nelder-Mead stops when the simplex is within xatol in every coordinate and its values within fatol.

        Returns
        -------
        MixedLMResults
        """
        return _CALL(LMM_FIT, (self, MixedLMResults(), start_params, reml, niter_sa, do_cg, fe_pen, cov_pen, free,
                               full_output, method, maxiter, xatol, fatol), _CONTEXT)


class MixedGLMResults(MixedLMResults):
    """The result of `MixedGLM.fit`: the attributes of `MixedLMResults` (``cov_params_default`` is the inverse of
    the fixed effects' information with the random effects integrated out at their modes, ``random_effects`` the
    conditional modes, ``fittedvalues`` the conditional means, and ``scale``, ``method`` and ``reml`` are absent),
    and

    Attributes
    ----------
    llf : float
        The Laplace approximation of the log-likelihood.
    deviance : float
        ``-2`` times the Laplace log-likelihood without the Poisson ``log y!`` constant (the minimized objective).
    approximation : str
        'laplace'.
    digest_ : str
        The hash of the fitted state that decides this result's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (log-likelihood, deviance, criteria,
        convergence and the optimizer's counts).
    """


class MixedGLM:
    """Generalized linear mixed model for binary and count data, fitted by the Laplace approximation.

    The binomial (0 / 1 response, logit link) or Poisson (count response, log link) model with random intercepts
    and slopes per group. The fixed effects and the random-effects covariance maximize the Laplace approximation of
    the likelihood by Nelder-Mead (as R lme4's ``glmer`` with ``nAGQ=1``). Computation is float64, on the
    GPU or on the CPU. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

    Parameters
    ----------
    endog : array-like of shape (n_samples,)
        The response: 0 and 1 for the binomial family, non-negative integers for the Poisson family.
    exog : array-like of shape (n_samples, n_fixed)
        The fixed-effects design (include a column of ones for an intercept).
    groups : array-like of shape (n_samples,)
        The group label of each row.
    exog_re : array-like of shape (n_samples, n_random) or None, default None
        The random-effects design; None is a random intercept.
    family : Binomial or Poisson
        The family with its canonical link; statsmodels family objects and the names 'binomial' and 'poisson' are
        accepted too.
    missing : {'none'}, default 'none'
        Rows with missing values are refused.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None or ``'gpu'``) or the CPU (``'cpu'``).

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.mixedmodels import MixedGLM, Binomial
    >>> x = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], 6)
    >>> groups = np.repeat(np.arange(6), 5)
    >>> endog = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0.0])
    >>> res = MixedGLM(endog, np.column_stack([np.ones(30), x]), groups, family=Binomial()).fit()
    >>> res.params.shape
    (2,)
    """

    def __init__(self, endog, exog, groups, exog_re=None, family=None, missing="none", *, device=None):
        self.endog = endog
        self.exog = exog
        self.groups = groups
        self.exog_re = exog_re
        self.family = family
        self.missing = missing
        self.device = device

    def fit(self, method=None, *, maxiter=1000, xatol=1e-6, fatol=1e-8):
        """Fit the model.

        Parameters
        ----------
        method : {None, 'nm'}, default None
            The optimizer: Nelder-Mead over the fixed effects and the random-effects covariance together.
        maxiter : int, default 1000
            Most Nelder-Mead iterations.
        xatol, fatol : float, default 1e-6 and 1e-8
            Nelder-Mead stops when the simplex is within xatol in every coordinate and its values within fatol.

        Returns
        -------
        MixedGLMResults
        """
        return _CALL(GLMM_FIT, (self, MixedGLMResults(), method, maxiter, xatol, fatol), _CONTEXT)
