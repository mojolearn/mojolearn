# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Bayesian sampling: Markov chain Monte Carlo with many chains at once, and convergence diagnostics.

The samplers follow NumPyro's interface: build a target (one of the built-in models below), wrap it in a sampler
(:class:`NUTS`, :class:`HMC` or :class:`RandomWalkMetropolis`), and run it with :class:`MCMC`. Warmup follows Stan:
the step size is tuned by dual averaging and a diagonal mass matrix is estimated in windows of growing length. All
chains run at once, one chain per GPU thread (or per CPU task), so thousands of chains cost little more than one.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. For a sampler this means every
chain takes the same accept and reject decisions, the same tree directions and the same U-turns on every device, so
the draws themselves are identical, not just their distribution. Computation is float32.

The diagnostics follow ArviZ: :func:`rhat`, :func:`ess`, :func:`mcse` and :func:`summary` take arrays of shape
``(chain, draw, *shape)`` or a dict of them (as :meth:`MCMC.get_samples` returns with ``group_by_chain=True``).

Example
-------
>>> import numpy as np
>>> from mojolearn import bayes
>>> model = bayes.MultivariateNormalModel(np.zeros(2, np.float32), np.eye(2, dtype=np.float32))
>>> mcmc = bayes.MCMC(bayes.NUTS(model), num_warmup=500, num_samples=1000, num_chains=4)
>>> mcmc.run(0)
>>> samples = mcmc.get_samples()          # {"x": array of shape (4000, 2)}
>>> bayes.rhat(mcmc.get_samples(group_by_chain=True))["x"]
"""
from ._bayes_door import CALL as _CALL, CONTEXT as _CONTEXT, RUN as _RUN, GET_SAMPLES as _GET_SAMPLES, \
    GET_EXTRA as _GET_EXTRA, RHAT as _RHAT, ESS as _ESS, MCSE as _MCSE, SUMMARY as _SUMMARY
from ._mode import CheckMixin as _CheckMixin
from . import _digest_fields
from ._bayes_usermodel import UserModel  # lane nf-usermodels (2026-12-01): a log density stated as a program

# DIGESTS (lane cov-nf-c, 2026-12-01). A run MCMC takes `digest_` and `training_digest_` from the shared base
# (`_mode.CheckMixin`): one native call that hashes, in Mojo, the fields entered below, so a user runs the same chains
# on two devices and compares two strings. The kept draws, the extra fields and their names decide every answer of
# `get_samples`, `get_extra_fields` and `summary`; `last_state` (the chains' last positions, tuned step sizes and mass
# diagonals) is the run's published end state. NumPyro's names carry no trailing "_", so they are named here and the
# door marks the run fitted (`_mojolearn_fitted`). The targets and the samplers hold only their constructor data and
# have no digest. Rows entered once, at this module's import, before the classes; nothing runs during a run.
_digest_fields.rows(EXTRA_BY_NAME={"MCMC": ("_samples", "_extra", "_extra_fields", "last_state")})

__all__ = ["MultivariateNormalModel", "LinearRegressionModel", "LogisticRegressionModel", "HierarchicalNormalModel",
           "UserModel", "RandomWalkMetropolis", "HMC", "NUTS", "MCMC", "rhat", "ess", "mcse", "summary"]

# bayes/models.mojo MODEL_* and bayes/samplers.mojo ALGO_*
_MODEL_MVN = 1
_MODEL_LINREG = 2
_MODEL_LOGREG = 3
_MODEL_HIER = 4
_ALGO_RWM = 1
_ALGO_HMC = 2
_ALGO_NUTS = 3


class MultivariateNormalModel:
    """A multivariate normal target: x ~ MultivariateNormal(loc, covariance_matrix).

    Mainly a test target with known moments: the draws' mean and covariance converge to `loc` and
    `covariance_matrix`.

    Parameters
    ----------
    loc : array-like of shape (k,)
        The mean.
    covariance_matrix : array-like of shape (k, k)
        A symmetric positive definite covariance (its lower triangle is read).

    Notes
    -----
    Samples are returned under the name ``"x"``, shape ``(..., k)``.
    """
    _kind = _MODEL_MVN

    def __init__(self, loc, covariance_matrix):
        self.loc = loc
        self.covariance_matrix = covariance_matrix


class LinearRegressionModel:
    """Bayesian linear regression with a normal likelihood.

    ``y_i ~ Normal(X_i . coef + intercept, sigma)``, with priors ``coef_j ~ Normal(0, prior_scale)``,
    ``intercept ~ Normal(0, intercept_scale)`` and ``sigma ~ HalfNormal(sigma_scale)``. The sampler works on
    ``log(sigma)``.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The covariates.
    y : array-like of shape (n_samples,)
        The responses.
    fit_intercept : bool, default True
        Whether the model has an intercept.
    prior_scale : float, default 10.0
        Scale of the normal prior on each coefficient.
    intercept_scale : float, default 10.0
        Scale of the normal prior on the intercept.
    sigma_scale : float, default 10.0
        Scale of the half-normal prior on the noise standard deviation.

    Notes
    -----
    Samples are returned as ``"coef"`` (shape ``(..., n_features)``), ``"intercept"`` (when fitted) and
    ``"sigma"``.
    """
    _kind = _MODEL_LINREG

    def __init__(self, X, y, *, fit_intercept=True, prior_scale=10.0, intercept_scale=10.0, sigma_scale=10.0):
        self.X = X
        self.y = y
        self.fit_intercept = fit_intercept
        self.prior_scale = prior_scale
        self.intercept_scale = intercept_scale
        self.sigma_scale = sigma_scale


class LogisticRegressionModel:
    """Bayesian logistic regression.

    ``y_i ~ Bernoulli(sigmoid(X_i . coef + intercept))``, with priors ``coef_j ~ Normal(0, prior_scale)`` and
    ``intercept ~ Normal(0, intercept_scale)``.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The covariates.
    y : array-like of shape (n_samples,)
        The labels, 0 or 1 (or False and True).
    fit_intercept : bool, default True
        Whether the model has an intercept.
    prior_scale : float, default 2.5
        Scale of the normal prior on each coefficient.
    intercept_scale : float, default 10.0
        Scale of the normal prior on the intercept.

    Notes
    -----
    Samples are returned as ``"coef"`` (shape ``(..., n_features)``) and ``"intercept"`` (when fitted).
    """
    _kind = _MODEL_LOGREG

    def __init__(self, X, y, *, fit_intercept=True, prior_scale=2.5, intercept_scale=10.0):
        self.X = X
        self.y = y
        self.fit_intercept = fit_intercept
        self.prior_scale = prior_scale
        self.intercept_scale = intercept_scale


class HierarchicalNormalModel:
    """The hierarchical normal model of the eight-schools example, in its non-centred form.

    ``theta_j = mu + tau * eta_j`` and ``y_j ~ Normal(theta_j, sigma_j)``, with priors ``mu ~ Normal(0, mu_scale)``,
    ``tau ~ HalfCauchy(tau_scale)`` and ``eta_j ~ Normal(0, 1)``. The sampler works on ``mu``, ``log(tau)`` and
    ``eta``.

    Parameters
    ----------
    y : array-like of shape (n_groups,)
        The observed group effects.
    sigma : array-like of shape (n_groups,)
        Their known, positive standard errors.
    mu_scale : float, default 5.0
        Scale of the normal prior on the population mean.
    tau_scale : float, default 5.0
        Scale of the half-Cauchy prior on the population standard deviation.

    Notes
    -----
    Samples are returned as ``"mu"``, ``"tau"``, ``"theta"`` and ``"eta"`` (the last two of shape
    ``(..., n_groups)``).
    """
    _kind = _MODEL_HIER

    def __init__(self, y, sigma, *, mu_scale=5.0, tau_scale=5.0):
        self.y = y
        self.sigma = sigma
        self.mu_scale = mu_scale
        self.tau_scale = tau_scale


class RandomWalkMetropolis:
    """Random-walk Metropolis: propose ``theta + scale * z`` with ``z ~ Normal(0, I)`` in the unconstrained space and
    accept with the Metropolis probability.

    Parameters
    ----------
    model : a mojolearn.bayes model
        The target.
    scale : float, default 1.0
        The proposal's standard deviation. Warmup does not tune it.
    """
    _algo = _ALGO_RWM

    def __init__(self, model, scale=1.0):
        self.model = model
        self.scale = scale


class HMC:
    """Hamiltonian Monte Carlo with a fixed number of leapfrog steps per iteration.

    Parameters
    ----------
    model : a mojolearn.bayes model
        The target.
    step_size : float, default 1.0
        The leapfrog step size, the starting point of its tuning when `adapt_step_size`.
    adapt_step_size : bool, default True
        Tune the step size during warmup (Stan's dual averaging).
    adapt_mass_matrix : bool, default True
        Estimate a diagonal mass matrix during warmup (Stan's windows).
    dense_mass : bool, default False
        Must be False: the mass matrix is diagonal.
    target_accept_prob : float, default 0.8
        The acceptance probability the step-size tuning aims at.
    trajectory_length : float, default 2*pi
        With `num_steps` None, each iteration takes ``ceil(trajectory_length / step_size)`` leapfrog steps (at most
        1024).
    num_steps : int or None, default None
        The number of leapfrog steps per iteration (at most 1024).
    """
    _algo = _ALGO_HMC

    def __init__(self, model, step_size=1.0, adapt_step_size=True, adapt_mass_matrix=True, dense_mass=False,
                 target_accept_prob=0.8, trajectory_length=6.283185307179586, num_steps=None):
        self.model = model
        self.step_size = step_size
        self.adapt_step_size = adapt_step_size
        self.adapt_mass_matrix = adapt_mass_matrix
        self.dense_mass = dense_mass
        self.target_accept_prob = target_accept_prob
        self.trajectory_length = trajectory_length
        self.num_steps = num_steps


class NUTS:
    """The No-U-Turn sampler with multinomial sampling of the trajectory.

    Each iteration doubles the trajectory in a random direction until it makes a U-turn (Stan's criterion), a
    leapfrog step diverges, or `max_tree_depth` doublings were made; the next state is drawn from the trajectory in
    proportion to its probability.

    Parameters
    ----------
    model : a mojolearn.bayes model
        The target.
    step_size : float, default 1.0
        The leapfrog step size, the starting point of its tuning when `adapt_step_size`.
    adapt_step_size : bool, default True
        Tune the step size during warmup (Stan's dual averaging).
    adapt_mass_matrix : bool, default True
        Estimate a diagonal mass matrix during warmup (Stan's windows).
    dense_mass : bool, default False
        Must be False: the mass matrix is diagonal.
    target_accept_prob : float, default 0.8
        The acceptance probability the step-size tuning aims at.
    max_tree_depth : int, default 10
        The most doublings per iteration (at most 15).
    """
    _algo = _ALGO_NUTS

    def __init__(self, model, step_size=1.0, adapt_step_size=True, adapt_mass_matrix=True, dense_mass=False,
                 target_accept_prob=0.8, max_tree_depth=10):
        self.model = model
        self.step_size = step_size
        self.adapt_step_size = adapt_step_size
        self.adapt_mass_matrix = adapt_mass_matrix
        self.dense_mass = dense_mass
        self.target_accept_prob = target_accept_prob
        self.max_tree_depth = max_tree_depth


class MCMC(_CheckMixin):
    """Run a sampler: warmup, then the kept draws of every chain.

    Parameters
    ----------
    sampler : NUTS, HMC or RandomWalkMetropolis
        The sampler and its target.
    num_warmup : int
        Warmup iterations per chain (discarded; the step size and mass matrix are tuned here).
    num_samples : int
        Iterations per chain after warmup.
    num_chains : int, default 1
        Independent chains, all run at once.
    thinning : int, default 1
        Keep every `thinning`-th draw: ``num_samples // thinning`` draws per chain.
    postprocess_fn : None
        Must be None (a Python callable is not run during sampling).
    chain_method : {'parallel', 'sequential', 'vectorized'}, default 'parallel'
        Accepted for NumPyro compatibility; every value runs all chains at once and gives the same draws.
    progress_bar : bool, default True
        Accepted for NumPyro compatibility; no progress bar is shown.
    jit_model_args : bool, default False
        Accepted for NumPyro compatibility; it changes nothing.
    device : {None, 'gpu', 'cpu'}, default None
        Where the chains run: None on this installation's device, 'gpu' on the GPU (it requires a GPU installation),
        'cpu' on the CPU. Every device returns the same draws.

    Attributes
    ----------
    last_state : dict
        After :meth:`run`: ``"z"`` the chains' last unconstrained positions ``(num_chains, n_params)``,
        ``"step_size"`` the tuned step sizes ``(num_chains,)`` and ``"inverse_mass_matrix"`` the tuned diagonals
        ``(num_chains, n_params)``.
    """

    def __init__(self, sampler, *, num_warmup, num_samples, num_chains=1, thinning=1, postprocess_fn=None,
                 chain_method="parallel", progress_bar=True, jit_model_args=False, device=None):
        self.sampler = sampler
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.num_chains = num_chains
        self.thinning = thinning
        self.postprocess_fn = postprocess_fn
        self.chain_method = chain_method
        self.progress_bar = progress_bar
        self.jit_model_args = jit_model_args
        self.device = device

    def run(self, rng_key=0, *args, extra_fields=(), init_params=None, **kwargs):
        """Run warmup and sampling for every chain.

        Parameters
        ----------
        rng_key : int, default 0
            A non-negative integer seed. Chain ``c`` reads its own stream of the seed, so the draws do not depend on
            how many chains run or where.
        *args, **kwargs
            Model arguments are not taken (the built-in models hold their data); passing any raises TypeError.
        extra_fields : tuple of str, default ()
            The per-draw fields :meth:`get_extra_fields` returns besides ``"diverging"``: any of
            ``"accept_prob"``, ``"potential_energy"``, ``"num_steps"`` and ``"tree_depth"``.
        init_params : array-like of shape (n_params,) or (num_chains, n_params), or None
            Starting points in the unconstrained space (scale parameters as their logarithm). None draws each
            coordinate uniformly from (-2, 2), as Stan and NumPyro do.

        Returns
        -------
        None
        """
        return _CALL(_RUN, (self, rng_key, init_params, extra_fields, args, kwargs), _CONTEXT)

    def get_samples(self, group_by_chain=False):
        """The kept draws, by name.

        Parameters
        ----------
        group_by_chain : bool, default False
            Shape ``(num_chains, num_draws, ...)`` when True, else ``(num_chains * num_draws, ...)``.

        Returns
        -------
        dict of str to Array (float32)
        """
        return _CALL(_GET_SAMPLES, (self, group_by_chain), _CONTEXT)

    def get_extra_fields(self, group_by_chain=False):
        """Per-draw diagnostics: ``"diverging"`` (1 for a divergent transition) and the fields named in
        ``run(extra_fields=...)``: ``"accept_prob"`` (the transition's mean acceptance probability),
        ``"potential_energy"`` (the negative log density, up to a constant), ``"num_steps"`` (leapfrog steps) and
        ``"tree_depth"`` (NUTS doublings).

        Returns
        -------
        dict of str to Array
        """
        return _CALL(_GET_EXTRA, (self, group_by_chain), _CONTEXT)

    def summary(self, var_names=None):
        """ArviZ's summary columns of the draws, computed on the device the chains ran on: see :func:`summary`.

        Returns
        -------
        dict of str to dict of str to float or Array
        """
        return _CALL(_SUMMARY, (self, var_names, None, True), _CONTEXT)


def rhat(data, *, var_names=None, method="rank", device=None):
    """The potential scale reduction factor R-hat (ArviZ's definitions).

    Parameters
    ----------
    data : array-like of shape (chain, draw, *shape), or dict of such arrays
        The draws (at least 4 per chain).
    var_names : list of str or None, default None
        The keys of a dict to read (None: all).
    method : {'rank', 'split', 'folded', 'z_scale', 'identity'}, default 'rank'
        'rank' is the rank-normalized split R-hat (the larger of the bulk and folded forms).
    device : {None, 'gpu', 'cpu'}, default None
        Where the diagnostics run: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same values.

    Returns
    -------
    float for a (chain, draw) array, Array of the parameter shape otherwise; a dict of those for a dict.
    R-hat compares chains, so an array with a single chain gives NaN, as in ArviZ.
    """
    return _CALL(_RHAT, (data, var_names, method, False, device), _CONTEXT)


def ess(data, *, var_names=None, method="bulk", relative=False, prob=None, device=None):
    """The effective sample size (ArviZ's definitions, Geyer's initial monotone sequence).

    Parameters
    ----------
    data : array-like of shape (chain, draw, *shape), or dict of such arrays
        The draws (at least 4 per chain).
    var_names : list of str or None, default None
        The keys of a dict to read (None: all).
    method : str, default 'bulk'
        Which effective sample size: 'bulk', 'tail', 'quantile', 'local', 'mean', 'sd', 'median', 'mad',
        'z_scale', 'folded' or 'identity'.
    relative : bool, default False
        Divide by the number of draws.
    prob : float, tuple of two floats, or None, default None
        The probability read by the 'tail', 'quantile' and 'local' methods, as in ArviZ. 'tail': one value ``p``
        uses the quantiles ``p`` and ``1 - p``, a pair ``(low, high)`` uses those two, and None uses 0.89 and
        1 - 0.89. 'quantile': one value, None meaning 0.89. None takes ArviZ's default for a dict or Dataset
        (``rcParams["stats.ci_prob"]``) for an array too, where ArviZ's array interface requires ``prob``. 'local': a pair ``(low, high)``, the ESS of the draws
        between those two quantiles. A probability must lie in (0, 1] (a pair's lower one in [0, 1]); the other
        methods take no ``prob``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the diagnostics run: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same values.

    Returns
    -------
    float for a (chain, draw) array, Array of the parameter shape otherwise; a dict of those for a dict.
    """
    return _CALL(_ESS, (data, var_names, method, relative, device, prob), _CONTEXT)


def mcse(data, *, var_names=None, method="mean", device=None):
    """The Monte Carlo standard error of the mean or of the standard deviation.

    Parameters
    ----------
    data : array-like of shape (chain, draw, *shape), or dict of such arrays
        The draws (at least 4 per chain).
    var_names : list of str or None, default None
        The keys of a dict to read (None: all).
    method : {'mean', 'sd'}, default 'mean'
        Which estimate's standard error.
    device : {None, 'gpu', 'cpu'}, default None
        Where the diagnostics run: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same values.

    Returns
    -------
    float for a (chain, draw) array, Array of the parameter shape otherwise; a dict of those for a dict.
    """
    return _CALL(_MCSE, (data, var_names, method, False, device), _CONTEXT)


def summary(data, *, var_names=None, device=None):
    """ArviZ's summary columns: mean, sd, mcse_mean, mcse_sd, ess_bulk, ess_tail and r_hat.

    Parameters
    ----------
    data : array-like of shape (chain, draw, *shape), or dict of such arrays
        The draws (at least 4 per chain). A single array is reported under the name ``"x"``.
    var_names : list of str or None, default None
        The keys of a dict to read (None: all).
    device : {None, 'gpu', 'cpu'}, default None
        Where the diagnostics run: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same values.

    Returns
    -------
    dict of str to dict of str to float or Array
        For each name, each column: a float for a scalar parameter, an Array of the parameter shape otherwise.
    """
    return _CALL(_SUMMARY, (data, var_names, device, False), _CONTEXT)
