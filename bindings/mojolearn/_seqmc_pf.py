# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Particle filters and their built-in state-space models (lane nf-particle-hmm, 2026-12-01).

`ParticleFilter.filter` is one native call of the family's entry (`_seqmc_door.py`, bindings/seqmc_family_door.mojo,
bindings/seqmc_pf_door.mojo), which reads the filter, the model's parameters and the data, runs seqmc/pf.mojo on the
GPU or the host cores and publishes the results. The model classes hold parameters only; nothing in them is called
during a run.
"""
from ._seqmc_door import CALL as _CALL, CONTEXT as _CONTEXT, PF_FILTER, GET_PARAMS, SET_PARAMS, VENDOR_USED
from ._mode import CheckMixin as _CheckMixin
from . import _digest_fields

__all__ = ["ParticleFilter", "LinearGauss", "MVLinearGauss", "StochVol", "BearingsOnly"]


class _Model:
    _KIND = -1
    _PARAM_NAMES = ()

    def get_params(self, deep=True):
        """Return the model's parameters as a dictionary."""
        return _CALL(GET_PARAMS, (self, self._PARAM_NAMES), _CONTEXT)

    def set_params(self, **params):
        """Set parameters and return the model."""
        return _CALL(SET_PARAMS, (self, self._PARAM_NAMES, params), _CONTEXT)


class LinearGauss(_Model):
    """The univariate linear Gaussian state-space model, as ``particles.state_space_models.LinearGauss``.

    ``X_0 ~ N(0, sigma0^2)``, ``X_t = rho X_{t-1} + sigmaX U_t``, ``Y_t = X_t + sigmaY V_t`` with U and V standard
    normal.

    Parameters
    ----------
    sigmaX : float, default 1.0
    sigmaY : float, default 0.2
    rho : float, default 0.9
    sigma0 : float or None, default None
        None uses the stationary scale ``sigmaX / sqrt(1 - rho^2)`` (|rho| must be below 1).
    """

    _KIND = 0
    _PARAM_NAMES = ("sigmaX", "sigmaY", "rho", "sigma0")

    def __init__(self, sigmaX=1.0, sigmaY=0.2, rho=0.9, sigma0=None):
        self.sigmaX = sigmaX
        self.sigmaY = sigmaY
        self.rho = rho
        self.sigma0 = sigma0


class MVLinearGauss(_Model):
    """The multivariate linear Gaussian state-space model, as ``particles.state_space_models.MVLinearGauss``.

    ``X_0 ~ N(mu0, cov0)``, ``X_t = F X_{t-1} + U_t`` with ``U_t ~ N(0, covX)``, ``Y_t = G X_t + V_t`` with
    ``V_t ~ N(0, covY)``. The state and the observation have at most 4 dimensions. Only the lower triangles of the
    covariances are read; covX and cov0 may be singular (a deterministic direction), covY must be positive definite.

    Parameters
    ----------
    F : array-like of shape (dx, dx)
    G : array-like of shape (dy, dx)
    covX : array-like of shape (dx, dx)
    covY : array-like of shape (dy, dy)
    mu0 : array-like of shape (dx,) or None, default None
        None is zeros.
    cov0 : array-like of shape (dx, dx) or None, default None
        None is covX.
    """

    _KIND = 1
    _PARAM_NAMES = ("F", "G", "covX", "covY", "mu0", "cov0")

    def __init__(self, F=None, G=None, covX=None, covY=None, mu0=None, cov0=None):
        self.F = F
        self.G = G
        self.covX = covX
        self.covY = covY
        self.mu0 = mu0
        self.cov0 = cov0


class StochVol(_Model):
    """The stochastic volatility model, as ``particles.state_space_models.StochVol``.

    ``X_0 ~ N(mu, sigma^2 / (1 - rho^2))``, ``X_t = mu + rho (X_{t-1} - mu) + sigma U_t``,
    ``Y_t ~ N(0, exp(X_t))``.

    Parameters
    ----------
    mu : float, default -1.02
    rho : float, default 0.9702
        Must be strictly between -1 and 1.
    sigma : float, default 0.178
    """

    _KIND = 2
    _PARAM_NAMES = ("mu", "rho", "sigma")

    def __init__(self, mu=-1.02, rho=0.9702, sigma=0.178):
        self.mu = mu
        self.rho = rho
        self.sigma = sigma


class BearingsOnly(_Model):
    """Bearings-only tracking of a target moving at nearly constant velocity in the plane.

    The state is ``(x, y, vx, vy)``. Each step of length ``dt`` adds ``dt`` times the velocity to the position, and
    a random acceleration of scale ``sigmaX`` held over the step moves the position by ``sigmaX dt^2 / 2`` and the
    velocity by ``sigmaX dt`` per axis. The observation is the bearing ``atan2(y - sensor_y, x - sensor_x)`` plus
    normal noise of scale ``sigmaY`` (radians); the residual is wrapped into (-pi, pi]. The defaults are the
    example of Gordon, Salmond and Smith (1993) in this state order.

    Parameters
    ----------
    sigmaX : float, default 0.001
    sigmaY : float, default 0.005
    dt : float, default 1.0
    x0 : array-like of shape (4,), default (0.0, 0.4, 0.0, -0.05)
        Mean of the initial state.
    sigma0 : float or array-like of shape (4,), default (0.5, 0.3, 0.005, 0.01)
        Standard deviations of the initial state (independent coordinates).
    sensor : array-like of shape (2,), default (0.0, 0.0)
        Position of the sensor.
    """

    _KIND = 3
    _PARAM_NAMES = ("sigmaX", "sigmaY", "dt", "x0", "sigma0", "sensor")

    def __init__(self, sigmaX=0.001, sigmaY=0.005, dt=1.0, x0=(0.0, 0.4, 0.0, -0.05),
                 sigma0=(0.5, 0.3, 0.005, 0.01), sensor=(0.0, 0.0)):
        self.sigmaX = sigmaX
        self.sigmaY = sigmaY
        self.dt = dt
        self.x0 = x0
        self.sigma0 = sigma0
        self.sensor = sensor


class UserStateSpace(_Model):
    """A state-space model whose transition and observation are your own programs.

    ``X_0 ~ N(mu0, cov0)``, ``X_t = transition(X_{t-1}, Z_t)`` with ``Z_t`` standard normal noise of the state's
    size, and the observation's log-density ``log p(Y_t | X_t) = observation(X_t, Y_t)``. Each program is captured
    with ``mojolearn.ops.Session.capture`` and saved with ``Program.save(path)``: pass the path (or the program's
    record tuple ``(int_words, float_words, parameters)``). The transition takes two inputs, the state and the
    noise (dx numbers each), and returns the next state (dx numbers); the observation takes the state and the
    observation (dy numbers) and returns one number. The state and the observation have at most 4 dimensions. The
    auxiliary filter's look-ahead point is the transition at zero noise.

    Parameters
    ----------
    transition : str or path-like or tuple
        The transition program.
    observation : str or path-like or tuple
        The observation log-density program.
    mu0 : array-like of shape (dx,) or None, default None
        None is zeros.
    cov0 : array-like of shape (dx, dx) or None, default None
        None is the identity.

    Examples
    --------
    >>> from mojolearn import seqmc
    >>> model = seqmc.UserStateSpace("transition.mlprog", "observation.mlprog")  # doctest: +SKIP
    >>> pf = seqmc.ParticleFilter(model, N=1000).filter(data)  # doctest: +SKIP
    """

    _KIND = 4
    _PARAM_NAMES = ("transition", "observation", "mu0", "cov0")

    def __init__(self, transition=None, observation=None, mu0=None, cov0=None):
        self.transition = transition
        self.observation = observation
        self.mu0 = mu0
        self.cov0 = cov0


class ParticleFilter:
    """Bootstrap or auxiliary particle filter on a built-in state-space model.

    Follows the ``particles`` library's ``SMC`` with a bootstrap Feynman-Kac model (``auxiliary=False``) or an
    auxiliary one whose look-ahead weight is ``p(y_t | E[X_t | x_{t-1}])`` (``auxiliary=True``). The particles are
    resampled when the effective sample size of the weights falls below ``ESSrmin * N``. Many independent filters
    run at once: pass data of shape (n_filters, T, dy).

    Every random draw is a pure function of ``random_state``, the filter, and the draw's position, and the
    resampling picks particle ``i`` for slot ``j`` as the first index whose fixed-order cumulative weight exceeds
    ``(j + U) / N`` of the total: every device keeps the same particles and returns the same bits.

    Parameters
    ----------
    model : LinearGauss, MVLinearGauss, StochVol or BearingsOnly
        The state-space model. A Python model class is not accepted (it would have to be called during the run).
    N : int, default 100
        Particles per filter.
    resampling : {'systematic', 'stratified'}, default 'systematic'
        The resampling scheme. 'multinomial', 'residual', 'ssp' and 'killing' raise ValueError.
    ESSrmin : float, default 0.5
        Resample when the effective sample size is below ``ESSrmin * N`` (1.0: at every step; 0: never).
    auxiliary : bool, default False
        Run the auxiliary particle filter.
    store_history, verbose, qmc : bool, default False
        Must be False (``particles`` parameters this filter does not provide).
    collect : None, default None
        Must be None: the weighted means and variances are always kept.
    random_state : int or None, default None
        Seed of the random stream (None is 0). A NumPy generator raises ValueError.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. Every device returns the same result.

    Attributes
    ----------
    logLt_ : float, or Array of shape (n_filters,)
        Estimate of the log-likelihood of the data.
    logLts_ : Array of shape (T,) or (n_filters, T), float64
        The estimate after each step (``particles``' ``summaries.logLts``).
    ESSs_ : Array of shape (T,) or (n_filters, T), float64
        Effective sample size of the weights each step's resampling decision used.
    rs_flags_ : Array of shape (T,) or (n_filters, T), int64
        1 where the filter resampled.
    means_, vars_ : Array of shape (T, dx) or (n_filters, T, dx), float64
        Weighted mean and variance of the state after each step (the filtering moments).
    X_ : Array of shape (N, dx) or (n_filters, N, dx), float64
        The final particles.
    lw_ : Array of shape (N,) or (n_filters, N), float64
        Their log-weights, normalized so that their exponentials sum to one.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import seqmc
    >>> y = np.array([0.1, -0.3, 0.2, 0.05, -0.1], dtype=np.float32)
    >>> pf = seqmc.ParticleFilter(seqmc.StochVol(), N=200, random_state=1).filter(y)
    >>> pf.means_.shape
    (5, 1)
    """

    _PARAM_NAMES = ("model", "N", "resampling", "ESSrmin", "auxiliary", "store_history", "verbose", "qmc",
                    "collect", "random_state", "device")

    # Device-selectable (lane tfix-a, 2026-12-05): `filter`, its one public call, reads `device` and runs on the image
    # it names, the host column for device="cpu" beside a GPU set (bindings/seqmc_pf_door.mojo `seqmc_pf_filter`:
    # `seq_device`, then bindings/seqmc_unpack.mojo `seq_image`).
    _mojolearn_device = True

    def __init__(self, model=None, *, N=100, resampling="systematic", ESSrmin=0.5, auxiliary=False,
                 store_history=False, verbose=False, qmc=False, collect=None, random_state=None, device=None):
        self.model = model
        self.N = N
        self.resampling = resampling
        self.ESSrmin = ESSrmin
        self.auxiliary = auxiliary
        self.store_history = store_history
        self.verbose = verbose
        self.qmc = qmc
        self.collect = collect
        self.random_state = random_state
        self.device = device

    # `digest_` and `training_digest_` (lane cov-nf-a, 2026-12-01): the shared properties of _mode.CheckMixin (one
    # native call each), without CheckMixin's `check`, which needs a predict or transform of rows that a filter does
    # not have. The digest of a filter that has run hashes the public results `filter` publishes (logLt_, logLts_,
    # ESSs_, rs_flags_, means_, vars_, X_, lw_) by the shared rule of bindings/mojolearn/_digest_fields.py (every public
    # field ending in "_"); `training_digest_` has nothing to add. Nothing per call.
    digest_ = vars(_CheckMixin)["digest_"]
    training_digest_ = vars(_CheckMixin)["training_digest_"]

    def filter(self, data):
        """Run the filter over the data.

        Parameters
        ----------
        data : array-like of shape (T,), (T, dy) or (n_filters, T, dy)
            The observations of each step (one filter), or of each filter of a batch.

        Returns
        -------
        self
        """
        return _CALL(PF_FILTER, (self, data), _CONTEXT)

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def get_params(self, deep=True):
        """Return the constructor parameters as a dictionary."""
        return _CALL(GET_PARAMS, (self, self._PARAM_NAMES), _CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters and return the filter."""
        return _CALL(SET_PARAMS, (self, self._PARAM_NAMES, params), _CONTEXT)


# glue: once, the class's rows of the digest tables (CheckMixin declares its own subclasses)
_digest_fields.declare(ParticleFilter)
