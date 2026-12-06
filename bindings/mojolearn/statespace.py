# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Kalman filtering and smoothing for linear and nonlinear state-space models, and structural time series.

`KalmanFilter` is the linear-Gaussian filter with pykalman's names and parameters: `filter`, `smooth` (the
Rauch-Tung-Striebel smoother), `loglikelihood`, and `filter_information` (the information form, which also takes a
diffuse prior). `ExtendedKalmanFilter` and `UnscentedKalmanFilter` filter the built-in tracking models
(constant velocity or constant turn, observed as positions or as range and bearing), each in the covariance form or
the square-root form. `UnobservedComponents` fits local level, local linear trend and seasonal structural models by
maximum likelihood.

Every filter runs many independent filters at once: observations of shape ``(n_timesteps, n_dim_obs)`` are one
filter, and ``(n_filters, n_timesteps, n_dim_obs)`` are ``n_filters`` filters, each with the shared model arrays or
with its own (a leading axis of ``n_filters``). A NaN in an observation marks it missing: that step is predicted and
not updated, as pykalman does for a masked step.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

The computation is float32 with every sum in a fixed order, so results agree with pykalman and statsmodels to
float32 rounding, not bit for bit. Every class takes ``device=None | "gpu" | "cpu"``: None runs on this
installation's device, "cpu" on the CPU, "gpu" requires a GPU installation.

Examples
--------
>>> import numpy as np
>>> from mojolearn.statespace import KalmanFilter
>>> kf = KalmanFilter(transition_matrices=[[1.0, 1.0], [0.0, 1.0]], observation_matrices=[[1.0, 0.0]])
>>> X = np.arange(10, dtype=np.float32).reshape(10, 1)
>>> means, covariances = kf.filter(X)
"""
from . import _backend as _ss_backend
from . import _native_family_bridge as _ss_bridge
from ._mode import CheckMixin as _CheckMixin, ParamsMixin
from . import _digest_fields
from . import _digest_rows_statespace  # noqa: F401 - the family's digest rows, before any class (lane cov-nf-a)

__all__ = ["KalmanFilter", "ExtendedKalmanFilter", "UnscentedKalmanFilter", "UnobservedComponents",
           "UnobservedComponentsResults"]

# The state-space bindings (the GPU image and its CPU identical image), connected once, at this module's import,
# never on a call. Every public method below is ONE native call of the door, `x_statespace_call(op, args, context)`
# (bindings/statespace_door.mojo): it reads the arguments, admits the buffers and the device, and runs the filters.
_ss_bridge.connect_bindings("_mojolearn_x_statespace")
_CONTEXT = _ss_bridge.shared_context()


def _connect():
    # glue: the door of the selected tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_statespace"][_ss_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.statespace needs the compiled _mojolearn_x_statespace binding: " + reason)
        return unavailable
    return record[0].x_statespace_call


_DOOR = _connect()

# the door's operation codes (bindings/statespace_door.mojo SSD_*) and model kinds (statespace/request.mojo)
_KF_FILTER = 1
_KF_SMOOTH = 2
_KF_LOGLIK = 3
_KF_INFO = 4
_NL_FILTER = 5
_NL_LOGLIK = 6
_UC_FIT = 7
_VENDOR_USED = 8
_EKF = 1
_UKF = 2

_PYKALMAN_EM_VARS = ['transition_covariance', 'observation_covariance', 'initial_state_mean',
                     'initial_state_covariance']


class KalmanFilter(ParamsMixin):
    """Kalman filter and Rauch-Tung-Striebel smoother for a linear-Gaussian state-space model.

    Follows pykalman's ``KalmanFilter``. The model is::

        x[0]   ~ N(initial_state_mean, initial_state_covariance)
        x[t+1] = transition_matrices @ x[t] + transition_offsets + N(0, transition_covariance)
        z[t]   = observation_matrices @ x[t] + observation_offsets + N(0, observation_covariance)

    where ``x[0]`` is the state at the first observation, before it is seen. Every argument left as None takes
    pykalman's default: identity matrices and covariances, zero offsets and mean. The state dimension is read from
    the first given model array, then from `n_dim_state`, else 1; the observation dimension from the observations.
    The filter and smoother carry the Cholesky factor of each covariance (the square-root form), so every
    covariance they return is positive semidefinite, even after a very wide initial covariance.

    Parameters
    ----------
    transition_matrices : array-like of shape (n_dim_state, n_dim_state), optional
        The transition matrix; ``(n_filters, n_dim_state, n_dim_state)`` gives each filter its own.
    observation_matrices : array-like of shape (n_dim_obs, n_dim_state), optional
        The observation matrix.
    transition_covariance : array-like of shape (n_dim_state, n_dim_state), optional
        The covariance of the transition noise.
    observation_covariance : array-like of shape (n_dim_obs, n_dim_obs), optional
        The covariance of the observation noise.
    transition_offsets : array-like of shape (n_dim_state,), optional
        Added to every transition.
    observation_offsets : array-like of shape (n_dim_obs,), optional
        Added to every observation.
    initial_state_mean : array-like of shape (n_dim_state,), optional
        The mean of the state at the first observation.
    initial_state_covariance : array-like of shape (n_dim_state, n_dim_state), optional
        The covariance of the state at the first observation.
    random_state : None or int, optional
        Kept for pykalman compatibility; no method here draws random numbers.
    em_vars : list of str, optional
        Kept for pykalman compatibility; expectation-maximization fitting (pykalman's ``em``) is not available.
    n_dim_state : int, optional
        The state dimension when no model array gives it.
    n_dim_obs : int, optional
        The observation dimension; it must match the observations.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Each model array may also carry a leading axis of ``n_filters`` when the observations have shape
    ``(n_filters, n_timesteps, n_dim_obs)``: every filter then runs with its own array. pykalman's time-varying
    arrays (a leading axis of ``n_timesteps``) are not supported and raise ValueError. The state and observation
    dimensions are at most 16.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.statespace import KalmanFilter
    >>> kf = KalmanFilter(transition_covariance=[[0.01]], observation_covariance=[[1.0]])
    >>> X = np.array([[1.0], [1.2], [np.nan], [0.9]], dtype=np.float32)
    >>> smoothed_means, smoothed_covariances = kf.smooth(X)
    >>> ll = kf.loglikelihood(X)
    """

    # Device-selectable (lane tfix-a, 2026-12-05): every public call reads `device` and runs on the image it names,
    # the host column for device="cpu" beside a GPU set (bindings/statespace_door.mojo `_set_route`, called by `_kf`,
    # `_nl` and `_uc` for every filter, smoother, log-likelihood and fit).
    _mojolearn_device = True

    def __init__(self, transition_matrices=None, observation_matrices=None, transition_covariance=None,
                 observation_covariance=None, transition_offsets=None, observation_offsets=None,
                 initial_state_mean=None, initial_state_covariance=None, random_state=None,
                 em_vars=_PYKALMAN_EM_VARS, n_dim_state=None, n_dim_obs=None, *, device=None):
        self.transition_matrices = transition_matrices
        self.observation_matrices = observation_matrices
        self.transition_covariance = transition_covariance
        self.observation_covariance = observation_covariance
        self.transition_offsets = transition_offsets
        self.observation_offsets = observation_offsets
        self.initial_state_mean = initial_state_mean
        self.initial_state_covariance = initial_state_covariance
        self.random_state = random_state
        self.em_vars = em_vars
        self.n_dim_state = n_dim_state
        self.n_dim_obs = n_dim_obs
        self.device = device

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _DOOR(_VENDOR_USED, (self,), _CONTEXT)

    def filter(self, X):
        """Run the Kalman filter.

        Parameters
        ----------
        X : array-like of shape (n_timesteps, n_dim_obs) or (n_filters, n_timesteps, n_dim_obs)
            The observations; NaN marks a missing one.

        Returns
        -------
        filtered_state_means : Array of shape (n_timesteps, n_dim_state)
            The mean of each state given the observations up to and including its step.
        filtered_state_covariances : Array of shape (n_timesteps, n_dim_state, n_dim_state)
            Their covariances. Both gain a leading ``n_filters`` axis for a batch of filters.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn.statespace import KalmanFilter
        >>> means, covs = KalmanFilter().filter(np.ones((5, 1), dtype=np.float32))
        """
        return _DOOR(_KF_FILTER, (self, X), _CONTEXT)

    def smooth(self, X):
        """Run the Rauch-Tung-Striebel smoother.

        Parameters
        ----------
        X : array-like of shape (n_timesteps, n_dim_obs) or (n_filters, n_timesteps, n_dim_obs)
            The observations; NaN marks a missing one.

        Returns
        -------
        smoothed_state_means : Array of shape (n_timesteps, n_dim_state)
            The mean of each state given every observation.
        smoothed_state_covariances : Array of shape (n_timesteps, n_dim_state, n_dim_state)
            Their covariances. Both gain a leading ``n_filters`` axis for a batch of filters.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn.statespace import KalmanFilter
        >>> means, covs = KalmanFilter().smooth(np.ones((5, 1), dtype=np.float32))
        """
        return _DOOR(_KF_SMOOTH, (self, X), _CONTEXT)

    def loglikelihood(self, X):
        """The log-likelihood of the observations under the model.

        Parameters
        ----------
        X : array-like of shape (n_timesteps, n_dim_obs) or (n_filters, n_timesteps, n_dim_obs)
            The observations; a missing step contributes nothing.

        Returns
        -------
        float, or Array of shape (n_filters,) for a batch of filters

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn.statespace import KalmanFilter
        >>> ll = KalmanFilter().loglikelihood(np.zeros((4, 1), dtype=np.float32))
        """
        return _DOOR(_KF_LOGLIK, (self, X), _CONTEXT)

    def filter_information(self, X, initial_information_vector=None, initial_information_matrix=None):
        """Run the information filter: the filter on the inverse covariance.

        The information matrix is ``inv(P)`` and the information vector ``inv(P) @ mean``. With an initial
        information of zero (a diffuse prior, which the covariance form cannot express) the first steps carry no
        prior. The transition matrix and the observation covariance must be invertible.

        Parameters
        ----------
        X : array-like of shape (n_timesteps, n_dim_obs) or (n_filters, n_timesteps, n_dim_obs)
            The observations; NaN marks a missing one.
        initial_information_vector : array-like of shape (n_dim_state,), optional
            The information vector of the state at the first observation.
        initial_information_matrix : array-like of shape (n_dim_state, n_dim_state), optional
            Its information matrix. Give both or neither; by default they are made from `initial_state_mean`
            and `initial_state_covariance`.

        Returns
        -------
        information_vectors : Array of shape (n_timesteps, n_dim_state)
        information_matrices : Array of shape (n_timesteps, n_dim_state, n_dim_state)
            After each step's update. Both gain a leading ``n_filters`` axis for a batch of filters.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn.statespace import KalmanFilter
        >>> kf = KalmanFilter(transition_covariance=[[0.0]])
        >>> y, Y = kf.filter_information(np.ones((3, 1), dtype=np.float32), [0.0], [[0.0]])
        """
        return _DOOR(_KF_INFO, (self, X, initial_information_vector, initial_information_matrix), _CONTEXT)


class ExtendedKalmanFilter(ParamsMixin):
    """Extended Kalman filter for the built-in tracking models.

    The motion and observation models are linearized at the current estimate (their Jacobians are exact). The
    covariance form follows the linear filter; the square-root form propagates the Cholesky factor by orthogonal
    triangularization.

    Parameters
    ----------
    transition_model : {"constant_velocity", "constant_turn"}, default "constant_velocity"
        The motion model. "constant_velocity" has the state ``(px, py, vx, vy)``; "constant_turn" has
        ``(px, py, vx, vy, omega)``, a coordinated turn of rate `omega` (radians per unit time; a rate of 0 is
        the constant-velocity motion).
    observation_model : {"position", "range_bearing"}, default "position"
        "position" observes ``(px, py)``; "range_bearing" observes the range and the bearing (radians, from the x
        axis, in ``[-pi, pi)``) from `sensor_position`.
    dt : float, default 1.0
        The time between steps.
    sensor_position : (float, float), default (0.0, 0.0)
        Where the range and bearing are measured from.
    transition_covariance : array-like of shape (n_dim_state, n_dim_state), optional
        The transition noise covariance (identity by default).
    observation_covariance : array-like of shape (2, 2), optional
        The observation noise covariance (identity by default).
    initial_state_mean, initial_state_covariance : array-like, optional
        The state at the first observation (zeros and identity by default).
    square_root : bool, default False
        Carry the Cholesky factor of the covariance instead of the covariance (the square-root form, which keeps
        it positive definite); the covariances must then be positive definite.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    The model arrays may carry a leading axis of ``n_filters`` as in `KalmanFilter`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.statespace import ExtendedKalmanFilter
    >>> ekf = ExtendedKalmanFilter(observation_model="range_bearing", sensor_position=(-10.0, 0.0))
    >>> X = np.array([[10.0, 0.0], [10.5, 0.05], [11.1, 0.1]], dtype=np.float32)
    >>> means, covs = ekf.filter(X)
    """

    # Device-selectable (lane tfix-a, 2026-12-05): every public call reads `device` and runs on the image it names,
    # the host column for device="cpu" beside a GPU set (bindings/statespace_door.mojo `_set_route`, called by `_kf`,
    # `_nl` and `_uc` for every filter, smoother, log-likelihood and fit).
    _mojolearn_device = True

    def __init__(self, transition_model="constant_velocity", observation_model="position", dt=1.0,
                 sensor_position=(0.0, 0.0), transition_covariance=None, observation_covariance=None,
                 initial_state_mean=None, initial_state_covariance=None, square_root=False, *, device=None):
        self.transition_model = transition_model
        self.observation_model = observation_model
        self.dt = dt
        self.sensor_position = sensor_position
        self.transition_covariance = transition_covariance
        self.observation_covariance = observation_covariance
        self.initial_state_mean = initial_state_mean
        self.initial_state_covariance = initial_state_covariance
        self.square_root = square_root
        self.device = device

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _DOOR(_VENDOR_USED, (self,), _CONTEXT)

    def filter(self, X):
        """Run the filter.

        Parameters
        ----------
        X : array-like of shape (n_timesteps, 2) or (n_filters, n_timesteps, 2)
            The observations; NaN marks a missing one.

        Returns
        -------
        filtered_state_means : Array of shape (n_timesteps, n_dim_state)
        filtered_state_covariances : Array of shape (n_timesteps, n_dim_state, n_dim_state)
            Both gain a leading ``n_filters`` axis for a batch of filters.
        """
        return _DOOR(_NL_FILTER, (self, X, _EKF), _CONTEXT)

    def loglikelihood(self, X):
        """The log-likelihood of the observations (the sum of each step's Gaussian innovation term).

        Returns
        -------
        float, or Array of shape (n_filters,) for a batch of filters
        """
        return _DOOR(_NL_LOGLIK, (self, X, _EKF), _CONTEXT)


class UnscentedKalmanFilter(ParamsMixin):
    """Unscented Kalman filter for the built-in tracking models.

    Uses the ``2 * n_dim_state + 1`` scaled sigma points of van der Merwe with parameters `alpha`, `beta` and
    `kappa`. The square-root form carries the Cholesky factor (QR triangularization and rank-one updates).
    pykalman's ``transition_functions`` and ``observation_functions`` (Python callables) are not supported: name a
    built-in model instead.

    Parameters
    ----------
    transition_model : {"constant_velocity", "constant_turn"}, default "constant_velocity"
        The motion model. "constant_velocity" has the state ``(px, py, vx, vy)``; "constant_turn" has
        ``(px, py, vx, vy, omega)``, a coordinated turn of rate `omega` (radians per unit time; a rate of 0 is
        the constant-velocity motion).
    observation_model : {"position", "range_bearing"}, default "position"
        "position" observes ``(px, py)``; "range_bearing" observes the range and the bearing (radians, from the x
        axis, in ``[-pi, pi)``) from `sensor_position`.
    dt : float, default 1.0
        The time between steps.
    sensor_position : (float, float), default (0.0, 0.0)
        Where the range and bearing are measured from.
    transition_covariance : array-like of shape (n_dim_state, n_dim_state), optional
        The transition noise covariance (identity by default).
    observation_covariance : array-like of shape (2, 2), optional
        The observation noise covariance (identity by default).
    initial_state_mean, initial_state_covariance : array-like, optional
        The state at the first observation (zeros and identity by default).
    square_root : bool, default False
        Carry the Cholesky factor of the covariance instead of the covariance (the square-root form, which keeps
        it positive definite); the covariances must then be positive definite.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    alpha : float, default 1.0
        The spread of the sigma points. Values much below 1 give a large negative central weight; in float32
        keep alpha near 1.
    beta : float, default 2.0
        Prior knowledge of the distribution (2 is optimal for a Gaussian).
    kappa : float, default 0.0
        The secondary scaling parameter; ``n_dim_state + kappa`` must be positive.
    transition_functions, observation_functions : None
        Accepted for pykalman compatibility; anything but None raises TypeError.

    The model arrays may carry a leading axis of ``n_filters`` as in `KalmanFilter`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.statespace import UnscentedKalmanFilter
    >>> ukf = UnscentedKalmanFilter(transition_model="constant_turn", dt=0.5)
    >>> X = np.array([[0.0, 0.0], [0.5, 0.1], [1.0, 0.3]], dtype=np.float32)
    >>> ll = ukf.loglikelihood(X)
    """

    # Device-selectable (lane tfix-a, 2026-12-05): every public call reads `device` and runs on the image it names,
    # the host column for device="cpu" beside a GPU set (bindings/statespace_door.mojo `_set_route`, called by `_kf`,
    # `_nl` and `_uc` for every filter, smoother, log-likelihood and fit).
    _mojolearn_device = True

    def __init__(self, transition_model="constant_velocity", observation_model="position", dt=1.0,
                 sensor_position=(0.0, 0.0), transition_covariance=None, observation_covariance=None,
                 initial_state_mean=None, initial_state_covariance=None, square_root=False, alpha=1.0, beta=2.0,
                 kappa=0.0, transition_functions=None, observation_functions=None, *, device=None):
        self.transition_model = transition_model
        self.observation_model = observation_model
        self.dt = dt
        self.sensor_position = sensor_position
        self.transition_covariance = transition_covariance
        self.observation_covariance = observation_covariance
        self.initial_state_mean = initial_state_mean
        self.initial_state_covariance = initial_state_covariance
        self.square_root = square_root
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self.transition_functions = transition_functions
        self.observation_functions = observation_functions
        self.device = device

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _DOOR(_VENDOR_USED, (self,), _CONTEXT)

    def filter(self, X):
        """Run the filter.

        Parameters
        ----------
        X : array-like of shape (n_timesteps, 2) or (n_filters, n_timesteps, 2)
            The observations; NaN marks a missing one.

        Returns
        -------
        filtered_state_means : Array of shape (n_timesteps, n_dim_state)
        filtered_state_covariances : Array of shape (n_timesteps, n_dim_state, n_dim_state)
            Both gain a leading ``n_filters`` axis for a batch of filters.
        """
        return _DOOR(_NL_FILTER, (self, X, _UKF), _CONTEXT)

    def loglikelihood(self, X):
        """The log-likelihood of the observations (the sum of each step's Gaussian innovation term).

        Returns
        -------
        float, or Array of shape (n_filters,) for a batch of filters
        """
        return _DOOR(_NL_LOGLIK, (self, X, _UKF), _CONTEXT)


class UnobservedComponents:
    """Structural time-series model: level, trend and seasonal components, fitted by maximum likelihood.

    Follows statsmodels' ``UnobservedComponents`` for the components it supports. The observation is the level
    plus the seasonal plus an irregular term; the level moves by the trend (when there is one) and, when
    stochastic, by its own noise; the seasonal is the dummy form of period `seasonal`. Every component variance
    that is stochastic is a parameter, named as statsmodels names it (``sigma2.irregular``, ``sigma2.level``,
    ``sigma2.trend``, ``sigma2.seasonal``). Many series are fitted at once when `endog` has shape
    ``(n_series, nobs)``.

    Parameters
    ----------
    endog : array-like of shape (nobs,), (nobs, 1) or (n_series, nobs)
        The series; NaN marks a missing observation.
    level : bool or str, default False
        A specification name ("local level" or "llevel", "local linear trend" or "lltrend", "smooth trend" or
        "strend", "deterministic constant" or "dconstant", "deterministic trend" or "dtrend", "local linear
        deterministic trend" or "lldtrend"), or True to build the model from `trend`, `irregular` and the
        ``stochastic_*`` flags. A model needs a level and an irregular component; the specifications without one
        ("random walk", "random trend", "fixed intercept", ...) raise NotImplementedError.
    trend : bool, default False
        Include a trend (with ``level=True``).
    seasonal : int, optional
        The seasonal period (at least 2). The state has at most 16 entries, so the period is at most 15 (14 with a
        trend).
    irregular : bool, default False
        Include the irregular term (with ``level=True``; it is required).
    stochastic_level, stochastic_trend : bool, default False
        Whether the level and the trend have their own noise (with ``level=True``).
    stochastic_seasonal : bool, default True
        Whether the seasonal has its own noise.
    freq_seasonal, cycle, autoregressive, exog, stochastic_freq_seasonal, stochastic_cycle, damped_cycle,
    cycle_period_bounds :
        statsmodels' other components; they are not supported and raise NotImplementedError unless left at their
        defaults.
    mle_regression : bool, default True
        Accepted for statsmodels compatibility (it applies to `exog`, which is not supported).
    use_exact_diffuse : bool, default False
        Accepted for statsmodels compatibility. The log-likelihood is always the exact diffuse one (the first
        steps, until the states are identified, are its burn-in); the smoothed states always start from an
        approximate diffuse prior.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.statespace import UnobservedComponents
    >>> y = np.cumsum(np.ones(40, dtype=np.float32)) + np.tile([0.5, -0.5], 20).astype(np.float32)
    >>> res = UnobservedComponents(y, level="local level", seasonal=2).fit()
    >>> res.params.shape
    (2,)
    """

    # Device-selectable (lane tfix-a, 2026-12-05): every public call reads `device` and runs on the image it names,
    # the host column for device="cpu" beside a GPU set (bindings/statespace_door.mojo `_set_route`, called by `_kf`,
    # `_nl` and `_uc` for every filter, smoother, log-likelihood and fit).
    _mojolearn_device = True

    def __init__(self, endog, level=False, trend=False, seasonal=None, freq_seasonal=None, cycle=False,
                 autoregressive=None, exog=None, irregular=False, stochastic_level=False, stochastic_trend=False,
                 stochastic_seasonal=True, stochastic_freq_seasonal=None, stochastic_cycle=False, damped_cycle=False,
                 cycle_period_bounds=None, mle_regression=True, use_exact_diffuse=False, *, device=None):
        self.endog = endog
        self.level = level
        self.trend = trend
        self.seasonal = seasonal
        self.freq_seasonal = freq_seasonal
        self.cycle = cycle
        self.autoregressive = autoregressive
        self.exog = exog
        self.irregular = irregular
        self.stochastic_level = stochastic_level
        self.stochastic_trend = stochastic_trend
        self.stochastic_seasonal = stochastic_seasonal
        self.stochastic_freq_seasonal = stochastic_freq_seasonal
        self.stochastic_cycle = stochastic_cycle
        self.damped_cycle = damped_cycle
        self.cycle_period_bounds = cycle_period_bounds
        self.mle_regression = mle_regression
        self.use_exact_diffuse = use_exact_diffuse
        self.device = device

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _DOOR(_VENDOR_USED, (self,), _CONTEXT)

    def fit(self, start_params=None, method="nm", maxiter=500, disp=False, callback=None):
        """Fit the component variances by maximum likelihood and smooth the states.

        Parameters
        ----------
        start_params : array-like of shape (n_params,), optional
            Starting variances (positive), in the order of `param_names`. By default every variance starts at the
            variance of the series' first differences divided by the number of parameters.
        method : {"nm"}, default "nm"
            The optimizer: Nelder-Mead over the log variances. statsmodels' default is "lbfgs", which is not
            available here; the maximum found is the same to the optimizer's tolerance.
        maxiter : int, default 500
            The most Nelder-Mead iterations.
        disp : bool, default False
            Accepted for statsmodels compatibility; nothing is printed.
        callback : None
            A Python callable is not supported; anything but None raises TypeError.

        Returns
        -------
        UnobservedComponentsResults
        """
        return _DOOR(_UC_FIT, (self, UnobservedComponentsResults(self), start_params, method, maxiter, disp,
                                callback), _CONTEXT)


class UnobservedComponentsResults:
    """The result of `UnobservedComponents.fit`, with statsmodels' attribute names.

    Attributes
    ----------
    model : UnobservedComponents
        The model that was fitted.
    params : Array of shape (n_params,) or (n_series, n_params)
        The fitted variances, in the order of `param_names`.
    param_names : list of str
        ``sigma2.irregular``, ``sigma2.level``, ``sigma2.trend``, ``sigma2.seasonal`` (those in the model).
    llf : float or Array of shape (n_series,)
        The exact diffuse log-likelihood at `params`.
    aic, bic : float or Array of shape (n_series,)
        ``-2 llf + 2 n_params`` and ``-2 llf + n_params log(nobs_effective)``.
    nobs : int
        The observations per series.
    nobs_effective : float or Array of shape (n_series,)
        The observed steps after the diffuse burn-in (the steps the log-likelihood sums).
    smoothed_state : Array of shape (k_states, nobs) or (n_series, k_states, nobs)
        The smoothed states: the level, then the trend, then the seasonal states.
    smoothed_state_cov : Array of shape (k_states, k_states, nobs) or (n_series, k_states, k_states, nobs)
        Their covariances.
    mle_retvals : dict
        ``iterations`` and ``converged`` (1.0 when the simplex met its tolerance) of the optimizer.
    """

    # `digest_` and `training_digest_` (lane cov-nf-a, 2026-12-01): the shared properties of _mode.CheckMixin (one
    # native call each), without CheckMixin's `check`, which answers rows by predict or transform, which this object
    # does not have. The fitted results' digest: the variances, the log-likelihood and its criteria, the smoothed states
    # and covariances (bindings/mojolearn/_digest_rows_statespace.py); `training_digest_`: the optimizer's record.
    # Nothing per call.
    digest_ = vars(_CheckMixin)["digest_"]
    training_digest_ = vars(_CheckMixin)["training_digest_"]

    def __init__(self, model):
        self.model = model


# glue: once, the class's rows of the digest tables (CheckMixin declares its own subclasses)
_digest_fields.declare(UnobservedComponentsResults)
