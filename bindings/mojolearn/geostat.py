# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Geostatistics: empirical variograms, variogram models and kriging.

Every public function and method is one native call of the geostat family's entry (`_geostat_door.py`,
bindings/geostat_door.mojo); the computation runs on the GPU or the CPU in float32 with the same result on every
device. The empirical variogram follows GSTools' ``vario_estimate``; the kriging classes follow PyKrige.
"""
from ._geostat_door import (CALL as _CALL, CONTEXT as _CONTEXT, VARIO, STANDARD_BINS, MODEL_FIT, MODEL_EVAL,
                            KRIGE_INIT, KRIGE_EXEC, VENDOR_USED)
# `digest_` and `training_digest_` (lane cov-nf-d, 2026-12-01): the two shared properties of `_mode.CheckMixin` (one
# native digest read each, bindings/fitted_digest_door.mojo), without CheckMixin's `check`: these classes answer
# through `variogram` / `covariance` / `execute`, not `predict` / `transform`, so `check` could not run them.
# `_digest_rows_geostat` names the fields that decide their answers. Nothing here runs at fit or at a call: one
# declaration per class, at import (bottom of the module).
from ._mode import CheckMixin as _CheckMixin, ParamsMixin as _ParamsMixin, SklearnTagsMixin as _SklearnTagsMixin
from . import _digest_fields
from . import _digest_rows_geostat  # noqa: F401  (import-time: the family's rows of the digest tables)
_DIGEST = vars(_CheckMixin)["digest_"]
_TRAINING_DIGEST = vars(_CheckMixin)["training_digest_"]

__all__ = ["vario_estimate", "standard_bins", "VariogramModel", "SimpleKriging", "OrdinaryKriging",
           "UniversalKriging", "OrdinaryKriging3D"]

# the kriging kinds of bindings/geostat_door.mojo
_SIMPLE = 0
_ORDINARY = 1
_UNIVERSAL = 2

_PI_OVER_8 = 0.39269908169872414


def vario_estimate(pos, field, bin_edges=None, sampling_size=None, sampling_seed=None, estimator="matheron",
                   latlon=False, direction=None, angles=None, angles_tol=_PI_OVER_8, bandwidth=None,
                   no_data=float("nan"), mask=None, mesh_type="unstructured", return_counts=False, mean=None,
                   normalizer=None, trend=None, fit_normalizer=False, *, device=None):
    """Estimate the empirical variogram of a field, as GSTools' ``vario_estimate``.

    Every pair of points contributes to the bin of its distance (a pair belongs to bin ``b`` when
    ``bin_edges[b] <= h < bin_edges[b + 1]``). With directions, a pair also counts for each direction it lies
    within ``angles_tol`` of (either orientation) and, with a bandwidth, within ``bandwidth`` of the direction's
    axis.

    Parameters
    ----------
    pos : array-like of shape (dim, n_points)
        Coordinates of the points (one row per dimension, as GSTools).
    field : array-like of shape (n_points,)
        Values at the points. Every value must be finite.
    bin_edges : array-like of shape (n_bins + 1,) or None, default None
        Increasing bin edges; None uses `standard_bins`.
    sampling_size, sampling_seed : None
        Random subsampling of the points is not available; must be None.
    estimator : {'matheron', 'cressie'}, default 'matheron'
        Matheron's estimator (half the mean squared difference) or the robust Cressie-Hawkins estimator.
    latlon : bool, default False
        Must be False (great-circle distances are not available).
    direction : array-like of shape (n_directions, dim) or None, default None
        Direction vectors (normalised here) of a directional variogram.
    angles : array-like or None, default None
        In two dimensions, the angles (radians) of the directions, instead of `direction`.
    angles_tol : float, default pi / 8
        Largest angle between a pair and a direction.
    bandwidth : float or None, default None
        Largest distance of a pair from the direction's axis.
    no_data : float, default nan
        Must be NaN; non-finite field values are refused.
    mask, mean, normalizer, trend : None
        Not available; must be None.
    mesh_type : {'unstructured'}, default 'unstructured'
    return_counts : bool, default False
        Also return the number of pairs in each bin.
    fit_normalizer : bool, default False
        Must be False.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU, 'cpu' on the CPU. Every
        device returns the same float32 result.

    Returns
    -------
    bin_center : Array of shape (n_bins,), float32
    gamma : Array of shape (n_bins,) or (n_directions, n_bins), float32
        The estimated semivariance (0 for an empty bin).
    counts : Array of the shape of `gamma`, int64
        Returned when `return_counts` is True.

    Examples
    --------
    >>> import mojolearn
    >>> centers, gamma = mojolearn.vario_estimate([[0.0, 1.0, 2.0, 3.0]], [0.0, 1.0, 0.0, 1.0], [0.5, 1.5, 2.5])
    >>> float(gamma[0])
    0.5
    """
    return _CALL(VARIO, (pos, field, bin_edges, estimator, direction, angles, angles_tol, bandwidth, return_counts,
                         device, sampling_size, sampling_seed, latlon, no_data, mask, mesh_type, mean, normalizer,
                         trend, fit_normalizer), _CONTEXT)


def standard_bins(pos=None, dim=2, latlon=False, mesh_type="unstructured", field_shape=None, max_dist=None,
                  bin_no=None, *, device=None):
    """Standard bin edges for `vario_estimate`, as GSTools' ``standard_bins``.

    Parameters
    ----------
    pos : array-like of shape (dim, n_points) or None, default None
        Coordinates of the points; needed unless both `max_dist` and `bin_no` are given.
    dim : int, default 2
        Accepted for GSTools compatibility; the dimension is read from `pos`.
    latlon : bool, default False
        Must be False.
    mesh_type : {'unstructured'}, default 'unstructured'
    field_shape : None
        Must be None.
    max_dist : float or None, default None
        Largest edge; None is a third of the diagonal of the points' bounding box.
    bin_no : int or None, default None
        Number of bins; None is GSTools' Sturges rule ``ceil(2 log2(n_points) + 1)``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU, 'cpu' on the CPU. Every
        device returns the same float32 edges.

    Returns
    -------
    Array of shape (bin_no + 1,), float32
        Evenly spaced edges from 0 to `max_dist`.

    Examples
    --------
    >>> import mojolearn
    >>> list(mojolearn.standard_bins(max_dist=2.0, bin_no=2))
    [0.0, 1.0, 2.0]
    """
    return _CALL(STANDARD_BINS, (pos, dim, latlon, mesh_type, field_shape, max_dist, bin_no, device), _CONTEXT)


class VariogramModel:
    """A variogram model, its least-squares fit to an empirical variogram and its evaluation.

    The models follow PyKrige's parameterisation with ``(psill, range, nugget)``: spherical
    ``nugget + psill (1.5 s - 0.5 s^3)`` below the range (``s = h / range``), exponential
    ``nugget + psill (1 - exp(-3 h / range))``, Gaussian ``nugget + psill (1 - exp(-(7 h / (4 range))^2))``,
    Matern with smoothness `nu` and length scale `range`, and the pure nugget.

    Parameters
    ----------
    model : {'spherical', 'exponential', 'gaussian', 'matern', 'nugget'}, default 'spherical'
    psill, range, nugget : float, default 1.0, 1.0, 0.0
        The parameters used before `fit` (and by `variogram` and `covariance` when the model is not fitted).
    nu : {0.5, 1.5, 2.5}, default 1.5
        Smoothness of the Matern model.
    weight : bool, default False
        Fit with PyKrige's logistic weights, which favour the short lags.
    loss : {'soft_l1', 'linear'}, default 'soft_l1'
        The fit's loss: PyKrige's robust soft L1 loss or plain least squares.
    device : {None, 'gpu', 'cpu'}, default None
        Where `fit`, `variogram` and `covariance` run: None on this installation's device, 'gpu' on the GPU, 'cpu'
        on the CPU. Every device returns the same float32 parameters and values.

    Attributes
    ----------
    psill_, range_, nugget_, sill_ : float
        The fitted parameters (``sill_ = psill_ + nugget_``).
    variogram_model_parameters_ : Array of shape (3,), float32
        ``[psill, range, nugget]``.
    n_iter_ : int
        Iterations of the fit.
    converged_ : bool
        Whether the fit's stopping test held.
    digest_ : str
        The hash of the fitted model (its kind, ``nu`` and fitted parameters): the same string on every device for
        the same fit, so two fits can be compared.
    training_digest_ : str
        The hash of the fit's record (``n_iter_``, ``converged_``).

    Examples
    --------
    >>> import mojolearn
    >>> m = mojolearn.VariogramModel("exponential").fit([1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 0.9, 0.95])
    >>> m.converged_ in (True, False)
    True
    """

    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    # scikit-learn's estimator surface (lane tfix-c, 2026-12-05, Andrew: every public class with fit has it): the
    # constructor-signature `get_params` / `set_params` of _mode.ParamsMixin (its native parameter schema, connected
    # when this module loads; `set_params` rebuilds through the constructor and drops a fit, as every package
    # estimator's does) and the tag methods of _mode.SklearnTagsMixin, taken as the digest properties are taken from
    # CheckMixin. Nothing per call.
    _get_param_names = vars(_ParamsMixin)["_get_param_names"]
    get_params = vars(_ParamsMixin)["get_params"]
    set_params = vars(_ParamsMixin)["set_params"]
    __sklearn_tags__ = vars(_SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(_SklearnTagsMixin)["__sklearn_is_fitted__"]

    def __init__(self, model="spherical", psill=1.0, range=1.0, nugget=0.0, nu=1.5, weight=False,
                 loss="soft_l1", *, device=None):
        self.model = model
        self.psill = psill
        self.range = range
        self.nugget = nugget
        self.nu = nu
        self.weight = weight
        self.loss = loss
        self.device = device

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def fit(self, lags, semivariance, weights=None):
        """Fit the model's parameters to an empirical variogram.

        Parameters
        ----------
        lags : array-like of shape (n_lags,)
            Lag distances (bin centres or mean pair distances).
        semivariance : array-like of shape (n_lags,)
        weights : array-like of shape (n_lags,) or None, default None
            Non-negative weight of each lag's residual (instead of ``weight=True``).

        Returns
        -------
        self : VariogramModel
        """
        return _CALL(MODEL_FIT, (self, lags, semivariance, weights), _CONTEXT)

    def variogram(self, h):
        """The semivariance at distances `h` (float32 Array of the shape of `h`)."""
        return _CALL(MODEL_EVAL, (self, h, 0), _CONTEXT)

    def covariance(self, h):
        """The covariance ``sill - variogram(h)`` at distances `h` (the total sill at ``h = 0``)."""
        return _CALL(MODEL_EVAL, (self, h, 1), _CONTEXT)


_KRIGING_NOTES = """
    The system is solved in its covariance form ``C(h) = sill - gamma(h)`` by Cholesky, so the variogram model must
    be bounded: 'linear', 'power' and 'hole-effect' are refused, and the default model is 'spherical' (PyKrige's is
    'linear'). Results are float32. When `variogram_parameters` is None the model is fitted to the experimental
    variogram as PyKrige does (``nlags`` bins, soft L1 loss), by a pinned Levenberg-Marquardt schedule, so fitted
    parameters can differ from PyKrige's where the objective is flat. The kriging variance is clamped at 0.
"""


class _Kriging:
    _kind = _ORDINARY
    digest_ = _DIGEST
    training_digest_ = _TRAINING_DIGEST

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def execute(self, style, xpoints, ypoints, mask=None, backend="vectorized", n_closest_points=None):
        """Krige at the given points.

        Parameters
        ----------
        style : {'grid', 'points'}
            'grid': the grid of every (x, y) pair, results of shape (len(ypoints), len(xpoints)); 'points': the
            pairs (xpoints[i], ypoints[i]). 'masked' is not available.
        xpoints, ypoints : array-like
        mask : None
            Belongs to style 'masked'; must be None.
        backend : {'vectorized', 'loop', 'C'}, default 'vectorized'
            Accepted for PyKrige compatibility; every value runs the same computation.
        n_closest_points : int or None, default None
            Krige each point from its nearest data points only (a moving window; ties go to the lower data index).

        Returns
        -------
        zvalues : Array, float32
            The kriged estimates.
        sigmasq : Array, float32
            The kriging variances.
        """
        return _CALL(KRIGE_EXEC, (self, style, (xpoints, ypoints), mask, backend, n_closest_points, None), _CONTEXT)


class OrdinaryKriging(_Kriging):
    __doc__ = """Ordinary kriging in two dimensions, as PyKrige's ``OrdinaryKriging``.

    The estimate at a point is the weighted sum of the data with weights summing to one (an unknown constant
    mean); the variance is the kriging variance.
""" + _KRIGING_NOTES + """
    Parameters
    ----------
    x, y : array-like of shape (n,)
        Coordinates of the data.
    z : array-like of shape (n,)
        Values of the data.
    variogram_model : {'spherical', 'exponential', 'gaussian', 'matern', 'nugget'}, default 'spherical'
    variogram_parameters : list or dict or None, default None
        ``[psill, range, nugget]`` (``[nugget]`` for 'nugget'; a fourth entry ``nu`` for 'matern'), or a dict with
        'psill' or 'sill', 'range', 'nugget' (and 'nu'). None fits them.
    variogram_function : None
        Custom Python variogram functions are not available; must be None.
    nlags : int, default 6
        Bins of the experimental variogram.
    weight : bool, default False
        Fit with PyKrige's logistic weights.
    anisotropy_scaling : float, default 1.0
    anisotropy_angle : float, default 0.0
        Degrees, counterclockwise.
    verbose, enable_plotting, enable_statistics, pseudo_inv : bool, default False
        Must be False.
    coordinates_type : {'euclidean'}, default 'euclidean'
    exact_values : bool, default True
        Whether the estimate honours the data at the data points (the nugget is then not a measurement error).
    pseudo_inv_type : str, default 'pinv'
        Accepted for PyKrige compatibility; unused.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. Every device returns the same float32 result.

    Attributes
    ----------
    lags, semivariance : Array, float32
        The experimental variogram.
    variogram_model_parameters : Array of shape (3,), float32
        ``[psill, range, nugget]``.
    digest_ : str
        The hash of the state that decides every `execute` answer (the data, the drift rows, the variogram model and
        the settings `execute` reads): the same string on every device for the same data and parameters.

    Examples
    --------
    >>> import mojolearn
    >>> ok = mojolearn.OrdinaryKriging([0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0],
    ...                                variogram_parameters=[1.0, 2.0, 0.0])
    >>> z, ss = ok.execute("points", [0.5], [0.5])
    >>> round(float(z[0]), 4)
    2.5
    """

    _kind = _ORDINARY

    def __init__(self, x, y, z, variogram_model="spherical", variogram_parameters=None, variogram_function=None,
                 nlags=6, weight=False, anisotropy_scaling=1.0, anisotropy_angle=0.0, verbose=False,
                 enable_plotting=False, enable_statistics=False, coordinates_type="euclidean", exact_values=True,
                 pseudo_inv=False, pseudo_inv_type="pinv", *, device=None):
        self.variogram_model = variogram_model
        self.variogram_parameters = variogram_parameters
        self.variogram_function = variogram_function
        self.nlags = nlags
        self.weight = weight
        self.anisotropy_scaling = anisotropy_scaling
        self.anisotropy_angle = anisotropy_angle
        self.verbose = verbose
        self.enable_plotting = enable_plotting
        self.enable_statistics = enable_statistics
        self.coordinates_type = coordinates_type
        self.exact_values = exact_values
        self.pseudo_inv = pseudo_inv
        self.pseudo_inv_type = pseudo_inv_type
        self.device = device
        _CALL(KRIGE_INIT, (self, self._kind, (x, y), z, 0.0, None, None), _CONTEXT)


class SimpleKriging(_Kriging):
    __doc__ = """Simple kriging in two dimensions: kriging with a known mean (GSTools' ``krige.Simple``), with
    PyKrige's ``OrdinaryKriging`` interface.
""" + _KRIGING_NOTES + """
    Parameters
    ----------
    x, y, z : array-like of shape (n,)
        Coordinates and values of the data.
    mean : float, default 0.0
        The known mean of the field.
    variogram_model, variogram_parameters, variogram_function, nlags, weight, anisotropy_scaling,
    anisotropy_angle, verbose, enable_plotting, enable_statistics, coordinates_type, exact_values, pseudo_inv,
    pseudo_inv_type, device
        As in `OrdinaryKriging`.

    Examples
    --------
    >>> import mojolearn
    >>> sk = mojolearn.SimpleKriging([0.0, 1.0], [0.0, 0.0], [1.0, 1.0], mean=1.0,
    ...                              variogram_parameters=[1.0, 2.0, 0.0])
    >>> float(sk.execute("points", [0.5], [3.0])[0][0])
    1.0
    """

    _kind = _SIMPLE

    def __init__(self, x, y, z, mean=0.0, variogram_model="spherical", variogram_parameters=None,
                 variogram_function=None, nlags=6, weight=False, anisotropy_scaling=1.0, anisotropy_angle=0.0,
                 verbose=False, enable_plotting=False, enable_statistics=False, coordinates_type="euclidean",
                 exact_values=True, pseudo_inv=False, pseudo_inv_type="pinv", *, device=None):
        self.mean = mean
        self.variogram_model = variogram_model
        self.variogram_parameters = variogram_parameters
        self.variogram_function = variogram_function
        self.nlags = nlags
        self.weight = weight
        self.anisotropy_scaling = anisotropy_scaling
        self.anisotropy_angle = anisotropy_angle
        self.verbose = verbose
        self.enable_plotting = enable_plotting
        self.enable_statistics = enable_statistics
        self.coordinates_type = coordinates_type
        self.exact_values = exact_values
        self.pseudo_inv = pseudo_inv
        self.pseudo_inv_type = pseudo_inv_type
        self.device = device
        _CALL(KRIGE_INIT, (self, _SIMPLE, (x, y), z, mean, None, None), _CONTEXT)


class UniversalKriging(_Kriging):
    __doc__ = """Universal kriging in two dimensions, as PyKrige's ``UniversalKriging``: ordinary kriging with
    drift terms (a mean that is a linear combination of known functions, estimated by generalised least squares).
""" + _KRIGING_NOTES + """
    Parameters
    ----------
    x, y, z : array-like of shape (n,)
        Coordinates and values of the data.
    drift_terms : list of str or None, default None
        'regional_linear' (a mean linear in x and y) and 'specified' (the arrays of `specified_drift`). PyKrige's
        'point_log' and 'external_Z' are not available (give their values as a specified drift); 'functional'
        calls Python functions and is not available.
    point_drift, external_drift, external_drift_x, external_drift_y, functional_drift : None
        Parameters of the unavailable drift terms; must be None.
    specified_drift : list of array-like of shape (n,) or None, default None
        Values of each specified drift at the data.
    variogram_model, variogram_parameters, variogram_function, nlags, weight, anisotropy_scaling,
    anisotropy_angle, verbose, enable_plotting, exact_values, pseudo_inv, pseudo_inv_type, device
        As in `OrdinaryKriging`.

    Examples
    --------
    >>> import mojolearn
    >>> uk = mojolearn.UniversalKriging([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 2.0, 3.0],
    ...                                 variogram_parameters=[0.1, 1.0, 0.0], drift_terms=["regional_linear"])
    >>> z, ss = uk.execute("points", [1.5], [0.5])
    """

    _kind = _UNIVERSAL

    def __init__(self, x, y, z, variogram_model="spherical", variogram_parameters=None, variogram_function=None,
                 nlags=6, weight=False, anisotropy_scaling=1.0, anisotropy_angle=0.0, drift_terms=None,
                 point_drift=None, external_drift=None, external_drift_x=None, external_drift_y=None,
                 specified_drift=None, functional_drift=None, verbose=False, enable_plotting=False,
                 exact_values=True, pseudo_inv=False, pseudo_inv_type="pinv", *, device=None):
        self.variogram_model = variogram_model
        self.variogram_parameters = variogram_parameters
        self.variogram_function = variogram_function
        self.nlags = nlags
        self.weight = weight
        self.anisotropy_scaling = anisotropy_scaling
        self.anisotropy_angle = anisotropy_angle
        self.drift_terms = drift_terms
        self.point_drift = point_drift
        self.external_drift = external_drift
        self.external_drift_x = external_drift_x
        self.external_drift_y = external_drift_y
        self.specified_drift = specified_drift
        self.functional_drift = functional_drift
        self.verbose = verbose
        self.enable_plotting = enable_plotting
        self.exact_values = exact_values
        self.pseudo_inv = pseudo_inv
        self.pseudo_inv_type = pseudo_inv_type
        self.device = device
        _CALL(KRIGE_INIT, (self, _UNIVERSAL, (x, y), z, 0.0, drift_terms, specified_drift), _CONTEXT)

    def execute(self, style, xpoints, ypoints, mask=None, backend="vectorized", specified_drift_arrays=None):
        """Krige at the given points.

        Parameters
        ----------
        style : {'grid', 'points'}
            As in `OrdinaryKriging.execute`.
        xpoints, ypoints : array-like
        mask : None
            Must be None.
        backend : {'vectorized', 'loop', 'C'}, default 'vectorized'
            Accepted for PyKrige compatibility; every value runs the same computation.
        specified_drift_arrays : list of array-like or None, default None
            Values of each specified drift at the points (one value per output cell).

        Returns
        -------
        zvalues, sigmasq : Array, float32
        """
        return _CALL(KRIGE_EXEC, (self, style, (xpoints, ypoints), mask, backend, None, specified_drift_arrays),
                     _CONTEXT)


class OrdinaryKriging3D(_Kriging):
    __doc__ = """Ordinary kriging in three dimensions, as PyKrige's ``OrdinaryKriging3D``.
""" + _KRIGING_NOTES + """
    Parameters
    ----------
    x, y, z : array-like of shape (n,)
        Coordinates of the data.
    val : array-like of shape (n,)
        Values of the data.
    variogram_model, variogram_parameters, variogram_function, nlags, weight, verbose, enable_plotting,
    exact_values, pseudo_inv, pseudo_inv_type, device
        As in `OrdinaryKriging`.
    anisotropy_scaling_y, anisotropy_scaling_z, anisotropy_angle_x, anisotropy_angle_y, anisotropy_angle_z :
        float, default 1.0, 1.0, 0.0, 0.0, 0.0
        Three-dimensional anisotropy is not available; must keep their defaults.

    Examples
    --------
    >>> import mojolearn
    >>> ok3 = mojolearn.OrdinaryKriging3D([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 2.0, 3.0],
    ...                                   variogram_parameters=[1.0, 3.0, 0.0])
    >>> z, ss = ok3.execute("points", [0.2], [0.2], [0.2])
    """

    _kind = _ORDINARY

    def __init__(self, x, y, z, val, variogram_model="spherical", variogram_parameters=None,
                 variogram_function=None, nlags=6, weight=False, anisotropy_scaling_y=1.0, anisotropy_scaling_z=1.0,
                 anisotropy_angle_x=0.0, anisotropy_angle_y=0.0, anisotropy_angle_z=0.0, verbose=False,
                 enable_plotting=False, exact_values=True, pseudo_inv=False, pseudo_inv_type="pinv", *,
                 device=None):
        self.variogram_model = variogram_model
        self.variogram_parameters = variogram_parameters
        self.variogram_function = variogram_function
        self.nlags = nlags
        self.weight = weight
        self.anisotropy_scaling_y = anisotropy_scaling_y
        self.anisotropy_scaling_z = anisotropy_scaling_z
        self.anisotropy_angle_x = anisotropy_angle_x
        self.anisotropy_angle_y = anisotropy_angle_y
        self.anisotropy_angle_z = anisotropy_angle_z
        self.verbose = verbose
        self.enable_plotting = enable_plotting
        self.exact_values = exact_values
        self.pseudo_inv = pseudo_inv
        self.pseudo_inv_type = pseudo_inv_type
        self.device = device
        _CALL(KRIGE_INIT, (self, _ORDINARY, (x, y, z), val, 0.0, None, None), _CONTEXT)

    def execute(self, style, xpoints, ypoints, zpoints, mask=None, backend="vectorized", n_closest_points=None):
        """Krige at the given points.

        Parameters
        ----------
        style : {'grid', 'points'}
            'grid': results of shape (len(zpoints), len(ypoints), len(xpoints)); 'points': the triples.
        xpoints, ypoints, zpoints : array-like
        mask : None
            Must be None.
        backend : {'vectorized', 'loop'}, default 'vectorized'
            Accepted for PyKrige compatibility; every value runs the same computation.
        n_closest_points : int or None, default None
            Krige each point from its nearest data points only.

        Returns
        -------
        kvalues, sigmasq : Array, float32
        """
        return _CALL(KRIGE_EXEC, (self, style, (xpoints, ypoints, zpoints), mask, backend, n_closest_points, None),
                     _CONTEXT)


# glue: once per class, at import, its rows of the digest tables (CheckMixin's __init_subclass__ is not taken)
for _cls in (VariogramModel, _Kriging, OrdinaryKriging, SimpleKriging, UniversalKriging, OrdinaryKriging3D):  # glue
    _digest_fields.declare(_cls)
del _cls
