# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes: lane nlme-sim-1 (2026-11-29). Each public function is ONE native call
# (`family_pm_*`, bindings/linalg_ops_pmx_door.mojo on the linalg door); the door selects the
# `_mojolearn_x_pmx` image (pmx/native_device.mojo, or the CPU image pmx/native_host.mojo), validates,
# runs the table with the GIL released and returns a dict of arrays. The math is pmx/words.mojo.
# References: the vpc R package (Keizer) and PsN `vpc` for the visual predictive check, the npde R
# package (Comets, Brendel, Mentre) for NPDE/NPD and `gof.test`, Royston (1995) / SciPy for Shapiro-Wilk.
"""Simulation diagnostics for population (nonlinear mixed-effects) models.

:func:`simulate_random_effects` draws the between-subject (ETA) and residual (EPS) random effects of a
population model, :func:`vpc` computes a visual predictive check and :func:`npde` the normalised
prediction distribution errors with their summary tests. The functions take arrays (observations in
NONMEM's long layout, one row per observation; simulated replicates as the rows of a matrix) and return
arrays: plotting is left to the caller.

The draws use a counter-based generator with one stream per replicate and subject (ETA) or replicate and
observation (EPS), so the same ``random_state`` gives the same draws whatever the device or the number of
workers. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> from mojolearn import pharmacometrics as pmx
>>> draws = pmx.simulate_random_effects(np.eye(2, dtype=np.float32), n_subjects=10, n_replicates=100)
>>> draws["eta"].shape
(100, 10, 2)
"""


def simulate_random_effects(omega, sigma=None, n_subjects=1, n_observations=0, n_replicates=1, random_state=0,
                            *, numeric_mode=None, device=None):
    """Draw between-subject and residual random effects of a population model.

    ETA ~ N(0, OMEGA) for every (replicate, subject) and EPS ~ N(0, SIGMA) for every (replicate,
    observation), as NONMEM's ``$SIMULATION`` draws them for a model with these variance blocks.

    Parameters
    ----------
    omega : array-like of shape (n_eta, n_eta)
        The between-subject covariance matrix, symmetric positive definite.
    sigma : array-like of shape (n_eps, n_eps) or None, default=None
        The residual covariance matrix; None draws no EPS.
    n_subjects : int, default=1
        Subjects per replicate.
    n_observations : int, default=0
        Observations per replicate (all subjects together).
    n_replicates : int, default=1
        Number of simulated replicates of the study.
    random_state : int, default=0
        Seed of the streams, a non-negative int.
    numeric_mode : {'identical', 'fast'} or None, default=None
        Numeric mode; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default=None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    dict
        ``'eta'``: float32 array (n_replicates, n_subjects, n_eta); ``'eps'``: float32 array
        (n_replicates, n_observations, n_eps).

    Raises
    ------
    ValueError
        For a matrix that is not square, symmetric and positive definite, or a negative count or seed.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> omega = np.array([[0.09, 0.01], [0.01, 0.04]], dtype=np.float32)
    >>> d = mojolearn.pharmacometrics.simulate_random_effects(omega, np.eye(1, dtype=np.float32) * 0.01,
    ...     n_subjects=24, n_observations=240, n_replicates=200, random_state=7)
    >>> d["eps"].shape
    (200, 240, 1)
    """
    return _NATIVE(None, "family_pm_simulate_random_effects", (None, omega, sigma, n_subjects, n_observations,
                   n_replicates, random_state, numeric_mode, device), _NATIVE_CONTEXT)


def vpc(time, observed, simulated, *, bins=10, stratify=None, pi=(0.05, 0.5, 0.95), ci=(0.05, 0.5, 0.95),
        pred_corr=False, pred=None, pred_corr_lower_bnd=0.0, lloq=None, uloq=None, bin_mid="mean",
        numeric_mode=None, device=None):
    """Visual predictive check: observed and simulated percentiles by time bin.

    Follows the vpc R package's ``vpc()`` and PsN's ``vpc``: the observations are binned by ``time``; in
    every stratum and bin the percentiles ``pi`` of the observed values and of each simulated replicate
    are computed (R's quantile type 7), and the percentiles of the replicates' percentiles at the levels
    ``ci`` give the prediction intervals the observed percentiles are compared with.

    Parameters
    ----------
    time : array-like of shape (n,)
        The independent variable of each observation (time after dose, or any covariate).
    observed : array-like of shape (n,)
        The observed dependent variable.
    simulated : array-like of shape (n_replicates, n)
        The dependent variable of each simulated replicate, observation for observation.
    bins : int or array-like, default=10
        An int: that many bins with equal observation counts (edges at the quantiles of ``time``).
        Otherwise the strictly increasing bin edges; bin b holds ``edges[b] <= time < edges[b + 1]``,
        the last bin is closed, and observations outside the edges are left out.
    stratify : array-like of shape (n,) or None, default=None
        Non-negative integer stratum codes; None is one stratum.
    pi : array-like, default=(0.05, 0.5, 0.95)
        The percentiles computed in every bin, as fractions in [0, 1].
    ci : array-like, default=(0.05, 0.5, 0.95)
        The levels of the intervals over the replicates' percentiles, as fractions in [0, 1].
    pred_corr : bool, default=False
        Prediction correction (pcVPC, Bergstrand 2011): every value is scaled by the median population
        prediction of its bin over its own, ``lb + (y - lb) * (PRED_bin - lb) / (PRED - lb)``.
    pred : array-like of shape (n,) or None, default=None
        The population predictions; required with ``pred_corr=True``.
    pred_corr_lower_bnd : float, default=0.0
        The lower bound ``lb`` of the prediction correction; every ``pred`` must exceed it.
    lloq, uloq : float or None, default=None
        Limits of quantification. Values below ``lloq`` (above ``uloq``) are censored before the
        prediction correction; a percentile that falls among censored values is NaN, and the fraction of
        values below ``lloq`` is reported per bin.
    bin_mid : {'mean', 'middle'}, default='mean'
        The x position reported for each bin: the mean ``time`` of its observations, or the middle of its
        edges.
    numeric_mode : {'identical', 'fast'} or None, default=None
        Numeric mode; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default=None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    dict
        ``'bin_edges'`` (n_bins + 1,), ``'bin_count'`` (n_strata, n_bins), ``'bin_mid'`` (n_strata, n_bins),
        ``'obs_quantiles'`` (n_strata, n_bins, len(pi)), ``'sim_quantiles'`` (n_replicates, n_strata,
        n_bins, len(pi)), ``'sim_quantiles_ci'`` (n_strata, n_bins, len(pi), len(ci)),
        ``'obs_blq_fraction'`` (n_strata, n_bins), ``'sim_blq_fraction_ci'`` (n_strata, n_bins, len(ci)),
        ``'pred_bin_median'`` (n_strata, n_bins; NaN without prediction correction), ``'pi'``, ``'ci'``.
        Empty bins hold NaN.

    Raises
    ------
    ValueError
        For mismatched lengths, a non-finite value, bin edges that are not strictly increasing, a level
        outside [0, 1], a negative stratum code, or a ``pred`` not above ``pred_corr_lower_bnd``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> t = np.tile(np.arange(1, 11, dtype=np.float32), 20)
    >>> sim = rng.normal(size=(100, t.size)).astype(np.float32)
    >>> out = mojolearn.pharmacometrics.vpc(t, sim[0], sim[1:], bins=5)
    >>> out["sim_quantiles_ci"].shape
    (1, 5, 3, 3)
    """
    return _NATIVE(None, "family_pm_vpc", (None, time, observed, simulated, bins, stratify, pi, ci, pred_corr,
                   pred, pred_corr_lower_bnd, lloq, uloq, bin_mid, numeric_mode, device), _NATIVE_CONTEXT)


def npde(observed, simulated, ids, *, decorr_method="cholesky", lloq=None, cens_method="omit", ties=True,
         numeric_mode=None, device=None):
    """Normalised prediction distribution errors (NPDE) and discrepancies (NPD).

    Follows the npde R package: for each subject the simulated replicates give the mean vector and the
    covariance of its observations; the observed and the simulated vectors are decorrelated by that
    covariance, the prediction distribution error of each observation is the fraction of replicates
    below it (0 and 1 replaced by 1/K and 1 - 1/K), and NPDE is its standard normal quantile. NPD is
    the same without decorrelation. The summary tests are the package's ``gof.test``: a t-test of mean
    0, a chi-square (Fisher) test of variance 1, the Shapiro-Wilk test of normality and the global test
    (three times the smallest p-value, at most 1).

    Parameters
    ----------
    observed : array-like of shape (n,)
        The observed dependent variable, rows of a subject contiguous.
    simulated : array-like of shape (n_replicates, n)
        The simulated dependent variable of each replicate, observation for observation (at least two
        replicates, and more replicates than any subject has observations).
    ids : array-like of shape (n,)
        Integer subject identifiers; a new subject starts where the identifier changes, as in NONMEM.
    decorr_method : {'cholesky', 'inverse'}, default='cholesky'
        Decorrelation by the inverse Cholesky factor of the covariance or by its inverse square root.
    lloq : float or None, default=None
        Lower limit of quantification; observations below it are censored.
    cens_method : {'omit'}, default='omit'
        Censored observations are left out of the decorrelation and get NaN.
    ties : bool, default=True
        Must be True: tied discrepancies are not smoothed.
    numeric_mode : {'identical', 'fast'} or None, default=None
        Numeric mode; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default=None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    dict
        ``'npde'``, ``'npd'``, ``'pde'``, ``'pd'``: float32 arrays (n,), NaN for censored observations;
        ``'npde_tests'``, ``'npd_tests'``: dicts with ``n``, ``mean``, ``variance``, ``skewness``,
        ``kurtosis`` (excess), ``t_statistic``, ``p_mean``, ``p_variance``, ``w_statistic``,
        ``p_normality`` and ``p_global``.

    Raises
    ------
    ValueError
        For mismatched shapes, a non-finite value, fewer than two replicates, a subject whose simulated
        covariance is not positive definite, or an unsupported option.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(1)
    >>> ids = np.repeat(np.arange(20), 4)
    >>> sim = rng.normal(size=(200, ids.size)).astype(np.float32)
    >>> out = mojolearn.pharmacometrics.npde(sim[0], sim[1:], ids)
    >>> out["npde"].shape
    (80,)
    """
    return _NATIVE(None, "family_pm_npde", (None, observed, simulated, ids, decorr_method, lloq, cens_method,
                   ties, numeric_mode, device), _NATIVE_CONTEXT)


# The compiled owner of this module's public functions (bindings/linalg_ops_pmx_door.mojo), connected once at
# import: each public function is one native call; the native owner selects the numeric binding.
from . import _native_family_bridge  # noqa: E402
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("linalg")  # family_pm_* (lane nlme-sim-1)
_native_family_bridge.connect_bindings("_mojolearn_x_pmx")
from ._native_owner_lifetime import connect_owner_context as _connect_owner_context  # noqa: E402
_connect_owner_context(_NATIVE_CONTEXT)

__all__ = ["simulate_random_effects", "vpc", "npde"]
