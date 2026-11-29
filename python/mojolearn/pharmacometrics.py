# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes: lane nlme-sim-1 (2026-11-29). Each public function is ONE native call
# (`x_pmx_call` of `_mojolearn_x_pmx_host`, bindings/pmx_family_door.mojo -> bindings/linalg_ops_pmx_door.mojo;
# lane audit-build moved it off the linalg door's `family_pm_*` names, 2026-11-29); the door selects the
# `_mojolearn_x_pmx` image (pmx/native_device.mojo, or the CPU image pmx/native_host.mojo), validates,
# runs the table with the GIL released and returns a dict of arrays. The math is pmx/words.mojo.
# References: the vpc R package (Keizer) and PsN `vpc` for the visual predictive check, the npde R
# package (Comets, Brendel, Mentre) for NPDE/NPD and `gof.test`, Royston (1995) / SciPy for Shapiro-Wilk.
# The simulated replicates these functions read come from `NonlinearMixedEffects.simulate(...,
# n_replicates=K)` (_pmx_estimator.py) or from any other simulator.
"""Pharmacometrics: population models, dosing simulation and their diagnostics.

:class:`NonlinearMixedEffects` estimates a population model from NONMEM-style records (FO, FOCE, FOCEI,
Laplace, SAEM); :func:`read_nmtran` reads a NONMEM control stream into its specification and
``NonlinearMixedEffects.from_nmtran`` builds the estimator from one. :func:`simulate` runs NONMEM-style dosing records through a structural model: the closed-form
one-, two- and three-compartment models, any linear compartment system (matrix exponential), or an ODE model
of the right-hand-side catalogue (Michaelis-Menten, indirect response, target-mediated binding, transit
chains, zero-order input) integrated by Dormand-Prince 5(4) (``'RK45'``) or variable-order BDF (``'BDF'``).
:func:`expm` and :func:`expm_multiply` are the matrix exponentials those models use (also in
:mod:`mojolearn.linalg`).

:func:`vpc` computes a visual predictive check and :func:`npde` the normalised prediction distribution
errors with their summary tests. Both take arrays: the observations in NONMEM's long layout (one row per
observation) and the simulated replicates as the rows of a matrix, for example the output of
``NonlinearMixedEffects.simulate(..., n_replicates=K)`` at the observation records. They return arrays:
plotting is left to the caller. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and
AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> from mojolearn import pharmacometrics as pmx
>>> rng = np.random.default_rng(0)
>>> t = np.tile(np.arange(1, 9, dtype=np.float32), 10)
>>> sim = rng.normal(size=(50, t.size)).astype(np.float32)
>>> pmx.vpc(t, sim[0], sim[1:], bins=4)["obs_quantiles"].shape
(1, 4, 3)
"""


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
    return _NATIVE(None, _PM_VPC, (None, time, observed, simulated, bins, stratify, pi, ci, pred_corr,
                   pred, pred_corr_lower_bnd, lloq, uloq, bin_mid, numeric_mode, device), _NATIVE_CONTEXT)


def npde(observed, simulated, ids, *, decorr_method="cholesky", lloq=None, cens_method="omit", ties=True,
         numeric_mode=None, device=None):
    """Normalised prediction distribution errors (NPDE) and discrepancies (NPD).

    Follows the npde R package: for each subject the simulated replicates give the mean vector and the
    covariance of its observations; the observed and the simulated vectors are decorrelated by that
    covariance, the prediction distribution error of each observation is the fraction of replicates
    below it (0 and 1 replaced by 1/(2K) and 1 - 1/(2K)), and NPDE is its standard normal quantile. NPD is
    the same without decorrelation. The summary tests are the package's ``gof.test``: a t-test of mean
    0, a chi-square (Fisher) test of variance 1, the Shapiro-Wilk test of normality and the global test;
    as ``gof.test`` reports them, each p-value is Bonferroni-corrected (three times its value, at most 1)
    and the global p-value is the smallest of the three.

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
        The npde package's ``'polar'`` raises ValueError.
    lloq : float or None, default=None
        Lower limit of quantification; observations below it are censored.
    cens_method : {'omit'}, default='omit'
        Censored observations are left out of the decorrelation and get NaN. The npde package's
        default, ``'cdf'`` (imputing each censored value from the simulated distribution below the
        limit), and its ``'ipred'``, ``'ppred'`` and ``'fix'`` methods are not offered: they raise
        ValueError naming ``'omit'``.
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
    return _NATIVE(None, _PM_NPDE, (None, observed, simulated, ids, decorr_method, lloq, cens_method,
                   ties, numeric_mode, device), _NATIVE_CONTEXT)


# The compiled entry of this module's public functions: `x_pmx_call` of the nlme family's host binding
# `_mojolearn_x_pmx_host` (bindings/pmx_family_door.mojo; the door bindings/linalg_ops_pmx_door.mojo), connected
# once at import with the family owners' shared admission context: each public function is one native call; the
# door selects the numeric binding. Until lane audit-build (2026-11-29) these were `family_pm_*` names of the
# linalg door (`connect("linalg")`). The operation words are PMX_CALL_* of bindings/linalg_ops_pmx_door.mojo.
_PM_VPC = 0
_PM_NPDE = 1
from . import _backend, _native_family_bridge  # noqa: E402


def _connect():
    # glue: once, at import: (the entry, the shared context); without the binary the module stays importable and
    # the entry raises the reason when called (as `connect()` did for this module before)
    from types import BuiltinFunctionType
    try:
        context = _native_family_bridge.shared_context()
        module = _backend.load_host_module("_mojolearn_x_pmx_host")  # import-time: the family's host binding
        entry = module.x_pmx_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_x_pmx_host requires the compiled x_pmx_call entry")
        return entry, context
    except ImportError as error:
        message = f"mojolearn: the pharmacometrics diagnostics need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return entry, {"family_unavailable": str(error)}


_NATIVE, _NATIVE_CONTEXT = _connect()
_native_family_bridge.connect_bindings("_mojolearn_x_pmx")
from ._native_owner_lifetime import connect_owner_context as _connect_owner_context  # noqa: E402
_connect_owner_context(_NATIVE_CONTEXT)

# lane pkpd-unify-1 (2026-11-29): the one public home of the pharmacometrics work. The estimator
# (`_pmx_estimator`, its own `_mojolearn_nlme` binding) and the simulator with the matrix exponentials
# (`_pmx_numerics`, the `_mojolearn_pkpd` binding) stay in their own private modules, so each native family
# keeps its own files (bindings/release_families.json) and a module is imported, and its binding connected,
# when one of its names is first touched: once per process, never on a call.
_LAZY = {
    "NonlinearMixedEffects": "._pmx_estimator",
    "read_nmtran": "._pmx_estimator",  # lane nmtran-1: NM-TRAN control streams, the estimator's binding
    "simulate": "._pmx_numerics",
    "expm": "._pmx_numerics",
    "expm_multiply": "._pmx_numerics",
}


def __getattr__(name):
    # glue: import-time resolution of a lazy public name, once (the value is bound in this module)
    where = _LAZY.get(name)
    if where is None:
        raise AttributeError(f"module 'mojolearn.pharmacometrics' has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(where, __package__), name)
    globals()[name] = value
    return value


__all__ = ["NonlinearMixedEffects", "simulate", "vpc", "npde", "expm", "expm_multiply", "read_nmtran"]
