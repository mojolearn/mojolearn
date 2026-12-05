# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-pharmadev, 2026-12-01): the public home of the drug-development family. Each public
# function is ONE call of the family's entry `x_pharmadev_call` (bindings/pharmadev_family_door.mojo, registered by
# `_mojolearn_pharmadev_host`; the door bindings/pharmadev_native_door.mojo), connected once at import with the
# family owners' shared admission context. Validation, refusals, computation and packing are native; this module
# only names the arguments. The operation words are bindings/pharmadev_operation_names.mojo PD_OPN_*.
"""Drug development: non-compartmental analysis, bioequivalence, dose-response curves and PBPK.

:func:`nca` computes the non-compartmental pharmacokinetic parameters of many subjects at once
(Cmax, Tmax, AUC by linear or linear-up / log-down trapezoids, the terminal slope and half-life,
clearance, volume and the extrapolated AUC), with the names and selection rules of the PKNCA R
package. :func:`bioequivalence` runs the two one-sided tests of average bioequivalence on
log-transformed exposure metrics such as AUC and Cmax. :func:`drm` fits dose-response and
exposure-response curves (the four- and five-parameter log-logistic models of the drc R package,
Emax and sigmoid Emax) to one or thousands of curves at once by Levenberg-Marquardt.
:func:`pbpk_simulate` runs a flow-limited whole-body physiologically based pharmacokinetic model
from NONMEM-style dosing records, integrated by the same stiff BDF solver (or Dormand-Prince
5(4), or the exact matrix exponential) as :func:`mojolearn.pharmacometrics.simulate`.

Computation is float32 for :func:`nca`, :func:`drm` and :func:`pbpk_simulate` and float64 for
:func:`bioequivalence`. In ``identical``
mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Examples
--------
>>> import numpy as np
>>> from mojolearn import pharmadev
>>> t = np.array([0, 0.5, 1, 2, 4, 8, 12, 24], dtype=np.float32)
>>> c = np.array([0, 4.1, 6.0, 5.2, 3.6, 1.8, 0.9, 0.12], dtype=np.float32)
>>> r = pharmadev.nca(c, t, dose=100.0)
>>> float(np.asarray(r["cmax"])[0])
6.0
"""

# The operation words of `x_pharmadev_call` (bindings/pharmadev_operation_names.mojo PD_OPN_*): one literal table.
_PD_NCA = 0
_PD_BIOEQUIVALENCE = 1
_PD_DRM = 2
_PD_PBPK_SIMULATE = 3


def nca(conc, time, *, subject=None, dose=None, route="extravascular", duration=None,
        auc_method="lin up/log down", min_hl_points=3, adj_r_squared_factor=1e-4,
        allow_tmax_in_half_life=False, first_tmax=True, numeric_mode=None, device=None):
    """Non-compartmental analysis of one or many concentration-time profiles.

    Follows PKNCA's single-dose calculations. The area under the curve is summed from the
    first sample to the last sample with a positive concentration (Tlast). The terminal
    elimination rate ``lambda_z`` is the negative slope of log concentration on time over
    the last points after Tmax: every point count from `min_hl_points` up to all such
    points is fitted, and the fit with the most points whose adjusted R squared is within
    `adj_r_squared_factor` of the best is chosen (PKNCA's ``adj.r.squared`` rule). Every
    subject is analysed independently and in parallel.

    Parameters
    ----------
    conc : array-like of shape (n_rows,)
        Concentrations, float32. NaN marks a missing sample, which is skipped. A
        concentration below the limit of quantification is given as 0.
    time : array-like of shape (n_rows,)
        Sample times; they must increase strictly within each subject.
    subject : array-like of int of shape (n_rows,), optional
        Subject identifiers. A subject's rows are contiguous; a new subject starts wherever
        the identifier changes. None treats every row as one subject.
    dose : float or array-like of shape (n_subjects,), optional
        The dose of each subject, used for clearance and volume. None leaves them NaN.
    route : {'extravascular', 'intravascular'}, default 'extravascular'
        For the extravascular route the clearance and volume are apparent (CL/F, Vz/F) and
        ``vss_obs`` is NaN.
    duration : float or array-like of shape (n_subjects,), optional
        Infusion duration of an intravascular dose; MRT is corrected by half of it.
    auc_method : {'lin up/log down', 'linear', 'lin-log'}, default 'lin up/log down'
        Interpolation between samples (PKNCA's ``auc.method``): 'linear' uses linear
        trapezoids everywhere; 'lin up/log down' uses the log trapezoid where the
        concentration falls and both are positive; 'lin-log' uses linear trapezoids before
        Tmax and log trapezoids from Tmax on.
    min_hl_points : int, default 3
        The fewest points of a terminal-slope fit (at least 3).
    adj_r_squared_factor : float, default 1e-4
        A fit with more points is preferred while its adjusted R squared is within this of
        the best.
    allow_tmax_in_half_life : bool, default False
        Whether the sample at Tmax may be a point of the terminal-slope fit.
    first_tmax : bool, default True
        When the largest concentration occurs more than once, Tmax is its first time (True)
        or its last (False).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    dict of str to array
        One float32 array of shape (n_subjects,) for each of ``cmax``, ``tmax``,
        ``tlast``, ``clast_obs``, ``auclast``, ``aumclast``, ``lambda_z``, ``r_squared``,
        ``adj_r_squared``, ``lambda_z_intercept`` (log scale), ``lambda_z_time_first``,
        ``span_ratio``, ``half_life``, ``clast_pred``, ``aucinf_obs``, ``aucinf_pred``,
        ``aucpext_obs``, ``aucpext_pred`` (percent), ``aumcinf_obs``, ``aumcinf_pred``,
        ``mrt_obs``, ``cl_obs``, ``vz_obs`` and ``vss_obs``; ``lambda_z_n_points`` (int32)
        and ``subject`` (the identifier of each subject, int64). A quantity that cannot be
        computed (no terminal phase, no dose) is NaN.

    Raises
    ------
    ValueError
        For mismatched lengths, a non-finite or non-increasing time, a negative or
        infinite concentration, or an unknown option.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pharmadev
    >>> t = np.tile(np.array([0, 1, 2, 4, 8, 12], dtype=np.float32), 2)
    >>> c = np.array([0, 5, 4, 2.5, 1, 0.4, 0, 3, 3.5, 2, 0.8, 0.3], dtype=np.float32)
    >>> ids = np.repeat([1, 2], 6)
    >>> r = pharmadev.nca(c, t, subject=ids, dose=50.0)
    >>> np.asarray(r["half_life"]).shape
    (2,)
    """
    return _NATIVE(None, _PD_NCA, (conc, time, subject, dose, route, duration, auc_method, min_hl_points,
                                   adj_r_squared_factor, allow_tmax_in_half_life, first_tmax, numeric_mode, device),
                   _NATIVE_CONTEXT)


def bioequivalence(test, reference, sequence=None, *, design="2x2", alpha=0.05, theta1=0.8, theta2=None,
                   device=None):
    """Average bioequivalence by two one-sided tests on the log scale.

    Each metric (for example AUC and Cmax) is log-transformed and the geometric mean ratio
    test / reference is estimated with its ``100 (1 - 2 alpha)`` percent confidence
    interval. Bioequivalence is concluded when the interval lies within
    ``[theta1, theta2]`` (by default 0.80 to 1.25), which is the same decision as both
    one-sided tests rejecting at level `alpha`. The names follow the PowerTOST R package.

    For the ``'2x2'`` crossover the treatment difference is estimated free of the period
    effect from the two sequences, with the residual mean square of the crossover analysis
    of variance; ``'paired'`` analyses the within-subject differences without a period
    term; ``'parallel'`` compares two independent groups with a pooled variance.

    Parameters
    ----------
    test, reference : array-like of shape (n,) or (n, n_metrics)
        Positive exposure values (not logged), float64. For ``'2x2'`` and ``'paired'`` row
        i of both is the same subject; for ``'parallel'`` the groups may differ in size.
    sequence : array-like of int of shape (n,), optional
        Required for ``'2x2'``: 0 for sequence TR (test in the first period), 1 for RT.
    design : {'2x2', 'paired', 'parallel'}, default '2x2'
        The study design.
    alpha : float, default 0.05
        Level of each one-sided test.
    theta1 : float, default 0.8
        Lower bioequivalence limit of the ratio.
    theta2 : float, optional
        Upper limit; default ``1 / theta1``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the analysis runs. None uses this installation's device. Every device returns the same values.

    Returns
    -------
    dict of str to array
        Float64 arrays of shape (n_metrics,): ``point_estimate`` (the geometric mean
        ratio), ``ci_lower``, ``ci_upper``, ``p_lower`` and ``p_upper`` (the two one-sided
        tests), ``p_value`` (their maximum), ``log_difference``, ``se`` (log scale),
        ``df``, ``mse`` and ``cv`` (the intra-subject CV for the crossover and paired
        designs, the total CV for the parallel design); ``bioequivalent`` (uint8, 1 when
        the interval lies within the limits).

    Raises
    ------
    ValueError
        For a value that is not positive and finite, mismatched shapes, a sequence word
        other than 0 and 1, too few subjects, or limits out of range.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pharmadev
    >>> auc_t = np.array([95.0, 110, 102, 88, 120, 99])
    >>> auc_r = np.array([100.0, 105, 98, 92, 115, 104])
    >>> r = pharmadev.bioequivalence(auc_t, auc_r, [0, 0, 0, 1, 1, 1])
    >>> bool(np.asarray(r["bioequivalent"])[0])
    True
    """
    return _NATIVE(None, _PD_BIOEQUIVALENCE, (test, reference, sequence, design, alpha, theta1, theta2, device),
                   _NATIVE_CONTEXT)


def drm(dose, response, *, curveid=None, fct="LL.4", weights=None, start=None, max_it=500, rel_tol=1e-6,
        numeric_mode=None, device=None):
    """Fit dose-response curves by nonlinear least squares.

    The models and their parameter order follow the drc R package (``LL.4``, ``LL.5``) and
    the DoseFinding R package (``emax``, ``sigEmax``)::

        LL.4     f(x) = c + (d - c) / (1 + exp(b (log x - log e)))          b, c, d, e
        LL.5     f(x) = c + (d - c) / (1 + exp(b (log x - log e)))^f        b, c, d, e, f
        emax     f(x) = e0 + eMax x / (ed50 + x)                            e0, eMax, ed50
        sigEmax  f(x) = e0 + eMax x^h / (ed50^h + x^h)                      e0, eMax, ed50, h

    ``e``, ``f`` and ``ed50`` are kept positive (fitted on the log scale). Each curve is
    fitted by Levenberg-Marquardt from the self-starting values (or `start`); the standard
    errors come from the residual variance and the Jacobian at the solution. Every curve is
    fitted independently and in parallel, one GPU thread per curve.

    Parameters
    ----------
    dose : array-like of shape (n_rows,)
        Doses or exposures, finite and non-negative, float32.
    response : array-like of shape (n_rows,)
        Responses.
    curveid : array-like of int of shape (n_rows,), optional
        Curve identifiers (drc's ``curveid``). A curve's rows are contiguous; a new curve
        starts wherever the identifier changes. None fits one curve.
    fct : {'LL.4', 'LL.5', 'emax', 'sigEmax'}, default 'LL.4'
        The model.
    weights : array-like of shape (n_rows,), optional
        Positive weights of the squared residuals.
    start : array-like of shape (n_parameters,) or (n_curves, n_parameters), optional
        Starting values in the reported parameterization; None uses the self-starter.
    max_it : int, default 500
        The most Jacobian evaluations per curve (drc's ``maxIt``).
    rel_tol : float, default 1e-6
        Convergence when an accepted step lowers the residual sum of squares by at most
        this fraction (drc's ``relTol``; its default 1e-7 is below float32 resolution).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    dict of str to array
        ``coefficients`` and ``standard_errors`` (float32, shape (n_curves, n_parameters),
        the order above), ``rss`` and ``sigma`` (the residual sum of squares and residual
        standard error, float32), ``df`` (residual degrees of freedom), ``n_iter``,
        ``status`` (0 converged by `rel_tol`, 1 converged with no further decrease
        possible, 2 `max_it` reached, 3 too few observations, 4 failed), ``converged``
        (uint8, 1 for status 0 or 1) and ``curveid`` (the identifier of each curve, int64).

    Raises
    ------
    ValueError
        For mismatched lengths, a negative or non-finite dose, a non-finite response, a
        weight that is not positive, an unknown model, or a start of the wrong shape.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pharmadev
    >>> x = np.array([0.1, 0.3, 1, 3, 10, 30, 100], dtype=np.float32)
    >>> y = np.array([98.0, 95, 85, 60, 30, 12, 5], dtype=np.float32)
    >>> fit = pharmadev.drm(x, y, fct="LL.4")
    >>> np.asarray(fit["coefficients"]).shape
    (1, 4)
    """
    return _NATIVE(None, _PD_DRM, (dose, response, curveid, fct, weights, start, max_it, rel_tol, numeric_mode,
                                   device), _NATIVE_CONTEXT)


def pbpk_simulate(time, amt=None, *, id=None, evid=None, cmt=None, rate=None, ii=None, ss=None, addl=None,
                  volumes=None, flows=None, partition_coefficients=None, blood_to_plasma=1.0, fraction_unbound=1.0,
                  hepatic_clint=0.0, renal_clearance=0.0, ka=1.0, vmax=None, km=None, bioavailability=None, lag=None,
                  initial=None, method="BDF", rtol=1e-3, atol=1e-6, max_step=float("inf"), first_step=None,
                  dense_output=True, max_steps=100000, ss_rtol=1e-6, ss_atol=1e-9, max_ss_iter=1000,
                  numeric_mode=None, device=None):
    """Simulate a flow-limited whole-body PBPK model from dosing and observation records.

    Fifteen compartments: the gut lumen (the oral dosing compartment, ``cmt=1``), venous
    blood (the intravenous one, ``cmt=2``), arterial blood, lung, adipose, bone, brain,
    heart, kidney, muscle, skin, liver, gut, spleen and the rest of the body. Every tissue is
    perfusion limited: blood leaves tissue T at concentration ``C_T * blood_to_plasma /
    Kp_T``. Gut and spleen drain into the liver; the hepatic intrinsic clearance acts on the
    unbound concentration ``fraction_unbound * C_liver / Kp_liver`` (well stirred) and the
    renal clearance on the plasma concentration in equilibrium with the kidney. The cardiac
    output is the sum of the flows, so mass is conserved. With `vmax` and `km` a saturable
    hepatic elimination ``vmax * Cu / (km + Cu)`` is added on the same unbound concentration.

    The records follow :func:`mojolearn.pharmacometrics.simulate` (NONMEM's EVID, CMT, RATE,
    II, SS, ADDL; bolus and zero-order infusions, additional doses, steady state, lag time
    and bioavailability of the oral dose, resets). Every subject is integrated independently
    and in parallel, one GPU thread per subject.

    Parameters
    ----------
    time : array-like of shape (n_rows,)
        Record times, non-decreasing within each subject (hours).
    amt, id, evid, cmt, rate, ii, ss, addl : array-like of shape (n_rows,), optional
        NONMEM's record columns. Without `evid` a record with a non-zero amount is a dose.
    volumes : array-like of shape (14,) or (n_subjects, 14), optional
        Litres, in the order venous, arterial, lung, adipose, bone, brain, heart, kidney,
        muscle, skin, liver, gut, spleen, rest. Default: a 70 kg adult (3.396, 1.698, 0.5,
        10.0, 4.579, 1.45, 0.33, 0.31, 35.0, 7.8, 1.8, 1.65, 0.15, 1.337).
    flows : array-like of shape (11,) or (n_subjects, 11), optional
        Blood flows (L/h) to adipose, bone, brain, heart, kidney, muscle, skin, gut, spleen,
        hepatic artery and the rest of the body. Default: 15.6, 15.0, 42.0, 14.4, 74.4,
        45.0, 18.0, 66.0, 4.62, 18.0, 22.98 (cardiac output 336 L/h).
    partition_coefficients : float or array-like of shape (12,) or (n_subjects, 12), optional
        Tissue-to-plasma partition coefficients of lung, adipose, bone, brain, heart, kidney,
        muscle, skin, liver, gut, spleen and the rest. Default 1 for every tissue.
    blood_to_plasma, fraction_unbound, hepatic_clint, renal_clearance, ka : float or array-like of shape (n_subjects,)
        The blood-to-plasma ratio, the fraction unbound in plasma, the hepatic intrinsic
        clearance (L/h, unbound), the renal clearance (L/h, plasma) and the first-order
        absorption rate from the gut lumen (1/h).
    vmax, km : float or array-like of shape (n_subjects,), optional
        Saturable hepatic elimination (amount/h and concentration); both or neither.
    bioavailability, lag : float or array-like of shape (n_subjects,), optional
        Bioavailability and lag time of doses into the gut lumen.
    initial : array-like of shape (15,) or (n_subjects, 15), optional
        Initial amounts. Default zero.
    method : {'BDF', 'RK45', 'expm'}, default 'BDF'
        Variable-order BDF (stiff), Dormand-Prince 5(4), or the exact matrix exponential of
        the linear model ('expm' cannot carry the saturable term).
    rtol, atol, max_step, first_step, dense_output, max_steps, ss_rtol, ss_atol, max_ss_iter
        The solver and steady-state options of :func:`mojolearn.pharmacometrics.simulate`.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    dict of str to array
        ``amounts`` (float32, (n_rows, 15)): the amount in every compartment at every record
        (before that record's own dose); ``concentrations`` (float32, (n_rows, 16)): amount
        over volume per compartment (the gut-lumen column holds its amount) and, last, the
        venous plasma concentration; ``nfev``, ``njev``, ``nlu``, ``nsteps`` (int32 per
        subject) and ``subject`` (the identifier of each subject, int64).

    Raises
    ------
    ValueError
        For a malformed record, a parameter out of range, an integration failure (named
        with its subject and record), or mismatched shapes.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pharmadev
    >>> t = np.array([0, 0.5, 1, 2, 4, 8, 24], dtype=np.float32)
    >>> amt = np.array([100, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    >>> r = pharmadev.pbpk_simulate(t, amt, cmt=np.full(7, 2, dtype=np.int32), hepatic_clint=20.0,
    ...                             fraction_unbound=0.3, partition_coefficients=2.0)
    >>> np.asarray(r["concentrations"]).shape
    (7, 16)
    """
    return _NATIVE(None, _PD_PBPK_SIMULATE, (
        time, amt, id, evid, cmt, rate, ii, ss, addl, volumes, flows, partition_coefficients, blood_to_plasma,
        fraction_unbound, hepatic_clint, renal_clearance, ka, vmax, km, bioavailability, lag, initial, method, rtol,
        atol, max_step, first_step, dense_output, max_steps, ss_rtol, ss_atol, max_ss_iter, numeric_mode, device),
        _NATIVE_CONTEXT)


# The family's entry `x_pharmadev_call`, connected once at import with the family owners' shared admission context.
from . import _backend, _native_family_bridge  # noqa: E402


def _connect():
    # glue: once, at import: (the family's entry, the shared context); without the binary the module stays importable
    # and the entry raises the reason when called
    from types import BuiltinFunctionType
    try:
        context = _native_family_bridge.shared_context()
        module = _backend.load_host_module("_mojolearn_pharmadev_host")  # import-time: the family's host binding
        entry = module.x_pharmadev_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_pharmadev_host requires the compiled x_pharmadev_call entry")
        return entry, context
    except ImportError as error:
        message = f"mojolearn: the drug-development functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return entry, {"family_unavailable": str(error)}


_NATIVE, _NATIVE_CONTEXT = _connect()
_native_family_bridge.connect_bindings("_mojolearn_pharmadev")
from ._native_owner_lifetime import connect_owner_context as _connect_owner_context  # noqa: E402
_connect_owner_context(_NATIVE_CONTEXT)

__all__ = ["nca", "bioequivalence", "drm", "pbpk_simulate"]
