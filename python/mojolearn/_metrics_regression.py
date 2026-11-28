# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The regression metrics (`family_metric_*`), one native call each.

Their public names are held by `_expansion_metrics.py`, which imports this
module (`_metrics_impl.py` re-exports them under `mojolearn.metrics`);
`_metrics_common.py` holds the native owner connection.
"""
from ._metrics_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ---------------------------------------------------------------------------
# Regression (scikit-learn 1.9 sklearn/metrics/_regression.py)
# ---------------------------------------------------------------------------

# TOMBSTONE: `_TERM` (the reg_term name -> kind dict, a Python context table) deleted 2026-11-12 by lane
# metric-programs-2: core/metrics_program_plan.mojo `metric_term`; code recoverable at 4f5a5ae6d8.


def regression_error_options(name, y_true, y_pred, sample_weight, multioutput, numeric_mode):
    """mean_squared_error / mean_absolute_error / root_mean_squared_error
    with sample_weight, multioutput or 2-D targets (lane/metrics); the 1-D
    unweighted call keeps its original kernel and bits."""
    return _NATIVE(None, _OP.family_metric_regression_error,
                   (name, y_true, y_pred, sample_weight, multioutput, numeric_mode, None), _NATIVE_CONTEXT)


def mean_squared_log_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                           numeric_mode=None, device=None):
    """scikit-learn 1.9 `mean_squared_log_error`: the mean of
    `(log1p(y) - log1p(p))^2` (portable log1p, IDENTITY_PATHS row 51);
    values <= -1 are refused as scikit-learn refuses them.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_msle, (y_true, y_pred, sample_weight, multioutput, numeric_mode, device),
                   _NATIVE_CONTEXT)


def root_mean_squared_log_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                                numeric_mode=None, device=None):
    """scikit-learn 1.9 `root_mean_squared_log_error` (per-output root, then averaged).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_rmsle, (y_true, y_pred, sample_weight, multioutput, numeric_mode, device),
                   _NATIVE_CONTEXT)


def mean_absolute_percentage_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                                   numeric_mode=None, device=None):
    """scikit-learn 1.9 `mean_absolute_percentage_error`: `|p - y| / max(|y|,
    eps)` with numpy's float64 epsilon, averaged (not multiplied by 100).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_mape, (y_true, y_pred, sample_weight, multioutput, numeric_mode, device),
                   _NATIVE_CONTEXT)


def mean_pinball_loss(y_true, y_pred, *, sample_weight=None, alpha=0.5, multioutput="uniform_average",
                      numeric_mode=None, device=None):
    """scikit-learn 1.9 `mean_pinball_loss` (alpha is rounded to Float32).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_pinball, (y_true, y_pred, sample_weight, multioutput, numeric_mode, alpha, device),
                   _NATIVE_CONTEXT)


def median_absolute_error(y_true, y_pred, *, multioutput="uniform_average", sample_weight=None,
                          numeric_mode=None, device=None):
    """scikit-learn 1.9 `median_absolute_error`: the per-output median of
    ``|y - p|`` (the weighted percentile at 50 with averaging when weighted, the
    same answer as numpy's median when not), from a stable device sort.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_medae, (y_true, y_pred, sample_weight, multioutput, numeric_mode, device),
                   _NATIVE_CONTEXT)


def max_error(y_true, y_pred, *, numeric_mode=None, device=None):
    """scikit-learn 1.9 `max_error` (single output).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_max_error, (y_true, y_pred, numeric_mode, device), _NATIVE_CONTEXT)


def explained_variance_score(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                             force_finite=True, numeric_mode=None, device=None):
    """scikit-learn 1.9 `explained_variance_score`: `1 - Var(y - p) / Var(y)`
    with (weighted) means, one program (the means, then the centered
    squares); force_finite=False returns scikit-learn's NaN / -inf by value.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_explained_variance,
                   (y_true, y_pred, sample_weight, multioutput, force_finite, numeric_mode, device), _NATIVE_CONTEXT)


def r2_score_options(y_true, y_pred, sample_weight, multioutput, force_finite, numeric_mode):
    """r2_score with multioutput, 2-D targets or force_finite=False
    (lane/metrics): `sum w (y - p)^2` over `sum w (y - avg)^2` per output;
    the 1-D default call keeps its original kernel and bits."""
    return _NATIVE(None, _OP.family_metric_r2_options,
                   (y_true, y_pred, sample_weight, multioutput, force_finite, numeric_mode, None), _NATIVE_CONTEXT)


def mean_tweedie_deviance(y_true, y_pred, *, sample_weight=None, power=0, numeric_mode=None, device=None):
    """scikit-learn 1.9 `mean_tweedie_deviance` (single output; the power is
    rounded to Float32; pow/log are the portable row-12 functions).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_tweedie, (y_true, y_pred, sample_weight, numeric_mode, power, device),
                   _NATIVE_CONTEXT)


def mean_poisson_deviance(y_true, y_pred, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `mean_poisson_deviance` (Tweedie power 1).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_poisson, (y_true, y_pred, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


def mean_gamma_deviance(y_true, y_pred, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `mean_gamma_deviance` (Tweedie power 2).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_gamma, (y_true, y_pred, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


def d2_tweedie_score(y_true, y_pred, *, sample_weight=None, power=0, numeric_mode=None, device=None):
    """scikit-learn 1.9 `d2_tweedie_score`: `1 - dev(y, p) / dev(y, avg y)`
    in one program; a zero null deviance answers NaN (0/0) or -inf as
    numpy's float division does.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_d2_tweedie, (y_true, y_pred, sample_weight, numeric_mode, power, device),
                   _NATIVE_CONTEXT)


def d2_pinball_score(y_true, y_pred, *, sample_weight=None, alpha=0.5, multioutput="uniform_average",
                     numeric_mode=None, device=None):
    """scikit-learn 1.9 `d2_pinball_score`: the pinball loss against the
    (weighted, averaged) alpha-quantile of y_true per output, one program.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_d2_pinball, (y_true, y_pred, sample_weight, multioutput, numeric_mode, alpha, device),
                   _NATIVE_CONTEXT)


def d2_absolute_error_score(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                            numeric_mode=None, device=None):
    """scikit-learn 1.9 `d2_absolute_error_score` (d2_pinball_score at alpha 0.5).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_d2_absolute, (y_true, y_pred, sample_weight, multioutput, numeric_mode, device),
                   _NATIVE_CONTEXT)


# glue: once at import. The metrics door holds these functions' public names
# and `_PROG_CONTEXT`, which the native label door reads from it; imported
# first, this module imports it, and it imports every metrics module (this one
# included).
from . import _expansion_metrics  # noqa: E402,F401
