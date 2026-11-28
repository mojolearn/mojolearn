# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The combined reports (`regression_report`, `ranking_report`), one native
call each.

Their public names are held by `_expansion_metrics.py`, which imports this
module (`_metrics_impl.py` re-exports them under `mojolearn.metrics`);
`_metrics_common.py` holds the native owner connection.
"""
from ._metrics_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ---------------------------------------------------------------------------
# The splitters' random draws (DEVIATION 6108; x_metrics/split.mojo)
# ---------------------------------------------------------------------------


def regression_report(y_true, y_pred, *, sample_weight=None,
                      multioutput="uniform_average", force_finite=True,
                      numeric_mode="identical", device=None):
    """Return mean squared error, mean absolute error and R² together.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_metric_regression_report,
                   (y_true, y_pred, sample_weight, multioutput, force_finite, numeric_mode, device),
                   _NATIVE_CONTEXT)


def ranking_report(y_true, y_score, *, pos_label=None, sample_weight=None,
                   include_curves=False, numeric_mode="identical", device=None):
    """Return binary ROC AUC, average precision and optional curves together.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_curve_ranking_report,
                   (y_true, y_score, pos_label, sample_weight, include_curves, numeric_mode, device),
                   _NATIVE_CONTEXT)


# glue: once at import. The metrics door holds these functions' public names
# and `_PROG_CONTEXT`, which the native label door reads from it; imported
# first, this module imports it, and it imports every metrics module (this one
# included).
from . import _expansion_metrics  # noqa: E402,F401
