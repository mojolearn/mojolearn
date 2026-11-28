# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The curve metrics (`family_mexp_curve_*`: roc_curve, det_curve, auc,
average_precision_score, top_k_accuracy_score), one native call each.

Their public names are held by `_expansion_metrics.py`, which imports this
module (`_metrics_impl.py` re-exports them under `mojolearn.metrics`);
`_metrics_common.py` holds the native owner connection.
"""
from ._metrics_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ---------------------------------------------------------------------------
# Ranking and probabilistic scores (scikit-learn 1.9 _ranking.py, _classification.py)
# ---------------------------------------------------------------------------

# Engineering notes (moved from the docstring):
# scikit-learn 1.9 `roc_curve` for binary targets: fpr, tpr, thresholds
# (Float64; the first threshold is +inf). The sort, the cumulative
# counts, the collinear drop and the rates run on the device (lane
# cpu4-python: x_metrics/curve_out.mojo; an empty class's NaN rates
# there too).
def roc_curve(y_true, y_score, *, pos_label=None, sample_weight=None, drop_intermediate=True,
              numeric_mode=None, device=None):
    """Receiver operating characteristic curve for binary targets.

    Follows scikit-learn's `roc_curve`. Returns ``fpr``, ``tpr`` and ``thresholds`` as
    float64 arrays; the first threshold is ``+inf``. Computed on the GPU.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_curve_roc,
                   (y_true, y_score, pos_label, sample_weight, drop_intermediate, numeric_mode, device),
                   _NATIVE_CONTEXT)


# Engineering notes (moved from the docstring):
# scikit-learn 1.9 `det_curve`: fpr, fnr, thresholds, formed on the
# device (lane cpu4-python: x_metrics/curve_out.mojo); a zero class
# weight raises as the Python division by zero did.
def det_curve(y_true, y_score, *, pos_label=None, sample_weight=None, drop_intermediate=False,
              numeric_mode=None, device=None):
    """Detection error tradeoff curve for binary targets.

    Follows scikit-learn's `det_curve`. Returns ``fpr``, ``fnr`` and ``thresholds``,
    computed on the GPU. A zero class weight raises ``ZeroDivisionError``.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_curve_det,
                   (y_true, y_score, pos_label, sample_weight, drop_intermediate, numeric_mode, device),
                   _NATIVE_CONTEXT)


# Engineering notes (moved from the docstring):
# scikit-learn 1.9 `auc`: the trapezoid rule over a monotonic x, on
# the device (lane cpu4-python: x_metrics/curve_out.mojo auc_xy; the host
# column runs the same units): binary64 terms (x[i] - x[i-1]) * (y[i] +
# y[i-1]) / 2, summed as a float-float in fixed chunks (the host fsum
# left the route); a non-finite term's IEEE answer. A list or an integer
# buffer is converted to Float64 first.
def auc(x, y, *, device=None):
    """Area under a curve by the trapezoid rule.

    Follows scikit-learn's `auc`. `x` must be monotonic. Lists and integer arrays are
    converted to float64 first. Computed on the GPU.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_curve_auc, (x, y, device), _NATIVE_CONTEXT)


def average_precision_score(y_true, y_score, *, average="macro", pos_label=1, sample_weight=None,
                            numeric_mode=None, device=None):
    """scikit-learn 1.9 `average_precision_score` (binary and multiclass
    one-vs-rest; multilabel-indicator targets are refused by name).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_curve_average_precision,
                   (y_true, y_score, pos_label, sample_weight, numeric_mode, average, device),
                   _NATIVE_CONTEXT)


def top_k_accuracy_score(y_true, y_score, *, k=2, normalize=True, sample_weight=None, labels=None,
                         numeric_mode=None, device=None):
    """scikit-learn 1.9 `top_k_accuracy_score`: a hit when the true class is
    among the k largest scores, ties ordered as numpy's stable argsort
    reversed (the larger class index first).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_curve_top_k,
                   (y_true, y_score, k, normalize, sample_weight, labels, numeric_mode, device),
                   _NATIVE_CONTEXT)


# glue: once at import. The metrics door holds these functions' public names
# and `_PROG_CONTEXT`, which the native label door reads from it; imported
# first, this module imports it, and it imports every metrics module (this one
# included).
from . import _expansion_metrics  # noqa: E402,F401
