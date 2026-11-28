# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The probabilistic and ranking scores (`family_mexp_rank_*`), one native
call each.

Their public names are held by `_expansion_metrics.py`, which imports this
module (`_metrics_impl.py` re-exports them under `mojolearn.metrics`);
`_metrics_common.py` holds the native owner connection.
"""
from ._metrics_common import _NATIVE, _NATIVE_CONTEXT, _OP


def brier_score_loss(y_true, y_proba, *, sample_weight=None, pos_label=None, labels=None,
                     scale_by_half="auto", numeric_mode=None, device=None):
    """scikit-learn 1.9 `brier_score_loss` (binary vector or multiclass
    matrix): the mean of `sum_c (onehot - p)^2`, halved by default for the
    binary case.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_brier,
                   (y_true, y_proba, sample_weight, pos_label, labels, scale_by_half, numeric_mode, device),
                   _NATIVE_CONTEXT)


def d2_log_loss_score(y_true, y_proba=None, *, sample_weight=None, labels=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `d2_log_loss_score`: one minus the log loss over the
    log loss of the (weighted) class frequencies.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_d2_log_loss,
                   (y_true, y_proba, sample_weight, labels, None, numeric_mode, device),
                   _NATIVE_CONTEXT)


def d2_brier_score(y_true, y_proba, *, sample_weight=None, pos_label=None, labels=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `d2_brier_score`: one minus the Brier score over the
    Brier score of the (weighted) class frequencies.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_d2_brier,
                   (y_true, y_proba, sample_weight, labels, pos_label, numeric_mode, device),
                   _NATIVE_CONTEXT)


def hinge_loss(y_true, pred_decision, *, labels=None, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `hinge_loss`: binary (labels mapped to -1 / +1, the
    larger class positive) or Crammer-Singer multiclass margins.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_hinge,
                   (y_true, pred_decision, labels, sample_weight, numeric_mode, device),
                   _NATIVE_CONTEXT)


def dcg_score(y_true, y_score, *, k=None, log_base=2, sample_weight=None, ignore_ties=False,
              numeric_mode=None, device=None):
    """scikit-learn 1.9 `dcg_score`: tie-averaged gains by default;
    ignore_ties=True ranks tied scores by DESCENDING column index (numpy's
    `argsort(...)[::-1]` there, whose tie order its unstable sort leaves
    unspecified; this one is fixed).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_dcg,
                   (y_true, y_score, k, log_base, sample_weight, ignore_ties, numeric_mode, device),
                   _NATIVE_CONTEXT)


# Engineering notes (moved from the docstring):
# scikit-learn 1.9 `ndcg_score`: each row's DCG over its ideal DCG
# (0 when the row has no relevant item), (weighted) averaged. The gains,
# the per-row ratios (`rank_epi` NDCG_ROW: the binary64 quotient narrowed
# to Float32), their (weighted) PairSum and the mean run in one device
# program (lane cpu2-l7-metrics: no host epilogue over the rows).
def ndcg_score(y_true, y_score, *, k=None, sample_weight=None, ignore_ties=False, numeric_mode=None, device=None):
    """Normalized discounted cumulative gain.

    Follows scikit-learn's `ndcg_score`: each row's DCG divided by its ideal DCG (0 when
    the row has no relevant item), averaged over rows, weighted when `sample_weight` is
    given. Computed on the GPU.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_ndcg,
                   (y_true, y_score, k, sample_weight, ignore_ties, numeric_mode, device),
                   _NATIVE_CONTEXT)


def coverage_error(y_true, y_score, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `coverage_error` (multilabel indicator y_true).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_coverage, (y_true, y_score, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


def label_ranking_average_precision_score(y_true, y_score, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `label_ranking_average_precision_score`.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_lrap, (y_true, y_score, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


def label_ranking_loss(y_true, y_score, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `label_ranking_loss` (tied scores count as misordered).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_rank_loss, (y_true, y_score, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


# glue: once at import. The metrics door holds these functions' public names
# and `_PROG_CONTEXT`, which the native label door reads from it; imported
# first, this module imports it, and it imports every metrics module (this one
# included).
from . import _expansion_metrics  # noqa: E402,F401
