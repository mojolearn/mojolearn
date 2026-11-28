# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The classification metrics (`family_mexp_cls_*`, `family_mcls_accuracy_fraction`),
one native call each.

Their public names are held by `_expansion_metrics.py`, which imports this
module (`_metrics_impl.py` re-exports them under `mojolearn.metrics`);
`_metrics_common.py` holds the native owner connection.
"""
from ._metrics_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

# Engineering notes (moved from the docstring):
# Per-label one-vs-rest 2x2 confusion matrices, `[[tn, fp], [fn, tp]]`.
#
# scikit-learn 1.9 `multilabel_confusion_matrix` for binary and multiclass
# 1-D targets (strings or integers). Unweighted counts are exact Int64;
# with sample_weight they are Float64 images of Float32 per-label PairSums
# (DEVIATION 6100). Multilabel-indicator input and samplewise=True are
# refused by name (metrics/NOT_IMPLEMENTED.tsv).
def multilabel_confusion_matrix(y_true, y_pred, *, sample_weight=None, labels=None,
                                samplewise=False, numeric_mode=None, device=None):
    """Per-label one-vs-rest 2x2 confusion matrices, ``[[tn, fp], [fn, tp]]``.

    Follows scikit-learn's `multilabel_confusion_matrix` for binary and multiclass 1-D
    targets (strings or integers). Unweighted counts are exact integers; with
    `sample_weight` they are float64. Multilabel-indicator input and ``samplewise=True``
    raise an error.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_mlcm,
                   (y_true, y_pred, sample_weight, labels, samplewise, numeric_mode, device),
                   _NATIVE_CONTEXT)


# Engineering notes (moved from the docstring):
# scikit-learn 1.9 `precision_recall_fscore_support` for binary and
# multiclass 1-D targets: per-label sums on the device (exact integers, or
# Float32 PairSums of sample_weight), the ratios and averages in the
# binary64 epilogue (DEVIATION 6106). zero_division is 'warn', 0.0, 1.0 or
# np.nan; average='samples' (multilabel) is refused by name.
def precision_recall_fscore_support(y_true, y_pred, *, beta=1.0, labels=None, pos_label=1,
                                    average=None, warn_for=("precision", "recall", "f-score"),
                                    sample_weight=None, zero_division="warn", numeric_mode=None, device=None):
    """Precision, recall, F-score and support for each label.

    Follows scikit-learn's `precision_recall_fscore_support` for binary and multiclass
    1-D targets. `zero_division` is ``'warn'``, 0.0, 1.0 or ``np.nan``.
    ``average='samples'`` (multilabel) raises an error.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_prfs,
                   (y_true, y_pred, beta, labels, pos_label, average, warn_for, sample_weight, zero_division, numeric_mode, device),
                   _NATIVE_CONTEXT)


def fbeta_score(y_true, y_pred, *, beta, labels=None, pos_label=1, average="binary",
                sample_weight=None, zero_division="warn", numeric_mode=None, device=None):
    """scikit-learn 1.9 `fbeta_score` (binary / multiclass 1-D targets); see
    precision_recall_fscore_support.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_fbeta,
                   (y_true, y_pred, beta, labels, pos_label, average, sample_weight, zero_division, numeric_mode, device),
                   _NATIVE_CONTEXT)


def jaccard_score(y_true, y_pred, *, labels=None, pos_label=1, average="binary",
                  sample_weight=None, zero_division="warn", numeric_mode=None, device=None):
    """scikit-learn 1.9 `jaccard_score`, `tp / (tp + fp + fn)` per label,
    for binary and multiclass 1-D targets; see precision_recall_fscore_support
    for the sums and the epilogue.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_jaccard,
                   (y_true, y_pred, labels, pos_label, average, sample_weight, zero_division, numeric_mode, device),
                   _NATIVE_CONTEXT)


def balanced_accuracy_score(y_true, y_pred, *, sample_weight=None, adjusted=False, numeric_mode=None, device=None):
    """scikit-learn 1.9 `balanced_accuracy_score`: the mean per-class recall
    over the classes present in y_true (a class with no true weight is
    dropped with sklearn's warning), chance-adjusted when `adjusted`.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_balanced_accuracy,
                   (y_true, y_pred, sample_weight, adjusted, numeric_mode, device),
                   _NATIVE_CONTEXT)


def matthews_corrcoef(y_true, y_pred, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `matthews_corrcoef` (binary and multiclass): the
    covariance form over the per-class true / predicted sums and the trace.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_matthews, (y_true, y_pred, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


def cohen_kappa_score(y1, y2, *, labels=None, weights=None, sample_weight=None,
                      replace_undefined_by=float("nan"), numeric_mode=None, device=None):
    """scikit-learn 1.9 `cohen_kappa_score`: the (weighted) confusion matrix
    over `labels` on the device, the kappa in the binary64 epilogue;
    weights None, 'linear' or 'quadratic'.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_kappa,
                   (y1, y2, labels, weights, sample_weight, replace_undefined_by, numeric_mode, device),
                   _NATIVE_CONTEXT)


def hamming_loss(y_true, y_pred, *, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `hamming_loss` for binary / multiclass 1-D targets:
    the (weighted) fraction of mismatched labels.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_hamming, (y_true, y_pred, sample_weight, numeric_mode, device), _NATIVE_CONTEXT)


def zero_one_loss(y_true, y_pred, *, normalize=True, sample_weight=None, numeric_mode=None, device=None):
    """scikit-learn 1.9 `zero_one_loss` for binary / multiclass 1-D targets.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_zero_one,
                   (y_true, y_pred, sample_weight, normalize, numeric_mode, device),
                   _NATIVE_CONTEXT)


def accuracy_fraction(y_true, y_pred, sample_weight=None, numeric_mode=None):
    """sklearn's ClassifierMixin.score / accuracy_score over labels of any
    kind: the (weighted) match count over the row count or the weight total,
    both from the x_metrics binding's grouped sums (lane pyglue-sweep: the
    weight total is the program's PairSum, not a host sum; lane
    box-run-2-fix: the weighted hit and total are soft-f64 sums on the
    device, `_wsum_sf64`, no longer Float32 PairSums). Lane
    cgr4-py-compute: the estimators' `score` methods called this instead of
    a per-row Python comparison."""
    return _NATIVE(None, _OP.family_mcls_accuracy_fraction, (y_true, y_pred, sample_weight, numeric_mode, None),
                   _NATIVE_CONTEXT)


def class_likelihood_ratios(y_true, y_pred, *, labels=None, sample_weight=None,
                            replace_undefined_by=float("nan"), numeric_mode=None, device=None):
    """scikit-learn 1.9 `class_likelihood_ratios` (binary targets): LR+ and
    LR- from the 2 x 2 (weighted) confusion matrix; `replace_undefined_by`
    np.nan, 1.0 or {'LR+': v, 'LR-': v}.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_likelihood_ratios,
                   (y_true, y_pred, labels, sample_weight, replace_undefined_by, numeric_mode, device),
                   _NATIVE_CONTEXT)


def positive_likelihood_ratio(y_true, y_pred, *, numeric_mode=None):
    """scikit-learn 1.9 `metrics._scorer.positive_likelihood_ratio`: LR+ of
    `class_likelihood_ratios(y_true, y_pred, replace_undefined_by=1.0)`, the
    metric of the 'positive_likelihood_ratio' scorer."""
    return _NATIVE(None, _OP.family_mexp_cls_likelihood_ratios,
                   (y_true, y_pred, None, None, 1.0, numeric_mode, 0, None), _NATIVE_CONTEXT)


def negative_likelihood_ratio(y_true, y_pred, *, numeric_mode=None):
    """scikit-learn 1.9 `metrics._scorer.negative_likelihood_ratio`: LR- of
    `class_likelihood_ratios(y_true, y_pred, replace_undefined_by=1.0)`, the
    metric of the 'neg_negative_likelihood_ratio' scorer."""
    return _NATIVE(None, _OP.family_mexp_cls_likelihood_ratios,
                   (y_true, y_pred, None, None, 1.0, numeric_mode, 1, None), _NATIVE_CONTEXT)


def classification_report(y_true, y_pred, *, labels=None, target_names=None, sample_weight=None,
                          digits=2, output_dict=False, zero_division="warn", numeric_mode=None, device=None):
    """scikit-learn 1.9 `classification_report` for binary / multiclass 1-D
    targets, from precision_recall_fscore_support.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cls_report,
                   (y_true, y_pred, labels, target_names, sample_weight, digits, output_dict, zero_division, numeric_mode, device),
                   _NATIVE_CONTEXT)


# glue: once at import. The metrics door holds these functions' public names
# and `_PROG_CONTEXT`, which the native label door reads from it; imported
# first, this module imports it, and it imports every metrics module (this one
# included).
from . import _expansion_metrics  # noqa: E402,F401
