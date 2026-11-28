# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The clustering metrics (`family_mexp_cluster_*`), one native call each.

Their public names are held by `_expansion_metrics.py`, which imports this
module (`_metrics_impl.py` re-exports them under `mojolearn.metrics`);
`_metrics_common.py` holds the native owner connection.
"""
from ._metrics_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ---------------------------------------------------------------------------
# Clustering (scikit-learn 1.9 sklearn/metrics/cluster/)
# ---------------------------------------------------------------------------


def contingency_matrix(labels_true, labels_pred, *, eps=None, sparse=False, dtype="int64", numeric_mode=None, device=None):
    """scikit-learn 1.9 `contingency_matrix` (dense): exact counts from the
    device grouping, rows the sorted classes, columns the sorted clusters;
    `eps` adds a constant and makes the result Float64. The result is always
    dense; `sparse=True` raises `NotImplementedError`.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cluster_contingency,
                   (labels_true, labels_pred, eps, sparse, dtype, numeric_mode, device),
                   _NATIVE_CONTEXT)


def pair_confusion_matrix(labels_true, labels_pred, *, numeric_mode=None, device=None):
    """scikit-learn 1.9 `pair_confusion_matrix`: the 2 x 2 Int64 pair counts
    from the exact contingency matrix (exact Int64 in the binding: every
    pair count is below 2^62).

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cluster_pair_confusion,
                   (labels_true, labels_pred, numeric_mode, device),
                   _NATIVE_CONTEXT)


# Engineering notes (moved from the docstring):
# scikit-learn 1.9 `normalized_mutual_info_score`, in nats as scikit-learn
# (exact device contingency counts; the logarithms are the portable binary64
# ones of `_portable_math`, DEVIATION 6106).
def normalized_mutual_info_score(labels_true, labels_pred, *, average_method="arithmetic", numeric_mode=None, device=None):
    """Normalized mutual information between two clusterings.

    Follows scikit-learn's `normalized_mutual_info_score`, in nats.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cluster_nmi,
                   (labels_true, labels_pred, average_method, numeric_mode, device),
                   _NATIVE_CONTEXT)


def adjusted_mutual_info_score(labels_true, labels_pred, *, average_method="arithmetic", numeric_mode=None, device=None):
    """scikit-learn 1.9 `adjusted_mutual_info_score`: (MI - E[MI]) /
    (mean(H) - E[MI]) with scikit-learn's epsilon guards.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cluster_ami,
                   (labels_true, labels_pred, average_method, numeric_mode, device),
                   _NATIVE_CONTEXT)


def calinski_harabasz_score(X, labels, *, numeric_mode=None, device=None):
    """scikit-learn 1.9 `calinski_harabasz_score`: the between- over the
    within-cluster dispersion, scaled by (n - k) / (k - 1), in one device
    program.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cluster_calinski_harabasz, (X, labels, numeric_mode, device), _NATIVE_CONTEXT)


def davies_bouldin_score(X, labels, *, numeric_mode=None, device=None):
    """scikit-learn 1.9 `davies_bouldin_score`: the mean over clusters of the
    worst (s_i + s_j) / d(c_i, c_j), in one device program.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.
    """
    return _NATIVE(None, _OP.family_mexp_cluster_davies_bouldin, (X, labels, numeric_mode, device), _NATIVE_CONTEXT)


# glue: once at import. The metrics door holds these functions' public names
# and `_PROG_CONTEXT`, which the native label door reads from it; imported
# first, this module imports it, and it imports every metrics module (this one
# included).
from . import _expansion_metrics  # noqa: E402,F401
