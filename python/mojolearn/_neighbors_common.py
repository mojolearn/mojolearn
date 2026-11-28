# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The neighbors expansion's shared part: the family owner connection
(`_NATIVE`, `_NATIVE_CONTEXT`, the cluster door), the operation codes, the
`x_neighbors` kernel and unary codes, the import-time A/B arms and their
tables, and the `_XNeighbors` base every neighbors algorithm module builds on.

`_expansion_neighbors.py` is the door that holds the public names; each
algorithm's classes live in their own module (`_neighbors_<algorithm>.py`;
OneClassSVM in `_svm_one_class.py`, KernelPCA in `_decomp_kernel_pca.py`).
"""
# glue: once at import. The classes and functions defined below keep
# `mojolearn._expansion_neighbors` as their module, as when they were defined
# in that file: pickles, the device table rows, `_native_*` recipe keys and
# the generated API pages all name them there.
globals()["__name__"] = __package__ + "._expansion_neighbors"
import os
import struct

from ._array import Array
from ._buffer import addr, addr_ro, empty, zeros
from ._lazy_out import _empty_out
from ._mode import NumericModeMixin, available_if
from . import _native_family_bridge
from ._native_method_marker import native_method as _native_local_method

# The compiled family owner (bindings/neighbors_native_unpack.mojo), connected once
# at import: PolynomialCountSketch's `fit`, `transform` and `fit_transform`
# are one native call each, handed the binding `_bind` resolves.
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("cluster")
# Lane ne1-h-labels: operations pass as integer codes from the one native
# table (bindings/native_operation_codes.mojo), read once at import.
from ._native_ops import codes as _operation_codes  # noqa: E402
_OP = _operation_codes()

# PolynomialCountSketch's NumPy RandomState metadata (random_state=None or a
# RandomState) is connected natively at the first such call
# (providers/python/pcs_rng_pyapi_pack.mojo _pcs_connect); importing the package
# never loads NumPy (NUMPY_FREE_CONTRACT.md).

# x_neighbors/items.mojo's codes
_KERNELS = {"linear": 0, "poly": 1, "polynomial": 1, "rbf": 2, "sigmoid": 3, "laplacian": 4,
            "cosine": 5, "chi2": 6, "additive_chi2": 7}
_U_EXP, _U_LOG, _U_SQRT, _U_TANH, _U_COS, _U_SIN, _U_IDENTITY, _U_RECIP = range(8)


# TOMBSTONE: _expansion_neighbors._dense / _f32 (no caller; the neighbors doors admit X natively)
# deleted 2026-11-15 by lane py-buffer; code recoverable at 8579360a2e.


def _accuracy(y_true, y_pred, sample_weight=None):
    """sklearn's accuracy_score: the (weighted) fraction of exact label
    matches (`_expansion_metrics.accuracy_fraction`: grouped sums in the
    x_metrics binding, no per-row Python)."""
    from ._expansion_metrics import accuracy_fraction
    return accuracy_fraction(y_true, y_pred, sample_weight)


# TOMBSTONE: _expansion_neighbors._f32_1d / _i32 (no caller) deleted 2026-11-15 by lane
# py-buffer; code recoverable at 8579360a2e.


def _f32_scalar(v):
    """A Python double rounded once to float32, as a Python float."""
    return Array.from_list([float(v)], "<f4").tolist()[0]




#: A/B arm (lane neighbors-apple2): the k-NN primitive as the two ops it
#: fuses, `sqdist` then `knn_select` through an n x m matrix. Same bits.
_UNFUSED_KNN = os.environ.get("MOJOLEARN_XN_UNFUSED_KNN", "") == "1"
#: A/B arm: KNNImputer.transform over every cell instead of the missing ones.
_UNCOMPACT_IMPUTE = os.environ.get("MOJOLEARN_XN_UNCOMPACT_IMPUTE", "") == "1"
#: A/B arm: the one-item forms these replaced (PolynomialCountSketch's
#: per-row `pcs`, LabelSpreading's per-cell-degree `ls_laplacian`, PageRank's
#: dangling rows in Python).
_OLD_ITEMS = os.environ.get("MOJOLEARN_XN_OLD_ITEMS", "") == "1"
# The A/B arms above as the LocalOutlierFactor / NearestCentroid / KNNImputer
# owner reads them (bindings/neighbors_local_native_door.mojo): the import-time values.
_native_family_bridge.tables(family_xn_loc_flags={"unfused_knn": _UNFUSED_KNN,
                                                  "uncompact_impute": _UNCOMPACT_IMPUTE,
                                                  "old_items": _OLD_ITEMS})
# The shared native label, weight and score steps those owners read
# (bindings/classical_labels_door.mojo: encode/decode, accuracy, the base helpers).
from ._native_labels_bridge import label_context as _label_context  # noqa: E402
_native_family_bridge.tables(**_label_context())
# TOMBSTONE: MOJOLEARN_XN_FAST_TILED_RBF (DROPPED-noise) deleted 2026-10-03 by f103d7381; code recoverable at f103d7381^.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_TILED_RBF.patch; record in docs/TOMBSTONES.md.
# LabelPropagation / LabelSpreading's kNN-graph loop is one resident op
# (`lp_iterate_knn`) on every binary.


def _kfeat_flags(est):
    """lane apple-fast-w2-kfeat: the chi2 samplers' FAST + Apple fit entries
    compiled into the bound binary (x_neighbors/kfeat_dev.mojo, all default:
    bit 1 ACHI2_DEVSCAN, bit 2 SCHI2_MOJO_MT, bit 4 SCHI2_LAZYW);
    0 on the FAST tier without them, on IDENTICAL and on the host column."""
    if not est._fast_tier():
        return 0
    fn = getattr(est._bind(), "x_neighbors_kfeat_flags", None)
    return int(fn()) if fn is not None else 0


# TOMBSTONE: x_neighbors_lp_fast_resident (dead export: always 1) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch


def _p2m_relabel(est, lab, name=None):
    """(count, labels): lab renumbered by first occurrence on the device
    (`xn_p2m_relabel`), or None when a label falls outside [0, n)."""
    n = lab.shape[0]
    out = empty((max(n, 1),), "<i4")
    info = empty((2,), "<i4")
    getattr(est._bind(name), "xn_p2m_relabel")(
        [addr_ro(lab, name="xn_p2m_relabel input"), addr(out, name="xn_p2m_relabel output"),
         addr(info, name="xn_p2m_relabel output")], [n], [])
    cnt, bad = info.tolist()
    if bad:
        return None
    return int(cnt), out


class _XNeighbors(NumericModeMixin):
    """The primitives, one method each. Every buffer is an owned Array held
    in a local for the duration of the call (the `_buffer` contract)."""

    _BINDING = "_mojolearn_x_neighbors"

    def _op(self, name, bufs, ints=(), floats=()):
        addrs = [addr(a, name=f"xn_{name} output") if w else addr_ro(a, name=f"xn_{name} input")
                 for a, w in bufs]  # glue: buffer addresses and binding params
        getattr(self._bind(), "xn_" + name)(addrs, [int(v) for v in ints], [float(v) for v in floats])  # glue: buffer addresses and binding params

    def _sqdist(self, A, B):
        n, d = A.shape
        m = B.shape[0]
        out = _empty_out((n, m), "<f4")
        self._op("sqdist", [(A, 0), (B, 0), (out, 1)], (n, m, d))
        return out


    def _fast_tier(self):
        """True on the FAST tier (the lane/apple-fast-neighbors2 switches
        apply there only; IDENTICAL keeps its ops)."""
        try:
            return self.numeric_mode_used() == "fast"
        except Exception:
            return False

    def _kernel(self, A, B, kind, gamma, coef0, degree):
        n, d = A.shape
        m = B.shape[0]
        out = _empty_out((n, m), "<f4")
        self._op("kernel", [(A, 0), (B, 0), (out, 1)], (n, m, d, _KERNELS[kind], int(degree)),
                 (_f32_scalar(gamma), _f32_scalar(coef0)))
        return out

    def _matmul(self, A, B):
        n, k = A.shape
        m = B.shape[1]
        out = _empty_out((n, m), "<f4")
        self._op("matmul", [(A, 0), (B, 0), (out, 1)], (n, k, m))
        return out

    def _unary(self, X, op, a=1.0, b=0.0):
        out = empty(X.shape, "<f4")
        self._op("unary", [(X, 0), (out, 1)], (X.size, op), (a, b))
        return out

    def _knn_select(self, D, k, exclude_self):
        n, m = D.shape
        dist = _empty_out((n, k), "<f4")
        idx = empty((n, k), "<i4")
        self._op("knn_select", [(D, 0), (dist, 1), (idx, 1)], (n, m, k, 1 if exclude_self else 0))
        return dist, idx

    # TOMBSTONE: _take_rows / _take_cols (no caller) deleted 2026-11-15 by lane py-buffer;
    # code recoverable at 8579360a2e.

    def _knn_sq(self, Q, R, k, exclude_self):
        """(squared distances, indices) of the k nearest rows of R to each row
        of Q, ascending by (value, index): `knn_select(sqdist(Q, R))` without
        the n x m matrix (the fused `knn_sq` item runs the same statements;
        MOJOLEARN_XN_UNFUSED_KNN=1 restores the two ops, an A/B arm)."""
        if _UNFUSED_KNN:
            return self._knn_select(self._sqdist(Q, R), k, exclude_self)
        n, d = Q.shape
        m = R.shape[0]
        dist = _empty_out((n, k), "<f4")
        idx = empty((n, k), "<i4")
        self._op("knn_sq" if _OLD_ITEMS else "knn_sq_tiled", [(Q, 0), (R, 0), (dist, 1), (idx, 1)],
                 (n, m, d, k, 1 if exclude_self else 0))
        return dist, idx

    def _knn(self, Q, R, k, exclude_self):
        """Exact k-NN, euclidean: (distances, indices), ascending by (distance,
        index)."""
        sq, idx = self._knn_sq(Q, R, k, exclude_self)
        return self._unary(sq, _U_SQRT), idx


