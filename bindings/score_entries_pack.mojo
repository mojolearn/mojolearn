# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The R^2 and accuracy Python entries of the device metrics image, one body
for two bindings (lane metrics-split-1, 2026-11-28).

`accuracy_score`, `accuracy_score_weighted`, `r2_score` and
`r2_score_weighted` moved verbatim out of `bindings/_mojolearn_metrics.mojo`.
That binding still registers them for the public metric functions
(`mojolearn.metrics`); `bindings/_mojolearn_score.mojo` registers the same
four under the same names for every estimator's `score()` (the label door's
R^2, bindings/classical_labels_door.mojo `labels_r2`; the tree doors' R^2 and
accuracy, bindings/trees_public_score_door.mojo, trees_public_mixin_score_unpack.mojo),
so an estimator lane loads these four entries and not the whole metrics
binding. Same address contracts, same `params` lists, same kernels
(metrics/score_estimator.mojo, metrics/r2_entry_device.mojo; the address
loads of metrics/metrics_loads_run.mojo). None of these imports
metrics/estimator.mojo, so an edit to another metric's kernel does not
change this file's source closure.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased

from bindings.metrics_params_unpack import _want
from metrics.r2_entry_device import _r2_value, _r2_weighted_value, _accuracy_value, _accuracy_weighted_value


def accuracy_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::accuracy_score_py`: the fraction of agreeing positions.

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("accuracy_score"), params, 1)
    var n = Int(py=params[0])
    var yt_word = Int(py=y_true_addr)
    var yp_word = Int(py=y_pred_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        # one body with the R^2 table's MR_ACCURACY (metrics/r2_entry_device.mojo; lane FW-MS, wave 6)
        out = _accuracy_value(yt_word, yp_word, n)
    return PythonObject(Float64(out))


def accuracy_score_weighted_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted accuracy (`metrics/impl/weighted_scores.mojo`), scikit-learn's
    `np.average(y_true == y_pred, weights=w)` in Float32.

    `params`, in this exact order (matched in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("accuracy_score_weighted"), params, 1)
    var n = Int(py=params[0])
    var yt_word = Int(py=y_true_addr)
    var yp_word = Int(py=y_pred_addr)
    var w_word = Int(py=w_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        # one body with the R^2 table's MR_ACCURACY_WEIGHTED (metrics/r2_entry_device.mojo; lane FW-MS, wave 6)
        out = _accuracy_weighted_value(yt_word, yp_word, w_word, n)
    return PythonObject(Float64(out))


def r2_score_weighted_binding(
    y_addr: PythonObject,
    y_hat_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted R2 (`metrics/impl/weighted_scores.mojo`), scikit-learn's
    weighted `r2_score` with `force_finite=True`, Float32.

    `params`, in this exact order (matched in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("r2_score_weighted"), params, 1)
    var n = Int(py=params[0])
    var y_word = Int(py=y_addr)
    var yh_word = Int(py=y_hat_addr)
    var w_word = Int(py=w_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_weighted_value(y_word, yh_word, w_word, n)
    return PythonObject(Float64(out))


def r2_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::r2_score_py`, the float overload (DEVIATIONS 653, 657).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("r2_score"), params, 1)
    var n = Int(py=params[0])
    var y_word = Int(py=y_true_addr)
    var yh_word = Int(py=y_pred_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_value(y_word, yh_word, n)
    return PythonObject(Float64(out))
