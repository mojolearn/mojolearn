# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The R^2 and accuracy Python entries of the device metrics image, one body
for two bindings (lane metrics-split-1, 2026-11-28).

`accuracy_score`, `accuracy_score_weighted`, `r2_score` and
`r2_score_weighted` moved verbatim out of `bindings/_mojolearn_metrics.mojo`.
That binding still registers them for the public metric functions
(`mojolearn.metrics`). `bindings/_mojolearn_score.mojo` registered the same
four for every estimator's `score()` until lane SCR (wave 6, 2026-12-05): the
label and tree doors now call that image's R^2 table (MR_R2, MR_R2_WEIGHTED,
MR_ACCURACY, MR_ACCURACY_WEIGHTED), which runs the same metrics/r2_entry_device.mojo
functions these entries run; `_mojolearn_score` registers the four again only
for its Darwin build gate (bindings/build_score.sh; audit ASCR, wave 6). Same address contracts, same `params` lists, same kernels
(metrics/score_estimator.mojo, metrics/r2_entry_device.mojo; the address
loads of metrics/metrics_loads_run.mojo). None of these imports
metrics/estimator.mojo, so an edit to another metric's kernel does not
change this file's source closure.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased

from bindings.metrics_params_unpack import _want
from metrics.metrics_loads_run import _load_i32, _load_f32
from metrics.r2_entry_device import _r2_value, _r2_weighted_value
from metrics.score_estimator import accuracy_score_host, accuracy_score_weighted_host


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
    # The caller's label words are copied with the GIL held, as at f2ed0dbf1e (audit lane XG, wave 6: FW-MS had
    # moved these loads into the GIL release, where a write from another Python thread could tear them); the
    # fraction over the copies runs released. Same body as the R^2 table's MR_ACCURACY
    # (metrics/r2_entry_device.mojo `_accuracy_value`: these loads, then `accuracy_score_host`).
    var yt = _load_i32(Int(py=y_true_addr), n)
    var yp = _load_i32(Int(py=y_pred_addr), n)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = accuracy_score_host(yt, yp, n)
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
    # The caller's words (the tree adapters' score hands its admitted sample_weight here, the caller's own float32
    # array when it is one) are copied with the GIL held, as at f2ed0dbf1e (audit lane XG, wave 6); the weighted
    # fraction over the copies runs released. Same body as MR_ACCURACY_WEIGHTED (`_accuracy_weighted_value`).
    var yt = _load_i32(Int(py=y_true_addr), n)
    var yp = _load_i32(Int(py=y_pred_addr), n)
    var w = _load_f32(Int(py=w_addr), n)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = accuracy_score_weighted_host(yt, yp, w, n)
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
