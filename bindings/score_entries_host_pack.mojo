# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The R^2 and accuracy Python entries of the CPU metrics image, one body for
two host bindings (lane metrics-split-1, 2026-11-28).

HOST ONLY. `accuracy_score`, `accuracy_score_weighted`, `r2_score` and
`r2_score_weighted` moved verbatim out of `bindings/_mojolearn_metrics_host.mojo`,
which still registers them for the public metric functions on the CPU column.
`bindings/_mojolearn_score_host.mojo` registered the same four for every
estimator's `score()` on the CPU column until lane SCR (wave 6, 2026-12-05):
the scores now call its CPU R^2 table, which runs the same
metrics/host/r2_entry_host.mojo functions these entries run. Same address contracts,
same `params` lists, same host bodies (`metrics/host/metrics_oracle.mojo`,
`metrics/host/r2_entry_host.mojo`). `_want` is the metrics binding's
(bindings/metrics_params_unpack.mojo); the metrics host keeps its own copy of
the same text, which its other entries call.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased

from bindings.metrics_params_unpack import _want
from bindings.host_metrics_index_unpack import _index
from metrics.host.r2_entry_host import _r2_value, _r2_weighted_value, _accuracy_value, _accuracy_weighted_value


def accuracy_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::accuracy_score_py` on the host. `params`: `0 n`."""
    _want(String("accuracy_score"), params, 1)
    var n = _index(params[0])
    var yt_word = _index(y_true_addr)
    var yp_word = _index(y_pred_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        # one body with the R^2 table's MR_ACCURACY (metrics/host/r2_entry_host.mojo; lane FW-MS, wave 6)
        out = _accuracy_value(yt_word, yp_word, n)
    return PythonObject(Float64(out))


def accuracy_score_weighted_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted accuracy on the host. `params`: `0 n`."""
    _want(String("accuracy_score_weighted"), params, 1)
    var n = _index(params[0])
    var yt_word = _index(y_true_addr)
    var yp_word = _index(y_pred_addr)
    var w_word = _index(w_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        # one body with the R^2 table's MR_ACCURACY_WEIGHTED (its n <= 0 refusal included; lane FW-MS, wave 6)
        out = _accuracy_weighted_value(yt_word, yp_word, w_word, n)
    return PythonObject(Float64(out))


def r2_score_weighted_binding(
    y_addr: PythonObject,
    y_hat_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted R2 on the host (`force_finite=True`). `params`: `0 n`."""
    _want(String("r2_score_weighted"), params, 1)
    var n = _index(params[0])
    var y_word = _index(y_addr)
    var yh_word = _index(y_hat_addr)
    var w_word = _index(w_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_weighted_value(y_word, yh_word, w_word, n)
    return PythonObject(Float64(out))


def r2_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::r2_score_py` on the host, the float overload
    (DEVIATIONS 653, 657). `params`: `0 n`."""
    _want(String("r2_score"), params, 1)
    var n = _index(params[0])
    var y_word = _index(y_true_addr)
    var yh_word = _index(y_pred_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_value(y_word, yh_word, n)
    return PythonObject(Float64(out))
