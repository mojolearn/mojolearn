# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-list surface of the metrics of the native R^2 table: accuracy, r2,
weighted r2 and the three regression errors (lane metrics-split-1, 2026-11-28).

They are here, apart from `metrics/estimator.mojo` (whose module note, the
untraced implemented entries, what this surface validates and what it leaves
to the kernels, DEVIATIONS 890-899, applies to them), so that
`metrics/r2_entry_device.mojo` compiles these kernels' imports only: an edit
to another metric's kernel then does not change its source closure.

The DeviceContext slot is the metrics binding's ("MojolearnMetricsContext*V3",
core/neural_context.mojo), named here as `metrics/estimator.mojo` and
`metrics/metrics_store.mojo` name it: one process-lifetime context per tier
whichever binary or module creates it.
"""

from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL

#: The metrics binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
comptime _DEVCTX_SLOT = "MojolearnMetricsContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnMetricsContextFastV3"

from std.math import isfinite
from metrics.impl.regression_errors import r2_score, regression_error, weighted_r2_score
from metrics.checks.device_io import upload_f32, upload_i32
from metrics.impl.stats.detail.scores import accuracy_score as accuracy_score_py
from metrics.label_pair_admission import (
    metrics_check_pair as _check_pair,
    metrics_check_float_pair as _check_float_pair,
)


def accuracy_score_host(
    y_true: List[Int32], y_pred: List[Int32], n: Int
) raises -> Float64:
    """`ML::Metrics::accuracy_score_py` (cuML `accuracy_score.cu`): the
    FRACTION of positions where the two label arrays agree.

    NOTE FOR A READER COMPARING SURFACES: cuML 26.08's own Python
    `accuracy_score` (`python/cuml/cuml/metrics/_classification.py:54`) is
    pure cupy and does not call this kernel at all. This entry is the C++
    one, which is what `metrics/` implemented."""
    _check_pair(y_true, y_pred, n)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dt = upload_i32(ctx, y_true)
    var dp = upload_i32(ctx, y_pred)
    var out = accuracy_score_py(ctx, dt, dp, n)
    _ = dt^
    _ = dp^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return out


def r2_score_weighted_host(
    y: List[Float32], y_hat: List[Float32], w: List[Float32], n: Int
) raises -> Float64:
    """scikit-learn's weighted `r2_score` (`force_finite=True`)."""
    if n <= 0 or len(y) < n or len(y_hat) < n or len(w) < n:
        raise Error("ValueError: r2_score: y, y_pred and sample_weight must hold n=" + String(n) + " values")
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dy = upload_f32(ctx, y)
    var dyh = upload_f32(ctx, y_hat)
    var dw = upload_f32(ctx, w)
    var value = weighted_r2_score(ctx, dy, dyh, dw, n)
    _ = dy^
    _ = dyh^
    _ = dw^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return value


def r2_score_host(
    y_true: List[Float32], y_pred: List[Float32], n: Int
) raises -> Float64:
    """scikit-learn's `r2_score` (`force_finite=True`): a target without spread scores 1.0 where every prediction meets
    it and 0.0 otherwise, and a target whose squares overflow Float32 the one NaN of every column."""
    _check_float_pair(y_true, y_pred, n)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var dy = upload_f32(ctx, y_true)
    var dh = upload_f32(ctx, y_pred)
    var value = r2_score(ctx, dy, dh, n)
    _ = dy^
    _ = dh^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return value


def regression_error_host[absolute: Bool = False, root: Bool = False](
    y_true: List[Float32], y_pred: List[Float32], n: Int
) raises -> Float64:
    """Validate/upload only; the residuals and the sum run on the GPU."""
    _check_float_pair(y_true, y_pred, n)
    for i in range(n):
        if not isfinite(y_true[i]) or not isfinite(y_pred[i]):
            raise Error("ValueError: regression_error: inputs must be finite Float32")
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var y = upload_f32(ctx, y_true)
    var prediction = upload_f32(ctx, y_pred)
    var result = regression_error[absolute, root](ctx, y, prediction, n)
    _ = y^
    _ = prediction^
    _ = ctx^
    return result


# The other metrics' host-list entries stay in metrics/estimator.mojo (the metric functions' surface).
