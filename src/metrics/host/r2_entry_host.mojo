# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host metrics image's bodies of the default regression metrics and of the unweighted accuracy over plain addresses, and
their native table entry (lane calltable-xseq, 2026-11-11): `metrics_r2_host_v1` (metrics/metrics_entry_table.mojo). The
rows are read in place; the sums are metrics/regression_sums.mojo's, the device image's terms and tree.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.hostptr import f32_ptr, i32_ptr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from metrics.metrics_entry_table import (
    MetricsEntryKey, MetricsR2Owner, MR_ACCURACY, MR_MAE, MR_R2, MR_R2_WEIGHTED, MR_RMSE, metrics_r2_check_spans,
    metrics_r2_publish,
)
from metrics.host.metrics_oracle import host_accuracy_score_ptr
from metrics.host.metrics_host_entries_impl import regression_inputs_finite
from metrics.regression_sums import host_r2_score, host_regression_error, host_weighted_r2


def _rows(n: Int) raises:
    if n <= 0:
        raise Error("ValueError: metrics: n must be positive, got " + String(n))


def _r2_value(y_addr: Int, yh_addr: Int, n: Int) raises -> Float64:
    """`r2_score`'s host body over plain addresses (a null one is refused before the rows' count)."""
    var y = f32_ptr(y_addr)
    var yh = f32_ptr(yh_addr)
    _rows(n)
    return host_r2_score(y, yh, n)


def _r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float64:
    """`r2_score` with weights."""
    var y = f32_ptr(y_addr)
    var yh = f32_ptr(yh_addr)
    var w = f32_ptr(w_addr)
    _rows(n)
    return host_weighted_r2(y, yh, w, n)


def _regression_error_value(operation: Int, y_addr: Int, yh_addr: Int, n: Int) raises -> Float64:
    """MR_MSE / MR_MAE / MR_RMSE."""
    var y = f32_ptr(y_addr)
    var yh = f32_ptr(yh_addr)
    _rows(n)
    regression_inputs_finite(y, yh, n)
    return host_regression_error(y, yh, n, operation == MR_MAE, operation == MR_RMSE)


def metrics_r2_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of the host image's metrics table (`METRICS_R2_ABI`)."""
    try:
        var n = metrics_r2_check_spans(operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var value: Float64
        if operation == MR_ACCURACY:
            value = _accuracy_value(a[unsafe_offset=0], a[unsafe_offset=1], n)
        elif operation == MR_R2:
            value = _r2_value(a[unsafe_offset=0], a[unsafe_offset=1], n)
        elif operation == MR_R2_WEIGHTED:
            value = _r2_weighted_value(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], n)
        else:
            value = _regression_error_value(operation, a[unsafe_offset=0], a[unsafe_offset=1], n)
        # (the answer's address is the request's last)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=na - 1])[] = value
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


comptime METRICS_R2_HOST_OWNER = SharedSlot[MetricsR2Owner, "MojolearnMetricsR2HostOwnerV1"]


def publish_metrics_r2_host() raises:
    """Publish the host R^2 entry at module init (vendor word 0)."""
    var owner = METRICS_R2_HOST_OWNER.get_or_create_ptr()
    metrics_r2_publish(MetricsEntryKey(Int(GLOBAL_NUMERIC_MODE), 0), Int(owner), metrics_r2_host_v1)


def _accuracy_value(yt_addr: Int, yp_addr: Int, n: Int) raises -> Float64:
    """`accuracy_score`'s host body over plain addresses."""
    return host_accuracy_score_ptr(i32_ptr(yt_addr), i32_ptr(yp_addr), n)
