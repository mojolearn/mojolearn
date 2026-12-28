# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device metrics image's bodies of the default regression metrics and of the unweighted accuracy over plain addresses, and
their native table entry (lane calltable-xseq, 2026-11-11): `metrics_r2_device_v1` (metrics/metrics_entry_table.mojo). The
rows go up once; the kernels are metrics/impl/regression_errors.mojo's and metrics/impl/accuracy_score.mojo's.
"""
from core.hostptr import read_f32
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from metrics.metrics_entry_table import (
    MetricsEntryKey, MetricsR2Owner, MR_ACCURACY, MR_MAE, MR_MSE, MR_R2, MR_R2_WEIGHTED, metrics_r2_check_spans,
    metrics_r2_publish, metrics_vendor_word,
)
from metrics.score_estimator import accuracy_score_host, r2_score_host, r2_score_weighted_host, regression_error_host
from metrics.metrics_loads_run import _load_i32


def _r2_value(y_addr: Int, yh_addr: Int, n: Int) raises -> Float64:
    """`r2_score`'s body over plain addresses."""
    var y = read_f32(y_addr, max(0, n))
    var yh = read_f32(yh_addr, max(0, n))
    return r2_score_host(y, yh, n)


def _r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float64:
    """`r2_score` with weights."""
    var y = read_f32(y_addr, max(0, n))
    var yh = read_f32(yh_addr, max(0, n))
    var w = read_f32(w_addr, max(0, n))
    return r2_score_weighted_host(y, yh, w, n)


def _accuracy_value(yt_addr: Int, yp_addr: Int, n: Int) raises -> Float64:
    """`accuracy_score`'s body over plain addresses: both label vectors copied once, the fraction."""
    var yt = _load_i32(yt_addr, n)
    var yp = _load_i32(yp_addr, n)
    return accuracy_score_host(yt, yp, n)


def _regression_error_value(operation: Int, y_addr: Int, yh_addr: Int, n: Int) raises -> Float64:
    """MR_MSE / MR_MAE / MR_RMSE over both vectors, copied once."""
    var y = read_f32(y_addr, max(0, n))
    var yh = read_f32(yh_addr, max(0, n))
    if operation == MR_MSE:
        return regression_error_host[False, False](y, yh, n)
    if operation == MR_MAE:
        return regression_error_host[True, False](y, yh, n)
    return regression_error_host[False, True](y, yh, n)


def metrics_r2_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _metrics_r2_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _metrics_r2_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of this image's metrics table (`METRICS_R2_ABI`), for native callers in other modules."""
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


comptime METRICS_R2_DEVICE_OWNER = SharedSlot[MetricsR2Owner, "MojolearnMetricsR2DeviceOwnerV1"]


def publish_metrics_r2_device() raises:
    """Publish the R^2 entry at module init; a build with no GPU vendor
    publishes nothing (its callers refuse: "provider is not published")."""
    var word = metrics_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    var owner = METRICS_R2_DEVICE_OWNER.get_or_create_ptr()
    metrics_r2_publish(MetricsEntryKey(Int(GLOBAL_NUMERIC_MODE), word), Int(owner), metrics_r2_device_v1)


struct MetricsR2Unkeyed(Defaultable, Movable):
    """The entry of an image with no GPU vendor word (a build for vendor "none"), held for the image lifetime: the
    keyed table has no slot for it (vendor words 0-3), so the image publishes this entry's address with vendor -1
    in `metrics_r2_key` and the regression door calls it directly (lane typed-core-L8 wave 4h)."""

    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(metrics_r2_device_v1)


comptime METRICS_R2_UNKEYED = SharedSlot[MetricsR2Unkeyed, ("MojolearnMetricsR2UnkeyedIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnMetricsR2UnkeyedFastV1")]


def metrics_r2_key_words() raises -> Tuple[Int, Int, Int]:
    """The `metrics_r2_key` an image publishes: (mode, vendor word, 0) when the keyed table holds its entry, else
    (mode, -1, address of the image-lifetime entry) so a build with no GPU vendor serves the regression defaults it
    served before (lane typed-core-L8 wave 4h)."""
    var word = metrics_vendor_word(COMPILED_VENDOR)
    if word >= 0:
        return (Int(GLOBAL_NUMERIC_MODE), word, 0)
    var unkeyed = METRICS_R2_UNKEYED.get_or_create_ptr()
    return (Int(GLOBAL_NUMERIC_MODE), -1, Int(unkeyed[].entries.unsafe_ptr()))
