# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device metrics image's R^2 bodies over plain addresses and their
native table entry (lane calltable-xseq, 2026-11-11). `_mojolearn_metrics`
publishes `metrics_r2_device_v1` (core/metrics_entry_table.mojo) at module
init and its Python `r2_score` / `r2_score_weighted` entries run the same
bodies (`r2_score_host`, `r2_score_weighted_host`: host reductions, as
before); `read_f32(addr, max(0, n))` is the binding's `_load_f32`.
"""
from core.hostptr import read_f32
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from metrics.metrics_entry_table import (
    MetricsEntryKey, MetricsR2Owner, MR_R2, MR_R2_WEIGHTED, MR_MSE, MR_MAE, MR_R2_SLOTS, MR_R2_WEIGHTED_SLOTS,
    MR_ACCURACY, MR_ACCURACY_WEIGHTED, metrics_r2_check_spans, metrics_r2_publish, metrics_vendor_word,
    MR_RMSE, MR_LOAD, MR_ON_LOADED, MR_FREE, MetricsLoaded, metrics_loaded_keep, metrics_loaded_at,
    metrics_loaded_free, MR_ACC_LOAD, MR_GB_OOB,
)
from metrics.r2_slot_device import r2_slot_run
from metrics.gb_oob_device import gb_oob_curve_device
from std.memory import bitcast
from metrics.slot_ops import MS_R2, MS_R2_W
from metrics.score_estimator import r2_score_host, r2_score_weighted_host, regression_error_host
from metrics.score_estimator import accuracy_score_host, accuracy_score_weighted_host
from metrics.metrics_loads_run import _load_i32, _load_f32


def _r2_value(y_addr: Int, yh_addr: Int, n: Int) raises -> Float32:
    """`r2_score`'s body over plain addresses: the Python entry of `bindings/_mojolearn_metrics.mojo` and the
    native table entry `metrics_r2_device_v1` (core/metrics_entry_table.mojo)."""
    var y = read_f32(y_addr, max(0, n))
    var yh = read_f32(yh_addr, max(0, n))
    return r2_score_host(y, yh, n)


def _r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float32:
    """`r2_score_weighted`'s body over plain addresses (both entries)."""
    var y = read_f32(y_addr, max(0, n))
    var yh = read_f32(yh_addr, max(0, n))
    var w = read_f32(w_addr, max(0, n))
    return r2_score_weighted_host(y, yh, w, n)


def _accuracy_value(yt_addr: Int, yp_addr: Int, n: Int) raises -> Float32:
    """`accuracy_score`'s body over plain addresses (moved unchanged from
    bindings/score_entries_pack.mojo `accuracy_score_binding`, which calls it,
    lane FW-MS wave 6): both label vectors copied once (`_load_i32`), the
    fraction. The table entry's MR_ACCURACY runs it too."""
    var yt = _load_i32(yt_addr, n)
    var yp = _load_i32(yp_addr, n)
    return accuracy_score_host(yt, yp, n)


def _accuracy_weighted_value(yt_addr: Int, yp_addr: Int, w_addr: Int, n: Int) raises -> Float32:
    """`accuracy_score_weighted`'s body over plain addresses (both entries;
    MR_ACCURACY_WEIGHTED)."""
    var yt = _load_i32(yt_addr, n)
    var yp = _load_i32(yp_addr, n)
    var w = _load_f32(w_addr, n)
    return accuracy_score_weighted_host(yt, yp, w, n)


def _regression_target(target: Int) raises:
    """MR_LOAD / MR_ON_LOADED: the target must be one of the three regression errors (lane XG-A, wave 7b)."""
    if target != MR_MSE and target != MR_MAE and target != MR_RMSE:
        raise Error("ValueError: metrics r2: operation " + String(target) + " has no two-phase form")


def _accuracy_target(target: Int) raises:
    """MR_ACC_LOAD: the target must be one of the two accuracy operations (lane R3-FUN, wave 7 round 3)."""
    if target != MR_ACCURACY and target != MR_ACCURACY_WEIGHTED:
        raise Error("ValueError: metrics r2: operation " + String(target) + " has no two-phase accuracy form")


def _regression_error_value(operation: Int, y: List[Float32], yh: List[Float32], n: Int) raises -> Float32:
    """The reduction of MR_MSE / MR_MAE / MR_RMSE (any other word: RMSE, as the one-call arm's `else`) over the
    two copies (`regression_error_binding`'s released part); the one-call arm and MR_ON_LOADED both run it."""
    if operation == MR_MSE:
        return regression_error_host[False, False](y, yh, n)
    if operation == MR_MAE:
        return regression_error_host[True, False](y, yh, n)
    return regression_error_host[False, True](y, yh, n)


from core.device_work_lock import DeviceWorkHold, device_work_entry


def metrics_r2_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _metrics_r2_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _metrics_r2_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The R^2 entry of this image's metrics table (`METRICS_R2_ABI`), for
    native callers in other modules; the caller releases the GIL."""
    try:
        var n = metrics_r2_check_spans(operation, aa, na, pp, np, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var value: Float32
        if operation == MR_GB_OOB:
            # (lane w520-s4a) GradientBoosting's out-of-bag curve (metrics/gb_oob_body.mojo)
            var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            gb_oob_curve_device(a[0], a[1], a[2], n, q[1], q[2], UInt64(q[3]), q[4],
                bitcast[DType.float32](UInt32(q[5])), UInt64(q[6]), bitcast[DType.float32](UInt32(q[7])), a[3])
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        if operation == MR_R2_SLOTS or operation == MR_R2_WEIGHTED_SLOTS:
            # The device-input R^2 (lane SC, wave 6): the score binding's
            # `metric_slots` body, `r2_slot_run`, over the same words (was
            # reached by name with Python lists).
            var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            var inputs = 2 if operation == MR_R2_SLOTS else 3
            var addrs = List[Int](capacity=inputs)
            var slots = List[Int](capacity=inputs)
            for i in range(inputs):  # small-loop(inputs: 2 or 3 R^2 inputs)
                addrs.append(a[i])
                slots.append(q[1 + i])
            var counts: List[Int] = [n]
            var answer = r2_slot_run(MS_R2 if operation == MR_R2_SLOTS else MS_R2_W, addrs, slots, counts,
                                     List[Float64](), List[Int]())
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[inputs])[] = answer
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        if operation == MR_ACCURACY:
            # lane FW-MS, wave 6: the Python `accuracy_score` entry's body (the public accuracy_score's default)
            value = _accuracy_value(a[0], a[1], n)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[2])[] = Float64(value)
        elif operation == MR_ACCURACY_WEIGHTED:
            value = _accuracy_weighted_value(a[0], a[1], a[2], n)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[3])[] = Float64(value)
        elif operation == MR_R2:
            value = _r2_value(a[0], a[1], n)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[2])[] = Float64(value)
        elif operation == MR_R2_WEIGHTED:
            value = _r2_weighted_value(a[0], a[1], a[2], n)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[3])[] = Float64(value)
        elif operation == MR_LOAD:
            # lane XG-A, wave 7b: the one-call body's two copies (`_load_f32`, `regression_error_binding`), made
            # with the caller's GIL held, into a handle; the target checked before any copy.
            var target = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[1]
            _regression_target(target)
            var y = read_f32(a[0], max(0, n))
            var yh = read_f32(a[1], max(0, n))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[2])[] = metrics_loaded_keep(
                MetricsLoaded(y^, yh^))
        elif operation == MR_ACC_LOAD:
            # lane R3-FUN, wave 7 round 3: `_accuracy_value` / `_accuracy_weighted_value`'s copies (`_load_i32`
            # y_true, y_pred, then `_load_f32` the weights), in their order, made with the caller's GIL held as the
            # by-name exports made them, into a handle; the target checked before any copy.
            var target = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[1]
            _accuracy_target(target)
            var yt = _load_i32(a[0], n)
            var yp = _load_i32(a[1], n)
            var w = List[Float32]()
            if target == MR_ACCURACY_WEIGHTED:
                w = _load_f32(a[2], n)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[3])[] = metrics_loaded_keep(
                MetricsLoaded(yt^, yp^, w^))
        elif operation == MR_ON_LOADED:
            # lane XG-A, wave 7b: the reduction over the handle's copies (GIL released by the caller). Lane R3-FUN:
            # an accuracy target (MR_ACC_LOAD's handle) runs `accuracy_score_host` / `_weighted_host` on its copies.
            var target = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[1]
            if target == MR_ACCURACY or target == MR_ACCURACY_WEIGHTED:
                var held = metrics_loaded_at(a[0])
                if target == MR_ACCURACY:
                    value = accuracy_score_host(held[].first_i32, held[].second_i32, n)
                else:
                    value = accuracy_score_weighted_host(held[].first_i32, held[].second_i32, held[].third, n)
            else:
                _regression_target(target)
                var held = metrics_loaded_at(a[0])
                value = _regression_error_value(target, held[].first, held[].second, n)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[3])[] = Float64(value)
        elif operation == MR_FREE:
            metrics_loaded_free(a[0])
        else:
            # lane w3f3-c: the Python `mean_squared_error` / `mean_absolute_error` /
            # `root_mean_squared_error` entries' body (`regression_error_binding`)
            var y = read_f32(a[0], max(0, n))
            var yh = read_f32(a[1], max(0, n))
            value = _regression_error_value(operation, y, yh, n)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[2])[] = Float64(value)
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
    in `metrics_r2_key` and the regression door calls it directly (lane typed-core-L8 wave 4h: before 4g such an
    image ran the same bodies through its by-name `mean_squared_error` / `mean_absolute_error` /
    `root_mean_squared_error` / `r2_score` / `r2_score_weighted` entries)."""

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
