# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-input R^2 (MS_R2, MS_R2_W): ONE body for two bindings (lane care-2-classical, 2026-12-02).

`metrics/slot_entry_device.mojo` `metric_slot_run` (the metrics binding's `metric_slots`) and the R^2 table's
MR_R2_SLOTS / MR_R2_WEIGHTED_SLOTS (metrics/r2_entry_device.mojo; lane SC wave 6, was the score binding's by-name
`metric_slots`, R^2 only) both run this. Each input is a resident store slot read in
place (slot >= 0) or the host words at its address uploaded once (`metrics/slot_inputs.mojo` `MetricInputs`); the
kernels are the by-name entries' (metrics/impl/r2_score.mojo `r2_score_py`, metrics/impl/weighted_scores.mojo
`weighted_r2_score`) on the same words, so the same bits as the host-input entries.

Why the score binding has it: lane untangle-bridges moved the k-NN, radius, KernelRidge and SVGP regressors' `score`
from the metrics binding to the score binding, which had no device-input form, so inside a `resident()` scope the
target y (and the prediction) were uploaded again on every score. With this entry they are read in place again.
Imports only the two R^2 kernels and the slot inputs: no other metric's kernel enters the score binding's closure.
"""
from metrics.slot_inputs import MetricInputs
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from metrics.slot_ops import MS_R2, MS_R2_W
from metrics.impl.r2_score import r2_score_py
from metrics.impl.weighted_scores import weighted_r2_score


def r2_slot_value(mut inputs: MetricInputs, op: Int, addrs: List[Int], slots: List[Int], n: Int) raises -> Float64:
    """R^2 (MS_R2: y, y_hat) or weighted R^2 (MS_R2_W: y, y_hat, w) of `n` float32 words per input. The caller keeps
    `inputs` alive past this call (its slot references and uploads outlive the launches)."""
    if n <= 0:
        raise Error("ValueError: metrics: n must be positive, got " + String(n))
    var ctx = inputs.ctx.copy()
    if op == MS_R2:
        var da = inputs.f32(slots[0], addrs[0], n)
        var db = inputs.f32(slots[1], addrs[1], n)
        var value = Float64(r2_score_py(ctx, da, db, n))
        _ = da^
        _ = db^
        return value
    if op == MS_R2_W:
        var dy = inputs.f32(slots[0], addrs[0], n)
        var dyh = inputs.f32(slots[1], addrs[1], n)
        var dw = inputs.f32(slots[2], addrs[2], n)
        var value = Float64(weighted_r2_score(ctx, dy, dyh, dw, n))
        _ = dy^
        _ = dyh^
        _ = dw^
        return value
    raise Error("ValueError: metric_slots: operation " + String(op) + " is not an R^2 operation")


def r2_slot_run(op: Int, addrs: List[Int], slots: List[Int], ints: List[Int], floats: List[Float64],
                outs: List[Int]) raises -> Float64:
    """The R^2 table's MR_R2_SLOTS / MR_R2_WEIGHTED_SLOTS body (was the score binding's `metric_slots`): the R^2
    operations of `metric_slot_run`'s table only, with its word
    counts (MS_R2: 2 inputs, MS_R2_W: 3; one integer n; no floats, no outputs). Called with the GIL released."""
    var want = 2 if op == MS_R2 else (3 if op == MS_R2_W else 0)
    if want == 0:
        raise Error("ValueError: metric_slots: the score binding runs MS_R2 / MS_R2_W only, got operation " + String(op))
    if len(addrs) != want or len(slots) != want or len(ints) != 1 or len(floats) != 0 or len(outs) != 0:
        raise Error("ValueError: metric_slots: operation " + String(op) + " takes " + String(want)
                    + " inputs, 1 integer, 0 floats and 0 outputs")
    # THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): MetricInputs launches on
    # the x_prep store's context (x_prep/store_slot.mojo `x_prep_ctx`, fixed at device 0), while the entry
    # (metrics/r2_entry_device.mojo) holds the caller's plan-root record only: hold device 0's too (nested pair).
    var hold = DeviceWorkHold(device_work_entry_root0())
    var inputs = MetricInputs()
    var value = r2_slot_value(inputs, op, addrs, slots, ints[0])
    _ = inputs^  # the slot references and uploads outlive every launch above
    hold.give()
    return value
