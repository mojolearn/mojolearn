# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-input R^2 (MS_R2, MS_R2_W) of `metrics/slot_entry_device.mojo` `metric_slot_run`. Each input is a resident
store slot read in place (slot >= 0) or the host words at its address uploaded once (`metrics/slot_inputs.mojo`
`MetricInputs`); the kernels are the host-input entry's (metrics/impl/regression_errors.mojo) on the same words, so the same
bits.
"""
from metrics.slot_inputs import MetricInputs
from metrics.slot_ops import MS_R2, MS_R2_W
from metrics.impl.regression_errors import own_r2_score, r2_score, weighted_r2_score


def r2_slot_value(mut inputs: MetricInputs, op: Int, addrs: List[Int], slots: List[Int], n: Int) raises -> Float64:
    """R^2 (MS_R2: y, y_hat) or weighted R^2 (MS_R2_W: y, y_hat, w) of `n` float32 words per input. The caller keeps
    `inputs` alive past this call (its slot references and uploads outlive the launches)."""
    if n <= 0:
        raise Error("ValueError: metrics: n must be positive, got " + String(n))
    var ctx = inputs.ctx.copy()
    if op == MS_R2:
        var da = inputs.f32(slots[0], addrs[0], n)
        var db = inputs.f32(slots[1], addrs[1], n)
        var value = r2_score(ctx, da, db, n)
        _ = da^
        _ = db^
        return value
    if op == MS_R2_W:
        var dy = inputs.f32(slots[0], addrs[0], n)
        var dyh = inputs.f32(slots[1], addrs[1], n)
        var dw = inputs.f32(slots[2], addrs[2], n)
        var value = weighted_r2_score(ctx, dy, dyh, dw, n)
        _ = dy^
        _ = dyh^
        _ = dw^
        return value
    raise Error("ValueError: metric_slots: operation " + String(op) + " is not an R^2 operation")


def own_r2_slot_value(mut inputs: MetricInputs, addrs: List[Int], slots: List[Int], n: Int, cols: Int,
                      weighted: Bool) raises -> Float64:
    """A regressor's own `score` (MS_OWN_R2: y and the predictions, n rows of `cols` float32 words each; MS_OWN_R2_W: the n
    rows' weights too) where the vectors lie (metrics/impl/regression_errors.mojo `own_r2_score`), in the words of the host's
    refusals (metricsfn/member_score.mojo). The caller keeps `inputs`, as `r2_slot_value`'s does."""
    if n < 2 or cols < 1:
        raise Error("ValueError: metrics: a score on the device reads two rows at least, got " + String(n))
    var ctx = inputs.ctx.copy()
    var y = inputs.f32(slots[0], addrs[0], n * cols)
    var prediction = inputs.f32(slots[1], addrs[1], n * cols)
    var finite = True
    var value: Float64
    if weighted:
        var w = inputs.f32(slots[2], addrs[2], n)
        value = own_r2_score[True](ctx, y, prediction, w, n, cols, finite)
        _ = w^
    else:
        var none = y.create_sub_buffer[DType.float32](0, 1)  # (not read: no weights)
        value = own_r2_score[False](ctx, y, prediction, none, n, cols, finite)
        _ = none^
    if not finite:
        inputs.scan_f32(y, n * cols, 0)
        var y_true = inputs.flags()[0] != 0
        raise Error("ValueError: mojolearn score: " + ("y_true" if y_true else "y_pred") + " contains NaN or infinity")
    _ = y^
    _ = prediction^
    return value
