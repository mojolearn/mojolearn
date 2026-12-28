# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-input R^2 (MS_R2, MS_R2_W) of `metrics/slot_entry_device.mojo` `metric_slot_run`. Each input is a resident
store slot read in place (slot >= 0) or the host words at its address uploaded once (`metrics/slot_inputs.mojo`
`MetricInputs`); the kernels are the by-name entries' (metrics/impl/r2_score.mojo `r2_score_py`,
metrics/impl/weighted_scores.mojo `weighted_r2_score`) on the same words, so the same bits as the host-input entries.
"""
from metrics.slot_inputs import MetricInputs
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
