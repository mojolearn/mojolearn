# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's neural primitive entries, called through their descriptor ABI.

One case per operation: embedding, RMS norm and linear forward on both entries
(training/neural_host_dispatch.mojo family 0, what a CausalLM calls, and
training/host/native_primitive_dispatch.mojo `host_primitive_v1`, the training
table), ce_loss and the per-call optimizer step on the training table, with
literal expected values.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.entry_table import EntryRef, entry_ref_call
from training.samba_entry_table import (
    SAMBA_PRIM_EMBEDDING_FORWARD, SAMBA_PRIM_RMS_NORM_FORWARD, SAMBA_PRIM_LINEAR_FORWARD,
    SAMBA_PRIM_CE_LOSS, SAMBA_PRIM_OPTIMIZER_STEP,
)
from training.host.native_primitive_dispatch import host_primitive_v1
from training.neural_host_dispatch import neural_host_dispatch

comptime SAMBA_ENTRY_CASES = 8


def _call[training: Bool](op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    comptime if training:
        return entry_ref_call(EntryRef(host_primitive_v1, 0), op, addresses, ints, floats)
    else:
        return entry_ref_call(EntryRef(neural_host_dispatch[0], 0), op, addresses, ints, floats)


def _f32(mut l: List[Float32]) -> Int:
    return Int(l.unsafe_ptr())


def _i32(mut l: List[Int32]) -> Int:
    return Int(l.unsafe_ptr())


def _embedding[training: Bool]() raises:
    var w: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var ids: List[Int32] = [1, 0]
    var y: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    _ = _call[training](SAMBA_PRIM_EMBEDDING_FORWARD, [_f32(y), _f32(w), _i32(ids)], [2, 2, 2], [])
    require(y[0] == 3.0 and y[1] == 4.0 and y[2] == 1.0 and y[3] == 2.0, "embedding_forward")
    _ = w
    _ = ids


def _rms_norm[training: Bool]() raises:
    var x: List[Float32] = [2.0, 2.0]
    var w: List[Float32] = [1.0, 3.0]
    var y: List[Float32] = [0.0, 0.0]
    _ = _call[training](SAMBA_PRIM_RMS_NORM_FORWARD, [_f32(y), _f32(x), _f32(w)], [1, 2], [0.0])
    require(y[0] == 1.0 and y[1] == 3.0, "rms_norm_forward")
    _ = x
    _ = w


def _linear[training: Bool]() raises:
    var a: List[Float32] = [1.0, 2.0]
    var w: List[Float32] = [3.0, 4.0, 5.0, 6.0]
    var c: List[Float32] = [0.0, 0.0]
    _ = _call[training](SAMBA_PRIM_LINEAR_FORWARD, [_f32(c), _f32(a), _f32(w)], [1, 2, 2], [])
    require(c[0] == 11.0 and c[1] == 17.0, "linear_forward")
    _ = a
    _ = w


def run_case(unit: Int) raises:
    if unit == 0:
        _embedding[False]()
    elif unit == 1:
        _rms_norm[False]()
    elif unit == 2:
        _linear[False]()
    elif unit == 3:
        _embedding[True]()
    elif unit == 4:
        _rms_norm[True]()
    elif unit == 5:
        _linear[True]()
    elif unit == 6:
        var loss: List[Float32] = [0.0]
        var rows: List[Float32] = [0.0]
        var unused: List[Float32] = [0.0]
        var logits: List[Float32] = [0.0, 0.0]
        var targets: List[Int32] = [0]
        var count = _call[True](SAMBA_PRIM_CE_LOSS,
            [_f32(loss), _f32(rows), _f32(unused), _f32(logits), _i32(targets)], [1, 2, -100, 2, 0, 0], [0.0])
        require(count == 1 and abs(loss[0] - Float32(0.6931472)) < Float32(1e-6), "ce_loss")
        _ = rows
        _ = unused
        _ = logits
        _ = targets
    else:
        # SGD, lr 0.5, no momentum, clip off: 1.0 - 0.5 * 2.0.
        var param: List[Float32] = [1.0]
        var grad: List[Float32] = [2.0]
        var m: List[Float32] = [0.0]
        var v: List[Float32] = [0.0]
        var offsets: List[Int32] = [0, 1]
        var init: List[Int32] = [0]
        var info: List[Float32] = [0.0, 0.0, 0.0]
        var floats: List[Float64] = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        var n = _call[True](SAMBA_PRIM_OPTIMIZER_STEP,
            [_f32(param), _f32(grad), _f32(m), _f32(v), _i32(offsets), _i32(init), _f32(info)],
            [1, 0, 1, 0, 0], floats)
        require(n == 1 and param[0] == 0.0, "optimizer_step")
        _ = grad
        _ = m
        _ = v
        _ = offsets
        _ = init
        _ = info


def test_unavailable_operation() raises:
    """Operation 7 is a GPU column's only: the CPU table refuses it before reading a span."""
    var none = List[Int]()
    try:
        _ = _call[True](7, none, none, List[Float64]())
    except problem:
        require("unavailable operation" in String(problem), "unexpected refusal: " + String(problem))
        return
    raise Error("an unavailable operation did not refuse")


def test_run_case() raises:
    check_cases("run_case", SAMBA_ENTRY_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
