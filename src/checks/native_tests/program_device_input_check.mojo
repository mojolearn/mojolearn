# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM'S RUN ON THE CALLER'S DEVICE ARRAYS EQUALS ITS RUN ON HOST ARRAYS (lane forms-c, sub-lane F3,
2026-12-08): autograd/program_device_execution.mojo `program_device_execute` and its `_device_input` (the
device-to-device read of a caller's device array: a float32 C-order input is one device copy, any other dtype a raw
byte copy and the device cast), the route of a C Program run whose array block carries MOJOLEARN_LAYOUT_DEVICE
(autograd/session_member.mojo `_program_device_run`) and of ImportedProgram.run_torch.

One inference session on the device column. The program: out = x + z, inputs x and z (2, 4), captured from the
eager session. It runs twice on the same session:
  host    `run_program` on host arrays: x float32, z float64 (the host path's upload cast)
  device  `program_device_execute` on device buffers holding the SAME values: x float32 (the plain branch: one
          device copy), z float64 (the cast branch: raw bytes, then OP_CAST_F32), the output written into a device
          buffer and copied back here
The two outputs must be the same bytes, and both must equal x + z worked here (every value exact in float32).
On an Apple GPU the device route is refused in its words (ops_imported_run_device takes CUDA or ROCm buffers).

The C entry's refusals of a device array this library cannot read (the CPU library, another vendor or ordinal) are
capi/tests/smoke_device_array.h (part `device_array`).

FAIL-PROOF EDIT (registered fault arm, tools/identity_lanes/native_faults.checks): autograd/sabotage/
device_input_count.patch: `_device_input` reads one element fewer of each device input (n = count - 1), so the last
element of x and of z stays what a run of other numbers left in the program's input storage and the device run's last
output word differs from the host run's.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.kit import upload
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.cast_in import CastIn, CAST_KIND_FLOAT
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from autograd.rankn import ShapeN
from autograd.ops_api import ops_session, ops_session_open, ops_session_close, OPS_DEVICE, OPS_ADD
from autograd.program_device_execution import program_device_execute
from checks.native_tests.ops_higher_common import tensor, op2, same_words
from checks.native_tests.testsuite_cases import require

comptime _ROWS = 2
comptime _COLS = 4
comptime _N = _ROWS * _COLS


def _x() -> List[Float32]:
    var v: List[Float32] = [0.5, -1.25, 2.0, 3.75, -0.5, 1.5, -2.25, 4.5]
    return v^


def _z() -> List[Float64]:
    # every value exact in float32 (the cast loses nothing); the last nonzero, so a short read shows
    var v: List[Float64] = [1.0, 0.25, -3.5, 0.125, 2.5, -0.75, 6.0, 1.25]
    return v^


def _run_both(sid: Int) raises:
    var s = ops_session[DeviceExec, OPS_DEVICE](sid)
    var xs = _x()
    var zs = _z()
    var z32 = List[Float32](length=_N, fill=Float32(0))
    for i in range(_N):  # small-loop(eight fixture words)
        z32[i] = Float32(zs[i])
    var dims: List[Int] = [_ROWS, _COLS]
    var x = tensor(s[], xs, dims)
    var z = tensor(s[], z32, dims)
    var o = op2(s[], OPS_ADD, x, z)
    var ins: List[Int] = [x, z]
    var outs: List[Int] = [o]
    var pid = s[].capture(ins, outs)
    s[].reset()
    # the expected words, worked here: x + z in float32 (exact)
    var expected = List[Float32](length=_N, fill=Float32(0))
    for i in range(_N):  # small-loop(eight fixture words)
        expected[i] = xs[i] + z32[i]
    # host arrays: x float32, z float64
    var host_out = List[Float32](length=_N, fill=Float32(-7.5))
    var host_srcs: List[CastIn] = [
        CastIn.f32_c(Int(xs.unsafe_ptr()), _ROWS, _COLS),
        CastIn(Int(zs.unsafe_ptr()), CAST_KIND_FLOAT, 8, _ROWS, _COLS, _COLS * 8, 8),
    ]
    var host_dsts: List[FP] = [FP(unsafe_from_address=Int(host_out.unsafe_ptr()))]
    s[].run_program(pid, host_srcs, host_dsts)
    same_words(host_out, expected, "program on host arrays against x + z")
    # lane w1130: a program's input copies lie in the storage the session keeps from run to run, where the words of the
    # run above still are. A run of other numbers goes between, so an element the device run does not copy is a -3 and
    # not, by accident, the right word
    var others = List[Float32](length=_N, fill=Float32(-3))
    var spare = List[Float32](length=_N, fill=Float32(0))
    var other_srcs: List[CastIn] = [
        CastIn.f32_c(Int(others.unsafe_ptr()), _ROWS, _COLS), CastIn.f32_c(Int(others.unsafe_ptr()), _ROWS, _COLS),
    ]
    var spare_dsts: List[FP] = [FP(unsafe_from_address=Int(spare.unsafe_ptr()))]
    s[].run_program(pid, other_srcs, spare_dsts)
    _ = len(others)
    _ = len(spare)
    # device arrays holding the same values
    var dx = upload[DType.float32](s[].ex.ctx, xs)
    var dz = upload[DType.float64](s[].ex.ctx, zs)
    var dout = s[].ex.ctx.enqueue_create_buffer[DType.float32](_N)
    var dev_srcs: List[CastIn] = [
        CastIn.f32_c(Int(dx.unsafe_ptr()), _ROWS, _COLS),
        CastIn(Int(dz.unsafe_ptr()), CAST_KIND_FLOAT, 8, _ROWS, _COLS, _COLS * 8, 8),
    ]
    var shapes: List[ShapeN] = [ShapeN.of(dims), ShapeN.of(dims)]
    var counts: List[Int] = [_N]
    var addresses: List[Int] = [Int(dout.unsafe_ptr())]
    var texts: List[String] = [String("(2, 4)")]
    var floats: List[Bool] = [True]  # the float32 output: the device publishing pass reads it (no NaN here: unchanged)
    # lane w687: the caller's own output array (allocate False, no owners) and no caller stream (0: synchronized), the
    # arguments lane w683 added to program_device_execute (this check still called the old eight-argument form)
    var owners = List[Int]()
    comptime if TARGET_HAS_APPLE_GPU:
        var refused = False
        try:
            program_device_execute[OPS_DEVICE](sid, pid, dev_srcs, shapes, counts, addresses, texts, floats, False,
                                               owners, 0)
        except problem:
            refused = True
            require(String(problem).find("takes CUDA or ROCm device buffers") >= 0,
                    "the Apple device route refused in other words: " + String(problem))
        require(refused, "the Apple device route ran a program on device buffers")
    else:
        program_device_execute[OPS_DEVICE](sid, pid, dev_srcs, shapes, counts, addresses, texts, floats, False, owners,
                                           0)
        var dev_out = List[Float32](length=_N, fill=Float32(-7.5))
        s[].ex.ctx.enqueue_copy(dst_ptr=dev_out.unsafe_ptr(), src_buf=dout)
        s[].ex.ctx.synchronize()
        for i in range(_N):  # small-loop(eight output words): the first differing word named
            require(bitcast[DType.uint32](dev_out[i]) == bitcast[DType.uint32](host_out[i]),
                    "program on device arrays differs from its run on host arrays at " + String(i) + ": "
                    + String(dev_out[i]) + " against " + String(host_out[i]))
        same_words(dev_out, expected, "program on device arrays against x + z")
        _ = len(dev_out)
    # the buffers past the last queued read (Mojo frees a local at its last named use)
    _ = dx^
    _ = dz^
    _ = dout^
    _ = len(xs)
    _ = len(zs)
    _ = len(host_out)


def test_program_device_input() raises:
    var sid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), False)
    try:
        _run_both(sid)
    except error:
        ops_session_close[DeviceExec, OPS_DEVICE](sid)
        raise error
    ops_session_close[DeviceExec, OPS_DEVICE](sid)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
