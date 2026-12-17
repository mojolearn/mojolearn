# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADSCALER'S GATED STEPS ON A DEVICE (2026-12-17). Every gated kernel (autograd/amp_ops.mojo op_amp_step over each
op_opt kind, autograd/nn_optim_ops.mojo's RAdam, Adadelta, LAMB and Adafactor gates) launched on the GPU and on the host
over the same words: equal bits, the parameters or state really moved, and nothing moved when the cell's flag is set.

WHY. The only check of these bodies ran them on the host (amp_ops.mojo), and on an Apple GPU no store of a gated step landed:
the body changed a copy of its Args and passed it to a callee that was not inlined, so the pointers were read from the kernel's
frame (Metal has no such pointer). A model trained with grad_scaler=True never moved there; NVIDIA and AMD were right.

Planted fault: none of its own; the unfixed form is the fault on Metal (NVIDIA and AMD cannot show it).
Light: 16 kernels over 300 words; launches on one queue, nothing to split."""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.f32_pointer import FP
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import (
    Args, OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_ADAMAX, OPT_ADAGRAD, OPT_LION, OPT_NADAM,
)
from autograd.amp_ops import (
    AMP_CELL_WORDS, AMP_CELL_SCALE, AMP_CELL_FOUND, AMP_CELL_TAKEN, AMP_CELL_F5, AMP_CELL_F6, AMP_CELL_F7,
    OP_AMP_STEP, OP_AMP_NNO_STEP, OP_AMP_LAMB_UPD, OP_AMP_AF_ALPHA, OP_AMP_AF_ROW, OP_AMP_AF_COL, OP_AMP_AF_VEC,
)

comptime _N = 300
comptime _CASES = 14


def _words(seed: Int, scale: Float32, positive: Bool) -> List[Float32]:
    var w = List[Float32](length=_N, fill=Float32(0.0))
    for i in range(_N):  # small-loop(300 words)
        var v = Float32((i * 37 + seed * 101) % 211 - (0 if positive else 105)) * scale
        w[i] = v + (scale if positive else Float32(0.0))
    return w^


def _at(v: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _run[E: Exec](mut ex: E, which: Int, skip: Bool) raises -> List[Float32]:
    """Case `which` on `ex`: the five buffers after one gated step, in order."""
    var bufs = List[FP]()
    for k in range(5):  # small-loop(p, g, three states)
        var host = _words(k + 1, Float32(0.01), k == 2 or k == 3)
        var b = ex.alloc(_N)
        ex.upload(b, _at(host), _N)
        ex.sync()
        _ = len(host)
        bufs.append(b)
    var c = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))
    c[AMP_CELL_SCALE] = Float32(1024.0)
    c[AMP_CELL_FOUND] = Float32(1.0) if skip else Float32(0.0)
    c[AMP_CELL_TAKEN] = Float32(2.0)
    c[AMP_CELL_F5] = Float32(0.19)
    c[AMP_CELL_F6] = Float32(0.0447)
    c[AMP_CELL_F7] = Float32(0.01)
    var cell = ex.alloc(AMP_CELL_WORDS)
    ex.upload(cell, _at(c), AMP_CELL_WORDS)
    ex.sync()
    _ = len(c)
    var a = Args()
    a.p0 = bufs[0]
    a.p1 = bufs[1]
    a.p2 = bufs[2]
    a.p3 = bufs[3]
    a.p4 = bufs[4]
    a.f0 = Float32(0.01)
    a.f1 = Float32(0.9)
    a.f2 = Float32(0.99)
    a.f3 = Float32(1e-6)
    a.f4 = Float32(0.01)
    var kinds: List[Int] = [OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_ADAMAX, OPT_ADAGRAD, OPT_LION, OPT_NADAM]
    if which < 8:
        a.p5 = cell
        a.i0 = kinds[which]
        ex.launch[OP_AMP_STEP](a, _N)
    else:
        a.p6 = cell
        if which == 8 or which == 9:
            a.i3 = which - 8  # RAdam, Adadelta
            ex.launch[OP_AMP_NNO_STEP](a, _N)
        elif which == 10:
            a.f7 = Float32(0.1)
            ex.launch[OP_AMP_LAMB_UPD](a, _N)
        elif which == 11:
            a.i0 = _N  # Adafactor's alpha over the whole tensor
            ex.launch[OP_AMP_AF_ALPHA](a, 1)
        elif which == 12:
            a.i0 = 20  # 15 rows of 20
            ex.launch[OP_AMP_AF_ROW](a, 15)
        else:
            a.p2 = bufs[0]
            a.p0 = bufs[2]
            ex.launch[OP_AMP_AF_VEC](a, _N)
    ex.sync()
    var got = List[Float32](length=5 * _N, fill=Float32(0.0))
    for k in range(5):  # small-loop(five buffers)
        ex.download(_at(got) + k * _N, bufs[k], _N)
    ex.sync()
    return got^


def test_gated_steps_equal_the_host_and_move() raises:
    var start = List[Float32]()
    for k in range(5):  # small-loop(five buffers)
        start.extend(_words(k + 1, Float32(0.01), k == 2 or k == 3))
    var wrong = String("")
    for which in range(_CASES):  # small-loop(the gated kernels)
        for s in range(2):  # small-loop(taken, skipped)
            var skip = s == 1
            var dev = DeviceExec()
            var d = _run(dev, which, skip)
            var host = HostExec()
            var h = _run(host, which, skip)
            var moved = 0
            var differs = 0
            for i in range(5 * _N):  # small-loop(1500 words)
                if bitcast[DType.uint32](d[i]) != bitcast[DType.uint32](h[i]):
                    differs += 1
                if bitcast[DType.uint32](d[i]) != bitcast[DType.uint32](start[i]):
                    moved += 1
            # Adafactor's alpha is not gated: it writes the step's scratch only
            if differs != 0 or (moved == 0) != (skip and which != 11):
                wrong += "\n  case " + String(which) + (" skipped" if skip else " taken") + ": " + String(differs)
                wrong += " words differ from the host, " + String(moved) + " moved"
    require(wrong.byte_length() == 0, "gated steps on the device:" + wrong)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
