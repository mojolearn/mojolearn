# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential.compile(ignore_index=...) and loss="multi_margin" (lane p090n-loss2, 2026-12-01;
autograd/nn_losses3.mojo, autograd/nn_losses3_ops.mojo).

- The label remap (OP_NNL3_IGNORE_REMAP): the ignored class becomes -1, the classes above it move down one,
  exactly.
- The ignored class's search over sorted labels of several dtypes (int64, float32, int32 and uint8, whose byte 156
  is never -100) and its drop: the classes after it move down one item and the codes are remapped.
- The masked cross_entropy ('mean' over the kept rows) and nll ('sum') against float64 formulas written here from
  torch's definitions: value 1e-5 relative, every logit's gradient 1e-5 absolute; an ignored row's gradient is
  exactly zero.
- MultiMarginLoss with p = 1 and p = 2 (margin 0.5, 'mean' and 'sum') against its float64 formula, value and
  gradient (points off the hinge's kink).
Columns: the CPU column runs every case on HostExec; the device column runs the same calls on DeviceExec and
requires the host column's words.
"""
from std.math import exp, log
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args, dummy_ptr
from autograd.tape import Tape, Tensor
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM
from autograd.model_blocks import ModelRules
from autograd.nn_losses3_ops import OP_NNL3_IGNORE_REMAP
from autograd.nn_losses3 import nn_ignore_class, nn_ignore_class_drop, nn_masked_class_loss, nn_multi_margin_loss
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _B = 4
comptime _C = 3


def _fail(message: String) raises:
    print("FAIL NN_LOSSES_IGNORE", message)
    raise Error(message)


def _close(what: String, got: Float64, want: Float64, rel: Float64, absol: Float64) raises:
    if not (got == got) or abs(got - want) > rel * abs(want) + absol:
        _fail(what + ": got " + String(got) + " want " + String(want))


def _code_words(codes: List[Int]) -> List[Float32]:
    var w = List[Float32](length=len(codes), fill=Float32(0))
    for i in range(len(codes)):  # small-loop(fixture codes)
        w[i] = bitcast[DType.float32](Int32(codes[i]))
    return w^


def run_remap[E: Exec](mut ex: E) raises -> List[Float32]:
    """Codes [0, 1, 2, 3, 2, 4] with class 2 ignored: [0, 1, -1, 2, -1, 3]."""
    var codes: List[Int] = [0, 1, 2, 3, 2, 4]
    var want: List[Int] = [0, 1, -1, 2, -1, 3]
    var n = len(codes)
    var host = _code_words(codes)
    var dev = ex.alloc(n)
    ex.upload(dev, FP(unsafe_from_address=Int(host.unsafe_ptr())), n)
    var a = Args()
    a.p0 = dev
    a.i0 = 2
    ex.launch[OP_NNL3_IGNORE_REMAP](a, n)
    var got = List[Float32](length=n, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(got.unsafe_ptr())), dev, n)
    ex.sync()
    ex.free(dev)
    for i in range(n):  # small-loop(compared codes)
        if Int(bitcast[DType.int32](got[i])) != want[i]:
            _fail("remap code " + String(i) + ": got " + String(Int(bitcast[DType.int32](got[i]))))
    _ = host^
    return got^


def _bytes_of_i64(values: List[Int]) -> List[UInt8]:
    var b = List[UInt8](length=8 * len(values), fill=UInt8(0))
    for i in range(len(values)):  # small-loop(fixture labels)
        var u = bitcast[DType.uint64](Int64(values[i]))
        for j in range(8):  # small-loop(bytes of one label)
            b[8 * i + j] = UInt8((u >> UInt64(8 * j)) & UInt64(0xFF))
    return b^


def test_ignore_class_search_and_drop() raises:
    var labels: List[Int] = [-100, 0, 3]
    var i64 = _bytes_of_i64(labels)
    var at = Int(i64.unsafe_ptr())
    if nn_ignore_class(at, 3, CAST_KIND_SIGNED, 8, -100) != 0:
        _fail("int64 -100 is class 0")
    if nn_ignore_class(at, 3, CAST_KIND_SIGNED, 8, 3) != 2:
        _fail("int64 3 is class 2")
    if nn_ignore_class(at, 3, CAST_KIND_SIGNED, 8, 5) != -1:
        _fail("int64 5 is no class")
    var f32 = List[Float32](length=2, fill=Float32(0))
    f32[0] = Float32(-100.0)
    f32[1] = Float32(0.5)
    if nn_ignore_class(Int(f32.unsafe_ptr()), 2, CAST_KIND_FLOAT, 4, -100) != 0:
        _fail("float32 -100.0 is class 0")
    var u8 = List[UInt8](length=2, fill=UInt8(0))
    u8[1] = UInt8(156)  # the byte of -100, never the value -100
    if nn_ignore_class(Int(u8.unsafe_ptr()), 2, CAST_KIND_UNSIGNED, 1, -100) != -1:
        _fail("uint8 156 is not -100")
    # the drop: int32 classes [-100, 1, 2], codes [1, 0, 2, 0] -> classes [1, 2], codes [0, -1, 1, -1]
    var i32 = List[Int32](length=3, fill=Int32(0))
    i32[0] = Int32(-100)
    i32[1] = Int32(1)
    i32[2] = Int32(2)
    var host = HostExec()
    var sorted_codes: List[Int] = [1, 0, 2, 0]
    var codes = _code_words(sorted_codes)
    var dev = host.alloc(4)
    host.upload(dev, FP(unsafe_from_address=Int(codes.unsafe_ptr())), 4)
    var kept = nn_ignore_class_drop(host, Int(dev), 4, 3, Int(i32.unsafe_ptr()), CAST_KIND_SIGNED, 4, -100)
    var got = List[Float32](length=4, fill=Float32(0))
    host.download(FP(unsafe_from_address=Int(got.unsafe_ptr())), dev, 4)
    host.sync()
    host.free(dev)
    if kept != 2 or Int(i32[0]) != 1 or Int(i32[1]) != 2:
        _fail("drop: kept " + String(kept) + ", classes " + String(Int(i32[0])) + ", " + String(Int(i32[1])))
    var want: List[Int] = [0, -1, 1, -1]
    for i in range(4):  # small-loop(compared codes)
        if Int(bitcast[DType.int32](got[i])) != want[i]:
            _fail("drop code " + String(i))
    _ = i64^
    _ = f32^
    _ = u8^
    _ = codes^
    print("PASS NN_LOSSES_IGNORE search and drop")


def _logits() -> List[Float32]:
    var z = List[Float32](length=_B * _C, fill=Float32(0))
    for i in range(_B * _C):  # small-loop(fixture)
        z[i] = Float32(Float64((i * 7) % 11) / 5.0 - 1.0)
    return z^


def _targets() -> List[Int]:
    """Row 2 is ignored (-1: an all-zero one-hot row)."""
    return [1, 0, -1, 2]


def _one_hot(t: List[Int]) -> List[Float32]:
    var y = List[Float32](length=_B * _C, fill=Float32(0))
    for r in range(_B):  # small-loop(fixture rows)
        if t[r] >= 0:
            y[r * _C + t[r]] = Float32(1)
    return y^


def _tape_case[E: Exec](mut ex: E, which: Int, reduction: Int, p: Int) raises -> List[Float32]:
    """[the loss, the logits' gradient] of one call: which 0 masked cross_entropy, 1 masked nll, 2 multi_margin
    (margin 0.5, every row a class)."""
    var tape = Tape()
    var t = _targets()
    if which == 2:
        t[2] = 1
    var zt = tape.tensor(ex, _logits(), _B, _C, True)
    var yt = tape.tensor(ex, _one_hot(t), _B, _C, False)
    var loss: Tensor
    if which == 2:
        loss = nn_multi_margin_loss(tape, ex, zt, yt, Float32(0.5), p, reduction)
    elif which == 0:
        # lane w600a (merging w601a): the masked cross_entropy of a compiled fit is the one class-code body,
        # Tape.cross_entropy_classes, on the (rows, 1) codes with the ignored row's code -1 (autograd/model.mojo
        # model_loss); nn_masked_class_loss is nll's
        var codes = List[Float32](capacity=_B)
        for r in range(_B):  # small-loop(fixture rows)
            codes.append(Float32(t[r]))
        var ct = tape.tensor(ex, codes, _B, 1, False)
        loss = tape.cross_entropy_classes(ex, zt, ct, 1 if reduction == REDUCTION_SUM else 0, True, -1, False,
                                          dummy_ptr(), 0)
    else:
        loss = nn_masked_class_loss(tape, ex, True, reduction, zt, yt)
    tape.backward_scalar_with_rules(ex, loss, ModelRules())
    var words = tape.values(ex, loss)
    var g = tape.gradients(ex, zt)
    tape.release(ex)
    for i in range(len(g)):  # small-loop(gradient words)
        words.append(g[i])
    return words^


def _check_case(words: List[Float32], which: Int, reduction: Int, p: Int) raises:
    var z = _logits()
    var t = _targets()
    if which == 2:
        t[2] = 1
    var want = 0.0
    var grad = List[Float64](length=_B * _C, fill=0.0)
    var kept = 0
    for r in range(_B):  # small-loop(fixture rows)
        if t[r] < 0:
            continue
        kept += 1
        var base = r * _C
        if which == 2:
            for i in range(_C):  # small-loop(classes)
                if i == t[r]:
                    continue
                var h = 0.5 - Float64(z[base + t[r]]) + Float64(z[base + i])
                if h > 0.0:
                    want += h if p == 1 else h * h
                    var d = 1.0 if p == 1 else 2.0 * h
                    grad[base + i] += d / Float64(_C)
                    grad[base + t[r]] -= d / Float64(_C)
            continue
        var m = Float64(z[base])
        for i in range(_C):  # small-loop(classes)
            m = max(m, Float64(z[base + i]))
        var s = 0.0
        for i in range(_C):  # small-loop(classes)
            s += exp(Float64(z[base + i]) - m)
        for i in range(_C):  # small-loop(classes)
            var oh = 1.0 if i == t[r] else 0.0
            if which == 0:
                grad[base + i] += exp(Float64(z[base + i]) - m) / s - oh
            else:
                grad[base + i] -= oh
        want += (m + log(s) - Float64(z[base + t[r]])) if which == 0 else -Float64(z[base + t[r]])
    var scale = 1.0
    if reduction == REDUCTION_MEAN:
        scale = 1.0 / Float64(kept if which != 2 else _B)
    if which == 2:
        want /= Float64(_C)
    var what = "case " + String(which) + " reduction " + String(reduction) + " p " + String(p)
    _close(what + " loss", Float64(words[0]), want * scale, 1e-5, 1e-6)
    for i in range(_B * _C):  # small-loop(gradient words)
        _close(what + " gradient " + String(i), Float64(words[1 + i]), grad[i] * scale, 0.0, 1e-5)
        if which != 2 and t[i // _C] < 0 and words[1 + i] != Float32(0):
            _fail(what + ": an ignored row's gradient is not zero")


def test_masked_and_multi_margin() raises:
    # the cases: (which, reduction, p)
    var which: List[Int] = [0, 1, 2, 2]
    var reduction: List[Int] = [REDUCTION_MEAN, REDUCTION_SUM, REDUCTION_MEAN, REDUCTION_SUM]
    var power: List[Int] = [1, 1, 1, 2]
    var n = len(which)
    var host_words = List[List[Float32]]()
    var host = HostExec()
    host_words.append(run_remap(host))
    for k in range(n):  # small-loop(four cases)
        var w = _tape_case(host, which[k], reduction[k], power[k])
        _check_case(w, which[k], reduction[k], power[k])
        host_words.append(w^)
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        var device_words = List[List[Float32]]()
        device_words.append(run_remap(dev))
        for k in range(n):  # small-loop(four cases)
            device_words.append(_tape_case(dev, which[k], reduction[k], power[k]))
        for k in range(len(host_words)):  # small-loop(cases)
            for i in range(len(host_words[k])):  # small-loop(compared words)
                if bitcast[DType.uint32](host_words[k][i]) != bitcast[DType.uint32](device_words[k][i]):
                    _fail("case " + String(k) + " word " + String(i) + " differs between the columns")
    print("PASS NN_LOSSES_IGNORE", n, "loss cases")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
