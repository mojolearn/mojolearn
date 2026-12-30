# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An activation that keeps a word of its forward for its backward writes the words of the one that computes it again
(lane w1194; autograd/kept_ops.mojo, an experiment behind -D MOJOLEARN_NEURAL_FAST_KEEP_INTERMEDIATE=1, default off).

The check holds in a build with the define and in one without it:

  kernels, either build   silu, the tanh gelu and mish launched both ways on the same inputs: the value and the gradient
                          of the keeping launches are the other launches' words, bit for bit, on the host column and on
                          the device, and the device's words (the kept ones too) are the host column's
  by hand, at x = 0       silu: value 0, kept 1 + exp(0) = 2, gradient 1/2; tanh gelu: 0, tanh(0) = 0, 1/2; mish: 0,
                          tanh(log 2) = (4 - 1) / (4 + 1) = 0.6 kept, gradient 0.6
  the tape, either build  the gradient of a recorded activation is those same words; a node a gradient flows through has
                          its kept words exactly in a build with the define, and one of a constant never has

The inputs: a number of each sign, a subnormal of each sign, both zeros, and values where exp, tanh and the logistic
function saturate or overflow (40, -40, 100, -100). The fault arm: autograd/sabotage/w1194_silu_keeps_its_value.patch.
"""
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args
from autograd.tape import Tape
from autograd.import_api import imp_unary
from autograd.import_ops import OP_IMP_UNARY_FWD, OP_IMP_UNARY_VJP, IMP_SILU, IMP_GELU_TANH, IMP_MISH
from autograd.import_rules import ImportRules
from autograd.kept_ops import KEEP_INTERMEDIATE, kept_kind, launch_kept_fwd, launch_kept_vjp
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, check_cases, check_cases_serial, require

comptime _KINDS = 3
comptime _N = 12
comptime _ZERO_AT = 3  # where x is +0 and the upstream is 1


def _kind(unit: Int) -> Int:
    if unit == 0:
        return IMP_SILU
    if unit == 1:
        return IMP_GELU_TANH
    return IMP_MISH


def _name(unit: Int) -> String:
    if unit == 0:
        return "silu"
    if unit == 1:
        return "tanh gelu"
    return "mish"


def _inputs() -> List[Float32]:
    var x: List[Float32] = [2.5, -0.7, 0.3, 0.0, -1.75, 1.4142135, 40.0, -40.0, 100.0, -100.0, 1.0, 1.0]
    x[4] = bitcast[DType.float32](UInt32(0x80000000))  # the negative zero
    x[10] = bitcast[DType.float32](UInt32(0x00012345))  # a subnormal of each sign
    x[11] = bitcast[DType.float32](UInt32(0x80012345))
    return x^


def _upstream() -> List[Float32]:
    var g: List[Float32] = [1.5, -2.0, 0.75, 1.0, 3.0, 1.0, 0.5, -0.25, 2.0, 1.25, -1.0, 7.0]
    return g^


def _same(what: String, a: List[Float32], b: List[Float32], first: Int, second: Int, count: Int) raises:
    for i in range(count):  # small-loop(compared words)
        var u = a[first + i]
        var v = b[second + i]
        require(bitcast[DType.uint32](u) == bitcast[DType.uint32](v),
                what + ": word " + String(i) + " differs (" + String(u) + " against " + String(v) + ")")


def _down[E: Exec](mut ex: E, p: FP) raises -> List[Float32]:
    var words = List[Float32](length=_N, fill=Float32(-7.5))
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())), p, _N)
    ex.sync()
    return words^


def run_kinds[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    """[value | kept word | gradient] of activation `unit` by the keeping launches, held to the launches that keep
    nothing and to the tape's gradient."""
    var kind = _kind(unit)
    var name = _name(unit)
    require(kept_kind(kind), name + ": not a kind that keeps a word")
    var xv = _inputs()
    var gv = _upstream()
    var X = ex.alloc(_N)
    var G = ex.alloc(_N)
    var Y = ex.alloc(_N)
    var D = ex.alloc(_N)
    var KY = ex.alloc(_N)
    var KW = ex.alloc(_N)
    var KD = ex.alloc(_N)
    ex.upload(X, FP(unsafe_from_address=Int(xv.unsafe_ptr())), _N)
    ex.upload(G, FP(unsafe_from_address=Int(gv.unsafe_ptr())), _N)
    # the launches that keep nothing
    var a = Args()
    a.p0 = X
    a.p1 = Y
    a.i1 = kind
    ex.launch[OP_IMP_UNARY_FWD](a, _N)
    var b = Args()
    b.p0 = X
    b.p1 = Y
    b.p2 = G
    b.p3 = D
    b.i1 = kind
    ex.launch[OP_IMP_UNARY_VJP](b, _N)
    # the launches that keep a word and read it
    a.p1 = KY
    a.p2 = KW
    launch_kept_fwd(ex, a, kind, _N)
    b.p1 = KW
    b.p3 = KD
    launch_kept_vjp(ex, b, kind, _N)
    var y = _down(ex, Y)
    var d = _down(ex, D)
    var ky = _down(ex, KY)
    var kw = _down(ex, KW)
    var kd = _down(ex, KD)
    _same(name + ", the value beside a kept word", ky, y, 0, 0, _N)
    _same(name + ", the gradient from the kept word", kd, d, 0, 0, _N)
    # by hand at x = 0, upstream 1
    var want_kept = Float32(2.0) if unit == 0 else (Float32(0.0) if unit == 1 else Float32(0.6))
    var want_slope = Float32(0.6) if unit == 2 else Float32(0.5)
    require(ky[_ZERO_AT] == Float32(0), name + ": the value at 0")
    require(abs(kw[_ZERO_AT] - want_kept) <= Float32(3e-7), name + ": the kept word at 0 is " + String(kw[_ZERO_AT]))
    require(abs(kd[_ZERO_AT] - want_slope) <= Float32(3e-7), name + ": the gradient at 0 is " + String(kd[_ZERO_AT]))
    # the tape: the same gradient, by whichever pair of launches this build records
    var tape = Tape()
    var x = tape.tensor(ex, xv, 1, _N, True)
    var z = imp_unary(tape, ex, x, kind)
    var constant = tape.tensor(ex, xv, 1, _N, False)
    var free = imp_unary(tape, ex, constant, kind)
    require(tape._nodes[z._index].saved.i2 == (1 if KEEP_INTERMEDIATE else 0), name + ": what the node says it kept")
    require(tape._nodes[free._index].saved.i2 == 0, name + ": a value no gradient flows through kept a word")
    tape.backward_with_rules(ex, z, tape.tensor(ex, gv, 1, _N, False), ImportRules())
    var tv = tape.values(ex, z)
    var td = tape.gradients(ex, x)
    _same(name + ", the tape's value", tv, y, 0, 0, _N)
    _same(name + ", the tape's gradient", td, d, 0, 0, _N)
    tape.release(ex)
    var words = List[Float32](capacity=3 * _N)
    for i in range(_N):  # small-loop(fixture)
        words.append(ky[i])
    for i in range(_N):  # small-loop(fixture)
        words.append(kw[i])
    for i in range(_N):  # small-loop(fixture)
        words.append(kd[i])
    _ = xv^
    _ = gv^
    return words^


# The host column: each activation on its own host executor, across host cores. The device column is serial by nature
# (one context and its pool) and is held to the host column's words.
def test_kept_activations() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(unit: Int) raises:
            var host = HostExec()
            _ = run_kinds(host, unit)
        check_cases("kept_activations", _KINDS, host_case)
    else:
        def device_case(unit: Int) raises:
            var host = HostExec()
            var hw = run_kinds(host, unit)
            var dev = DeviceExec()
            var dw = run_kinds(dev, unit)
            _same(_name(unit) + ", device against host", dw, hw, 0, 0, 3 * _N)
        check_cases_serial("kept_activations", _KINDS, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
