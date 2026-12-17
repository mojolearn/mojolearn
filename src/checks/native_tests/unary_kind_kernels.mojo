# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Every formula of the kernels that still pick their formula by a run-time code, launched once each: the tape's
unary op (autograd/ops.mojo OP_AG_UNARY_FWD / OP_AG_UNARY_VJP, the code in a.i0: 7 formulas each way, RELU,
SIGMOID, TANH, EXP, LOG, SQRT, SCALE), the import family's unary op (autograd/import_ops.mojo OP_IMP_UNARY_FWD /
OP_IMP_UNARY_VJP, imp_unary_value / imp_unary_vjp_value, the code in a.i1: 31 kinds, IMP_ERF .. IMP_THRESHOLD)
and the metric terms (autograd/loss_ops.mojo OP_LS_METRIC_TERM, op_ls_metric_term, the code in a.i0: 6 kinds,
MT_EQUAL .. MT_CENTERED; the argmax rows on the device's cooperative route, 40 columns).

Why: Apple's shader compiler did not finish the elementwise loss kernel that switched over its formulas by a
run-time kind (docs/MODULAR_ASKS.md); these three switch the same way and build on Apple today, so a new formula
added to any of them is a known risk. Each formula is launched here on the device column, so a kernel that does
not build or does not return is seen as this check failing or hanging, and the device's words must be the host
column's, bit for bit, for every formula and both directions.

Fixture: 256 elements (whole vec4 groups), inputs in [-2, 2] without 0, or in (0.05, 2.05) for the formulas whose
domain is positive (LOG, SQRT, RECIPROCAL, POW_SCALAR), upstream 1 .. 2; each kind's parameters torch's usual
ones. The metric terms: 16 rows of 40 columns. No planted fault: this check adds no behaviour; it launches the
existing formulas, whose values the families' own checks own. The host column runs the units across host cores;
the device column is serial by nature (one context).
"""
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args
from autograd.ops import OP_AG_UNARY_FWD, OP_AG_UNARY_VJP, RELU, SIGMOID, TANH, EXP, LOG, SQRT, SCALE
from autograd.import_ops import (
    OP_IMP_UNARY_FWD, OP_IMP_UNARY_VJP, IMP_UNARY_LAST, IMP_LEAKY_RELU, IMP_ELU, IMP_HARD_SIGMOID, IMP_HARD_SWISH,
    IMP_CLIP, IMP_RECIPROCAL, IMP_POW_SCALAR, IMP_HARDTANH, IMP_CELU, IMP_HARDSHRINK, IMP_SOFTSHRINK, IMP_THRESHOLD,
)
from autograd.loss_ops import (
    OP_LS_METRIC_TERM, MT_EQUAL, MT_ARGMAX_EQUAL, MT_LOG_LOSS, MT_SQUARED, MT_ABSOLUTE, MT_CENTERED,
)
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.host_parallel import host_parallelize

comptime _N = 256
comptime _ROWS = 16
comptime _COLS = 40
comptime _AG_KINDS = 7
comptime _IMP_KINDS = IMP_UNARY_LAST
comptime _MT_KINDS = 6
comptime _UNITS = _AG_KINDS + _IMP_KINDS + _MT_KINDS


def _ag_kind(u: Int) -> Int:
    var kinds: List[Int] = [RELU, SIGMOID, TANH, EXP, LOG, SQRT, SCALE]
    return kinds[u]


def _positive(family: Int, kind: Int) -> Bool:
    """The formulas whose domain is positive take inputs in (0.05, 2.05)."""
    if family == 0:
        return kind == LOG or kind == SQRT
    return kind == IMP_RECIPROCAL or kind == IMP_POW_SCALAR


def _params(kind: Int) -> Tuple[Float32, Float32]:
    """The import family's kind parameters (f0, f1): torch's usual ones."""
    if kind == IMP_LEAKY_RELU:
        return (Float32(0.01), Float32(0))
    if kind == IMP_ELU or kind == IMP_CELU:
        return (Float32(1), Float32(0))
    if kind == IMP_HARD_SIGMOID or kind == IMP_HARD_SWISH:
        return (Float32(1.0 / 6.0), Float32(0.5))
    if kind == IMP_CLIP or kind == IMP_HARDTANH:
        return (Float32(-1), Float32(1))
    if kind == IMP_POW_SCALAR:
        return (Float32(2), Float32(0))
    if kind == IMP_HARDSHRINK or kind == IMP_SOFTSHRINK:
        return (Float32(0.5), Float32(0))
    if kind == IMP_THRESHOLD:
        return (Float32(0.1), Float32(20))
    return (Float32(0), Float32(0))


def _inputs(positive: Bool) -> List[Float32]:
    var x = List[Float32](length=_N, fill=Float32(0))
    for i in range(_N):  # small-loop(fixture)
        var k = (i * 7) % _N
        if positive:
            x[i] = Float32(0.05) + Float32(2.0) * Float32(k) / Float32(_N)
        else:
            x[i] = Float32(-2.0) + Float32(4.0) * (Float32(k) + Float32(0.5)) / Float32(_N)
    return x^


def _unary_unit[E: Exec](mut ex: E, family: Int, kind: Int) raises -> List[Float32]:
    """[forward N | VJP N] of one unary formula (family 0 the tape's, 1 the import family's)."""
    var xv = _inputs(_positive(family, kind))
    var gv = List[Float32](length=_N, fill=Float32(0))
    for i in range(_N):  # small-loop(fixture)
        gv[i] = Float32(1.0) + Float32(i % 5) * Float32(0.25)
    var X = ex.alloc(_N)
    var Y = ex.alloc(_N)
    var G = ex.alloc(_N)
    var D = ex.alloc(_N)
    ex.upload(X, FP(unsafe_from_address=Int(xv.unsafe_ptr())), _N)
    ex.upload(G, FP(unsafe_from_address=Int(gv.unsafe_ptr())), _N)
    var a = Args()
    a.p0 = X
    a.p1 = Y
    var b = Args()
    b.p0 = X
    b.p1 = Y
    b.p2 = G
    b.p3 = D
    if family == 0:
        a.i0 = kind
        a.f0 = Float32(0.5)  # SCALE's factor
        b.i0 = kind
        b.f0 = Float32(0.5)
        ex.launch[OP_AG_UNARY_FWD](a, _N)
        ex.launch[OP_AG_UNARY_VJP](b, _N)
    else:
        var p = _params(kind)
        a.i1 = kind
        a.f0 = p[0]
        a.f1 = p[1]
        b.i1 = kind
        b.f0 = p[0]
        b.f1 = p[1]
        ex.launch[OP_IMP_UNARY_FWD](a, _N)
        ex.launch[OP_IMP_UNARY_VJP](b, _N)
    var words = List[Float32](length=2 * _N, fill=Float32(0))
    var w = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    ex.download(w, Y, _N)
    ex.download(w + _N, D, _N)
    ex.sync()
    ex.free(X)
    ex.free(Y)
    ex.free(G)
    ex.free(D)
    _ = xv^
    _ = gv^
    return words^


def _metric_unit[E: Exec](mut ex: E, kind: Int) raises -> List[Float32]:
    """The terms of metric kind `kind`: one a row (MT_ARGMAX_EQUAL, MT_LOG_LOSS over 16 x 40) or one an element."""
    var n = _ROWS * _COLS
    var row_kind = kind == MT_ARGMAX_EQUAL or kind == MT_LOG_LOSS
    var threads = _ROWS if row_kind else n
    var p0 = List[Float32](length=n, fill=Float32(0))
    var p1 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        var k = (i * 13) % n
        if row_kind:
            p0[i] = Float32((i * 3) % _COLS)  # a class code a row (the first _ROWS words are read)
            p1[i] = Float32(0.02) + Float32(0.95) * Float32(k) / Float32(n)  # scores, or probabilities in (0, 1)
        elif kind == MT_EQUAL:
            p0[i] = Float32(i % 3)
            p1[i] = Float32((i * 5) % 3)
        else:
            p0[i] = Float32(-2.0) + Float32(4.0) * Float32(k) / Float32(n)
            p1[i] = Float32(1.0) - Float32(3.0) * Float32((i * 11) % n) / Float32(n)
    var A = ex.alloc(n)
    var B = ex.alloc(n)
    var T = ex.alloc(n)
    ex.upload(A, FP(unsafe_from_address=Int(p0.unsafe_ptr())), n)
    ex.upload(B, FP(unsafe_from_address=Int(p1.unsafe_ptr())), n)
    var a = Args()
    a.p0 = A
    a.p1 = B
    a.p2 = T
    a.i0 = kind
    a.i1 = _COLS
    ex.launch[OP_LS_METRIC_TERM](a, threads)
    var words = List[Float32](length=threads, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())), T, threads)
    ex.sync()
    ex.free(A)
    ex.free(B)
    ex.free(T)
    _ = p0^
    _ = p1^
    return words^


def run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    """Unit 0 .. 6: the tape's unary formulas; 7 .. 37: the import family's kinds 1 .. 31; 38 .. 43: the metric
    kinds 1 .. 6."""
    if unit < _AG_KINDS:
        return _unary_unit(ex, 0, _ag_kind(unit))
    if unit < _AG_KINDS + _IMP_KINDS:
        return _unary_unit(ex, 1, unit - _AG_KINDS + 1)
    return _metric_unit(ex, unit - _AG_KINDS - _IMP_KINDS + 1)


def _name(unit: Int) -> String:
    if unit < _AG_KINDS:
        return "tape unary kind " + String(_ag_kind(unit))
    if unit < _AG_KINDS + _IMP_KINDS:
        return "import unary kind " + String(unit - _AG_KINDS + 1)
    return "metric kind " + String(unit - _AG_KINDS - _IMP_KINDS + 1)


def _same(what: String, a: List[Float32], b: List[Float32]) raises:
    require(len(a) == len(b), what + ": word counts differ")
    for i in range(len(a)):  # small-loop(compared words)
        require(bitcast[DType.uint32](a[i]) == bitcast[DType.uint32](b[i]),
                what + ": word " + String(i) + " differs (" + String(a[i]) + " against " + String(b[i]) + ")")


def test_unary_kind_kernels() raises:
    comptime assert MT_CENTERED - MT_EQUAL + 1 == _MT_KINDS, "a metric kind added: count it here"
    var failed = List[Int](length=_UNITS, fill=0)
    var host_words = List[List[Float32]](length=_UNITS, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp}:
        try:
            var host = HostExec()
            wp[unit] = run_unit(host, unit)
        except error:
            print("FAIL UNARY_KIND_KERNELS unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(failure flags)
        require(failed[u] == 0, _name(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for u in range(_UNITS):  # driver-loop: over the formulas on the one device
            var dev = DeviceExec()
            var dw = run_unit(dev, u)
            _same(_name(u) + " device against host", dw, host_words[u])
    _ = failed^
    _ = host_words^
    print("PASS UNARY_KIND_KERNELS", _UNITS, "formulas launched (7 tape unary, 31 import unary, 6 metric)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
