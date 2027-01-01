# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The losses Sequential.compile gained in lane p090n-optim (2026-12-01; autograd/nn_losses2.mojo through
autograd/loss_ops.mojo): BCELoss, PoissonNLLLoss (log_input and the rate form, each with and without full),
SoftMarginLoss and HingeEmbeddingLoss (margin 0.5), and MultiLabelSoftMarginLoss's body (bce_with_logits with
pos_weight 1).

- Terms: each kind's per-element loss (its own kernel, OP_LS_KIND_FWD + kind) against a float64 formula written here from torch's
  definitions, 1e-5 relative (+1e-6 absolute).
- Gradients: each kind's gradient with respect to the prediction (OP_LS_KIND_DP + kind, upstream 1) against
  the central difference of the float64 formula (step 1e-4), 2e-3 relative (+1e-4 absolute); points are kept
  off the hinge's and the BCE clamp's kinks.
Columns: the CPU column runs the kinds on HostExec across host cores; the device column runs the same launches on DeviceExec and
requires the host column's words.
"""
from std.math import exp, log, log1p
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args
from autograd.loss_ops import LS_BCE_LOGITS
from autograd.loss_launch import ls_launch_terms, ls_launch_vjp
from autograd.nn_losses2 import (
    LS_BCE, LS_HINGE_EMBEDDING, LS_POISSON, LS_POISSON_FULL, LS_POISSON_LOG, LS_POISSON_LOG_FULL, LS_SOFT_MARGIN,
)
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from core.host_parallel import host_parallelize

comptime _N = 24


def _fail(message: String) raises:
    print("FAIL NN_LOSSES3", message)
    raise Error(message)


def _close(what: String, got: Float64, want: Float64, rel: Float64, absol: Float64) raises:
    if not (got == got) or abs(got - want) > rel * abs(want) + absol:
        _fail(what + ": got " + String(got) + " want " + String(want))


def _kinds() -> List[Int]:
    return [LS_BCE, LS_POISSON_LOG, LS_POISSON, LS_POISSON_LOG_FULL, LS_POISSON_FULL, LS_SOFT_MARGIN,
            LS_HINGE_EMBEDDING, LS_BCE_LOGITS]


def _delta(kind: Int) -> Float32:
    if kind >= LS_POISSON_LOG and kind <= LS_POISSON_FULL:
        return Float32(1e-8)  # lane w1369: PoissonNLLLoss's eps, the kinds' scalar
    return Float32(0.5) if kind == LS_HINGE_EMBEDDING else Float32(1.0)


def _point(kind: Int, i: Int) -> Tuple[Float64, Float64]:
    """(prediction, target) i of the kind's fixture, in its domain and off its kinks."""
    var u = Float64((i * 5) % _N) / Float64(_N)  # [0, 1)
    var s = 1.0 if (i % 3) != 0 else -1.0
    if kind == LS_BCE:
        return (0.05 + 0.9 * u, Float64((i * 7) % 5) / 4.0)
    if kind == LS_POISSON or kind == LS_POISSON_FULL:
        return (0.2 + 2.0 * u, Float64(i % 5))
    if kind == LS_POISSON_LOG or kind == LS_POISSON_LOG_FULL:
        return (-1.0 + 2.0 * u, Float64(i % 5))
    if kind == LS_BCE_LOGITS:
        return (-2.0 + 4.0 * u, Float64(i % 2))
    var p = -1.5 + 3.0 * u
    if kind == LS_HINGE_EMBEDDING and abs(0.5 - p) < 0.05:
        p += 0.1
    return (p, s)


def _stirling(y: Float64) -> Float64:
    if y <= 1.0:
        return 0.0
    return y * log(y) - y + 0.5 * log(2.0 * 3.141592653589793 * y)


def _ref(kind: Int, p: Float64, y: Float64) -> Float64:
    """torch's definitions in float64."""
    if kind == LS_BCE:
        return -(y * max(log(p), -100.0) + (1.0 - y) * max(log1p(-p), -100.0))
    if kind == LS_POISSON_LOG:
        return exp(p) - y * p
    if kind == LS_POISSON_LOG_FULL:
        return exp(p) - y * p + _stirling(y)
    if kind == LS_POISSON:
        return p - y * log(p + 1e-8)
    if kind == LS_POISSON_FULL:
        return p - y * log(p + 1e-8) + _stirling(y)
    if kind == LS_SOFT_MARGIN:
        return log1p(exp(-y * p))
    if kind == LS_BCE_LOGITS:
        return max(p, 0.0) - p * y + log1p(exp(-abs(p)))
    # hinge embedding, margin 0.5, labels 1 and -1
    return p if y == 1.0 else max(0.0, 0.5 - p)


def run_kind[E: Exec](mut ex: E, kind: Int) raises -> List[Float32]:
    """The kind's terms and prediction gradients on its fixture, checked; returns them as words."""
    var pv = List[Float32](length=_N, fill=Float32(0))
    var yv = List[Float32](length=_N, fill=Float32(0))
    var ones = List[Float32](length=_N, fill=Float32(1))
    for i in range(_N):  # small-loop(fixture)
        var pt = _point(kind, i)
        pv[i] = Float32(pt[0])
        yv[i] = Float32(pt[1])
    var P = ex.alloc(_N)
    var Y = ex.alloc(_N)
    var G = ex.alloc(_N)
    var T = ex.alloc(_N)
    var D = ex.alloc(_N)
    ex.upload(P, FP(unsafe_from_address=Int(pv.unsafe_ptr())), _N)
    ex.upload(Y, FP(unsafe_from_address=Int(yv.unsafe_ptr())), _N)
    ex.upload(G, FP(unsafe_from_address=Int(ones.unsafe_ptr())), _N)
    var a = Args()
    a.p0 = P
    a.p1 = Y
    a.p2 = T
    a.i0 = kind
    a.f0 = _delta(kind)
    ls_launch_terms(ex, kind, a, _N)
    var b = Args()
    b.p0 = P
    b.p1 = Y
    b.p2 = G
    b.p3 = D
    b.i0 = kind
    b.i8 = 0
    b.f0 = _delta(kind)
    ls_launch_vjp(ex, kind, 0, b, _N)
    var words = List[Float32](length=2 * _N, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())), T, _N)
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())) + _N, D, _N)
    ex.sync()
    ex.free(P)
    ex.free(Y)
    ex.free(G)
    ex.free(T)
    ex.free(D)
    for i in range(_N):  # small-loop(compared words)
        var p = Float64(pv[i])
        var y = Float64(yv[i])
        var what = "kind " + String(kind) + " element " + String(i)
        _close(what + " term", Float64(words[i]), _ref(kind, p, y), 1e-5, 1e-6)
        var h = 1e-4
        var fd = (_ref(kind, p + h, y) - _ref(kind, p - h, y)) / (2.0 * h)
        _close(what + " gradient", Float64(words[_N + i]), fd, 2e-3, 1e-4)
    _ = pv^
    _ = yv^
    _ = ones^
    return words^


def test_nn_losses3_terms_and_gradients() raises:
    var kinds = _kinds()
    var n = len(kinds)
    var failed = List[Int](length=n, fill=0)
    var host_words = List[List[Float32]](length=n, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    var kp = kinds.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp, imm kp}:
        try:
            var host = HostExec()
            wp[unit] = run_kind(host, kp[unit])
        except error:
            print("FAIL NN_LOSSES3 kind", kp[unit], error)
            fp[unit] = 1
    host_parallelize(task, n)
    for u in range(n):  # small-loop(failure flags)
        if failed[u] != 0:
            _fail("kind " + String(kinds[u]) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for k in range(n):  # driver-loop: over the loss kinds on the one device
            var dev = DeviceExec()
            var dw = run_kind(dev, kinds[k])
            for i in range(len(dw)):  # small-loop(compared words)
                if bitcast[DType.uint32](host_words[k][i]) != bitcast[DType.uint32](dw[i]):
                    _fail("kind " + String(kinds[k]) + " word " + String(i) + " differs between the columns")
    _ = failed^
    _ = host_words^
    _ = kinds^
    print("PASS NN_LOSSES3", n, "kinds")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
