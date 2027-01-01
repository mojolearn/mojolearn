# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Every elementwise loss kind's own kernels, launched (autograd/loss_launch.mojo): the terms (OP_LS_KIND_FWD +
kind), both VJPs (OP_LS_KIND_DP / _DY + kind), the loss fold's leaf (OP_AGS_LOSS_PART + kind, through
autograd/fold.mojo loss_fold) and the reduced loss's VJPs (OP_AGS_LOSS_DP / _DY + kind).

Why: Apple's shader compiler did not finish the one kernel that picked the loss formula by a run-time kind
(docs/MODULAR_ASKS.md); each kind is now its own kernel, and a kernel that cannot be built shows up here, on the
device column, as a launch that fails or does not return. The device column requires the host column's words
for every form of every kind; the CPU column checks that the fold leaf's value is the sum of the stored terms
(the same words: loss_fold folds what the terms launch stores) and that the reduced VJP is the terms' VJP times
the factor (same words: g is formed by one rounded multiply in both).

Fixture: 10 x 20 elements (more than one 64-term leaf), prediction in (0.05, 0.95), target in (0, 1), each
kind's scalar its usual default (Huber delta 1, pos_weight 1, beta 1, margin 0.5). Serial by nature on the device
(one context); the host column runs the kinds across host cores.
"""
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args
from autograd.ops import AXIS_ALL
from autograd.fold import loss_fold, fold_partials
from autograd.loss_ops import LS_MSE, LS_MAE, LS_HUBER, LS_BCE_LOGITS
from autograd.nn_losses import LS_SMOOTH_L1, LS_NLL, LS_KL_DIV
from autograd.nn_losses2 import (
    LS_BCE, LS_HINGE_EMBEDDING, LS_POISSON, LS_POISSON_FULL, LS_POISSON_LOG, LS_POISSON_LOG_FULL, LS_SOFT_MARGIN,
)
from autograd.loss_launch import ls_launch_terms, ls_launch_vjp, ls_launch_fold_part, ls_launch_fold_vjp
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.host_parallel import host_parallelize

comptime _R = 10
comptime _C = 20
comptime _N = _R * _C
comptime _FACTOR = Float32(0.125)


def _kinds() -> List[Int]:
    return [LS_MSE, LS_MAE, LS_HUBER, LS_BCE_LOGITS, LS_SMOOTH_L1, LS_NLL, LS_KL_DIV, LS_BCE, LS_POISSON_LOG,
            LS_POISSON, LS_POISSON_LOG_FULL, LS_POISSON_FULL, LS_SOFT_MARGIN, LS_HINGE_EMBEDDING]


def _delta(kind: Int) -> Float32:
    if kind >= LS_POISSON_LOG and kind <= LS_POISSON_FULL:
        return Float32(1e-8)  # lane w1369: PoissonNLLLoss's eps, the kinds' scalar
    return Float32(0.5) if kind == LS_HINGE_EMBEDDING else Float32(1.0)


def run_kind[E: Exec](mut ex: E, kind: Int) raises -> List[Float32]:
    """[terms N | dp N | dy N | fold value 1 | fold dp N | fold dy N] of `kind` on `ex`."""
    var pv = List[Float32](length=_N, fill=Float32(0))
    var yv = List[Float32](length=_N, fill=Float32(0))
    var gv = List[Float32](length=_N, fill=Float32(0))
    for i in range(_N):  # small-loop(fixture)
        pv[i] = Float32(0.05) + Float32(0.9) * Float32((i * 7) % _N) / Float32(_N)
        yv[i] = Float32((i * 13) % _N + 1) / Float32(_N + 2)
        gv[i] = Float32(1.0) + Float32(i % 5) * Float32(0.25)
    var P = ex.alloc(_N)
    var Y = ex.alloc(_N)
    var G = ex.alloc(_N)
    var T = ex.alloc(_N)
    var DP = ex.alloc(_N)
    var DY = ex.alloc(_N)
    var F = ex.alloc(1)
    var FP_ = ex.alloc(_N)
    var FY = ex.alloc(_N)
    var parts = ex.alloc(fold_partials(_R, _C, AXIS_ALL))
    ex.upload(P, FP(unsafe_from_address=Int(pv.unsafe_ptr())), _N)
    ex.upload(Y, FP(unsafe_from_address=Int(yv.unsafe_ptr())), _N)
    ex.upload(G, FP(unsafe_from_address=Int(gv.unsafe_ptr())), _N)
    var a = Args()
    a.p0 = P
    a.p1 = Y
    a.p2 = T
    a.f0 = _delta(kind)
    ls_launch_terms(ex, kind, a, _N)
    var b = Args()
    b.p0 = P
    b.p1 = Y
    b.p2 = G
    b.p3 = DP
    b.f0 = _delta(kind)
    ls_launch_vjp(ex, kind, 0, b, _N)
    b.p3 = DY
    ls_launch_vjp(ex, kind, 1, b, _N)
    loss_fold(ex, F, P, Y, _R, _C, kind, _delta(kind), _FACTOR, parts)
    var c = Args()
    c.p0 = P
    c.p1 = Y
    c.p2 = G  # the upstream word: G[0]
    c.p3 = FP_
    c.f0 = _delta(kind)
    c.f1 = _FACTOR
    ls_launch_fold_vjp(ex, kind, 0, c, _N)
    c.p3 = FY
    ls_launch_fold_vjp(ex, kind, 1, c, _N)
    var words = List[Float32](length=5 * _N + 1, fill=Float32(0))
    var w = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    ex.download(w, T, _N)
    ex.download(w + _N, DP, _N)
    ex.download(w + 2 * _N, DY, _N)
    ex.download(w + 3 * _N, F, 1)
    ex.download(w + 3 * _N + 1, FP_, _N)
    ex.download(w + 4 * _N + 1, FY, _N)
    ex.sync()
    ex.free(P)
    ex.free(Y)
    ex.free(G)
    ex.free(T)
    ex.free(DP)
    ex.free(DY)
    ex.free(F)
    ex.free(FP_)
    ex.free(FY)
    ex.free(parts)
    _ = pv^
    _ = yv^
    _ = gv^
    return words^


def _same(what: String, a: List[Float32], b: List[Float32]) raises:
    require(len(a) == len(b), what + ": word counts differ")
    for i in range(len(a)):  # small-loop(compared words)
        require(bitcast[DType.uint32](a[i]) == bitcast[DType.uint32](b[i]),
                what + ": word " + String(i) + " differs (" + String(a[i]) + " against " + String(b[i]) + ")")


def _host_relations(kind: Int, w: List[Float32]) raises:
    """The fold's value is a finite or non-finite number like the terms' total, and a stored term's VJP times the
    factor is the reduced VJP where the upstream word is G[0] = 1 (gv[0]): each a check that the per-kind codes
    took the kind's own formulas (a kernel of the wrong kind gives other words)."""
    var total = Float64(0)
    for i in range(_N):  # small-loop(compared words)
        total += Float64(w[i])
    var got = Float64(w[3 * _N])
    var want = total * Float64(_FACTOR)
    var scale = max(1.0, abs(want))
    if want == want and abs(want) < 1e30:
        require(abs(got - want) <= 1e-4 * scale, "kind " + String(kind) + ": the fold leaf's value " + String(got)
                + " is not the factor times the stored terms' total " + String(want))
    for i in range(_N):  # small-loop(compared words)
        if i % 5 == 0:
            # gv[i] = 1 there: the stored VJP is the term's derivative; the reduced VJP is it times the factor
            var d = Float64(w[_N + i]) * Float64(_FACTOR)
            var r = Float64(w[3 * _N + 1 + i])
            if d == d and abs(d) < 1e30:
                require(abs(r - d) <= 1e-6 * max(1.0, abs(d)), "kind " + String(kind) + " element " + String(i)
                        + ": the reduced VJP " + String(r) + " is not the factor times the terms' VJP " + String(d))


def test_loss_kind_kernels() raises:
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
            _host_relations(kp[unit], wp[unit])
        except error:
            print("FAIL LOSS_KIND_KERNELS kind", kp[unit], error)
            fp[unit] = 1
    host_parallelize(task, n)
    for u in range(n):  # small-loop(failure flags)
        require(failed[u] == 0, "loss kind " + String(kinds[u]) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for k in range(n):  # driver-loop: over the loss kinds on the one device
            var dev = DeviceExec()
            var dw = run_kind(dev, kinds[k])
            _same("loss kind " + String(kinds[k]) + " device against host", dw, host_words[k])
    _ = failed^
    _ = host_words^
    _ = kinds^
    print("PASS LOSS_KIND_KERNELS", n, "kinds, six forms each")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
