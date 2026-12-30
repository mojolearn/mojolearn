# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One-vs-rest linear classifiers over several devices (lane w1191): glm/estimator.mojo `qn_fit_ovr_host` under a device
plan of several ranks. Its fits share what the first one puts on the devices: a dense X's column shards
(`qn_fit_x_shared`), a sparse X's blocks and gradient buffers (`QnSparseX.shard_room`). No public estimator sends a
one-vs-rest fit to several devices by a parameter of its own, so no verify test reaches the shared shards.

The expectation is the fit's own on one device: a gradient cell reads its own column of X whichever rank holds it, so in
an identical build every class's coefficients, intercept, objective and iteration count are the same words over 2 and 3
ranks of device 0 as without a plan, the second and third class's (which send no column) included. A `fast` build takes
another gradient kernel on one device; there they agree to 1e-3. The classes must differ from each other, or a class that
answered another's fit would pass.

Light: 24 rows of 4 columns, three classes; nothing to split. The fault arm (tools/identity_lanes/native_faults.checks):
glm/checks/sabotage/w1084ea_gradient_owner_column_early.patch.
"""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceContext

from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DEVICE_PLAN_GLM, device_plan_enter, device_plan_exit, device_plan_logical_set
from glm.estimator import qn_fit_ovr_host
from glm.impl.linear_model.qn import QN_LOSS_LOGISTIC

comptime ROWS = 24
comptime COLS = 4
comptime CLASSES = 3
comptime WIDTH = COLS + 1


def _x() -> List[Float32]:
    """Row-major eighths in [-1, 1], a quarter of them 0 (the sparse form's missing entries)."""
    var x = List[Float32](capacity=ROWS * COLS)
    for i in range(ROWS):  # small-loop(a check's rows)
        for j in range(COLS):
            var word = Float32((i * (3 + 2 * j) + 5 * j) % 17 - 8) * Float32(0.125)
            x.append(Float32(0.0) if (i + j) % 4 == 0 else word)
    return x^


def _p(words: List[Float32]) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))


def _fit(ranks: Int, csr: Bool) raises -> List[Float32]:
    """The three fits over `ranks` ranks of device 0 (1: no plan): their coefficient rows, then their info words."""
    var x = _x()
    var codes = List[Int32](capacity=ROWS)
    for i in range(ROWS):  # small-loop(a check's rows)
        codes.append(Int32((i * i + i // 5) % CLASSES))
    var indptr = List[Int32]()
    var indices = List[Int32]()
    var data = List[Float32]()
    indptr.append(Int32(0))
    for i in range(ROWS):  # small-loop(a check's rows)
        for j in range(COLS):
            if x[i * COLS + j] != Float32(0.0):
                indices.append(Int32(j))
                data.append(x[i * COLS + j])
        indptr.append(Int32(len(data)))
    var block: List[Int] = [Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()), len(data)]
    var source = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(block.unsafe_ptr())) if csr else _p(x)
    var words = List[Float32](length=CLASSES * WIDTH, fill=Float32(0.0))
    var info = List[Float32](length=3 * CLASSES, fill=Float32(0.0))
    var labels = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(codes.unsafe_ptr()))
    var ctx = DeviceContext()
    if ranks > 1:
        device_plan_logical_set(ranks)  # (a plan may then name one device several times)
        try:
            device_plan_enter(List[Int](length=ranks, fill=0), DEVICE_PLAN_GLM)
            try:
                qn_fit_ovr_host(ctx, source, labels, _p(words), _p(info), ROWS, COLS, 0, CLASSES, 0.0, 1.0, 1e-6, 1e-8, 60,
                                20, 5, True, True, QN_LOSS_LOGISTIC, False, _p(words), csr=csr)
                ctx.synchronize()
            finally:
                device_plan_exit()
        finally:
            device_plan_logical_set(0)
    else:
        qn_fit_ovr_host(ctx, source, labels, _p(words), _p(info), ROWS, COLS, 0, CLASSES, 0.0, 1.0, 1e-6, 1e-8, 60, 20, 5,
                        True, True, QN_LOSS_LOGISTIC, False, _p(words), csr=csr)
        ctx.synchronize()
    _ = len(x)  # each list read or written through its address above
    _ = len(codes)
    _ = len(indptr)
    _ = len(indices)
    _ = len(data)
    _ = len(block)
    words.extend(Span(info))
    return words^


def _agree(csr: Bool) raises:
    var form = String("sparse X") if csr else String("dense X")
    var one = _fit(1, csr)
    for k in range(1, CLASSES):  # small-loop(the classes)
        var apart = False
        for j in range(WIDTH):
            if one[k * WIDTH + j] != one[(k - 1) * WIDTH + j]:
                apart = True
        require(apart, form + ": two classes have one fit (the fixture decides nothing)")
    for ranks in range(2, 4):  # small-loop(two plans)
        var several = _fit(ranks, csr)
        require(len(several) == len(one), form + ": the fits' word counts differ")
        for i in range(len(one)):  # small-loop(the fits' few words)
            var same = bitcast[DType.uint32](several[i]) == bitcast[DType.uint32](one[i])
            comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
                # (the info words count steps, which another rounding may change)
                same = same or i >= CLASSES * WIDTH or abs(several[i] - one[i]) <= Float32(1e-3)
            require(same, form + " over " + String(ranks) + " ranks: word " + String(i) + " is " + String(several[i])
                    + ", on one device " + String(one[i]))


def test_dense_classes_share_the_column_shards() raises:
    _agree(False)


def test_sparse_classes_share_the_blocks() raises:
    _agree(True)


def main() raises:
    # The tests by name: the module reaches kernels, which discovery would build for the host.
    var suite = TestSuite()
    suite.test[test_dense_classes_share_the_column_shards]()
    suite.test[test_sparse_classes_share_the_blocks]()
    suite^.run()
