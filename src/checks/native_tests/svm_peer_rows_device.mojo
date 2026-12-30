# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The kernel tiles of an SVM fit over several devices, whose X each device keeps (lane w1191): svm/multi_gpu.mojo
`kernel_matrix_dispatch` against the rows [first, first + n) of X with `held`. A fit asks for a tile that does not begin at
row 0 only when X has more rows than one batch holds, which no verify test's X has.

Five calls share one `held`, as a fit's steps do: one row (so one rank takes X), then five rows against X's rows 0 to 3, 4
to 7 and 8, and one row again. The expectation is the same call on one device: an output cell reads its own two rows
whichever rank holds them, so the words are the same, over 2 and 3 ranks of device 0, for the linear kernel and the RBF one
(which reads X's row norms at the same offset). An identical build only: a `fast` library refuses the several devices.

Light: 9 rows of 3 columns; nothing to split. The fault arms (tools/identity_lanes/native_faults.checks):
svm/sabotage/w1191_peer_rows_from_the_first.patch, svm/checks/sabotage/w1084ea_kernel_owner_row_early.patch.
"""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceContext

from checks.native_tests.kit import download, upload
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan, plan_for_single
from svm.impl.distance.kernel_matrices import kernel_workspace_floats, row_norms_l2sq
from svm.impl.svm_parameter import KernelParams
from svm.multi_gpu import SVMPeerRows, kernel_matrix_dispatch

comptime ROWS = 9
comptime COLS = 3
#: the most rows of the left side and of one tile
comptime LEFT = 5
comptime TILE = 4


def _x() -> List[Float32]:
    var x = List[Float32](capacity=ROWS * COLS)
    for i in range(ROWS):  # small-loop(a check's rows)
        for j in range(COLS):
            x.append(Float32((i * (5 + 3 * j) + 7 * j) % 19 - 9) * Float32(0.1))
    return x^


def _tiles(plan: DevicePlan, kp: KernelParams) raises -> List[Float32]:
    """The five calls' cells, one call after another."""
    var ctx = DeviceContext()
    var words = _x()
    var x = upload[DType.float32](ctx, words)
    var a = upload[DType.float32](ctx, words)  # (the left side: X's first rows)
    var norms = ctx.enqueue_create_buffer[DType.float32](ROWS)
    var norm_a = ctx.enqueue_create_buffer[DType.float32](ROWS)
    row_norms_l2sq(ctx, norms, x, ROWS, COLS)
    row_norms_l2sq(ctx, norm_a, a, ROWS, COLS)
    ctx.synchronize()
    var tile = ctx.enqueue_create_buffer[DType.float32](LEFT * TILE)
    var ws = ctx.enqueue_create_buffer[DType.float32](kernel_workspace_floats(LEFT, TILE, COLS))
    var held = List[SVMPeerRows]()
    var lefts: List[Int] = [1, LEFT, LEFT, LEFT, 1]
    var firsts: List[Int] = [0, 0, 4, 8, 4]
    var counts: List[Int] = [TILE, TILE, TILE, 1, TILE]
    var cells = List[Float32]()
    for c in range(len(lefts)):  # small-loop(the five calls)
        kernel_matrix_dispatch(plan, ctx, kp, tile, a, x, firsts[c], lefts[c], counts[c], COLS, norm_a, norms, ws, held)
        var got = download[DType.float32](ctx, tile, lefts[c] * counts[c])
        cells.extend(Span(got))
    _ = held^
    _ = ws^
    _ = tile^
    _ = norm_a^
    _ = norms^
    _ = a^
    _ = x^
    return cells^


def _agree(kp: KernelParams, name: String) raises:
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var one = _tiles(plan_for_single(), kp)
        for ranks in range(2, 4):  # small-loop(two plans)
            var devices = List[Int](length=ranks, fill=0)
            var several = _tiles(DevicePlan(String(ranks), ranks, 0, devices^, True), kp)
            require(len(several) == len(one), name + ": the tiles' cell counts differ")
            for i in range(len(one)):  # small-loop(the tiles' few cells)
                require(bitcast[DType.uint32](several[i]) == bitcast[DType.uint32](one[i]), name + " over " + String(ranks)
                        + " ranks: cell " + String(i) + " is " + String(several[i]) + ", on one device " + String(one[i]))


def test_linear_tiles_read_their_own_rows() raises:
    _agree(KernelParams.linear(), String("linear kernel"))


def test_rbf_tiles_read_their_own_rows_and_norms() raises:
    _agree(KernelParams.rbf(0.5), String("RBF kernel"))


def main() raises:
    # The tests by name: the module reaches kernels, which discovery would build for the host.
    var suite = TestSuite()
    suite.test[test_linear_tiles_read_their_own_rows]()
    suite.test[test_rbf_tiles_read_their_own_rows_and_norms]()
    suite^.run()
