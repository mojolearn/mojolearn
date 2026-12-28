# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native device checks of the mixture-of-experts products in one launch each (sequence/moe_one_launch.mojo), which a
forward takes under -D MOJOLEARN_IDN_MOE_ONE_LAUNCH alone. The two entries are plain functions, so this check calls
them in every build.

THE WORKED CASE. Tokens x = (1, 2), (3, 1), (2, 1), (4, 1), one pick each: tokens 0, 2 and 3 go to expert 2, token 1 to
expert 0, none to expert 1; 'relu', one feature. So `order` = (1, 0, 2, 3) and the offsets are (0, 1, 1, 4): an expert
of one pair, an empty one and one of three, which fills a tile of two slots and half of the next.
  expert 0: gate (1, 0), up (0, 1), down (2, 3). expert 2: gate (1, 1), up (1, -1), down (1, 10).
  expert 1: 9 in every weight, so a pair sent to it shows.
  token 1, expert 0: gate 3, up 1, h = 3; down (6, 9); weight 2: (12, 18)
  token 0, expert 2: gate 3, up 1 - 2 = -1, h = -3; down (-3, -30); weight 1: (-3, -30)
  token 2, expert 2: gate 3, up 1, h = 3; down (3, 30); weight 1: (3, 30)
  token 3, expert 2: gate 5, up 3, h = 15; down (15, 150); weight 0.5: (7.5, 75)
h in slot order is (3, -3, 3, 15). Small integers: exact in float32 in any order of the sums.

THE HOST'S WORDS (an `identical` build): 11 tokens of width 300 (three leaves of the contract: 128, 128 and 44 terms),
131 features (two leaves, and an odd count, so the last thread of a tile holds one), 5 experts of which two get no
token, two picks. h and y are the words of the host column's items (`op_moe_hidden`, `op_moe_out`), 'silu'.

Light fixtures: two launches' worth of work; nothing to split on the host but the reference's cells, which run across its
cores. Fault arm (tools/identity_lanes/native_faults.checks): sequence/sabotage/w1059_one_launch_second_slot_lost.patch.
"""
from std.testing import TestSuite

from checks.native_tests.sequence_port_common import normal, same_bits
from checks.native_tests.testsuite_cases import require
from core.host_parallel import host_parallelize
from sequence.exec_device import DeviceExec
from sequence.moe import op_moe_hidden, op_moe_out
from sequence.moe_act_words import MOE_ACT_RELU
from sequence.moe_grouped_fold import MOE_GROUPED_GEMM
from sequence.moe_one_launch import moe_one_launch_hidden, moe_one_launch_out
from sequence.ops import FP, Args


def _at(values: List[Float32]) -> FP:
    """The list's words where they lie; the caller names the list again after the last use."""
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


def _put(mut ex: DeviceExec, values: List[Float32]) raises -> FP:
    """`values` in a buffer of the executor's own, drained."""
    var p = ex.alloc(len(values))
    ex.upload(p, _at(values), len(values))
    ex.sync()
    _ = len(values)
    return p


def _run[ANY: Bool](
    x: List[Float32], gate_up: List[Float32], down: List[Float32], weights: List[Float32], order: List[Float32],
    offsets: List[Float32], D: Int, F: Int, k: Int, n_experts: Int, act: Int, mut h: List[Float32],
    mut y: List[Float32],
) raises:
    """Both products on the device from grouped pairs: h in slot order, y."""
    var pairs = len(order)
    var ex = DeviceExec()
    var x_dev = _put(ex, x)
    var gate_up_dev = _put(ex, gate_up)
    var down_dev = _put(ex, down)
    var weights_dev = _put(ex, weights)
    var order_dev = _put(ex, order)
    var offsets_dev = _put(ex, offsets)
    var h_dev = ex.alloc(pairs * F)
    var s_dev = ex.alloc(pairs * D)
    var slot_of = ex.alloc(pairs)
    var y_dev = ex.alloc(len(y))
    moe_one_launch_hidden[ANY](ex.ctx, x_dev, gate_up_dev, order_dev, offsets_dev, h_dev, D, F, k, n_experts, pairs, act)
    moe_one_launch_out(ex.ctx, h_dev, down_dev, weights_dev, order_dev, offsets_dev, slot_of, s_dev, y_dev, D, F, k,
                       n_experts, pairs, pairs // k)
    ex.sync()
    ex.download(_at(h), h_dev, len(h))
    ex.download(_at(y), y_dev, len(y))
    _ = len(h)
    _ = len(y)


def test_worked_case() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 4.0, 1.0]
    # each expert's gate row, then its up row
    var gate_up: List[Float32] = [1.0, 0.0, 0.0, 1.0, 9.0, 9.0, 9.0, 9.0, 1.0, 1.0, 1.0, -1.0]
    var down: List[Float32] = [2.0, 3.0, 9.0, 9.0, 1.0, 10.0]
    var weights: List[Float32] = [1.0, 2.0, 1.0, 0.5]
    var order: List[Float32] = [1.0, 0.0, 2.0, 3.0]
    var offsets: List[Float32] = [0.0, 1.0, 1.0, 4.0]
    var h = List[Float32](length=4, fill=Float32(-99.0))
    var y = List[Float32](length=8, fill=Float32(-99.0))
    _run[True](x, gate_up, down, weights, order, offsets, 2, 1, 1, 3, MOE_ACT_RELU, h, y)
    var want_h: List[Float32] = [3.0, -3.0, 3.0, 15.0]
    var want_y: List[Float32] = [-3.0, -30.0, 12.0, 18.0, 3.0, 30.0, 7.5, 75.0]
    for i in range(len(h)):
        require(h[i] == want_h[i], "slot " + String(i) + ": h is " + String(h[i]) + ", want " + String(want_h[i]))
    for i in range(len(y)):
        require(y[i] == want_y[i], "output word " + String(i) + " is " + String(y[i]) + ", want " + String(want_y[i]))


def _normals(count: Int, salt: Int) -> List[Float32]:
    var values = List[Float32](capacity=count)
    for i in range(count):
        values.append(Float32(normal(salt, i)))
    return values^


def test_words_are_the_host_items() raises:
    comptime if not MOE_GROUPED_GEMM:
        return  # (a `fast` build's host items are other cells)
    comptime T = 11
    comptime D = 300
    comptime F = 131
    comptime E = 5
    comptime K = 2
    var x = _normals(T * D, 0x5901)
    var gate_up = _normals(E * 2 * F * D, 0x5902)
    var down = _normals(E * D * F, 0x5903)
    var weights = _normals(T * K, 0x5904)
    # the picks of token t: numbers t mod 3 and (t + 1) mod 3 of the experts 0, 1 and 3, which get 7, 8 and 7 pairs (odd
    # and even counts); expert 2, between two that have pairs, and expert 4, the last, get none
    var served: List[Int] = [0, 1, 3]
    var picks = List[Float32]()
    for t in range(T):
        picks.append(Float32(served[t % 3]))
        picks.append(Float32(served[(t + 1) % 3]))
    var order = List[Float32]()
    var offsets: List[Float32] = [0.0]
    for e in range(E):
        for p in range(T * K):
            if Int(picks[p]) == e:
                order.append(Float32(p))
        offsets.append(Float32(len(order)))
    var h = List[Float32](length=T * K * F, fill=Float32(0.0))
    var y = List[Float32](length=T * D, fill=Float32(0.0))
    _run[False](x, gate_up, down, weights, order, offsets, D, F, K, E, 0, h, y)

    var host_h = List[Float32](length=T * K * F, fill=Float32(0.0))
    var host_y = List[Float32](length=T * D, fill=Float32(0.0))
    var a = Args()
    a.p0 = _at(x)
    a.p1 = _at(gate_up)
    a.p2 = _at(picks)
    a.p3 = _at(host_h)
    a.i0 = D
    a.i1 = F
    a.i2 = K
    def hidden_cell(i: Int) {imm a}:
        op_moe_hidden[False](i, a)
    host_parallelize(hidden_cell, T * K * F)
    var b = Args()
    b.p0 = _at(host_h)
    b.p1 = _at(down)
    b.p2 = _at(picks)
    b.p3 = _at(weights)
    b.p4 = _at(host_y)
    b.i0 = D
    b.i1 = F
    b.i2 = K
    def out_cell(i: Int) {imm b}:
        op_moe_out(i, b)
    host_parallelize(out_cell, T * D)
    _ = len(x) + len(gate_up) + len(down) + len(weights) + len(picks) + len(host_h) + len(host_y)
    for slot in range(T * K):
        var pair = Int(order[slot])
        for f in range(F):
            require(same_bits(h[slot * F + f], host_h[pair * F + f]), "pair " + String(pair) + ", feature " + String(f)
                    + ": h is " + String(h[slot * F + f]) + ", the host's " + String(host_h[pair * F + f]))
    for i in range(T * D):
        require(same_bits(y[i], host_y[i]), "output word " + String(i) + " is " + String(y[i]) + ", the host's "
                + String(host_y[i]))


def main() raises:
    # The tests by name: the module reaches kernels, which discovery would build for the host.
    var suite = TestSuite()
    suite.test[test_worked_case]()
    suite.test[test_words_are_the_host_items]()
    suite^.run()
