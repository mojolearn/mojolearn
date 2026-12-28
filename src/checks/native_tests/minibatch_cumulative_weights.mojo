# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A weighted MiniBatchKMeans' cumulative weights made in the column (x_cluster/minibatch_cells.mojo THE CUMULATIVE
WEIGHTS; `ClusterOps.mb_cum_weights`): the host column's words, and on a GPU build the device's too, are the sums worked by
hand. The weights are 0, 1, 2, 3, 0, 1, 2, 3, ..: whole numbers, so every binary64 sum is exact in any order and word i is
6 * ((i + 1) // 4) + [0, 0, 1, 3][(i + 1) % 4].

  case 0: 7 rows, one run;  case 1: 1024, one full run;  case 2: 1025, a run and one row (a second level);
  case 3: 2100 rows;        case 4: 1,049,600 rows: 1,025 runs, so a third level.
A weight of -1, an infinite one and one that is not a number answer -1; rows taken out (`mb_zero_at`) leave the rest.
Sabotage: skip `mb_cum_base_cell`'s launch: every word from row 1024 on starts again from 0 and cases 2 to 4 fail."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, CPU_COLUMN_BUILD, require
from x_cluster.host.host_ops import HostOps
from x_cluster.ops import ClusterOps


def _rows(which: Int) -> Int:
    if which == 0:
        return 7
    if which == 1:
        return 1024
    if which == 2:
        return 1025
    return 2100 if which == 3 else 1049600


def _sum(count: Int) -> Int:
    """The sum of the first `count` weights, by the derivation of the module note."""
    var rest = count % 4
    return 6 * (count // 4) + (3 if rest == 3 else (1 if rest == 2 else 0))


def _column[O: ClusterOps](mut ops: O, which: Int, name: String) raises:
    var n = _rows(which)
    var weights = List[Float32](capacity=n)
    for i in range(n):  # small-loop(fixture)
        weights.append(Float32(i % 4))
    var w = ops.put(weights)
    var cum = ops.zeros_i(2 * n)
    var total = ops.mb_cum_weights(w, n, cum)
    require(total == Float64(_sum(n)), name + ": case " + String(which) + ": total " + String(total) + " for "
            + String(_sum(n)))
    var words = ops.get_i(cum, 2 * n)
    for i in range(n):  # small-loop(compared words)
        var got = bitcast[DType.float64](UInt64(bitcast[DType.uint32](words[2 * i]))
                                         | (UInt64(bitcast[DType.uint32](words[2 * i + 1])) << 32))
        require(got == Float64(_sum(i + 1)), name + ": case " + String(which) + ": word " + String(i) + " is "
                + String(got) + " for " + String(_sum(i + 1)))
    if which == 0:
        var not_weights: List[Float32] = [Float32(-1.0), bitcast[DType.float32](UInt32(0x7FC00000)),
                                          bitcast[DType.float32](UInt32(0x7F800000))]  # -1, NaN, infinity
        for bad in range(3):  # small-loop(three refused weights)
            var refused = weights.copy()
            refused[5] = not_weights[bad]
            var at = ops.put(refused)
            require(ops.mb_cum_weights(at, n, cum) == -1.0, name + ": weight " + String(bad) + " of -1, NaN, inf is told")
        # the rows 3 and 6 (weights 3 and 2) taken out, one of them named twice: what is left is 0, 1, 2, 0, 0, 1, 0
        var out_of = ops.put_i([Int32(3), Int32(6), Int32(3)])
        ops.mb_zero_at(w, out_of, 3)
        require(ops.mb_cum_weights(w, n, cum) == 4.0, name + ": two rows taken out leave 4 of 9")


def test_host_words() raises:
    def body(which: Int) raises:
        var ops = HostOps()
        _column(ops, which, "host")

    check_cases_serial("cumulative weights, host", 5, body)


def test_device_words() raises:
    comptime if not CPU_COLUMN_BUILD:
        from x_cluster.device_ops import DeviceOps

        def body(which: Int) raises:
            var ops = DeviceOps()
            _column(ops, which, "device")

        check_cases_serial("cumulative weights, device", 5, body)


def main() raises:
    var suite = TestSuite()
    suite.test[test_host_words]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_words]()
    suite^.run()
