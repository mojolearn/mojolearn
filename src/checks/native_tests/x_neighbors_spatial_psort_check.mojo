# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The replicates' permutation sort across the threads (x_neighbors/spatial_psort.mojo, lane devices-gaps-a,
2026-11-29) on the host column's executor (x_neighbors/spatial_host.mojo `SpatialCpu`), against a direct sort under
the same total order:

    7 replicates of 53 cells (a segment that is not a multiple of the run, three merge passes and the copy back),
    keys drawn by `draw_permutation_key` with every fifth key repeated from its neighbour (ties the cell breaks):
    every replicate's sorted cells equal the order (key, cell) ascending; with a library slot (2 libraries) the
    order (library, key, cell) ascending; each replicate is a permutation of its cells.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from x_neighbors.graph_par import GA, Lay
from x_neighbors.spatial_host import SpatialCpu
from x_neighbors.spatial_psort import ps_sort_pairs
from core.resample_index_map import draw_permutation_key, permutation_key_lt

comptime _K = 0
comptime _I = 1
comptime _K2 = 2
comptime _I2 = 3
comptime _LIB = 4
comptime _NSLOT = 5


def _lt(ka: Int64, ja: Int, kb: Int64, jb: Int, lib: List[Int32], use_lib: Bool) -> Bool:
    if use_lib and lib[ja] != lib[jb]:
        return lib[ja] < lib[jb]
    return permutation_key_lt(bitcast[DType.uint64](ka), ja, bitcast[DType.uint64](kb), jb)


def _case(use_lib: Bool) raises:
    var segs = 7
    var n = 53
    var total = segs * n
    var keys = List[Int64](length=total, fill=Int64(0))
    var lib = List[Int32](length=n, fill=Int32(0))
    for j in range(n):  # small-loop(over the fixture's cells)
        lib[j] = Int32(1 if (j * 7) % 3 == 0 else 0)
    for s in range(segs):  # small-loop(over the fixture's replicates)
        for j in range(n):  # small-loop(over the fixture's cells)
            var kv = bitcast[DType.int64](draw_permutation_key(UInt64(0x5EED), s, j))
            if j % 5 == 4:
                kv = keys[s * n + j - 1]
            keys[s * n + j] = kv
    var ex = SpatialCpu()
    var lb = Lay(_NSLOT)
    lb.l(_K, total)
    lb.i(_I, total)
    lb.l(_K2, total)
    lb.i(_I2, total)
    lb.i(_LIB, n)
    var g = ex.alloc(lb)
    var ko = Int(lb.off[_K])
    var io = Int(lb.off[_I])
    var lo = Int(lb.off[_LIB])
    for t in range(total):  # small-loop(over the fixture's pairs)
        ex.ll[ko + t] = keys[t]
        ex.li[io + t] = Int32(t % n)
    for j in range(n):  # small-loop(over the fixture's cells)
        ex.li[lo + j] = lib[j]
    ps_sort_pairs(ex, g, segs, n, _K, _I, _K2, _I2, _LIB if use_lib else -1)
    for s in range(segs):  # small-loop(over the fixture's replicates)
        # the expected order: an insertion sort of the replicate's cells under the same order
        var want = List[Int](length=n, fill=0)
        for j in range(n):  # small-loop(over the fixture's cells)
            want[j] = j
        for a in range(1, n):  # small-loop(over the fixture's cells)
            var v = want[a]
            var b = a
            while b > 0 and _lt(keys[s * n + v], v, keys[s * n + want[b - 1]], want[b - 1], lib, use_lib):
                want[b] = want[b - 1]
                b -= 1
            want[b] = v
        for j in range(n):  # small-loop(over the fixture's cells)
            var got = Int(ex.li[io + s * n + j])
            require(got == want[j], "replicate " + String(s) + " position " + String(j) + ": cell " + String(got)
                    + ", expected " + String(want[j]) + (" (with libraries)" if use_lib else ""))
            require(ex.ll[ko + s * n + j] == keys[s * n + want[j]], "the key travels with its cell")


def test_pair_sort() raises:
    _case(False)
    _case(True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
