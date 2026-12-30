# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SEARCH OF FINITE ROWS NEVER ANSWERS ITS EMPTY PLACE, 0xFFFFFFFF (neighbors/impl/detail/rows_filled_fast.mojo).

  case 0: the thread's form of the rule, in a kernel of its own (knn_overflow_kernels.mojo), in every build. Four queries of four
          places over at least four rows (E: the empty place): E E E E -> 0 1 2 3, all at +inf; 2 0 E E -> 2 0 1 3, the first
          two distances kept; 0 1 2 E -> 0 1 2 3; 3 1 0 2 stays, its distances too.
  case 1: the warp's form over the same four queries: the same answers (not on a fast build whose warp has 64 lanes, which has
          no such queue).
  case 2: the search itself (`knn_search`, euclidean, the arm the build picks). One feature. The rows 0, 1, 2, 3 from 2e19: the
          square 4e38 is past float32's range (3.4e38), so every distance is +inf and all are tied: 0 1 2 3.
  case 3: the rows 0, 2e19, 1, 3e19 from 1: the rows 1 and 3 have squares past the range, so 2 0 1 3 at 0, 1, +inf, +inf.
  case 4: the same rows from 2e19: the rows 1 and 3 give no number (inf + inf - inf) on an arm that holds every distance, and
          stand after the +inf of 0 and 2 there; an arm that never held one ties all four. So each row once, none past 3, and no
          distance in range.
Fault arm: w1142a-empty-place-left (tools/identity_lanes/native_faults.checks)."""
from std.testing import TestSuite
from max.gpu.host import DeviceContext

from checks.native_tests.knn_overflow_kernels import KO_BLOCK, KO_WARP, thread_filled_kernel, warp_filled_kernel
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.hostptr import f32_ptr, u32_ptr
from neighbors.estimator import knn_search

comptime _E = UInt32(0xFFFFFFFF)
comptime _INF = Float32.MAX  # +inf (Float32.MAX_FINITE is the largest finite one)


def _filled[warp: Bool]() raises:
    var ids: List[UInt32] = [_E, _E, _E, _E, 2, 0, _E, _E, 0, 1, 2, _E, 3, 1, 0, 2]
    var dist: List[Float32] = [9.0, 9.0, 9.0, 9.0, 0.5, 1.5, 9.0, 9.0, 1.0, 2.0, 3.0, 9.0, 1.0, 2.0, 3.0, 4.0]
    var want_ids: List[UInt32] = [0, 1, 2, 3, 2, 0, 1, 3, 0, 1, 2, 3, 3, 1, 0, 2]
    var want: List[Float32] = [_INF, _INF, _INF, _INF, 0.5, 1.5, _INF, _INF, 1.0, 2.0, 3.0, _INF, 1.0, 2.0, 3.0, 4.0]
    var ctx = DeviceContext()
    var d = ctx.enqueue_create_buffer[DType.float32](16)
    var i = ctx.enqueue_create_buffer[DType.uint32](16)
    ctx.enqueue_copy(dst_buf=d, src_ptr=dist.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=i, src_ptr=ids.unsafe_ptr())
    comptime if warp:
        ctx.enqueue_function[warp_filled_kernel](d.unsafe_ptr(), i.unsafe_ptr(), Int32(4), Int32(4), grid_dim=1,
                                                 block_dim=KO_BLOCK)
    else:
        ctx.enqueue_function[thread_filled_kernel](d.unsafe_ptr(), i.unsafe_ptr(), Int32(4), Int32(4), grid_dim=1,
                                                   block_dim=KO_BLOCK)
    ctx.enqueue_copy(dst_ptr=dist.unsafe_ptr(), src_buf=d)
    ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=i)
    ctx.synchronize()
    _ = d^
    _ = i^
    for p in range(16):  # small-loop(the four queries' places)
        require(ids[p] == want_ids[p], "the place " + String(p) + " holds the row " + String(ids[p]))
        require(dist[p] == want[p], "the place " + String(p) + " holds the distance " + String(dist[p]))


def body(unit: Int) raises:
    if unit == 0:
        _filled[False]()
        return
    if unit == 1:
        comptime if KO_WARP:
            _filled[True]()
        return
    var rows: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    if unit > 2:
        rows = [0.0, 2e19, 1.0, 3e19]
    var query: List[Float32] = [1.0]
    if unit != 3:
        query = [2e19]
    var dist = List[Float32](length=4, fill=Float32(-1.0))
    var ids = List[UInt32](length=4, fill=_E)
    var ctx = DeviceContext()
    _ = knn_search(ctx, f32_ptr(Int(rows.unsafe_ptr())), 4, f32_ptr(Int(query.unsafe_ptr())), 1, 1, 4,
                   f32_ptr(Int(dist.unsafe_ptr())), u32_ptr(Int(ids.unsafe_ptr())))
    _ = len(rows)  # read, and the answers written, through their addresses by the search
    _ = len(query)
    if unit == 4:
        var seen = List[Bool](length=4, fill=False)
        for p in range(4):  # small-loop(the places)
            require(Int(ids[p]) < 4 and not seen[Int(ids[p])], "the place " + String(p) + " holds the row " + String(ids[p]))
            seen[Int(ids[p])] = True
            require(not (dist[p] < _INF), "a distance past the range is answered as " + String(dist[p]))
        return
    var want: List[UInt32] = [0, 1, 2, 3]
    var far: List[Float32] = [_INF, _INF, _INF, _INF]
    if unit == 3:
        want = [2, 0, 1, 3]
        far = [0.0, 1.0, _INF, _INF]
    for p in range(4):  # small-loop(the places)
        require(ids[p] == want[p], "the place " + String(p) + " holds the row " + String(ids[p]))
        require(dist[p] == far[p], "the place " + String(p) + " holds the distance " + String(dist[p]))


def test_overflow_rows() raises:
    check_cases_serial("knn_overflow_rows", 5, body)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
