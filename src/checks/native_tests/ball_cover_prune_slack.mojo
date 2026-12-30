# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A ROW AT THE RADIUS IS NOT PRUNED (lane w1032; neighbors/impl/ball_cover/common.mojo, THE PRUNES CARRY A SLACK): the
ball cover's queries over an index made by hand, so the landmark is the one the case needs.

One landmark l = (0, 0) and its group of 130 rows: l itself, then 129 copies of y = (12, 12). One query q = (13, 13),
radius 1.4142137. By hand: q and y are apart by (1, 1), the squared distance 2; the radius in float32 is
11863284 / 2^23 = 1.41421365738, the lowest float32 whose square is not below 2 (2.0000002). So the 129 copies are within
the radius, and l, 338 away squared, is not.

What a prune without slack does: |q - l| = 13 sqrt 2 rounds to 9638918 / 2^19 and |y - l| = 12 sqrt 2 to 8897462 / 2^19,
so their difference is 741456 / 2^19 = 1.41421509, above the radius: the walk from the farthest row down stops after the
group's last rows (2 of 130 past the last whole chunk of 32 or 64), and 127 neighbours are lost. The landmark test
without slack loses all of them: (radius + |y - l|)^2 rounds to 338 less one step of 2^-15, below 338.

Then linkage's merges sorted by height and numbered again as SciPy's `label` does (x_cluster/tree_bodies.mojo
`merge_label`). Five observations, the merges (0, 1) at 1, (2, 5) at 3, (3, 4) at 2, (6, 7) at 4: the third fell. Sorted:
1, 2, 3, 4. Row 0 joins 0 and 1 into 5; row 1 joins 3 and 4 into 6; row 2 joins 2 and the cluster of 0 and 1, 5, into 7;
row 3 joins 7 and 6: (6, 7). And a merge that fell below one of its own sides: three observations, (0, 1) at 2 and
(2, 3) at 1. Sorted: the second first, whose sides' highest leaves are 2 and 1: (1, 2) into 3; then 0 and the cluster of
1: (0, 3). Merges in order are left alone, equal heights too.

And on the device the index built for 1,200 scattered rows: its groups, and the same neighbour sets as every pair of rows
compared, at three radii; with the landmarks' radii shrunk, fewer (neighbors/checks/ball_cover_check.mojo).

Sabotage: w1032-ball-cover-group-no-slack, w1032-ball-cover-landmark-no-slack (the prunes compared as they are),
w1032-merges-unsorted (a height that fell is not seen)."""
from std.testing import TestSuite
from checks.numerics import identical_sqrt
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from dbscan.host.dbscan_oracle import RBCHostIndex, host_rbc_eps_row
from x_cluster.host.host_ops import HostOps
from x_cluster.ops import ClusterOps

comptime ROWS = 130
comptime RADIUS = Float32(1.4142137)


def _rows() -> List[Float32]:
    var x = List[Float32](length=2 * ROWS, fill=Float32(12.0))
    x[0] = Float32(0.0)
    x[1] = Float32(0.0)
    return x^


def _separates() raises:
    var far = identical_sqrt(Float32(338.0))
    var near = identical_sqrt(Float32(288.0))
    require(RADIUS * RADIUS >= Float32(2.0), "the fixture: the squared radius is not below 2")
    require(far - near > RADIUS, "the fixture: the plain in-group prune would fire")
    require((RADIUS + near) * (RADIUS + near) < Float32(338.0), "the fixture: the plain landmark test would fail")


def test_host_row() raises:
    _separates()
    var x = _rows()
    var near = identical_sqrt(Float32(288.0))
    var stride = ROWS + 8
    var by_feature = List[Float32](length=2 * stride, fill=Float32(0.0))
    var cols = List[Int32](capacity=ROWS)
    var dists = List[Float32](length=ROWS, fill=near)
    dists[0] = Float32(0.0)
    for i in range(ROWS):  # small-loop(fixture)
        cols.append(Int32(i))
        by_feature[i] = x[2 * i]
        by_feature[stride + i] = x[2 * i + 1]
    var index = RBCHostIndex(
        1, List[Float32](length=2, fill=Float32(0.0)), x^, [0, ROWS], cols^, dists^, [near], by_feature^, stride,
    )
    var query = List[Float32](length=2, fill=Float32(13.0))
    var found = host_rbc_eps_row(index, query, 0, 2, RADIUS)
    require(len(found) == ROWS - 1, "host: " + String(len(found)) + " neighbours for 129")


def _sorted_as[O: ClusterOps](
    mut ops: O, name: String, children: List[Int32], heights: List[Float32], want: List[Int32], want_heights: List[Float32]
) raises:
    var m = len(heights)
    var made = ops.put_i(children)
    var hgt = ops.put(heights)
    require(ops.merge_falls(hgt, m), name + ": the height that fell is not seen")
    var dst = ops.zeros_i(2 * m)
    var dst_hgt = ops.zeros(m)
    ops.merge_sort(made, hgt, m + 1, m, dst, dst_hgt)
    var got = ops.get_i(dst, 2 * m)
    var got_heights = ops.get(dst_hgt, m)
    for t in range(m):  # small-loop(compared words)
        require(got_heights[t] == want_heights[t], name + ": the height of row " + String(t) + " is "
                + String(got_heights[t]) + " for " + String(want_heights[t]))
        require(got[2 * t] == want[2 * t] and got[2 * t + 1] == want[2 * t + 1], name + ": row " + String(t) + " joins "
                + String(got[2 * t]) + ", " + String(got[2 * t + 1]))


def _merges[O: ClusterOps](mut ops: O, name: String) raises:
    var apart: List[Int32] = [0, 1, 2, 5, 3, 4, 6, 7]
    var apart_heights: List[Float32] = [1.0, 3.0, 2.0, 4.0]
    var apart_want: List[Int32] = [0, 1, 3, 4, 2, 5, 6, 7]
    var apart_sorted: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    _sorted_as(ops, name + ", a merge below another", apart, apart_heights, apart_want, apart_sorted)
    var within: List[Int32] = [0, 1, 2, 3]
    var within_heights: List[Float32] = [2.0, 1.0]
    var within_want: List[Int32] = [1, 2, 0, 3]
    var within_sorted: List[Float32] = [1.0, 2.0]
    _sorted_as(ops, name + ", a merge below its own side", within, within_heights, within_want, within_sorted)
    var level: List[Float32] = [1.0, 1.0, 2.0, 2.0]
    var in_order = ops.put(level)
    require(not ops.merge_falls(in_order, 4), name + ": merges in order are sorted again")


def test_host_merges() raises:
    var ops = HostOps()
    _merges(ops, "host")


def test_device_rows() raises:
    comptime if not CPU_COLUMN_BUILD:
        from max.gpu.host import DeviceContext
        from checks.native_tests.kit import download, upload
        from neighbors.impl.ball_cover.ball_cover import (
            rbc_eps_nn_query_count, rbc_eps_nn_query_dense, rbc_eps_nn_query_fill,
        )

        var ctx = DeviceContext()
        var near = identical_sqrt(Float32(288.0))
        var ids = List[Int32](capacity=ROWS)
        var far = List[Float32](length=ROWS, fill=near)
        far[0] = Float32(0.0)
        for i in range(ROWS):  # small-loop(fixture)
            ids.append(Int32(i))
        var starts: List[Int32] = [Int32(0), Int32(ROWS)]
        var x = upload[DType.float32](ctx, _rows())
        var query = upload[DType.float32](ctx, List[Float32](length=2, fill=Float32(13.0)))
        var landmark = upload[DType.float32](ctx, List[Float32](length=2, fill=Float32(0.0)))
        var indptr = upload[DType.int32](ctx, starts)
        var cols = upload[DType.int32](ctx, ids)
        var dists = upload[DType.float32](ctx, far)
        var radii = upload[DType.float32](ctx, List[Float32](length=1, fill=near))
        var row_starts = ctx.enqueue_create_buffer[DType.int32](2)
        var degrees = ctx.enqueue_create_buffer[DType.int32](2)
        # the two passes (NVIDIA and AMD: the tiled kernel; Apple: the kernel made for two features)
        var edges = rbc_eps_nn_query_count(ctx, x, query, landmark, indptr, cols, dists, radii, row_starts, degrees,
                                           1, 2, 1, RADIUS)
        require(edges == ROWS - 1, "device: the count is " + String(edges) + " for 129")
        var columns = ctx.enqueue_create_buffer[DType.int32](edges)
        rbc_eps_nn_query_fill(ctx, x, query, landmark, indptr, cols, dists, radii, row_starts, columns, 1, 2, 1, RADIUS)
        var got = download[DType.int32](ctx, columns, edges)
        for e in range(edges):  # small-loop(compared words)
            require(got[e] == Int32(e + 1), "device: neighbour " + String(e) + " is row " + String(got[e]))
        # the dense form: the warp's walk on every vendor
        var marks = ctx.enqueue_create_buffer[DType.uint8](ROWS)
        rbc_eps_nn_query_dense(ctx, x, query, landmark, indptr, cols, dists, radii, marks, degrees, 1, 2, 1, ROWS, RADIUS)
        var degree = download[DType.int32](ctx, degrees, 1)
        require(degree[0] == Int32(ROWS - 1), "device: the dense form's degree is " + String(degree[0]) + " for 129")


def test_device_merges() raises:
    comptime if not CPU_COLUMN_BUILD:
        from x_cluster.device_ops import DeviceOps

        var ops = DeviceOps()
        _merges(ops, "device")


def test_device_same_sets() raises:
    comptime if not CPU_COLUMN_BUILD:
        from neighbors.checks.ball_cover_check import check_ball_cover

        check_ball_cover()


def test_device_radii_read() raises:
    comptime if not CPU_COLUMN_BUILD:
        from neighbors.checks.ball_cover_check import check_ball_cover_reach_by_sabotage

        check_ball_cover_reach_by_sabotage()


def main() raises:
    var suite = TestSuite()
    suite.test[test_host_row]()
    suite.test[test_host_merges]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_rows]()
        suite.test[test_device_merges]()
        suite.test[test_device_same_sets]()
        suite.test[test_device_radii_read]()
    suite^.run()
