# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Exact output invariance when a request crosses the 512-query batch boundary."""
from max.gpu.host import DeviceContext
from std.memory import bitcast
from bench.knn_smallk_dispatch_fixture import _coordinate
from neighbors.estimator import knn_search, plan_query_tile, DEFAULT_QUERY_TILE, QUERY_TILE_512_CANDIDATE, query_tile_bounded_budget_applies, knn_workspace_bytes_per_query_row, WORKSPACE_BUDGET_BYTES, KNN_ALLOCATED_TILE_PLAN
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_NVIDIA
from neighbors.impl.detail.knn_brute_force import knn_large_request
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL


def _case(n: Int, q: Int, d: Int, k: Int) raises:
    with DeviceContext() as ctx:
        var index = ctx.enqueue_create_host_buffer[DType.float32](n * d)
        var queries = ctx.enqueue_create_host_buffer[DType.float32](q * d)
        var distances = ctx.enqueue_create_host_buffer[DType.float32](q * k)
        var indices = ctx.enqueue_create_host_buffer[DType.uint32](q * k)
        ctx.synchronize()
        for row in range(n):
            for f in range(d):
                # Repeated index rows create composite-key tie boundaries.
                index.unsafe_ptr().unsafe_store(row * d + f, _coordinate(row % 257, f, 0))
        for row in range(q):
            for f in range(d):
                queries.unsafe_ptr().unsafe_store(row * d + f, _coordinate(row, f, 593))
        var expected = List[UInt32]()
        for arm in range(2):
            var used = knn_search(
                ctx, index.unsafe_ptr(), n, queries.unsafe_ptr(), q, d, k,
                distances.unsafe_ptr(), indices.unsafe_ptr(),
                requested_query_tile=256 if arm == 0 else DEFAULT_QUERY_TILE,
            )
            ctx.synchronize()
            for cell in range(q * k):
                var ix = indices.unsafe_ptr().unsafe_load(cell)
                var bits = bitcast[DType.uint32](distances.unsafe_ptr().unsafe_load(cell))
                if arm == 0:
                    expected.append(ix)
                    expected.append(bits)
                elif ix != expected[2 * cell] or bits != expected[2 * cell + 1]:
                    raise Error("query batching changed an output word")
            print("QUERY_BATCH_CASE", n, q, d, k, arm, "used_tile", used)


def _plan_is(n_index: Int, n_queries: Int, tile: Int, want: Int) raises:
    """`plan_query_tile` at k = 15 against a tile worked out BY HAND from the
    memory rule (lane verify-strength-1, 2026-11-28). The expected number is
    written here as a literal: the check never recomputes the planner's rule,
    so a change to the rule cannot move the expectation with it."""
    var got = plan_query_tile(n_index, n_queries, tile, 15)
    if got != want:
        raise Error(
            "plan_query_tile(" + String(n_index) + ", " + String(n_queries) + ", " + String(tile)
            + ") planned " + String(got) + "; the tile derived by hand from the memory rule is " + String(want)
        )


def run_checks() raises:
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        raise Error("query batch gate requires IDENTICAL")
    # DEVIATION 2631: the query clamp goes last, so a default tile wider than
    # the request (4,096 against 4,000 queries) comes back as the query count.
    var bench_tile = DEFAULT_QUERY_TILE if DEFAULT_QUERY_TILE < 4000 else 4000
    if plan_query_tile(400000, 4000, DEFAULT_QUERY_TILE, 15) != bench_tile:
        raise Error("default query batch unexpectedly shrank")
    if plan_query_tile(400000, 32, DEFAULT_QUERY_TILE, 15) != 32:
        raise Error("query clamp changed")
    # Host-only policy checks: no large allocation. No cliff at the benchmark
    # index: neighbors on both sides plan the same way, by the workspace
    # bound (`query_tile_bounded_budget_applies`), not by an exact row count.
    var nb_rows: List[Int] = [65535, 65537, 140000, 399999, 400001, 450000, 524288]
    for i in range(len(nb_rows)):
        var n_nb = nb_rows[i]
        var want_nb = bench_tile
        if QUERY_TILE_512_CANDIDATE and not query_tile_bounded_budget_applies(n_nb, 15):
            want_nb = -1
        var got_nb = plan_query_tile(n_nb, 4000, DEFAULT_QUERY_TILE, 15)
        if want_nb > 0 and got_nb != want_nb:
            raise Error("neighbor index " + String(n_nb) + " planned " + String(got_nb) + ", want " + String(want_nb))
    comptime if QUERY_TILE_512_CANDIDATE and TARGET_COLUMN == COLUMN_NVIDIA:
        comptime if KNN_ALLOCATED_TILE_PLAN:
            # The arm (lane sc-ann-1), NVIDIA IDENTICAL (tile 4096, index tile
            # 65,536), counted as allocated: k <= 64 holds k radix pairs a
            # row, so every index size is admitted; k > 64 holds n_index // 8
            # pairs a row and the bound sits near 262,144 rows
            # (4096 x (262,144 + 2 x 262,144) B = 3 GiB).
            if not query_tile_bounded_budget_applies(1000000, 15) or not query_tile_bounded_budget_applies(100000000, 15):
                raise Error("bounded workspace no longer admits a tiled k <= 64 index")
            if not query_tile_bounded_budget_applies(262144, 100) or query_tile_bounded_budget_applies(262152, 100):
                raise Error("bounded workspace edge for k > 64 moved off 262,144 rows")
        else:
            # The default plan, NVIDIA IDENTICAL (tile 4096, index tile
            # 65,536): the bound sits at 524,288 rows, well away from any
            # board index.
            if not query_tile_bounded_budget_applies(524288, 15) or query_tile_bounded_budget_applies(524289, 15):
                raise Error("bounded workspace edge moved off 524,288 rows")
    # The vector-load / metadata scope (`knn_large_request`) is a size rule:
    # the benchmark row's neighbors (other row counts, query counts) are in
    # it, small requests are not. d and k never enter it.
    var large_in: List[Int] = [399999, 4000, 400001, 4001, 400000, 2000, 1000000, 4000, 140000, 4100]
    for i in range(0, len(large_in), 2):
        if not knn_large_request(large_in[i], large_in[i + 1]):
            raise Error("large request scope dropped " + String(large_in[i]) + " x " + String(large_in[i + 1]))
    var large_out: List[Int] = [4000, 4000, 400000, 512, 65536, 2048]
    for i in range(0, len(large_out), 2):
        if knn_large_request(large_out[i], large_out[i + 1]):
            raise Error("large request scope admitted " + String(large_out[i]) + " x " + String(large_out[i + 1]))
    comptime if KNN_ALLOCATED_TILE_PLAN:
        # The arm: above the workspace bound the halving and the floor still hold.
        if not query_tile_bounded_budget_applies(1000000, 100) and plan_query_tile(1000000, 4000, DEFAULT_QUERY_TILE, 100) >= DEFAULT_QUERY_TILE:
            raise Error("million-row k > 64 index no longer halves its batch")
        if plan_query_tile(100000000, 4000, DEFAULT_QUERY_TILE, 100) != 32:
            raise Error("large-index floor changed")
        if plan_query_tile(100000000, 1, DEFAULT_QUERY_TILE, 100) != 1:
            raise Error("large-index query clamp changed")
        # DEVIATION 2631: a request tile at or under the row's default keeps
        # the bounded-index budget; above it the 768 MiB cap applies to the
        # allocated row cost (`knn_workspace_bytes_per_query_row`).
        var row_1024 = knn_workspace_bytes_per_query_row(400000, 15)
        var arm_1024 = 1024
        if not (DEFAULT_QUERY_TILE >= 1024 and query_tile_bounded_budget_applies(400000, 15)):
            while arm_1024 > 32 and arm_1024 * row_1024 > WORKSPACE_BUDGET_BYTES:
                arm_1024 = arm_1024 // 2
        if plan_query_tile(400000, 4000, 1024, 15) != arm_1024:
            raise Error("explicit 1024 query tile left its budget rule")
    else:
        # The default plan: above the workspace bound it retains every old
        # default shrink and floor.
        if not query_tile_bounded_budget_applies(1000000, 15) and plan_query_tile(1000000, 4000, DEFAULT_QUERY_TILE, 15) != 128:
            raise Error("million-row index changed historical batch shrink")
        if plan_query_tile(100000000, 4000, DEFAULT_QUERY_TILE, 15) != 32:
            raise Error("large-index historical floor changed")
        if plan_query_tile(100000000, 1, DEFAULT_QUERY_TILE, 15) != 1:
            raise Error("large-index query clamp changed")
        # DEVIATION 2631: a request tile at or under the row's default keeps the
        # bounded-index budget; above a 512 default the historical cap applies.
        var expect_1024 = 1024 if DEFAULT_QUERY_TILE >= 1024 else 256
        if plan_query_tile(400000, 4000, 1024, 15) != expect_1024:
            raise Error("explicit 1024 query tile left its budget rule")
        # HAND-DERIVED TILES OF THE DEFAULT PLAN (lane verify-strength-1, 2026-11-28; the plan lane
        # sc-hotpath-fix-1 put back as the default, `plan_query_tile`'s docstring). The rule: a query row
        # costs n_index x 4 bytes, the budget is 768 MiB = 805,306,368 bytes, the tile halves while
        # tile x row > budget and stops at 32. So a tile T survives up to n_index = 805,306,368 / (4 T):
        #   T = 1024: 196,608 rows    T = 256: 786,432 rows    T = 128: 1,572,864 rows    T = 64: 3,145,728 rows
        # Each edge is asserted on both sides (the neighbouring shape one row above plans half the tile).
        # 8,192 queries, so the query clamp never enters.
        comptime if not QUERY_TILE_512_CANDIDATE:
            # No bounded-index scope on this column: the rule above is the whole plan.
            _plan_is(196608, 8192, 1024, 1024)
            _plan_is(196609, 8192, 1024, 512)
            _plan_is(786432, 8192, 256, 256)
            _plan_is(786433, 8192, 256, 128)
            _plan_is(1572864, 8192, 256, 128)
            _plan_is(1572865, 8192, 256, 64)
            _plan_is(3145728, 8192, 256, 64)
            _plan_is(3145729, 8192, 256, 32)
            # 1024 requested at the 400,000-row index: 1024 and 512 rows are over (1,638,400,000 and
            # 819,200,000 bytes), 256 is under (409,600,000).
            _plan_is(400000, 8192, 1024, 256)
        comptime if QUERY_TILE_512_CANDIDATE and TARGET_COLUMN == COLUMN_NVIDIA:
            if DEFAULT_QUERY_TILE == 4096:
                # NVIDIA IDENTICAL, tile 4096, index tile 65,536. Inside the bounded scope
                # (4096 x (65,536 x 4 + n_index) <= 3 GiB, so n_index <= 524,288) a row is the index tile's
                # 262,144 bytes and the budget is that tile's 1 GiB: the default tile stands. One row above
                # the scope the row is 524,289 x 4 = 2,097,156 bytes against 768 MiB: 4096, 2048, 1024 and
                # 512 rows are over (512 x 2,097,156 = 1,073,743,872), 256 is under (536,871,936).
                _plan_is(400000, 8192, 4096, 4096)
                _plan_is(524288, 8192, 4096, 4096)
                _plan_is(524289, 8192, 4096, 256)
                _plan_is(524288, 8192, 1024, 1024)
                _plan_is(524289, 8192, 1024, 256)
                # Outside the scope the plain rule's edges hold here too.
                _plan_is(786432, 8192, 4096, 256)
                _plan_is(786433, 8192, 4096, 128)
                _plan_is(1572865, 8192, 4096, 64)
                _plan_is(3145729, 8192, 4096, 32)
    _case(513, 513, 17, 10)
    _case(65537, 513, 8, 15)
    # Crosses the 512, 2048 and 4096 batch boundaries and three column tiles.
    _case(140000, 4100, 11, 10)
    print("QUERY BATCH PASS", "enabled", QUERY_TILE_512_CANDIDATE, "default_tile", DEFAULT_QUERY_TILE, "cases", 3)
