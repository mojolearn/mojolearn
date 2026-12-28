# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TABLE ON THE DEVICE (hdbscan/impl/detail/metric_table_cells.mojo has the bodies and what a row is): the
brute-force route of an HDBSCAN whose metric is no euclidean distance. The fit's core distances, its spanning tree's edge
searches (hdbscan/impl/cluster/detail/sparse_mr_mst.mojo `_search_table`), the medoids and the queries read rows of it.

ONE KERNEL A METRIC fills it (`mt_fill_kernel`, `mt_cross_kernel`: the metric is a compile-time word); every reader is one
kernel for all metrics. One thread a cell; a reader is one thread a row.

THE BLOCKS. The whole m x m table is kept when it takes at most half of the device's free memory: it is filled once a fit.
Otherwise `cap` rows of it are held at a time, as many as that half holds, and a stage asks for the rows it reads, in
ascending order: a run of rows (the core distances, the medoids) or the listed points of an edge search. A row's words are
a function of the row alone and every answer is a minimum, a count or one row's fold, so the block size enters no
arithmetic. 'precomputed' keeps X itself as the table, always whole: its cells below the diagonal take the ones above.

THE LAUNCHES. A Metal command buffer that holds the GPU for seconds is aborted, so no launch issues more than
MT_LAUNCH_WORK operations (or one row's, when a row takes more) and one launch is waited for before the next. The bound is
the same on every column.

NOTHING COMES TO THE HOST but the three mark words, once a stage that fills (a fit: once).

LIFETIME. `MetricTable` owns its buffers; its functions may leave launches queued that read them, so the caller names the
table after its own wait. Unsafe operations: one, `mt_dp`, the pointer a launch hands its kernel."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from hdbscan.hdbscan_metric import (
    hdb_cell_predicts, hdb_cell_served, hdb_metric_cell, hdb_metric_name, hdb_metric_power,
)
from hdbscan.impl.detail.metric_table_cells import (
    MT_MARKS, MT_MARK_ASYMMETRIC, MT_MARK_NEGATIVE, MT_MARK_NONFINITE, MtI32, mt_asymmetric, mt_cross_cell,
    mt_exemplar_min, mt_get, mt_key_distance, mt_key_row, mt_kth, mt_medoid_cost, mt_nearest, mt_nonfinite, mt_put,
    mt_refuse, mt_self_cell, mt_word,
)
from neighbors.impl.distance.detail.distance_cells import (
    DPtr, PD_HAVERSINE, PD_METRIC_COUNT, PD_MINKOWSKI, PD_PRECOMPUTED,
)

comptime MT_TPB = 256
#: the most operations of one launch (module note THE LAUNCHES)
comptime MT_LAUNCH_WORK = 1 << 30


@always_inline
def mt_dp[T: DType](buf: DeviceBuffer[T]) -> MutPointer[Scalar[T], MutAnyOrigin]:
    """A device buffer as a kernel's argument: the one place a launch of the table takes a pointer. The caller holds the
    buffer past its own wait."""
    return MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(threads: Int) -> Int:
    return (threads + MT_TPB - 1) // MT_TPB if threads > 0 else 1


# ---------------------------------------------------------------- the kernels


def mt_fill_kernel[CELL: Int](
    cells: DPtr, x: DPtr, todo: MtI32, marks: MtI32, m_in: Int32, d_in: Int32, first: Int32, slot0: Int32, rows: Int32,
    listed: Int32, p: Float32,
):
    """Slots slot0 .. slot0 + rows - 1 of the table: slot s holds row first + s, or row todo[first + s] when `listed`."""
    var t = _tid()
    var m = Int(m_in)
    if t >= Int(rows) * m:
        return
    var r = t // m
    var j = t - r * m
    var slot = Int(slot0) + r
    var i = Int(first) + slot
    if listed != Int32(0):
        i = Int(mt_get(todo, i))
    var v = mt_self_cell[CELL](x, i, j, Int(d_in), p)
    if mt_nonfinite(v):
        mt_put(marks, MT_MARK_NONFINITE, Int32(1))
    mt_put(cells, slot * m + j, v)


def mt_mirror_kernel(cells: DPtr, marks: MtI32, m_in: Int32, slot0: Int32, rows: Int32):
    """'precomputed': the caller's matrix made the table in place. A cell below the diagonal is written by its own thread
    alone and takes the cell above it; a cell on or above the diagonal is rewritten flushed, which the thread below it
    does to whichever of the two words it reads, so the threads' order moves nothing."""
    var t = _tid()
    var m = Int(m_in)
    if t >= Int(rows) * m:
        return
    var r = t // m
    var j = t - r * m
    var i = Int(slot0) + r
    var own = mt_word(mt_get(cells, i * m + j))
    var v = mt_self_cell[PD_PRECOMPUTED](cells, i, j, m, Float32(0.0))
    if mt_nonfinite(own) or mt_nonfinite(v):
        mt_put(marks, MT_MARK_NONFINITE, Int32(1))
    elif own < Float32(0.0):
        mt_put(marks, MT_MARK_NEGATIVE, Int32(1))
    elif i > j and mt_asymmetric(own, v):
        mt_put(marks, MT_MARK_ASYMMETRIC, Int32(1))
    mt_put(cells, i * m + j, v)


def mt_cross_kernel[CELL: Int](
    cells: DPtr, q: DPtr, x: DPtr, marks: MtI32, m_in: Int32, d_in: Int32, first: Int32, slot0: Int32, rows: Int32, p: Float32,
):
    """Slots slot0 .. slot0 + rows - 1: slot s holds the distances of point first + s of `q` to the m rows of `x`."""
    var t = _tid()
    var m = Int(m_in)
    if t >= Int(rows) * m:
        return
    var r = t // m
    var j = t - r * m
    var slot = Int(slot0) + r
    var v = mt_cross_cell[CELL](q, Int(first) + slot, x, j, Int(d_in), p)
    if mt_nonfinite(v):
        mt_put(marks, MT_MARK_NONFINITE, Int32(1))
    mt_put(cells, slot * m + j, v)


def mt_core_kernel(cells: DPtr, core: DPtr, m_in: Int32, k: Int32, first: Int32, slot0: Int32, rows: Int32):
    """The core distances of rows first + slot0 .. , read at the slots slot0 .. ."""
    var r = _tid()
    if r >= Int(rows):
        return
    var m = Int(m_in)
    var slot = Int(slot0) + r
    mt_put(core, Int(first) + slot, mt_kth(cells, slot * m, m, Int(k)))


def mt_nearest_kernel(cells: DPtr, dists: DPtr, inds: MtI32, m_in: Int32, k_in: Int32, first: Int32, slot0: Int32, rows: Int32):
    """The k nearest rows of points first + slot0 .. , nearest first, a tie the lower row first."""
    var r = _tid()
    if r >= Int(rows):
        return
    var m = Int(m_in)
    var k = Int(k_in)
    var slot = Int(slot0) + r
    var at = (Int(first) + slot) * k
    var least = UInt64(0)
    for s in range(k):  # driver-loop: over the k answers of one point (k <= m: the caller's check)
        var key = mt_nearest(cells, slot * m, m, least)
        mt_put(dists, at + s, mt_key_distance(key))
        mt_put(inds, at + s, mt_key_row(key))
        least = key + UInt64(1)


def mt_medoid_kernel(cells: DPtr, labels: MtI32, probs: DPtr, cost: DPtr, m_in: Int32, first: Int32, slot0: Int32, rows: Int32):
    """The medoid costs of rows first + slot0 .. ."""
    var r = _tid()
    if r >= Int(rows):
        return
    var m = Int(m_in)
    var slot = Int(slot0) + r
    var i = Int(first) + slot
    mt_put(cost, i, mt_medoid_cost(cells, slot * m, labels, probs, m, i))


def mt_exemplar_kernel(cells: DPtr, offsets: MtI32, dst: DPtr, m_in: Int32, clusters: Int32, first: Int32, slot0: Int32, rows: Int32):
    """The smallest distance of points first + slot0 .. to each cluster's exemplars, a thread a (point, cluster)."""
    var t = _tid()
    var ns = Int(clusters)
    if t >= Int(rows) * ns:
        return
    var r = t // ns
    var c = t - r * ns
    var slot = Int(slot0) + r
    mt_put(dst, (Int(first) + slot) * ns + c, mt_exemplar_min(
        cells, slot * Int(m_in), Int(mt_get(offsets, c)), Int(mt_get(offsets, c + 1))))


# ---------------------------------------------------------------- the table


struct MetricTable(Movable):
    """The training rows' own table (module note); `on` False is the euclidean fit's, which has none."""

    var x: List[DeviceBuffer[DType.float32]]  # the rows (empty: no table)
    var cells: List[DeviceBuffer[DType.float32]]  # cap x m words ('precomputed': the rows' own buffer)
    var words: List[DeviceBuffer[DType.int32]]  # the marks, then one unread word (the list of an unlisted fill)
    var metric: Int
    var m: Int
    var d: Int
    var cap: Int
    var filled: Bool

    def __init__(out self):
        self.x = List[DeviceBuffer[DType.float32]]()
        self.cells = List[DeviceBuffer[DType.float32]]()
        self.words = List[DeviceBuffer[DType.int32]]()
        self.metric = 0
        self.m = 0
        self.d = 0
        self.cap = 0
        self.filled = False

    def on(self) -> Bool:
        return len(self.cells) > 0

    def whole(self) -> Bool:
        return self.cap == self.m


def _rows_held(ctx: DeviceContext, rows: Int, width: Int) raises -> Int:
    """How many of `rows` table rows of `width` words half of the device's free memory holds, at least one."""
    var free = Int(ctx.get_memory_info()[0])
    return max(1, min(rows, (free // 2) // (4 * max(width, 1))))


def metric_table_make(ctx: DeviceContext, x: DeviceBuffer[DType.float32], m: Int, d: Int, metric: Int) raises -> MetricTable:
    """The empty table of the m x d rows `x` under `metric` (a table metric's word: `hdb_metric_check` admitted it). The
    table holds a reference to `x`; for 'precomputed' it takes `x` as its cells and rewrites them."""
    var t = MetricTable()
    t.metric = metric
    t.m = m
    t.d = d
    t.x.append(x.copy())
    if hdb_metric_cell(metric) == PD_PRECOMPUTED:
        t.cap = m
        t.cells.append(x.copy())
    else:
        t.cap = _rows_held(ctx, m, m)
        t.cells.append(ctx.enqueue_create_buffer[DType.float32](t.cap * m))
    var marks = ctx.enqueue_create_buffer[DType.int32](MT_MARKS)
    ctx.enqueue_memset(marks, Int32(0))
    t.words.append(marks^)
    t.words.append(ctx.enqueue_create_buffer[DType.int32](1))
    return t^


@always_inline
def _cell_work[CELL: Int](d: Int) -> Int:
    """The operations of one cell, for the launch bound: a power is a logarithm and an exponential in integer steps."""
    comptime if CELL == PD_PRECOMPUTED:
        return 8
    elif CELL == PD_MINKOWSKI or CELL == PD_HAVERSINE:
        return 128 * d + 128
    else:
        return 8 * d + 64


@always_inline
def mt_per_launch(row_work: Int) -> Int:
    """The rows one launch takes when a row is `row_work` operations (module note THE LAUNCHES)."""
    return max(1, MT_LAUNCH_WORK // max(row_work, 1))


def _fill_launches[CELL: Int](ctx: DeviceContext, t: MetricTable, todo: DeviceBuffer[DType.int32], listed: Bool,
                              first: Int, count: Int) raises:
    var per = mt_per_launch(t.m * _cell_work[CELL](t.d))
    var slot = 0
    while slot < count:  # driver-loop: over the launches
        var rows = min(per, count - slot)
        comptime if CELL == PD_PRECOMPUTED:
            ctx.enqueue_function[mt_mirror_kernel](
                mt_dp(t.cells[0]), mt_dp(t.words[0]), Int32(t.m), Int32(slot), Int32(rows),
                grid_dim=(_grid(rows * t.m), 1, 1), block_dim=(MT_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[mt_fill_kernel[CELL]](
                mt_dp(t.cells[0]), mt_dp(t.x[0]), mt_dp(todo), mt_dp(t.words[0]), Int32(t.m), Int32(t.d), Int32(first),
                Int32(slot), Int32(rows), Int32(1 if listed else 0), hdb_metric_power(t.metric),
                grid_dim=(_grid(rows * t.m), 1, 1), block_dim=(MT_TPB, 1, 1),
            )
        slot += rows
        if slot < count:
            ctx.synchronize()


def _fill(ctx: DeviceContext, t: MetricTable, todo: DeviceBuffer[DType.int32], listed: Bool, first: Int, count: Int) raises:
    """The slots 0 .. count - 1 filled, the metric's kernel chosen once."""
    var cell = hdb_metric_cell(t.metric)
    comptime for c in range(PD_PRECOMPUTED, PD_METRIC_COUNT):
        comptime if hdb_cell_served(c):
            if cell == c:
                _fill_launches[c](ctx, t, todo, listed, first, count)
                return
    raise Error("HDBSCAN: metric word " + String(t.metric) + " has no distance table")


def metric_table_rows(ctx: DeviceContext, mut t: MetricTable, first: Int, count: Int) raises:
    """Rows first .. first + count - 1 (count at most `cap`) stand in the table: row i at slot i of a whole table (all of
    it filled at the first call), else at slot i - first. A whole table is asked from row 0. Queued."""
    if t.whole() and t.filled:
        return
    _fill(ctx, t, t.words[1], False, first, count)
    t.filled = t.whole()


def metric_table_listed(ctx: DeviceContext, mut t: MetricTable, todo: DeviceBuffer[DType.int32], count: Int) raises:
    """The rows todo[0 .. count - 1] (count at most `cap`) stand in the table: row i at slot i of a whole table, else row
    todo[s] at slot s. Queued: the caller keeps `todo` past its own wait."""
    if t.whole():
        metric_table_rows(ctx, t, 0, t.m)
    else:
        _fill(ctx, t, todo, True, 0, count)


def _marks_read(ctx: DeviceContext, marks: DeviceBuffer[DType.int32], metric: Int) raises:
    """The marks home (three words, one wait) and their refusal."""
    var home = List[Int32](length=MT_MARKS, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=marks)
    ctx.synchronize()
    mt_refuse(home, hdb_metric_name(metric))


def metric_table_core(ctx: DeviceContext, mut t: MetricTable, core: DeviceBuffer[DType.float32], k: Int) raises:
    """Every row's distance to its k-th nearest row, the row itself first, into `core`; the table's refusals. Waits."""
    if k < 1 or k > t.m:
        raise Error("hdbscan.metric_table_core: k=" + String(k) + " of " + String(t.m) + " rows")
    var per = mt_per_launch(31 * t.m)
    var first = 0
    while first < t.m:  # driver-loop: over the table's blocks (one, from row 0, when it is whole)
        var count = min(t.cap, t.m - first)
        metric_table_rows(ctx, t, first, count)
        var slot = 0
        while slot < count:  # driver-loop: over the launches
            var rows = min(per, count - slot)
            ctx.synchronize()
            ctx.enqueue_function[mt_core_kernel](
                mt_dp(t.cells[0]), mt_dp(core), Int32(t.m), Int32(k), Int32(first), Int32(slot), Int32(rows),
                grid_dim=(_grid(rows), 1, 1), block_dim=(MT_TPB, 1, 1),
            )
            slot += rows
        ctx.synchronize()
        first += count
    _marks_read(ctx, t.words[0], t.metric)


def metric_table_medoid_costs(ctx: DeviceContext, mut t: MetricTable, labels: DeviceBuffer[DType.int32],
                              probs: DeviceBuffer[DType.float32], cost: DeviceBuffer[DType.float32]) raises:
    """Every row's weighted distance sum over its cluster (`mt_medoid_cost`) into `cost`. Waits."""
    var per = mt_per_launch(4 * t.m)
    var first = 0
    while first < t.m:  # driver-loop: over the table's blocks (one, from row 0, when it is whole)
        var count = min(t.cap, t.m - first)
        metric_table_rows(ctx, t, first, count)
        var slot = 0
        while slot < count:  # driver-loop: over the launches
            var rows = min(per, count - slot)
            ctx.synchronize()
            ctx.enqueue_function[mt_medoid_kernel](
                mt_dp(t.cells[0]), mt_dp(labels), mt_dp(probs), mt_dp(cost), Int32(t.m), Int32(first), Int32(slot),
                Int32(rows),
                grid_dim=(_grid(rows), 1, 1), block_dim=(MT_TPB, 1, 1),
            )
            slot += rows
        ctx.synchronize()
        first += count


# ---------------------------------------------------------------- the queries' tables


def _cross_launches[CELL: Int](ctx: DeviceContext, cells: DeviceBuffer[DType.float32], q: DeviceBuffer[DType.float32],
                               x: DeviceBuffer[DType.float32], marks: DeviceBuffer[DType.int32], m: Int, d: Int,
                               first: Int, count: Int, p: Float32) raises:
    var per = mt_per_launch(m * _cell_work[CELL](d))
    var slot = 0
    while slot < count:  # driver-loop: over the launches
        var rows = min(per, count - slot)
        ctx.enqueue_function[mt_cross_kernel[CELL]](
            mt_dp(cells), mt_dp(q), mt_dp(x), mt_dp(marks), Int32(m), Int32(d), Int32(first), Int32(slot), Int32(rows), p,
            grid_dim=(_grid(rows * m), 1, 1), block_dim=(MT_TPB, 1, 1),
        )
        slot += rows
        ctx.synchronize()


def _cross_fill(ctx: DeviceContext, cells: DeviceBuffer[DType.float32], q: DeviceBuffer[DType.float32],
                x: DeviceBuffer[DType.float32], marks: DeviceBuffer[DType.int32], m: Int, d: Int, first: Int, count: Int,
                metric: Int) raises:
    """The distances of points first .. first + count - 1 of `q` to the m rows of `x`, at slots 0 .. count - 1. Waits."""
    var cell = hdb_metric_cell(metric)
    comptime for c in range(PD_PRECOMPUTED, PD_METRIC_COUNT):
        comptime if hdb_cell_predicts(c):
            if cell == c:
                _cross_launches[c](ctx, cells, q, x, marks, m, d, first, count, hdb_metric_power(metric))
                return
    raise Error("HDBSCAN: metric word " + String(metric) + " places no new point")


def metric_knn_device(ctx: DeviceContext, x: DeviceBuffer[DType.float32], m: Int, q: DeviceBuffer[DType.float32], nq: Int,
                      d: Int, k: Int, metric: Int, dists: DeviceBuffer[DType.float32], inds: DeviceBuffer[DType.int32]) raises:
    """The k nearest of the m x d rows `x` to each of the nq points `q` under a table metric, nearest first and a tie the
    lower row first, left on the device: `dists` and `inds`, nq x k. 1 <= k <= m (the caller's check). Waits."""
    var cap = _rows_held(ctx, nq, m)
    var cells = ctx.enqueue_create_buffer[DType.float32](cap * m)
    var marks = ctx.enqueue_create_buffer[DType.int32](MT_MARKS)
    ctx.enqueue_memset(marks, Int32(0))
    var per = mt_per_launch(4 * k * m)
    var first = 0
    while first < nq:  # driver-loop: over the table's blocks
        var count = min(cap, nq - first)
        _cross_fill(ctx, cells, q, x, marks, m, d, first, count, metric)
        var slot = 0
        while slot < count:  # driver-loop: over the launches
            var rows = min(per, count - slot)
            ctx.enqueue_function[mt_nearest_kernel](
                mt_dp(cells), mt_dp(dists), mt_dp(inds), Int32(m), Int32(k), Int32(first), Int32(slot), Int32(rows),
                grid_dim=(_grid(rows), 1, 1), block_dim=(MT_TPB, 1, 1),
            )
            slot += rows
            ctx.synchronize()
        first += count
    _marks_read(ctx, marks, metric)
    _ = cells^
    _ = marks^


def metric_exemplar_min_device(ctx: DeviceContext, points: DeviceBuffer[DType.float32], n_rows: Int,
                               exemplars: DeviceBuffer[DType.float32], n_ex: Int, d: Int, offsets: DeviceBuffer[DType.int32],
                               clusters: Int, metric: Int, dst: DeviceBuffer[DType.float32]) raises:
    """`exemplar_min_dist_kernel`'s answer (hdbscan/impl/detail/soft_clustering.mojo) under a table metric: the smallest
    distance of each point to each selected cluster's exemplars, n_rows x clusters into `dst`. Waits."""
    var cap = _rows_held(ctx, n_rows, n_ex)
    var cells = ctx.enqueue_create_buffer[DType.float32](cap * max(n_ex, 1))
    var marks = ctx.enqueue_create_buffer[DType.int32](MT_MARKS)
    ctx.enqueue_memset(marks, Int32(0))
    var per = mt_per_launch(2 * n_ex)
    var first = 0
    while first < n_rows:  # driver-loop: over the table's blocks
        var count = min(cap, n_rows - first)
        if n_ex > 0:
            _cross_fill(ctx, cells, points, exemplars, marks, n_ex, d, first, count, metric)
        var slot = 0
        while slot < count:  # driver-loop: over the launches
            var rows = min(per, count - slot)
            ctx.enqueue_function[mt_exemplar_kernel](
                mt_dp(cells), mt_dp(offsets), mt_dp(dst), Int32(n_ex), Int32(clusters), Int32(first), Int32(slot),
                Int32(rows),
                grid_dim=(_grid(rows * clusters), 1, 1), block_dim=(MT_TPB, 1, 1),
            )
            slot += rows
            ctx.synchronize()
        first += count
    _marks_read(ctx, marks, metric)
    _ = cells^
    _ = marks^
