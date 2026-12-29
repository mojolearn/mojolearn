# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A precomputed affinity's symmetry over HOST words (audit w1025a, 2026-12-28; the rule and its cells:
spectral/symmetric_cells.mojo): the dense matrix of a CPU library, whose fit reads its entries as triples, and the
stored triples of a sparse matrix on every library, whose words are the caller's. A dense matrix of a GPU library is
tested on the device, in the pass that refuses it (spectral/impl/sparse/linalg/detail/dense_graph.mojo).

  symmetric_dense_host     whether the n x n matrix is symmetric within the tolerance
  symmetric_dense_average  0.5 (A + A.T) of it as float32 words
  symmetric_triples        the triples of 0.5 (A + A.T) when a sparse matrix is not symmetric

PARALLEL: the dense passes over 64 x 64 tiles (a cell and the one across the diagonal lie n words apart), a block of rows
an item; the sparse ones over the stored entries, each looked up in its transpose's row. The order of nothing here is
summed, so the split moves no bit. Once per fit of a precomputed affinity, after its refusals. No state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.hostptr import read_f32, read_i32
from spectral.impl.sparse.coo import CooGraph
from spectral.impl.sparse.op.coo_ops import coo_sort
from spectral.spectral_preparation_api import SpectralCOOStorage
from spectral.symmetric_cells import symmetric_average, symmetric_dense_close, symmetric_sparse_close

comptime _TILE = 64


def symmetric_dense_host[dt: DType](address: Int, n: Int) -> Bool:
    """Whether the n x n matrix of `dt` words at `address` is symmetric within the tolerance, asked of the float32 words
    the solve reads."""
    if n < 2:
        return True
    var cells = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)
    var tiles = (n + _TILE - 1) // _TILE
    var uneven = List[UInt8](length=tiles, fill=UInt8(0))
    var told = uneven.unsafe_ptr()

    def _rows(b: Int) {imm cells, imm n, imm tiles, imm told}:
        var apart = False
        for q in range(b, tiles):
            for i in range(b * _TILE, min((b + 1) * _TILE, n)):
                for j in range(max(q * _TILE, i + 1), min((q + 1) * _TILE, n)):
                    if not symmetric_dense_close(cells[unsafe_offset=i * n + j].cast[DType.float32](),
                                                 cells[unsafe_offset=j * n + i].cast[DType.float32]()):
                        apart = True
        if apart:
            told.unsafe_store(b, UInt8(1))

    host_parallelize(_rows, tiles, n * n)
    var even = True
    for b in range(tiles):  # small-loop(one word per block of 64 rows)
        if uneven[b] != UInt8(0):
            even = False
    return even


def symmetric_dense_average[dt: DType](address: Int, n: Int) -> List[Float32]:
    """0.5 (A + A.T) of the n x n matrix of `dt` words at `address`."""
    var cells = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=address)
    var average = List[Float32](length=max(n * n, 1), fill=Float32(0.0))
    var dst = average.unsafe_ptr()
    var tiles = (n + _TILE - 1) // _TILE

    def _rows(b: Int) {imm cells, imm n, imm tiles, imm dst}:
        for q in range(tiles):
            for i in range(b * _TILE, min((b + 1) * _TILE, n)):
                for j in range(q * _TILE, min((q + 1) * _TILE, n)):
                    dst.unsafe_store(i * n + j, symmetric_average(cells[unsafe_offset=i * n + j].cast[DType.float32](),
                                                                  cells[unsafe_offset=j * n + i].cast[DType.float32]()))

    host_parallelize(_rows, tiles, 2 * n * n)
    _ = len(average)  # written through `dst` above
    return average^


def _entry_at(cols: List[Int32], starts: List[Int], row: Int, col: Int) -> Int:
    """The place of entry (row, col) in the triples sorted by row and column, or -1."""
    var lo = starts[row]
    var hi = starts[row + 1]
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(cols[mid]) < col:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < starts[row + 1] and Int(cols[lo]) == col else -1


def symmetric_triples(rows: Int, columns: Int, values: Int, count: Int, n: Int, mut made: SpectralCOOStorage) raises -> Bool:
    """The `count` triples (int32, int32, float32 at the three addresses) of a sparse n x n affinity: True, and `made` is
    left alone, when it is symmetric within the tolerance, else False and `made` holds the triples of 0.5 (A + A.T). A
    matrix that stores a cell twice or a cell outside the square answers True too: the fit refuses it in its own words."""
    var tasks = max(host_predict_task_count_work(count, 8 * count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var flags = List[UInt8](length=tasks, fill=UInt8(0))  # a word a task
    var told = flags.unsafe_ptr()
    var given_rows = read_i32(rows, count)
    var given_columns = read_i32(columns, count)

    def _outside(task: Int) {imm given_rows, imm given_columns, imm n, imm count, imm chunk, imm told}:
        for e in range(task * chunk, min((task + 1) * chunk, count)):  # this task's entries
            if given_rows[e] < 0 or Int(given_rows[e]) >= n or given_columns[e] < 0 or Int(given_columns[e]) >= n:
                told.unsafe_store(task, UInt8(1))

    host_parallelize(_outside, tasks)
    if _any(flags):
        return True
    var graph = coo_sort(CooGraph(n, given_rows^, given_columns^, read_f32(values, count)))
    # the rows' starts: the first entry of a row writes its own and those of the empty rows before it
    var starts = List[Int](length=n + 1, fill=0)
    var starts_at = starts.unsafe_ptr()

    def _lines(task: Int) {imm graph, imm count, imm chunk, imm starts_at, imm told}:
        for e in range(task * chunk, min((task + 1) * chunk, count)):  # this task's entries
            var row = Int(graph.rows[e])
            var before = Int(graph.rows[e - 1]) if e > 0 else -1
            if row == before and graph.cols[e] == graph.cols[e - 1]:
                told.unsafe_store(task, UInt8(1))
            for r in range(before + 1, row + 1):
                starts_at.unsafe_store(r, e)

    host_parallelize(_lines, tasks)
    if _any(flags):
        return True
    for r in range((Int(graph.rows[count - 1]) if count > 0 else -1) + 1, n + 1):  # small-loop(the empty rows at the end)
        starts[r] = count
    # each entry against the one across the diagonal, 0 where none is stored
    var average = List[Float32](length=count, fill=Float32(0.0))
    var alone = List[UInt8](length=count, fill=UInt8(0))
    var places = List[Int](length=tasks, fill=0)  # how many of a task's entries stand alone, then where theirs go
    var average_at = average.unsafe_ptr()
    var alone_at = alone.unsafe_ptr()
    var places_at = places.unsafe_ptr()

    def _entries(task: Int) {imm graph, imm starts, imm count, imm chunk, imm average_at, imm alone_at, imm places_at,
                             imm told}:
        var apart = False
        var single = 0
        for e in range(task * chunk, min((task + 1) * chunk, count)):
            var across = _entry_at(graph.cols, starts, Int(graph.cols[e]), Int(graph.rows[e]))
            var other = graph.vals[across] if across >= 0 else Float32(0.0)
            if not symmetric_sparse_close(graph.vals[e], other):
                apart = True
            average_at.unsafe_store(e, symmetric_average(graph.vals[e], other))
            if across < 0:
                alone_at.unsafe_store(e, UInt8(1))
                single += 1
        places_at.unsafe_store(task, single)
        if apart:
            told.unsafe_store(task, UInt8(1))

    host_parallelize(_entries, tasks)
    if not _any(flags):
        return True
    var total = count
    for t in range(tasks):  # small-loop(one word per task)
        var single = places[t]
        places[t] = total
        total += single
    made = SpectralCOOStorage(total)
    var to_rows = made.rows.unsafe_ptr()
    var to_columns = made.columns.unsafe_ptr()
    var to_values = made.values.unsafe_ptr()

    def _made(task: Int) {imm graph, imm average, imm alone, imm places, imm count, imm chunk, imm to_rows,
                          imm to_columns, imm to_values}:
        # the averaged triples, and behind them the cells only the transpose stores, in the entries' order
        var at = places[task]
        for e in range(task * chunk, min((task + 1) * chunk, count)):  # this task's entries
            to_rows.unsafe_store(e, graph.rows[e])
            to_columns.unsafe_store(e, graph.cols[e])
            to_values.unsafe_store(e, average[e])
            if alone[e] != UInt8(0):
                to_rows.unsafe_store(at, graph.cols[e])
                to_columns.unsafe_store(at, graph.rows[e])
                to_values.unsafe_store(at, average[e])
                at += 1

    host_parallelize(_made, tasks)
    return False


def _any(flags: List[UInt8]) -> Bool:
    """Whether a task raised its word."""
    for t in range(len(flags)):  # small-loop(one word per task)
        if flags[t] != UInt8(0):
            return True
    return False
