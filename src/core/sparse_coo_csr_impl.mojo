# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native COO -> CSR for a caller's sparse input (lane P1, audit A #3): the
# (row, col, value) entries of an exact SciPy COO/CSC container (read from its
# stored buffers, bindings/cfb_sparse_read.mojo) grouped by row with a stable
# counting sort, split across the host's cores. It replaces the call to the
# caller's own `tocsr()` (SciPy's Python conversion) inside the native
# operation. `sparse_coo_to_csr` keeps the stored order within a row and keeps
# duplicates; `sparse_coo_to_csr_summed` (below) merges them as `tocsr()` does,
# and `sparse_dense_row_counts` / `sparse_dense_fill` take the nonzeros of a
# natively densified BSR / DIA / DOK / LIL container.
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
# Scalar operations of one entry in a pass (core/host_predict_threads.mojo's
# unit): the counting sort's two passes load a row and a column, test them and
# raise or read a histogram word at a scattered address; a plain pass over
# entries or rows is a load, a test, a store and the index steps. The task
# counts move no word: the sort is stable whatever its chunks are.
comptime _SORT_ENTRY_WORK = 16
comptime _WORD_WORK = 8
# The per-task row histograms hold tasks * (rows + 1) int32 words; the task
# count is capped so they stay within this many bytes (memory reasoning: a
# very tall matrix uses fewer tasks rather than gigabytes of counters).
comptime _COUNTER_BYTES = 256 * 1024 * 1024


def sparse_coo_to_csr(n_rows: Int, n_cols: Int, nnz: Int, rows_addr: Int, cols_addr: Int, vals_addr: Int,
                      indptr_out: Int, indices_out: Int, vals_out: Int) -> Int:
    """`sparse_coo_to_csr_of[False]`: the grouping without source positions (every caller before lane sparse; the
    same instantiated body, so they do the same work)."""
    return sparse_coo_to_csr_of[False](n_rows, n_cols, nnz, rows_addr, cols_addr, vals_addr, indptr_out, indices_out,
                                       vals_out, 0)


def sparse_csc_to_csr[POS: Bool](n_rows: Int, n_cols: Int, nnz: Int, colptr_addr: Int, rowidx_addr: Int,
                                 vals_addr: Int, indptr_out: Int, indices_out: Int, vals_out: Int,
                                 pos_out: Int) -> Int:
    """A CSC (int32 column offsets at `colptr_addr`, int32 rows at `rowidx_addr`, float32 values at `vals_addr`,
    skipped when 0; structure already checked) as CSR, by the stable counting sort above over the entries in stored
    (column) order (lane sparse, docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.2 KERNEL "a CSC transposed into CSR by a
    stable counting sort"): within a row the columns come out ascending and a repeated (row, col) keeps its stored
    order, so a canonical CSC gives a canonical CSR and no sort inside a row is needed. `POS`: `pos_out` receives,
    per CSR entry, its CSC position (a transform whose result has the input's structure writes its values back in
    the caller's order). Returns 0, or 1 on a bound failure. One expansion of the column of every entry (nnz int32
    words), then the grouping; both split across the host's cores."""
    var cols = List[Int32](length=max(nnz, 1), fill=0)
    if nnz > 0:
        _expand_major(n_cols, nnz, _I32P(unsafe_from_address=colptr_addr), _I32P(unsafe_from_address=Int(cols.unsafe_ptr())))
    var status = sparse_coo_to_csr_of[POS](n_rows, n_cols, nnz, rowidx_addr, Int(cols.unsafe_ptr()), vals_addr,
                                           indptr_out, indices_out, vals_out, pos_out)
    _ = len(cols)  # read through its address above
    return status


def sparse_coo_to_csr_of[POS: Bool](n_rows: Int, n_cols: Int, nnz: Int, rows_addr: Int, cols_addr: Int,
                                    vals_addr: Int, indptr_out: Int, indices_out: Int, vals_out: Int,
                                    pos_out: Int) -> Int:
    """Group the `nnz` int32 (row, col) entries at `rows_addr`/`cols_addr`
    (and their float32 values at `vals_addr`, skipped when 0) by row:
    `indptr_out` gets `n_rows + 1` int32 offsets, `indices_out` the columns
    and `vals_out` the values in row order, entries of one row in their
    input order. 0 on success; 1 when a row is outside `[0, n_rows)` or a
    column outside `[0, n_cols)` (outputs then partly written)."""
    if n_rows < 1 or n_cols < 1 or nnz < 0 or n_rows > 2147483647 or n_cols > 2147483647 or nnz > 2147483647:
        return 1
    var ip = _I32P(unsafe_from_address=indptr_out)
    if nnz == 0:
        for r in range(n_rows + 1):  # driver-loop: zero offsets of an empty matrix
            ip.unsafe_store(r, Int32(0))
        return 0
    var tasks = host_predict_task_count_work(nnz, _SORT_ENTRY_WORK * nnz)
    var cap = _COUNTER_BYTES // ((n_rows + 1) * 4)
    if tasks > cap:
        tasks = cap
    if tasks < 1:
        tasks = 1
    var chunk = (nnz + tasks - 1) // tasks
    # counts[t * n_rows + r]: entries of row r in task t's chunk, then the
    # output position of task t's next entry of row r.
    var counts = List[Int32](length=tasks * n_rows, fill=0)
    var cp = counts.unsafe_ptr()
    var failed = List[Int](length=tasks, fill=0)
    var fp = failed.unsafe_ptr()
    var rp = _I32P(unsafe_from_address=rows_addr)
    var colp = _I32P(unsafe_from_address=cols_addr)

    def _count_task(t: Int) {imm cp, imm fp, imm rp, imm colp, imm chunk, imm nnz, imm n_rows, imm n_cols}:
        var lo = t * chunk
        var hi = lo + chunk
        if hi > nnz:
            hi = nnz
        var base = t * n_rows
        for j in range(lo, hi):
            var r = Int(rp[unsafe_offset=j])
            var c = Int(colp[unsafe_offset=j])
            if r < 0 or r >= n_rows or c < 0 or c >= n_cols:
                fp.unsafe_store(t, 1)
                return
            cp.unsafe_store(base + r, cp[unsafe_offset=base + r] + 1)

    if tasks == 1:
        _count_task(0)
    else:
        host_parallelize(_count_task, tasks)
    for t in range(tasks):  # small-loop(tasks: at most one per core): the failure words of the join
        if failed[t] != 0:
            return 1
    # Row totals, row blocks across the cores.
    var row_tasks = host_predict_task_count_work(n_rows, n_rows * (4 * tasks + 4))  # a row: its word of every task
    var row_chunk = (n_rows + row_tasks - 1) // row_tasks

    def _total_task(b: Int) {imm cp, imm ip, imm row_chunk, imm n_rows, imm tasks}:
        var lo = b * row_chunk
        var hi = lo + row_chunk
        if hi > n_rows:
            hi = n_rows
        for r in range(lo, hi):
            var total = Int32(0)
            for t in range(tasks):
                total += cp[unsafe_offset=t * n_rows + r]
            ip.unsafe_store(r + 1, total)

    if row_tasks == 1:
        _total_task(0)
    else:
        host_parallelize(_total_task, row_tasks)
    # The exclusive scan over rows: one pass of n_rows additions, a running
    # sum whose every step needs the previous one.
    ip.unsafe_store(0, Int32(0))
    for r in range(n_rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        ip.unsafe_store(r + 1, ip[unsafe_offset=r + 1] + ip[unsafe_offset=r])

    # Each task's starting position in each row, row blocks across the cores.
    def _offset_task(b: Int) {imm cp, imm ip, imm row_chunk, imm n_rows, imm tasks}:
        var lo = b * row_chunk
        var hi = lo + row_chunk
        if hi > n_rows:
            hi = n_rows
        for r in range(lo, hi):
            var at = ip[unsafe_offset=r]
            for t in range(tasks):
                var here = cp[unsafe_offset=t * n_rows + r]
                cp.unsafe_store(t * n_rows + r, at)
                at += here

    if row_tasks == 1:
        _offset_task(0)
    else:
        host_parallelize(_offset_task, row_tasks)
    var ix = _I32P(unsafe_from_address=indices_out)
    var vi = _F32P(unsafe_from_address=vals_addr)
    var vo = _F32P(unsafe_from_address=vals_out)
    var with_values = vals_addr != 0 and vals_out != 0
    var po = _I32P(unsafe_from_address=pos_out)

    def _scatter_task(t: Int) {imm cp, imm rp, imm colp, imm ix, imm vi, imm vo, imm po, imm with_values,
                               imm chunk, imm nnz, imm n_rows}:
        var lo = t * chunk
        var hi = lo + chunk
        if hi > nnz:
            hi = nnz
        var base = t * n_rows
        for j in range(lo, hi):
            var r = Int(rp[unsafe_offset=j])
            var at = Int(cp[unsafe_offset=base + r])
            cp.unsafe_store(base + r, Int32(at + 1))
            ix.unsafe_store(at, colp[unsafe_offset=j])
            if with_values:
                vo.unsafe_store(at, vi[unsafe_offset=j])
            comptime if POS:
                po.unsafe_store(at, Int32(j))  # the entry's source position (lane sparse; compiled out without POS)

    if tasks == 1:
        _scatter_task(0)
    else:
        host_parallelize(_scatter_task, tasks)
    _ = len(counts)
    _ = len(failed)
    return 0


# ------------------------------------------------- duplicates summed, dense
# Integration lane i2 (2026-11-09), correction to P1_NEIGHBORS_GRAPH_TOCSR:
# SciPy's `coo.tocsr()` SUMS duplicate (row, col) entries; the grouping above
# keeps them, so a graph built from a COO adjacency with repeated edges gave
# wrong PageRank weights and degrees. `sparse_coo_to_csr_summed` groups the
# entries by column, then by row (two stable counting sorts, so entries of one
# row come out in ascending column and repeated (row, col) entries in their
# stored order), then merges each run of one column into one entry whose value
# is the sum of the run IN STORED ORDER, left to right: one fixed order on
# every host, so the same bits wherever it runs.


def sparse_expand_major(n_major: Int, nnz: Int, ptr_addr: Int, out_addr: Int):
    """`_expand_major` by addresses (lane sparse: core/sparse_admit.mojo turns a CSC into the (row, col) entries the
    summed grouping takes)."""
    _expand_major(n_major, nnz, _I32P(unsafe_from_address=ptr_addr), _I32P(unsafe_from_address=out_addr))


def _expand_major(n_major: Int, nnz: Int, ptr: _I32P, out_major: _I32P):
    """`out_major[k] = c` for every k in `[ptr[c], ptr[c + 1])`, column blocks
    across the cores."""
    var split = _row_blocks(n_major, n_major + nnz)
    var blocks = split[0]
    var chunk = split[1]

    def _task(b: Int) {imm ptr, imm out_major, imm chunk, imm n_major}:
        var lo = b * chunk
        var hi = lo + chunk
        if hi > n_major:
            hi = n_major
        for c in range(lo, hi):
            for k in range(Int(ptr[unsafe_offset=c]), Int(ptr[unsafe_offset=c + 1])):
                out_major.unsafe_store(k, Int32(c))

    if blocks == 1:
        _task(0)
    else:
        host_parallelize(_task, blocks)


def _row_blocks(n_rows: Int, work: Int) -> Tuple[Int, Int]:
    """(blocks, rows per block) for a pass over rows that touches `work`
    words in all, across the cores (the one grain rule, `_WORD_WORK` a
    word; never more blocks than rows)."""
    var blocks = host_predict_task_count_work(n_rows, _WORD_WORK * work)
    return (blocks, (n_rows + blocks - 1) // blocks)


def sparse_coo_to_csr_summed(n_rows: Int, n_cols: Int, nnz: Int, rows_addr: Int, cols_addr: Int, vals_addr: Int,
                             indptr_out: Int, indices_out: Int, vals_out: Int) -> Int:
    """`sparse_coo_to_csr` with duplicate (row, col) entries merged, as
    SciPy's `coo.tocsr()` does: `indptr_out` gets `n_rows + 1` offsets, the
    first m words of `indices_out` (and of `vals_out`, when both value
    addresses are nonzero) the ascending columns of each row and the summed
    values. `indices_out` / `vals_out` must hold `nnz` words. Returns m
    (the entry count after merging), or -1 when an entry lies outside the
    shape."""
    if n_rows < 1 or n_cols < 1 or nnz < 0 or nnz > 2147483647:
        return -1
    var with_values = vals_addr != 0 and vals_out != 0
    var nv = nnz if with_values else 0
    # Pass 1: grouped by column (rows as the minor index), stored order kept.
    var tptr = List[Int32](length=n_cols + 1, fill=0)
    var trow = List[Int32](length=nnz, fill=0)
    var tval = List[Float32](length=nv, fill=0)
    if sparse_coo_to_csr(n_cols, n_rows, nnz, cols_addr, rows_addr, vals_addr if with_values else 0,
                         Int(tptr.unsafe_ptr()), Int(trow.unsafe_ptr()),
                         Int(tval.unsafe_ptr()) if with_values else 0) != 0:
        return -1
    var tcol = List[Int32](length=nnz, fill=0)
    _expand_major(n_cols, nnz, _I32P(unsafe_from_address=Int(tptr.unsafe_ptr())),
                  _I32P(unsafe_from_address=Int(tcol.unsafe_ptr())))
    # Pass 2: grouped by row; within a row ascending column, ties in stored order.
    var gptr = List[Int32](length=n_rows + 1, fill=0)
    var gcol = List[Int32](length=nnz, fill=0)
    var gval = List[Float32](length=nv, fill=0)
    if sparse_coo_to_csr(n_rows, n_cols, nnz, Int(trow.unsafe_ptr()), Int(tcol.unsafe_ptr()),
                         Int(tval.unsafe_ptr()) if with_values else 0,
                         Int(gptr.unsafe_ptr()), Int(gcol.unsafe_ptr()),
                         Int(gval.unsafe_ptr()) if with_values else 0) != 0:
        return -1
    var gp = _I32P(unsafe_from_address=Int(gptr.unsafe_ptr()))
    var gc = _I32P(unsafe_from_address=Int(gcol.unsafe_ptr()))
    var gv = _F32P(unsafe_from_address=Int(gval.unsafe_ptr()))
    var ip = _I32P(unsafe_from_address=indptr_out)
    var ix = _I32P(unsafe_from_address=indices_out)
    var vo = _F32P(unsafe_from_address=vals_out)
    var split = _row_blocks(n_rows, n_rows + nnz)
    var blocks = split[0]
    var row_chunk = split[1]

    # Distinct columns per row.
    def _count_task(b: Int) {imm gp, imm gc, imm ip, imm row_chunk, imm n_rows}:
        var lo = b * row_chunk
        var hi = lo + row_chunk
        if hi > n_rows:
            hi = n_rows
        for r in range(lo, hi):
            var start = Int(gp[unsafe_offset=r])
            var stop = Int(gp[unsafe_offset=r + 1])
            var distinct = 0
            for k in range(start, stop):
                if k == start or gc[unsafe_offset=k] != gc[unsafe_offset=k - 1]:
                    distinct += 1
            ip.unsafe_store(r + 1, Int32(distinct))

    if blocks == 1:
        _count_task(0)
    else:
        host_parallelize(_count_task, blocks)
    ip.unsafe_store(0, Int32(0))
    for r in range(n_rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        ip.unsafe_store(r + 1, ip[unsafe_offset=r + 1] + ip[unsafe_offset=r])

    # One entry per run; the run's values summed in stored order.
    def _fill_task(b: Int) {imm gp, imm gc, imm gv, imm ip, imm ix, imm vo, imm with_values, imm row_chunk, imm n_rows}:
        var lo = b * row_chunk
        var hi = lo + row_chunk
        if hi > n_rows:
            hi = n_rows
        for r in range(lo, hi):
            var start = Int(gp[unsafe_offset=r])
            var stop = Int(gp[unsafe_offset=r + 1])
            var at = Int(ip[unsafe_offset=r]) - 1
            for k in range(start, stop):
                if k == start or gc[unsafe_offset=k] != gc[unsafe_offset=k - 1]:
                    at += 1
                    ix.unsafe_store(at, gc[unsafe_offset=k])
                    if with_values:
                        vo.unsafe_store(at, gv[unsafe_offset=k])
                elif with_values:
                    vo.unsafe_store(at, vo[unsafe_offset=at] + gv[unsafe_offset=k])

    if blocks == 1:
        _fill_task(0)
    else:
        host_parallelize(_fill_task, blocks)
    _ = len(tptr)
    _ = len(trow)
    _ = len(tval)
    _ = len(tcol)
    _ = len(gptr)
    _ = len(gcol)
    _ = len(gval)
    return Int(ip[unsafe_offset=n_rows])


def sparse_dense_row_counts[D: DType = DType.float32](n_rows: Int, n_cols: Int, dense_addr: Int, indptr_out: Int) -> Int:
    """`indptr_out` (`n_rows + 1` int32 offsets) of the nonzero entries of the
    C-order `n_rows` x `n_cols` matrix of numbers D (float32, or float64) at `dense_addr` (a value is
    stored when it is not 0; NaN is stored); returns their count. Row blocks
    across the cores, then one serial prefix."""
    var dp = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dense_addr)
    var ip = _I32P(unsafe_from_address=indptr_out)
    var split = _row_blocks(n_rows, n_rows * n_cols)
    var row_chunk = split[1]

    def _task(b: Int) {imm dp, imm ip, imm row_chunk, imm n_rows, imm n_cols}:
        var lo = b * row_chunk
        var hi = lo + row_chunk
        if hi > n_rows:
            hi = n_rows
        for r in range(lo, hi):
            var count = 0
            for c in range(n_cols):
                if dp[unsafe_offset=r * n_cols + c] != 0:
                    count += 1
            ip.unsafe_store(r + 1, Int32(count))

    if split[0] == 1:
        _task(0)
    else:
        host_parallelize(_task, split[0])
    ip.unsafe_store(0, Int32(0))
    for r in range(n_rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        ip.unsafe_store(r + 1, ip[unsafe_offset=r + 1] + ip[unsafe_offset=r])
    return Int(ip[unsafe_offset=n_rows])


def sparse_dense_fill[D: DType = DType.float32](n_rows: Int, n_cols: Int, dense_addr: Int, indptr_addr: Int, indices_out: Int, vals_out: Int):
    """The nonzero entries counted by `sparse_dense_row_counts`, row by row in
    ascending column: columns into `indices_out`, values into `vals_out`
    (skipped when 0)."""
    var dp = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dense_addr)
    var ip = _I32P(unsafe_from_address=indptr_addr)
    var ix = _I32P(unsafe_from_address=indices_out)
    var vo = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=vals_out)
    var with_values = vals_out != 0
    var split = _row_blocks(n_rows, n_rows * n_cols)
    var row_chunk = split[1]

    def _task(b: Int) {imm dp, imm ip, imm ix, imm vo, imm with_values, imm row_chunk, imm n_rows, imm n_cols}:
        var lo = b * row_chunk
        var hi = lo + row_chunk
        if hi > n_rows:
            hi = n_rows
        for r in range(lo, hi):
            var at = Int(ip[unsafe_offset=r])
            for c in range(n_cols):
                var v = dp[unsafe_offset=r * n_cols + c]
                if v != 0:
                    ix.unsafe_store(at, Int32(c))
                    if with_values:
                        vo.unsafe_store(at, v)
                    at += 1

    if split[0] == 1:
        _task(0)
    else:
        host_parallelize(_task, split[0])
