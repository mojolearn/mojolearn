# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The typed host steps of rank_genes_groups(method='logreg') (lane ref-gaps-1, 2026-11-29), no Python object:
the tested cells of a group subset, a CSR X as dense float32 rows, and the per-row ranking of the coefficient
block. The door is bindings/prep_rank_logreg_door.mojo; the native check is
checks/native_tests/rank_logreg_rows_check.mojo. Each step splits its independent units (cell chunks, output
rows, result rows) across the host cores."""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]

#: cells (or rows) per host task of the tested-row scan and of the CSR densification
comptime RANK_ROW_CHUNK = 4096


def rank_tested_rows(codes: Int, n: Int, remap: List[Int32], mut rows: List[Int32], mut sub_codes: List[Int32]):
    """The cells of the tested groups in cell order and their codes among the tested groups (`remap[g]`, -1 for
    an untested group): one counting pass and one writing pass, each over cell chunks on the host cores, with
    the chunk offsets between them (a scan over the chunks)."""
    var tasks = (n + RANK_ROW_CHUNK - 1) // RANK_ROW_CHUNK
    var counts = List[Int](length=tasks + 1, fill=0)
    var cp = _WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var src = _I32P(unsafe_from_address=codes)
    var rp = _I32P(unsafe_from_address=Int(remap.unsafe_ptr()))

    def count(t: Int) {imm cp, imm src, imm rp, imm n}:
        var lo = t * RANK_ROW_CHUNK
        var hi = min(n, lo + RANK_ROW_CHUNK)
        var c = 0
        for i in range(lo, hi):  # driver-loop: over one chunk of cells (a count of the tested ones)
            if rp[unsafe_offset=Int(src[unsafe_offset=i])] >= 0:
                c += 1
        cp[unsafe_offset=t + 1] = c

    host_parallelize(count, tasks, 2 * n)
    for t in range(tasks):  # small-loop(the chunk offsets: one add per chunk of cells)
        counts[t + 1] += counts[t]
    var total = counts[tasks]
    rows = List[Int32](length=total, fill=0)
    sub_codes = List[Int32](length=total, fill=0)
    var dp = _I32P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var sp = _I32P(unsafe_from_address=Int(sub_codes.unsafe_ptr()))

    def fill(t: Int) {imm cp, imm src, imm rp, imm dp, imm sp, imm n}:
        var lo = t * RANK_ROW_CHUNK
        var hi = min(n, lo + RANK_ROW_CHUNK)
        var at = cp[unsafe_offset=t]
        for i in range(lo, hi):  # driver-loop: over one chunk of cells (the tested ones written in order)
            var g = rp[unsafe_offset=Int(src[unsafe_offset=i])]
            if g >= 0:
                dp[unsafe_offset=at] = Int32(i)
                sp[unsafe_offset=at] = g
                at += 1

    host_parallelize(fill, tasks, 2 * n)
    _ = len(counts)
    _ = len(remap)


def rank_csr_dense(indptr: Int, indices: Int, data: Int, d: Int, rows: Int, m: Int, dst: Int):
    """Rows of a CSR X as dense float32 rows at `dst` (m x d): output row r is source row `rows[r]` (int32 ids at
    `rows`, or r itself when `rows` is 0), zeros then each stored entry ADDED in stored order (a duplicate column
    sums, as scipy's toarray). One task per chunk of output rows."""
    var ip = _I32P(unsafe_from_address=indptr)
    var ix = _I32P(unsafe_from_address=indices)
    var dv = _F32P(unsafe_from_address=data)
    var op = _F32P(unsafe_from_address=dst)
    var rid = _I32P(unsafe_from_address=rows)
    var has_rows = rows != 0
    var tasks = (m + RANK_ROW_CHUNK - 1) // RANK_ROW_CHUNK

    def unit(t: Int) {imm ip, imm ix, imm dv, imm op, imm rid, imm has_rows, imm d, imm m}:
        var lo = t * RANK_ROW_CHUNK
        var hi = min(m, lo + RANK_ROW_CHUNK)
        for r in range(lo, hi):  # driver-loop: over one chunk of output rows (each written whole by this task)
            var s = Int(rid[unsafe_offset=r]) if has_rows else r
            var base = r * d
            for j in range(d):  # the row's zeros
                op[unsafe_offset=base + j] = Float32(0)
            for e in range(Int(ip[unsafe_offset=s]), Int(ip[unsafe_offset=s + 1])):  # the row's stored entries, in stored order
                op[unsafe_offset=base + Int(ix[unsafe_offset=e])] += dv[unsafe_offset=e]

    host_parallelize(unit, tasks, 2 * m)


def rank_rows_sorted(scores: Int, rows: Int, d: Int, by_abs: Bool, width: Int, names: Int, sorted_scores: Int):
    """PACK: per row of the rows x d float32 `scores`, the gene indices by score descending (`by_abs`: by
    |score|; the score itself is written with its sign), a tie by the lower index, the first `width` of them
    (int32 at `names`, float32 at `sorted_scores`, rows x width). One host task per row."""
    var sp = _F32P(unsafe_from_address=scores)
    var np = _I32P(unsafe_from_address=names)
    var op = _F32P(unsafe_from_address=sorted_scores)

    def row(j: Int) {imm sp, imm np, imm op, imm d, imm by_abs, imm width}:
        var order = List[Int](length=d, fill=0)
        for c in range(d):  # this row's gene indices
            order[c] = c
        var keys = sp.unsafe_offset(j * d)

        def less(a: Int, b: Int) {imm keys, imm by_abs} -> Bool:
            var ka = abs(keys[unsafe_offset=a]) if by_abs else keys[unsafe_offset=a]
            var kb = abs(keys[unsafe_offset=b]) if by_abs else keys[unsafe_offset=b]
            if ka != kb:
                return ka > kb
            return a < b

        var part = Span(unsafe_ptr=order.unsafe_ptr(), length=d)
        sort(part, less)
        for c in range(width):  # the row's first `width` genes
            np[unsafe_offset=j * width + c] = Int32(order[c])
            op[unsafe_offset=j * width + c] = keys[unsafe_offset=order[c]]
        _ = len(order)

    host_parallelize(row, rows, 32 * rows * d)

