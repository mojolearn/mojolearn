# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The structure of a caller's CSR, checked ONCE at admission (lane
sc-hotpath-fix-1, 2026-11-28; change-audit P item 5): the kernels that follow
index DATA and the columns by `indptr` and `indices` and do not test them.

Refused, in this order:
  1. `indptr[0] != 0`;
  2. `indptr[n] != nnz`;
  3. an offset that decreases, or lies outside `[0, nnz]`;
  4. a column outside `[0, d)`.

SPLIT ACROSS THE HOST CORES: the offsets over row chunks, then (only when the
offsets passed, so no column is read through a bad offset and the work is
bounded by `nnz`) the columns over entry chunks. Each task writes one word of
its own; the answer is the smallest refusal code any task found, so it does
not depend on the task order. No allocation beyond one word per task, no
Python, no device. No module state.
"""
from std.sys.info import num_physical_cores
from core.host_parallel import host_parallelize

comptime _WP = MutPointer[Int, MutUntrackedOrigin]

comptime CSR_STRUCTURE_OK = 0
comptime CSR_STRUCTURE_FIRST = 1
comptime CSR_STRUCTURE_LAST = 2
comptime CSR_STRUCTURE_OFFSETS = 3
comptime CSR_STRUCTURE_COLUMN = 4

#: The fewest words a host task takes: below it a split costs more than the scan (a size rule over the
#: word count, the grain of core/sparse_coo_csr_impl.mojo's tasks; not a dataset shape).
comptime _MIN_WORDS_PER_TASK = 65536


def _tasks(words: Int) -> Int:
    var tasks = (words + _MIN_WORDS_PER_TASK - 1) // _MIN_WORDS_PER_TASK
    var cores = num_physical_cores()
    if tasks > cores:
        tasks = cores
    return tasks if tasks > 1 else 1


def csr_structure_code(indptr_address: Int, indices_address: Int, n: Int, d: Int, nnz: Int) -> Int:
    """`CSR_STRUCTURE_OK`, or the first refusal of the module docstring for
    the CSR whose `n + 1` int32 offsets are at `indptr_address` and whose
    `nnz` int32 columns are at `indices_address` (`d` columns)."""
    return csr_structure_code_of[DType.int32, DType.int32](indptr_address, indices_address, n, d, nnz)


def csr_structure_code_of[IP: DType, IX: DType](
    indptr_address: Int, indices_address: Int, n: Int, d: Int, nnz: Int,
) -> Int:
    """`csr_structure_code` for offsets of type IP and columns of type IX (int32 or int64 each: lane scvi-3,
    the SCVI door admits scipy's and AnnData's int64 index arrays as they are; the int32 form is the same body
    instantiated, so its callers do the same work)."""
    if n < 0 or nnz < 0:
        return CSR_STRUCTURE_OFFSETS
    var ip = MutPointer[Scalar[IP], MutUntrackedOrigin](unsafe_from_address=indptr_address)
    if Int(ip.unsafe_load(0)) != 0:
        return CSR_STRUCTURE_FIRST
    if Int(ip.unsafe_load(n)) != nnz:
        return CSR_STRUCTURE_LAST
    var rt = _tasks(n)
    var rchunk = (n + rt - 1) // rt if n > 0 else 1
    var rbad = List[Int](length=rt, fill=0)
    var rp = _WP(unsafe_from_address=Int(rbad.unsafe_ptr()))

    def offsets(t: Int) {imm ip, imm rp, imm rchunk, imm n, imm nnz}:
        var hi = min(t * rchunk + rchunk, n)
        var bad = 0
        for r in range(t * rchunk, hi):  # this task's rows: one pair of offsets each
            var a = Int(ip.unsafe_load(r))
            var b = Int(ip.unsafe_load(r + 1))
            if a < 0 or b < a or b > nnz:
                bad = 1
        rp.unsafe_store(t, bad)

    host_parallelize(offsets, rt)
    var offsets_bad = False
    for t in range(rt):  # small-loop(one word per task, at most the core count)
        if rbad[t] != 0:
            offsets_bad = True
    _ = len(rbad)
    if offsets_bad:
        return CSR_STRUCTURE_OFFSETS
    if nnz == 0:
        return CSR_STRUCTURE_OK
    var cp = MutPointer[Scalar[IX], MutUntrackedOrigin](unsafe_from_address=indices_address)
    var ct = _tasks(nnz)
    var cchunk = (nnz + ct - 1) // ct
    var cbad = List[Int](length=ct, fill=0)
    var bp = _WP(unsafe_from_address=Int(cbad.unsafe_ptr()))

    def columns(t: Int) {imm cp, imm bp, imm cchunk, imm nnz, imm d}:
        var hi = min(t * cchunk + cchunk, nnz)
        var bad = 0
        for e in range(t * cchunk, hi):  # this task's entries: one column each
            var c = Int(cp.unsafe_load(e))
            if c < 0 or c >= d:
                bad = 1
        bp.unsafe_store(t, bad)

    host_parallelize(columns, ct)
    var columns_bad = False
    for t in range(ct):  # small-loop(one word per task, at most the core count)
        if cbad[t] != 0:
            columns_bad = True
    _ = len(cbad)
    if columns_bad:
        return CSR_STRUCTURE_COLUMN
    return CSR_STRUCTURE_OK


def csr_structure_words(code: Int, n: Int, d: Int, nnz: Int) -> String:
    """The refusal text of a `csr_structure_code` (the door puts its
    exception class and its own name in front)."""
    if code == CSR_STRUCTURE_FIRST:
        return "the CSR indptr must start at 0"
    if code == CSR_STRUCTURE_LAST:
        return "the CSR indptr must end at the number of stored values (" + String(nnz) + ")"
    if code == CSR_STRUCTURE_OFFSETS:
        return "the CSR indptr must not decrease and must stay within [0, " + String(nnz) + "]"
    return "a CSR column index lies outside [0, " + String(d) + ")"
