# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CSR index words of a sparse PCA / TruncatedSVD input as contiguous
native int32 (lane sc-sparse-pca-1, 2026-11-28): a strided, byte-swapped or
int64 offset or column buffer of the caller's SciPy container, narrowed
once at admission into a native copy. Split across the host cores; each
task writes its own words and one refusal word, so the result does not
depend on the task order. No Python, no device, no module state. A
contiguous native int32 buffer is read in place and never comes here."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.host_sparse_impl import host_sparse_index

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]


def _tasks(words: Int) -> Int:
    """Host tasks for a pass over `words` index words, eight scalar operations each (its load, tests, store and index
    steps): the one grain rule."""
    return host_predict_task_count_work(words, 8 * words)


def csr_index_words(source: Int, stride: Int, width: Int, native: Bool, count: Int, dest: Int) -> Bool:
    """Words 0..count-1 of the index buffer at `source` (byte stride
    `stride`, items of `width` 4 or 8 bytes, `native` byte order) as int32
    at `dest`. False when a word lies outside the int32 range (nothing else
    is checked here: core/csr_structure_check.mojo checks the structure of
    the int32 words afterwards)."""
    if count <= 0:
        return True
    var out = _I32P(unsafe_from_address=dest)
    var tasks = _tasks(count)
    var chunk = (count + tasks - 1) // tasks
    var bad = List[Int](length=tasks, fill=0)
    var bp = _WP(unsafe_from_address=Int(bad.unsafe_ptr()))

    def task(t: Int) {imm source, imm stride, imm width, imm native, imm count, imm out, imm chunk, imm bp}:
        var flagged = 0
        for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's index words
            var v = host_sparse_index(source, stride, width, native, i)
            if v < -2147483648 or v > 2147483647:
                flagged = 1
                v = 0
            out.unsafe_store(i, Int32(v))
        bp.unsafe_store(t, flagged)

    host_parallelize(task, tasks)
    var ok = True
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if bad[t] != 0:
            ok = False
    _ = len(bad)
    return ok


def csr_rows_ascending(ptr: Int, idx: Int, rows: Int) -> Bool:
    """Whether every row's int32 columns (offsets at `ptr`, columns at
    `idx`, the structure already checked) strictly increase: SciPy's
    canonical format, no column stored twice in a row (audit-9, 2026-11-28:
    the sparse PCA fits centre each stored word, which is exact only when a
    row stores a column once; a densified X sums the duplicates). Split
    across the host cores over row chunks; each task writes one word."""
    if rows <= 0:
        return True
    var pp = _I32P(unsafe_from_address=ptr)
    var ip = _I32P(unsafe_from_address=idx)
    var tasks = _tasks(Int(pp.unsafe_load(rows)))
    var chunk = (rows + tasks - 1) // tasks
    var bad = List[Int](length=tasks, fill=0)
    var bp = _WP(unsafe_from_address=Int(bad.unsafe_ptr()))

    def task(t: Int) {imm pp, imm ip, imm rows, imm chunk, imm bp}:
        var flagged = 0
        for r in range(t * chunk, min(rows, t * chunk + chunk)):  # this task's rows
            for p in range(Int(pp.unsafe_load(r)) + 1, Int(pp.unsafe_load(r + 1))):  # the row's stored columns
                if ip.unsafe_load(p) <= ip.unsafe_load(p - 1):
                    flagged = 1
        bp.unsafe_store(t, flagged)

    host_parallelize(task, tasks)
    var ok = True
    for t in range(tasks):  # small-loop(one word per task, at most the core count)
        if bad[t] != 0:
            ok = False
    _ = len(bad)
    return ok
