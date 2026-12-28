# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sizes of label groups, counted ONCE at admission and split across the host cores (lane sc-kernels-fix-1,
2026-11-28): rank_genes_groups refuses a group of fewer than two cells before its program runs.

`codes_first_small_group_of` counts the int32 codes per task into that task's own row of counters (so the tasks share
no word), adds the rows per group and answers the lowest group below the floor. Integer counts: the answer does not
depend on the task count or order. The counters are tasks x groups words, and the task count is held to n / groups,
so they never exceed n + groups words. No Python, no device. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]


def codes_first_small_group_of(codes_address: Int, n: Int, groups: Int, least: Int, wanted: List[Bool]) -> Int:
    """The lowest group g in [0, groups) with wanted[g] (an empty `wanted` asks every group) that fewer than `least` of the
    `n` int32 codes at `codes_address` name, or -1 when every one of them holds at least `least` (Scanpy refuses a
    singleton among the SELECTED groups only, scanpy tools/_rank_genes_groups.py:217-227). A code outside [0, groups) is
    counted nowhere."""
    if groups <= 0:
        return -1
    var every = len(wanted) == 0
    var cp = _I32P(unsafe_from_address=codes_address)
    # a code: two comparisons, a counter read and written; the counters stay within n + groups words
    var tasks = max(min(host_predict_task_count_work(n, 4 * n), n // groups), 1)
    var chunk = host_predict_chunk(n, tasks)
    var counts = List[Int](length=tasks * groups, fill=0)
    var wp = _WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(t: Int) {imm cp, imm wp, imm chunk, imm n, imm groups}:
        var hi = min(t * chunk + chunk, n)
        var row = wp.unsafe_offset(t * groups)
        for i in range(t * chunk, hi):  # this task's codes: one counter word each, in the task's own row
            var c = Int(cp.unsafe_load(i))
            if c >= 0 and c < groups:
                row.unsafe_store(c, row.unsafe_load(c) + 1)

    host_parallelize(count, tasks)
    var answer = -1
    for g in range(groups):  # small-loop(groups: the label groups, one sum over the tasks' rows each)
        if not every and not wanted[g]:
            continue
        var size = 0
        for t in range(tasks):  # small-loop(one word per task, at most the core count)
            size += counts[t * groups + g]
        if size < least:
            answer = g
            break
    _ = len(counts)
    return answer
