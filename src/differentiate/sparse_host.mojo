# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GROUPS OF A PATTERN'S COLUMNS ON THE HOST (lane w1432; differentiate/sparse_body.mojo THE GROUPS): one body for the CPU library's group_columns and
sparse_jacobian (sparse_run.mojo) and for the jac_sparsity of solve_ivp and least_squares (optimize/grouped_jacobian.mojo), which links no other file of this
family. Every step is split over the cores: the columns' bits, the rows' reach, and each pass of the colouring, whose cells read what other cells of the
pass may have just written or not: a column is settled from settled ones alone, so its group is the same either way.

State: none. Unsafe memory operations: the callers' words alone."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from differentiate.sparse_body import SJ_M, SJ_MARKS, SJ_N, SJ_WORDS, gc_cell, gc_packed, gc_row
from optimize.simplex_body import VF, VI

comptime _PF = MutPointer[Float32, MutAnyOrigin]
comptime _PI = MutPointer[Int32, MutAnyOrigin]


def gc_packed_host(spec: _PI, pattern: _PF, bits: _PI):
    """The columns' bits, n SJ_WORDS words."""
    var n = Int(spec[unsafe_offset=SJ_N])
    var count = n * Int(spec[unsafe_offset=SJ_WORDS])
    var work = n * Int(spec[unsafe_offset=SJ_M])
    var tasks = max(host_predict_task_count_work(count, work), 1)
    var chunk = host_predict_chunk(count, tasks)

    def packed(t: Int) {imm spec, imm pattern, imm bits, imm count, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's words)
            gc_packed(u, VI(spec), VF(pattern), VI(bits))

    host_parallelize(packed, tasks, work)


def gc_groups_host(spec: _PI, pattern: _PF, bits: _PI, groups: _PI) -> Int:
    """Each column's group, of the packed `bits`; how many groups there are."""
    var m = Int(spec[unsafe_offset=SJ_M])
    var n = Int(spec[unsafe_offset=SJ_N])
    var tasks = max(host_predict_task_count_work(m, m * n), 1)
    var chunk = host_predict_chunk(m, tasks)
    var reach = List[Int32](length=2 * tasks, fill=Int32(0))  # a task's widest row, and its fullest
    var reach_at = _PI(unsafe_from_address=Int(reach.unsafe_ptr()))

    def measured(t: Int) {imm pattern, imm reach_at, imm m, imm n, imm chunk}:
        var widest = 0
        var fullest = 0
        for i in range(t * chunk, min((t + 1) * chunk, m)):  # native data loop (this task's rows)
            var wide = 0
            var full = 0
            gc_row(i, n, VF(pattern), wide, full)
            widest = max(widest, wide)
            fullest = max(fullest, full)
        reach_at[unsafe_offset=2 * t] = Int32(widest)
        reach_at[unsafe_offset=2 * t + 1] = Int32(fullest)

    host_parallelize(measured, tasks, m * n)
    var band = 1
    var fullest = 0
    for t in range(tasks):  # small-loop(the tasks)
        band = max(band, Int(reach[2 * t]))
        fullest = max(fullest, Int(reach[2 * t + 1]))
    _ = len(reach)
    if band > max(fullest, 1):
        var found = _coloured(spec, bits, groups, n)
        if found <= band:
            return found
    for j in range(n):  # native data loop (over the columns)
        groups[unsafe_offset=j] = Int32(j % band)
    return min(band, n)


def _coloured(spec: _PI, bits: _PI, groups: _PI, n: Int) -> Int:
    """The greedy colouring in the mixed order, a pass over the columns at a time; how many groups it took."""
    var work = n * n * Int(spec[unsafe_offset=SJ_WORDS])
    var tasks = max(host_predict_task_count_work(n, work), 1)
    var chunk = host_predict_chunk(n, tasks)
    var line = Int(spec[unsafe_offset=SJ_MARKS])
    var marks = List[Int32](length=tasks * line, fill=Int32(0))
    var left = List[Int32](length=2 * tasks, fill=Int32(0))  # whether a task left a column waiting, and its groups' count
    var marks_at = _PI(unsafe_from_address=Int(marks.unsafe_ptr()))
    var left_at = _PI(unsafe_from_address=Int(left.unsafe_ptr()))
    for j in range(n):  # native data loop (over the columns)
        groups[unsafe_offset=j] = Int32(-1)

    def settled(t: Int) {imm spec, imm bits, imm groups, imm marks_at, imm left_at, imm n, imm chunk, imm line}:
        var waits = Int32(0)
        var most = Int32(0)
        for j in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's columns)
            if gc_cell(j, VI(spec), VI(bits), VI(groups), VI(marks_at.unsafe_offset(t * line))):
                most = max(most, groups[unsafe_offset=j] + Int32(1))
            else:
                waits = Int32(1)
        left_at[unsafe_offset=2 * t] = waits
        left_at[unsafe_offset=2 * t + 1] = most

    while True:  # driver-loop: over the passes of the colouring
        host_parallelize(settled, tasks, work)
        var waits = False
        var most = 0
        for t in range(tasks):  # small-loop(the tasks)
            waits = waits or left[2 * t] != Int32(0)
            most = max(most, Int(left[2 * t + 1]))
        if not waits:
            _ = len(marks)  # written through its address above
            return most
