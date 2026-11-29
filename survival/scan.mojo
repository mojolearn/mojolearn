# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fixed-order parallel scans and sums of the survival family (lane survival-2, 2026-11-29).

THE ORDER IS THE DATA'S, NEVER THE MACHINE'S. Rows are cut into chunks of SURV_CHUNK rows, a constant: chunk c owns
rows [c * SURV_CHUNK, (c + 1) * SURV_CHUNK). Every float sum is a fold within its chunk in ascending row order, then a
fold of the chunk results in ascending chunk order. The task count only decides which core runs which chunk, so the
words are the same on every machine and core count, and a device kernel that runs one chunk per thread block (one
column per thread) gives the same words (the form the device route of lane survival-2's item 4 takes).

    seg_scan(a, n, width, c0, c1, starts)   inclusive prefix of columns [c0, c1) of the row-major n x width matrix
                                            `a`, in place, restarting at every row r with starts[r] != 0
    fixed_column_sums(a, n, width, dst)     the sum of every column of `a`
    flag_starts(flags, n)                   the rows r with flags[r] != 0, ascending, then n

PARALLEL PLAN. Phase 1, one unit per chunk: the chunk's own prefix (restarting at its starts), and its tail (the
running value at its last row) with whether it holds a start. Phase 2, one unit per column: the carry into every chunk,
a fold over the chunks (O(n / SURV_CHUNK) per column, the second level of the tree). Phase 3, one unit per chunk: the
carry added to the chunk's rows before its first start. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, WP, tasks_for

comptime I8P = MutPointer[Int8, MutUntrackedOrigin]

#: rows per chunk (a constant of the fold order: changing it changes bits on every column together)
comptime SURV_CHUNK = 256


@always_inline
def chunk_count(n: Int) -> Int:
    return (n + SURV_CHUNK - 1) // SURV_CHUNK


def seg_scan(a: F64P, n: Int, width: Int, c0: Int, c1: Int, starts: I8P):
    """Inclusive segmented prefix sums of columns [c0, c1) of `a` (n rows of `width` words), in place."""
    var cols = c1 - c0
    if n < 1 or cols < 1:
        return
    var chunks = chunk_count(n)
    var tails = List[Float64](length=chunks * cols, fill=0.0)
    var has = List[Int](length=chunks, fill=0)
    var tp = F64P(unsafe_from_address=Int(tails.unsafe_ptr()))
    var hp = WP(unsafe_from_address=Int(has.unsafe_ptr()))
    var units = tasks_for(chunks, n * cols)
    var per = host_predict_chunk(chunks, units)

    def local(unit: Int) {imm a, imm n, imm width, imm c0, imm cols, imm starts, imm tp, imm hp, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            var lo = c * SURV_CHUNK
            var hi = min(lo + SURV_CHUNK, n)
            for r in range(lo, hi):  # the chunk's rows, ascending
                if starts[r] != 0:
                    hp[c] = 1
                if r == lo or starts[r] != 0:
                    continue
                for j in range(cols):  # the scanned columns
                    a[r * width + c0 + j] += a[(r - 1) * width + c0 + j]
            for j in range(cols):  # the chunk's tail (its last row's running value)
                tp[c * cols + j] = a[(hi - 1) * width + c0 + j]

    host_parallelize(local, units)
    # the carry into every chunk: the running value at the previous chunk's end (0 after a start in it)
    var carry = List[Float64](length=chunks * cols, fill=0.0)
    var cp = F64P(unsafe_from_address=Int(carry.unsafe_ptr()))
    var c_units = tasks_for(cols, chunks * cols)
    var c_per = host_predict_chunk(cols, c_units)

    def carries(unit: Int) {imm cols, imm tp, imm hp, imm cp, imm chunks, imm c_per}:
        for j in range(unit * c_per, min((unit + 1) * c_per, cols)):  # this task's columns
            var running = 0.0
            for c in range(chunks):  # ascending chunks: the tree's second level
                cp[c * cols + j] = running
                running = tp[c * cols + j] if hp[c] != 0 else running + tp[c * cols + j]

    host_parallelize(carries, c_units)

    def apply(unit: Int) {imm a, imm n, imm width, imm c0, imm cols, imm starts, imm cp, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            if c == 0:
                continue
            var lo = c * SURV_CHUNK
            var hi = min(lo + SURV_CHUNK, n)
            for r in range(lo, hi):  # the rows before the chunk's first start
                if starts[r] != 0:
                    break
                for j in range(cols):  # the scanned columns
                    a[r * width + c0 + j] += cp[c * cols + j]

    host_parallelize(apply, units)
    _ = len(tails)
    _ = len(has)
    _ = len(carry)


def fixed_column_sums(a: F64P, n: Int, width: Int, dst: F64P):
    """dst[j] = the sum over the n rows of column j: per chunk in ascending rows, then over chunks ascending."""
    if width < 1:
        return
    var chunks = chunk_count(n)
    if chunks < 1:
        for j in range(width):  # small-loop(columns of an empty input)
            dst[j] = 0.0
        return
    var part = List[Float64](length=chunks * width, fill=0.0)
    var pp = F64P(unsafe_from_address=Int(part.unsafe_ptr()))
    var units = tasks_for(chunks, n * width)
    var per = host_predict_chunk(chunks, units)

    def local(unit: Int) {imm a, imm n, imm width, imm pp, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            for r in range(c * SURV_CHUNK, min((c + 1) * SURV_CHUNK, n)):  # ascending rows
                for j in range(width):  # every column
                    pp[c * width + j] += a[r * width + j]

    host_parallelize(local, units)
    var c_units = tasks_for(width, chunks * width)
    var c_per = host_predict_chunk(width, c_units)

    def total(unit: Int) {imm width, imm pp, imm chunks, imm c_per, imm dst}:
        for j in range(unit * c_per, min((unit + 1) * c_per, width)):  # this task's columns
            var s = 0.0
            for c in range(chunks):  # ascending chunks
                s += pp[c * width + j]
            dst[j] = s

    host_parallelize(total, c_units)
    _ = len(part)


def flag_starts(flags: I8P, n: Int) -> List[Int]:
    """The rows with a nonzero flag, ascending, then n (integer work: counts per task, one prefix, placement)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units + 1, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(unit: Int) {imm flags, imm n, imm chunk, imm cp}:
        var c = 0
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if flags[r] != 0:
                c += 1
        cp[unit] = c

    host_parallelize(count, units)
    var total = 0
    for u in range(units):  # small-loop(tasks: at most the core count, an exclusive prefix)
        var c = counts[u]
        counts[u] = total
        total += c
    var out = List[Int](length=total + 1, fill=n)
    var op = WP(unsafe_from_address=Int(out.unsafe_ptr()))

    def place(unit: Int) {imm flags, imm n, imm chunk, imm cp, imm op}:
        var at = cp[unit]
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if flags[r] != 0:
                op[at] = r
                at += 1

    host_parallelize(place, units)
    _ = len(counts)
    return out^
