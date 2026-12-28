# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pieces the survx estimators share (lane nf-survx, 2026-12-01): event-code admission, the distinct causes, the
cause indicators, fixed-order prefix sums over table rows and integer offsets.

EVERY FOLD IS THE SURVIVAL FAMILY'S. Prefix sums over the rows of a table run through survival/scan.mojo `seg_scan`
(chunks of SURV_CHUNK rows, a constant; within a chunk ascending, the chunk tails as a tree of chunk scans), so the
words do not depend on the core count or the machine. Sorting and unique values come from survival/common.mojo
`sort_ids` / `segments` (the order (value, row index) ascending, a total order). Integer work (counts, offsets) is
exact in any order. Products feeding a sum go through `mul` (survival/common.mojo: `identical_mul64`, never fused).
No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, WP, tasks_for, sort_ids, segments
from survival.scan import I8P, seg_scan
from survival.w64 import ip

#: the largest event code the doors admit (codes are small non-negative integers held as float64 words)
comptime SURVX_MAX_CODE = 2147483647.0


def as_i32(src: List[Int]) -> List[Int32]:
    """The Int indices as the Int32 words both columns' bodies read, one task per chunk. The one body of the
    `_as_i32` copies survx/aj.mojo and survx/finegray.mojo carried byte-identical until lane dedup-core
    (2026-12-10); both import it as `_as_i32`. Integer narrowing, exact in any order."""
    var n = len(src)
    var out = List[Int32](length=max(n, 1), fill=Int32(0))
    var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(src.unsafe_ptr())).unsafe_origin_cast[
        MutAnyOrigin]()
    var op = ip(Int(out.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm sp, imm op}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[unsafe_offset=i] = Int32(sp[unsafe_offset=i])

    host_parallelize(body, units)
    return out^


def codes_admissible(p: F64P, n: Int) -> Bool:
    """Whether every one of the n words is a non-negative whole number at most SURVX_MAX_CODE (an event code:
    0 censored, k > 0 the cause), one flag per task."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = WP(unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            var v = p[unsafe_offset=i]
            if not (v >= 0.0 and v <= SURVX_MAX_CODE) or Float64(Int(v)) != v:
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var ok = True
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            ok = False
    return ok


def distinct_causes(p: F64P, n: Int) -> List[Float64]:
    """The distinct non-zero codes of the n words, ascending (the sort of survival/common.mojo, then the first word of
    every segment)."""
    var ids = sort_ids(p, n)
    var starts = segments(p, ids)
    var count = len(starts) - 1
    var out = List[Float64]()
    for s in range(count):  # small-loop(the distinct codes: a handful of causes)
        var v = p[unsafe_offset=ids[starts[s]]]
        if v != 0.0:
            out.append(v)
    _ = len(ids)
    return out^


def indicator_eq(p: F64P, n: Int, target: Float64) -> List[Float64]:
    """1.0 where p[i] == target, else 0.0."""
    var out = List[Float64](length=max(n, 1), fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def fill(unit: Int) {imm chunk, imm n, imm p, imm op, imm target}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[unsafe_offset=i] = 1.0 if p[unsafe_offset=i] == target else 0.0

    host_parallelize(fill, units)
    return out^


def prefix_columns(a: F64P, rows: Int, width: Int):
    """Inclusive prefix sums of every column of the row-major rows x width matrix `a`, in place, in the fixed order of
    survival/scan.mojo `seg_scan` (one segment: the only start is row 0)."""
    if rows < 1 or width < 1:
        return
    var first = List[Int8](length=rows, fill=Int8(0))
    first[0] = Int8(1)
    seg_scan(a, rows, width, 0, width, I8P(unsafe_from_address=Int(first.unsafe_ptr())))
    _ = len(first)


def int_offsets(counts: List[Int]) -> List[Int]:
    """The exclusive prefix of the n integer counts, then the total (n + 1 words): one sum per task, one prefix over
    the tasks, then each task's own running offsets (integer work: exact in any order)."""
    var n = len(counts)
    var out = List[Int](length=n + 1, fill=0)
    if n < 1:
        return out^
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var part = List[Int](length=units, fill=0)
    var pp = WP(unsafe_from_address=Int(part.unsafe_ptr()))
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var op = WP(unsafe_from_address=Int(out.unsafe_ptr()))

    def sums(unit: Int) {imm chunk, imm n, imm cp, imm pp}:
        var acc = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's counts
            acc += cp[unsafe_offset=i]
        pp[unsafe_offset=unit] = acc

    host_parallelize(sums, units)
    var total = 0
    for u in range(units):  # small-loop(tasks: at most the core count, an exclusive prefix)
        var c = part[u]
        part[u] = total
        total += c

    def place(unit: Int) {imm chunk, imm n, imm cp, imm pp, imm op}:
        var at = pp[unsafe_offset=unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's counts
            op[unsafe_offset=i] = at
            at += cp[unsafe_offset=i]

    host_parallelize(place, units)
    out[n] = total
    _ = len(part)
    return out^


def largest_where(t: F64P, codes: F64P, n: Int, target: Float64) -> Float64:
    """The largest t[i] with codes[i] == target, or -1.0 when no word has the code (durations are positive, so -1
    marks none). A maximum is exact in any order: one per task, then over the tasks."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var best = List[Float64](length=units, fill=-1.0)
    var bp = F64P(unsafe_from_address=Int(best.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm t, imm codes, imm target, imm bp}:
        var b = -1.0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if codes[unsafe_offset=i] == target and t[unsafe_offset=i] > b:
                b = t[unsafe_offset=i]
        bp[unsafe_offset=unit] = b

    host_parallelize(scan, units)
    var out = -1.0
    for u in range(units):  # small-loop(tasks: at most the core count)
        if best[u] > out:
            out = best[u]
    return out
