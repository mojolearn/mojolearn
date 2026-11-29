# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fixed-order scans and sums of the survival family (lane survival-2, 2026-11-29; one body for the host and the
device columns, lane survival-3).

THE ORDER IS THE DATA'S, NEVER THE MACHINE'S. Rows are cut into chunks of SURV_CHUNK rows, a constant: chunk c owns
rows [c * SURV_CHUNK, (c + 1) * SURV_CHUNK). Every float fold is a fold within its chunk in ascending row order, then
a fold of the chunk results in ascending chunk order. The task count only decides which core (or which device thread)
runs which (chunk, column), so the words are the same on every machine, core count and vendor.

    seg_scan(a, n, width, c0, c1, starts)       inclusive prefix sums of columns [c0, c1) of the row-major n x width
                                                matrix `a`, in place, restarting at every row r with starts[r] != 0
    seg_scan_mul(...)                           the same with products (the survival curves' prefix products)
    fixed_column_sums(a, n, width, dst)         the sum of every column of `a`
    flag_starts(flags, n)                       the rows r with flags[r] != 0, ascending, then n (integers)

THE BODIES (`scan_local_body`, `scan_carry_body`, `scan_apply_body`, `colsum_local_body`, `colsum_total_body`) are
the arithmetic; the host functions below run them across the cores, and survival/survival_device.mojo launches them
one (chunk, column) or one column per device thread. They take binary64 WORDS (survival/w64.mojo): a float64 buffer
is passed as its words. PARALLEL PLAN of a scan: phase 1, one unit per chunk: the chunk's own prefix (restarting at
its starts), its tail (the running value at its last row) and whether it holds a start; phase 2, one unit per column:
the carry into every chunk, a fold over the chunks (the tree's second level); phase 3, one unit per chunk: the carry
combined into the chunk's rows before its first start. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, WP, tasks_for
from survival.w64 import WP64, IP32, BP8, W_ZERO, W_ONE, wadd, wmul, wp, ip, bp

comptime I8P = MutPointer[Int8, MutUntrackedOrigin]

#: rows per chunk (a constant of the fold order: changing it changes bits on every column together)
comptime SURV_CHUNK = 256


@always_inline
def chunk_count(n: Int) -> Int:
    return (n + SURV_CHUNK - 1) // SURV_CHUNK


@always_inline
def _combine[MUL: Bool](a: UInt64, b: UInt64) -> UInt64:
    comptime if MUL:
        return wmul(a, b)
    else:
        return wadd(a, b)


@always_inline
def scan_local_body[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, tails: WP64, has: IP32,
                               c: Int, j0: Int, j1: Int):
    """Phase 1 of chunk c, columns [j0, j1) of the scanned columns: the chunk's own prefix, its tails, its start
    flag (every unit of the chunk writes the same flag)."""
    var lo = c * SURV_CHUNK
    var hi = min(lo + SURV_CHUNK, n)
    for r in range(lo, hi):  # the chunk's rows, ascending
        if starts[r] != 0:
            has[c] = 1
        if r == lo or starts[r] != 0:
            continue
        for j in range(j0, j1):  # the unit's columns
            var at = r * width + c0 + j
            a[at] = _combine[MUL](a[at], a[at - width])
    for j in range(j0, j1):  # the chunk's tail (its last row's running value)
        tails[c * cols + j] = a[(hi - 1) * width + c0 + j]


@always_inline
def scan_carry_body[MUL: Bool](cols: Int, tails: WP64, has: IP32, carry: WP64, chunks: Int, j: Int):
    """Phase 2 of column j: the running value at every chunk's start (the identity after a start in the chunk
    before)."""
    var running = W_ONE if MUL else W_ZERO
    for c in range(chunks):  # ascending chunks: the tree's second level
        carry[c * cols + j] = running
        running = tails[c * cols + j] if has[c] != 0 else _combine[MUL](running, tails[c * cols + j])


@always_inline
def scan_apply_body[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, carry: WP64, c: Int,
                               j0: Int, j1: Int):
    """Phase 3 of chunk c (c > 0), columns [j0, j1): the carry into the rows before the chunk's first start."""
    if c == 0:
        return
    var lo = c * SURV_CHUNK
    var hi = min(lo + SURV_CHUNK, n)
    for r in range(lo, hi):  # the rows before the chunk's first start
        if starts[r] != 0:
            break
        for j in range(j0, j1):  # the unit's columns
            var at = r * width + c0 + j
            a[at] = _combine[MUL](a[at], carry[c * cols + j])


@always_inline
def colsum_local_body(a: WP64, n: Int, width: Int, part: WP64, c: Int, j0: Int, j1: Int):
    """Chunk c's partial sum of columns [j0, j1): ascending rows from +0."""
    for j in range(j0, j1):  # the unit's columns
        part[c * width + j] = W_ZERO
    for r in range(c * SURV_CHUNK, min((c + 1) * SURV_CHUNK, n)):  # ascending rows
        for j in range(j0, j1):  # the unit's columns
            part[c * width + j] = wadd(part[c * width + j], a[r * width + j])


@always_inline
def colsum_total_body(width: Int, part: WP64, chunks: Int, dst: WP64, j: Int):
    """Column j's total: the chunk partials in ascending chunks from +0."""
    var s = W_ZERO
    for c in range(chunks):  # ascending chunks
        s = wadd(s, part[c * width + j])
    dst[j] = s


def seg_scan_words[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, c1: Int, starts: BP8):
    """The host column of a segmented scan (module docstring)."""
    var cols = c1 - c0
    if n < 1 or cols < 1:
        return
    var chunks = chunk_count(n)
    var tails = List[UInt64](length=chunks * cols, fill=W_ZERO)
    var has = List[Int32](length=chunks, fill=Int32(0))
    var tp = wp(Int(tails.unsafe_ptr()))
    var hp = ip(Int(has.unsafe_ptr()))
    var units = tasks_for(chunks, n * cols)
    var per = host_predict_chunk(chunks, units)

    def local(unit: Int) {imm a, imm n, imm width, imm c0, imm cols, imm starts, imm tp, imm hp, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            scan_local_body[MUL](a, n, width, c0, cols, starts, tp, hp, c, 0, cols)

    host_parallelize(local, units)
    var carry = List[UInt64](length=chunks * cols, fill=W_ZERO)
    var cp = wp(Int(carry.unsafe_ptr()))
    var c_units = tasks_for(cols, chunks * cols)
    var c_per = host_predict_chunk(cols, c_units)

    def carries(unit: Int) {imm cols, imm tp, imm hp, imm cp, imm chunks, imm c_per}:
        for j in range(unit * c_per, min((unit + 1) * c_per, cols)):  # this task's columns
            scan_carry_body[MUL](cols, tp, hp, cp, chunks, j)

    host_parallelize(carries, c_units)

    def apply(unit: Int) {imm a, imm n, imm width, imm c0, imm cols, imm starts, imm cp, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            scan_apply_body[MUL](a, n, width, c0, cols, starts, cp, c, 0, cols)

    host_parallelize(apply, units)
    _ = len(tails)
    _ = len(has)
    _ = len(carry)


def seg_scan(a: F64P, n: Int, width: Int, c0: Int, c1: Int, starts: I8P):
    """Inclusive segmented prefix sums of columns [c0, c1) of `a` (n rows of `width` words), in place."""
    seg_scan_words[False](wp(Int(a)), n, width, c0, c1, bp(Int(starts)))


def seg_scan_mul(a: F64P, n: Int, width: Int, c0: Int, c1: Int, starts: I8P):
    """Inclusive segmented prefix products of columns [c0, c1) of `a`, in place (lane survival-3)."""
    seg_scan_words[True](wp(Int(a)), n, width, c0, c1, bp(Int(starts)))


def fixed_column_sums(a: F64P, n: Int, width: Int, dst: F64P):
    """dst[j] = the sum over the n rows of column j: per chunk in ascending rows, then over chunks ascending."""
    if width < 1:
        return
    var aw = wp(Int(a))
    var dw = wp(Int(dst))
    var chunks = chunk_count(n)
    if chunks < 1:
        for j in range(width):  # small-loop(columns of an empty input)
            dw[j] = W_ZERO
        return
    var part = List[UInt64](length=chunks * width, fill=W_ZERO)
    var pp = wp(Int(part.unsafe_ptr()))
    var units = tasks_for(chunks, n * width)
    var per = host_predict_chunk(chunks, units)

    def local(unit: Int) {imm aw, imm n, imm width, imm pp, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            colsum_local_body(aw, n, width, pp, c, 0, width)

    host_parallelize(local, units)
    var c_units = tasks_for(width, chunks * width)
    var c_per = host_predict_chunk(width, c_units)

    def total(unit: Int) {imm width, imm pp, imm chunks, imm c_per, imm dw}:
        for j in range(unit * c_per, min((unit + 1) * c_per, width)):  # this task's columns
            colsum_total_body(width, pp, chunks, dw, j)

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


def flag_starts32(flags: I8P, n: Int) -> List[Int32]:
    """`flag_starts` as Int32 words (the form the shared bodies and the device read; lane survival-3)."""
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
    var out = List[Int32](length=total + 1, fill=Int32(n))
    var op = ip(Int(out.unsafe_ptr()))

    def place(unit: Int) {imm flags, imm n, imm chunk, imm cp, imm op}:
        var at = cp[unit]
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if flags[r] != 0:
                op[at] = Int32(r)
                at += 1

    host_parallelize(place, units)
    _ = len(counts)
    return out^
