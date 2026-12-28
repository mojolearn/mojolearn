# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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

THE BODIES (`scan_local_body`, `scan_apply_body`, `colsum_local_body`) are the arithmetic; the host functions below
run them across the cores, and survival/survival_device.mojo launches them one (chunk, column) per device thread
(lane devices-gaps-b removed `scan_carry_body` and `colsum_total_body`: the levels above are the same bodies). They take binary64 WORDS (survival/w64.mojo): a float64 buffer
is passed as its words. PARALLEL PLAN of a scan: phase 1, one unit per chunk: the chunk's own prefix (restarting at
its starts), its tail (the running value at its last row) and whether it holds a start; phase 2: the tails, a
(chunks x columns) matrix whose rows restart where a chunk held a start, are scanned THE SAME WAY, level above level
until a level is one chunk (a tree of chunk scans: lane devices-gaps-b, 2026-11-29; it was one unit per column folding
every chunk in turn); phase 3, one unit per chunk, top level down: the scanned tail of the chunk before (the carry)
combined into the chunk's rows before its first start. A column sum is the same tree: chunk partials, then the
partials' own chunk partials, until one chunk is left. Up to SURV_CHUNK chunks (n <= 65536 rows) the words are the
old serial fold's (one chunk of tails folded in ascending order); above it the association is the tree's, the same
on the host and on every device. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, WP, tasks_for
from survival.w64 import WP64, BP8, W_ZERO, wadd, wmul, wp, ip, bp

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
def scan_local_body[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, tails: WP64, has: BP8,
                               c: Int, j0: Int, j1: Int):
    """Phase 1 of chunk c, columns [j0, j1) of the scanned columns: the chunk's own prefix, its tails, its start
    flag (every unit of the chunk writes the same flag; the flags are the starts of the level above)."""
    var lo = c * SURV_CHUNK
    var hi = min(lo + SURV_CHUNK, n)
    # perf-audit-12: the flag is written whatever its value (0 or 1, the same from every unit of the chunk), so the
    # device scan no longer clears the whole flag buffer with a memset launch before every scan.
    var any_start = False
    for r in range(lo, hi):  # the chunk's rows, ascending
        if starts[unsafe_offset=r] != 0:
            any_start = True
        if r == lo or starts[unsafe_offset=r] != 0:
            continue
        for j in range(j0, j1):  # the unit's columns
            var at = r * width + c0 + j
            a[unsafe_offset=at] = _combine[MUL](a[unsafe_offset=at], a[unsafe_offset=at - width])
    has[unsafe_offset=c] = Int8(1) if any_start else Int8(0)
    for j in range(j0, j1):  # the chunk's tail (its last row's running value)
        tails[unsafe_offset=c * cols + j] = a[unsafe_offset=(hi - 1) * width + c0 + j]


@always_inline
def scan_apply_body[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, carry: WP64, c: Int,
                               j0: Int, j1: Int):
    """Phase 3 of chunk c (c > 0), columns [j0, j1): the carry into the rows before the chunk's first start. `carry`
    is the level above, scanned: its row c - 1 is the running value at chunk c's first row."""
    if c == 0:
        return
    var lo = c * SURV_CHUNK
    var hi = min(lo + SURV_CHUNK, n)
    for r in range(lo, hi):  # the rows before the chunk's first start
        if starts[unsafe_offset=r] != 0:
            break
        for j in range(j0, j1):  # the unit's columns
            var at = r * width + c0 + j
            a[unsafe_offset=at] = _combine[MUL](a[unsafe_offset=at], carry[unsafe_offset=(c - 1) * cols + j])


#: levels a tree can have: 256^8 = 2^64 rows need eight levels above the data
comptime SCAN_TREE_MAX = 9


struct ScanTree(Copyable, Movable):
    """The levels of a scan's or a column sum's tree, integers only, no allocation: level 0 is the data (`n` rows),
    level k > 0 has one row per chunk of level k - 1, and the top level is one chunk (depth 1 when n is one chunk).
    `t_off[k]` is the first word of level k's chunk tails (or partials) in a scratch of `cols` columns per chunk,
    `h_off[k]` the first of its chunks' start flags; `t_off[depth]` / `h_off[depth]` are the totals."""

    var depth: Int
    var rows: Array[Int, SCAN_TREE_MAX]
    var t_off: Array[Int, SCAN_TREE_MAX + 1]
    var h_off: Array[Int, SCAN_TREE_MAX + 1]

    def __init__(out self, n: Int, cols: Int):
        self.rows = Array[Int, SCAN_TREE_MAX](fill=0)
        self.t_off = Array[Int, SCAN_TREE_MAX + 1](fill=0)
        self.h_off = Array[Int, SCAN_TREE_MAX + 1](fill=0)
        self.depth = 1
        self.rows[0] = n
        var r = n
        while r > SURV_CHUNK and self.depth < SCAN_TREE_MAX:  # driver-loop: over the tree's levels (at most four below 2^31 rows)
            r = chunk_count(r)
            self.rows[self.depth] = r
            self.depth += 1
        for k in range(self.depth):  # driver-loop: over the tree's levels
            self.t_off[k + 1] = self.t_off[k] + chunk_count(self.rows[k]) * cols
            self.h_off[k + 1] = self.h_off[k] + chunk_count(self.rows[k])

    def words(self) -> Int:
        """Scratch words of every level's tails."""
        return self.t_off[self.depth]

    def flags(self) -> Int:
        """Start flags of every level."""
        return self.h_off[self.depth]


@always_inline
def colsum_local_body(a: WP64, n: Int, width: Int, part: WP64, c: Int, j0: Int, j1: Int):
    """Chunk c's partial sum of columns [j0, j1): ascending rows from +0."""
    for j in range(j0, j1):  # the unit's columns
        part[unsafe_offset=c * width + j] = W_ZERO
    for r in range(c * SURV_CHUNK, min((c + 1) * SURV_CHUNK, n)):  # ascending rows
        for j in range(j0, j1):  # the unit's columns
            part[unsafe_offset=c * width + j] = wadd(part[unsafe_offset=c * width + j], a[unsafe_offset=r * width + j])


def _scan_local_level[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, tails: WP64,
                                  has: BP8):
    """Phase 1 of one level across the cores."""
    var chunks = chunk_count(n)
    var units = tasks_for(chunks, n * cols)
    var per = host_predict_chunk(chunks, units)

    def local(unit: Int) {imm a, imm n, imm width, imm c0, imm cols, imm starts, imm tails, imm has, imm chunks,
                          imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            scan_local_body[MUL](a, n, width, c0, cols, starts, tails, has, c, 0, cols)

    host_parallelize(local, units)


def _scan_apply_level[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, carry: WP64):
    """Phase 3 of one level across the cores."""
    var chunks = chunk_count(n)
    var units = tasks_for(chunks, n * cols)
    var per = host_predict_chunk(chunks, units)

    def apply(unit: Int) {imm a, imm n, imm width, imm c0, imm cols, imm starts, imm carry, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            scan_apply_body[MUL](a, n, width, c0, cols, starts, carry, c, 0, cols)

    host_parallelize(apply, units)


struct HostScanScratch(Movable):
    """The host column's scan and sum work words, sized once for the largest use of a fit (never per iteration), as
    the device's `Scratch` is (survival/survival_device.mojo): every level's tails and start flags of a scan of at
    most `max_chunks_cols` chunk-column words and `max_chunks` chunks, and a column sum's partials. No word needs a
    clear between uses: each level writes every tail, flag and partial it later reads (`scan_local_body`,
    `colsum_local_body`). Lane perf-audit-12: the Cox Newton loop allocated these per scan, 3-5 times per iteration."""
    var tails: List[UInt64]
    var has: List[Int8]
    var part: List[UInt64]

    def __init__(out self, max_chunks_cols: Int, max_chunks: Int):
        var tail_cap = max(2 * max_chunks_cols, 1)
        self.tails = List[UInt64](length=tail_cap, fill=W_ZERO)
        self.has = List[Int8](length=max(2 * max_chunks + SCAN_TREE_MAX, 1), fill=Int8(0))
        self.part = List[UInt64](length=tail_cap, fill=W_ZERO)


def seg_scan_words[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, c1: Int, starts: BP8):
    """The host column of a segmented scan (module docstring): phase 1 up the tree, phase 3 down it."""
    var cols = c1 - c0
    if n < 1 or cols < 1:
        return
    var tree = ScanTree(n, cols)
    var tails = List[UInt64](length=tree.words(), fill=W_ZERO)
    var has = List[Int8](length=tree.flags(), fill=Int8(0))
    _seg_scan_tree[MUL](a, n, width, c0, cols, starts, tree, Int(tails.unsafe_ptr()), Int(has.unsafe_ptr()))
    _ = len(tails)
    _ = len(has)


def seg_scan_words_in[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, c1: Int, starts: BP8,
                                 mut s: HostScanScratch) raises:
    """`seg_scan_words` in the caller's kept work words (a loop's scans: nothing allocated per scan)."""
    var cols = c1 - c0
    if n < 1 or cols < 1:
        return
    var tree = ScanTree(n, cols)
    if tree.words() > len(s.tails) or tree.flags() > len(s.has):
        raise Error("survival scan: the host scratch does not hold this scan's tree (internal)")
    _seg_scan_tree[MUL](a, n, width, c0, cols, starts, tree, Int(s.tails.unsafe_ptr()), Int(s.has.unsafe_ptr()))


def _seg_scan_tree[MUL: Bool](a: WP64, n: Int, width: Int, c0: Int, cols: Int, starts: BP8, tree: ScanTree, tb: Int,
                              hb: Int):
    """The scan's two phases over the tree's levels, in the work words at `tb` (tails) and `hb` (flags)."""
    # up: level 0 is the data; level k > 0 is level k - 1's tails (cols columns), restarting at its start flags
    for k in range(tree.depth):  # driver-loop: over the tree's levels, bottom up
        var t = wp(tb + 8 * tree.t_off[k])
        var h = bp(hb + tree.h_off[k])
        if k == 0:
            _scan_local_level[MUL](a, n, width, c0, cols, starts, t, h)
        else:
            _scan_local_level[MUL](
                wp(tb + 8 * tree.t_off[k - 1]), tree.rows[k], cols, 0, cols, bp(hb + tree.h_off[k - 1]), t, h,
            )
    # down: each level's carry is the scanned level above
    var k = tree.depth - 1
    while k >= 1:  # driver-loop: over the tree's levels, top down
        var carry = wp(tb + 8 * tree.t_off[k - 1])
        if k == 1:
            _scan_apply_level[MUL](a, n, width, c0, cols, starts, carry)
        else:
            _scan_apply_level[MUL](
                wp(tb + 8 * tree.t_off[k - 2]), tree.rows[k - 1], cols, 0, cols, bp(hb + tree.h_off[k - 2]), carry,
            )
        k -= 1


def seg_scan(a: F64P, n: Int, width: Int, c0: Int, c1: Int, starts: I8P):
    """Inclusive segmented prefix sums of columns [c0, c1) of `a` (n rows of `width` words), in place."""
    seg_scan_words[False](wp(Int(a)), n, width, c0, c1, bp(Int(starts)))


def seg_scan_mul(a: F64P, n: Int, width: Int, c0: Int, c1: Int, starts: I8P):
    """Inclusive segmented prefix products of columns [c0, c1) of `a`, in place (lane survival-3)."""
    seg_scan_words[True](wp(Int(a)), n, width, c0, c1, bp(Int(starts)))


def _colsum_level(src: WP64, rows: Int, width: Int, part: WP64):
    """One level of a column sum's tree across the cores: every chunk's partials of `src` into `part`."""
    var chunks = chunk_count(rows)
    var units = tasks_for(chunks, rows * width)
    var per = host_predict_chunk(chunks, units)

    def local(unit: Int) {imm src, imm rows, imm width, imm part, imm chunks, imm per}:
        for c in range(unit * per, min((unit + 1) * per, chunks)):  # this task's chunks
            colsum_local_body(src, rows, width, part, c, 0, width)

    host_parallelize(local, units)


def fixed_column_sums(a: F64P, n: Int, width: Int, dst: F64P):
    """dst[j] = the sum over the n rows of column j: per chunk in ascending rows, then the chunk partials summed the
    same way, level above level, until one chunk is left (one level of partials, ascending, up to SURV_CHUNK chunks)."""
    if width < 1:
        return
    var aw = wp(Int(a))
    var dw = wp(Int(dst))
    var chunks = chunk_count(n)
    if chunks < 1:
        for j in range(width):  # small-loop(columns of an empty input)
            dw[unsafe_offset=j] = W_ZERO
        return
    # the tree (module docstring): each level's chunk partials are the next level's rows; the top level is one
    # chunk and writes `dst` itself
    var tree = ScanTree(n, width)
    var part = List[UInt64](length=max(tree.t_off[tree.depth - 1], 1), fill=W_ZERO)
    _colsum_tree(aw, width, dw, tree, Int(part.unsafe_ptr()))
    _ = len(part)


def fixed_column_sums_in(a: F64P, n: Int, width: Int, dst: F64P, mut s: HostScanScratch) raises:
    """`fixed_column_sums` in the caller's kept partial words (a loop's sums: nothing allocated per sum)."""
    if width < 1:
        return
    var dw = wp(Int(dst))
    if chunk_count(n) < 1:
        for j in range(width):  # small-loop(columns of an empty input)
            dw[unsafe_offset=j] = W_ZERO
        return
    var tree = ScanTree(n, width)
    if tree.t_off[tree.depth - 1] > len(s.part):
        raise Error("survival sum: the host scratch does not hold this sum's tree (internal)")
    _colsum_tree(wp(Int(a)), width, dw, tree, Int(s.part.unsafe_ptr()))


def _colsum_tree(aw: WP64, width: Int, dw: WP64, tree: ScanTree, pb: Int):
    """The column sum's levels: each level's chunk partials (at `pb`) are the next level's rows; the top writes dst."""
    var src = aw
    for k in range(tree.depth):  # driver-loop: over the tree's levels, bottom up
        var pp = dw if k == tree.depth - 1 else wp(pb + 8 * tree.t_off[k])
        _colsum_level(src, tree.rows[k], width, pp)
        src = pp


def flag_starts(flags: I8P, n: Int) -> List[Int]:
    """The rows with a nonzero flag, ascending, then n (integer work: counts per task, one prefix, placement)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units + 1, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(unit: Int) {imm flags, imm n, imm chunk, imm cp}:
        var c = 0
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if flags[unsafe_offset=r] != 0:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var total = 0
    for u in range(units):  # small-loop(tasks: at most the core count, an exclusive prefix)
        var c = counts[u]
        counts[u] = total
        total += c
    var out = List[Int](length=total + 1, fill=n)
    var op = WP(unsafe_from_address=Int(out.unsafe_ptr()))

    def place(unit: Int) {imm flags, imm n, imm chunk, imm cp, imm op}:
        var at = cp[unsafe_offset=unit]
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if flags[unsafe_offset=r] != 0:
                op[unsafe_offset=at] = r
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
            if flags[unsafe_offset=r] != 0:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var total = 0
    for u in range(units):  # small-loop(tasks: at most the core count, an exclusive prefix)
        var c = counts[u]
        counts[u] = total
        total += c
    var out = List[Int32](length=total + 1, fill=Int32(n))
    var op = ip(Int(out.unsafe_ptr()))

    def place(unit: Int) {imm flags, imm n, imm chunk, imm cp, imm op}:
        var at = cp[unsafe_offset=unit]
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if flags[unsafe_offset=r] != 0:
                op[unsafe_offset=at] = Int32(r)
                at += 1

    host_parallelize(place, units)
    _ = len(counts)
    return out^
