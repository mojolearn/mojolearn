# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAMPLE IMPROVED AFTER IT IS DRAWN (audit w769, 2026-12-23): the engines' `optimization` words of scipy.stats.qmc,
'random-cd' and 'lloyd' (scipy/stats/_qmc.py `_random_cd`, `_lloyd_centroidal_voronoi_tessellation`), on the n x d float32
points of one draw, in place, on the host's cores or in kernels, by the same unit bodies.

WHY NOTHING EXISTING TOOK THEM. stats.qmc.discrepancy sums over all pairs of points; an exchange needs the change of that sum
alone, over one point each. x_neighbors' triangulation (squidpy's spatial graphs) is of two dimensions and answers edges.
The factors of the discrepancy are core/discrepancy_d64.mojo's, the counter stream randstreams/stream.mojo's.

RANDOM-CD. SciPy exchanges one coordinate of two points drawn at random, keeps the exchange where the centered discrepancy
falls, and stops after 100 exchanges in a row that do not help, or 10,000. Exchange p here is a function of the stream and p
alone, so the 100 that may follow are judged at once against the points as they stand: the first that helps is made and the
rest are judged again, which is the serial walk's order and its answer. With q the pair's factor, s the point's own, and
products over the other coordinates R, B, A of points 1 and 2, n^2 times the change is
  2 sum_j (R_1j - R_2j) (q(x_2k, x_jk) - q(x_1k, x_jk)) + (B_1 - B_2) (q(x_2k, x_2k) - q(x_1k, x_1k))
  - 2 n (A_1 - A_2) (s(x_2k) - s(x_1k)),  j over the other points.
LLOYD. Ten times at most every point is moved toward the mean of the corners of its Voronoi cell by 10^(-t / 10) + 0.9 of the
way, unless that takes it out of the unit cube; it ends where the least city-block distance of two points changes by less
than 1e-5. A cell is a great cube cut by the bisector of each other point; its corners are kept with the d planes they lie
on, two of them are joined where they share d - 1, and a cut puts a corner on each edge it crosses. Corners at infinity (on
the cube) are left out, as SciPy leaves them out. Points in special position (a lattice's) are told apart by shifts of 1e-9
from the counter stream, as Qhull's option QJ does. Two to four dimensions: a cell of five has a thousand corners.

CAPS. The exchanges end at 10,000; the moves at 10; a cell holds LLOYD_CORNERS corners, and a point whose cell has more stays
where it is. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_f32, dfrom_int, dgt, dle, dlt, dmax, dmin,
    dmul, dneg, dsub, dto_f32, dw,
)
from core.discrepancy_d64 import cd_own, cd_pair
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from randstreams.stream import RandStream, rs_integer_at, rs_stream, rs_u32_at

#: THE WORDS of `optimization`: none, 'random-cd', 'lloyd'
comptime QMC_AS_DRAWN = 0
comptime QMC_RANDOM_CD = 1
comptime QMC_LLOYD = 2

comptime RS_TAG_IMPROVE: UInt64 = 0x0B71000000000001
comptime RS_TAG_JOG: UInt64 = 0x0B72000000000001

#: SciPy's own stops: exchanges in all, and in a row without help
comptime CD_EXCHANGES = 10000
comptime CD_UNCHANGED = 100
#: points of one unit of an exchange's sum; rounds between two reads of the state on a device
comptime CD_BLOCK = 256
comptime CD_ROUNDS = 16
#: what n times this leaves of the change is rounding, no help
comptime _CD_NOISE = dw(1e-15)

comptime LLOYD_MOVES = 10
comptime LLOYD_TOLERANCE = dw(1e-5)
comptime LLOYD_MAX_DIM = 4
comptime LLOYD_MAX_POINTS = 65536
comptime _JOG = dw(1e-9)
#: half the side of the cube every cell begins as
comptime _FAR = dw(1024.0)
comptime _LOG_TEN_TENTH = dw(0.23025850929940458)
comptime _NINE_TENTHS = dw(0.9)
#: 64-bit words of workspace of one launch over the cells
comptime _LLOYD_ROOM = 33554432

comptime QiF32P = MutPointer[Float32, MutAnyOrigin]
comptime QiU64P = MutPointer[UInt64, MutAnyOrigin]
comptime QiI32P = MutPointer[Int32, MutAnyOrigin]
comptime QI_TPB = 64


@always_inline
def _at(x: QiF32P, i: Int) -> D64:
    return dfrom_f32(x.unsafe_load(i))


@always_inline
def _drawn(seed_lo: UInt32, seed_hi: UInt32, tag: UInt64) -> RandStream:
    return rs_stream((UInt64(seed_hi) << 32) | UInt64(seed_lo), tag)


# ---------------------------------------------------------------- random-cd


@always_inline
def cd_sum_at(x: QiF32P, n: Int, d: Int, s: RandStream, p: Int, lo: Int, hi: Int) -> D64:
    """Exchange p's sum over the points lo .. hi - 1 (module note), the pair itself left out."""
    var k = Int(rs_integer_at(s, UInt64(3 * p), Int64(0), UInt64(d)))
    var one = Int(rs_integer_at(s, UInt64(3 * p + 1), Int64(0), UInt64(n)))
    var two = Int(rs_integer_at(s, UInt64(3 * p + 2), Int64(0), UInt64(n)))
    var total = D64_ZERO
    if one == two:
        return total
    var x1 = _at(x, one * d + k)
    var x2 = _at(x, two * d + k)
    for j in range(lo, hi):  # one block's points
        if j == one or j == two:
            continue
        var r1 = D64_ONE
        var r2 = D64_ONE
        for c in range(d):  # the coordinates
            if c == k:
                continue
            var y = _at(x, j * d + c)
            r1 = dmul(r1, cd_pair(_at(x, one * d + c), y))
            r2 = dmul(r2, cd_pair(_at(x, two * d + c), y))
        var y = _at(x, j * d + k)
        total = dadd(total, dmul(dsub(r1, r2), dsub(cd_pair(x2, y), cd_pair(x1, y))))
    return total


@always_inline
def cd_helps(x: QiF32P, n: Int, d: Int, s: RandStream, p: Int, sums: QiU64P, blocks: Int) -> Bool:
    """Whether exchange p lowers the discrepancy, from its blocks' sums."""
    var k = Int(rs_integer_at(s, UInt64(3 * p), Int64(0), UInt64(d)))
    var one = Int(rs_integer_at(s, UInt64(3 * p + 1), Int64(0), UInt64(n)))
    var two = Int(rs_integer_at(s, UInt64(3 * p + 2), Int64(0), UInt64(n)))
    if one == two:
        return False
    var total = D64_ZERO
    for b in range(blocks):  # the blocks
        total = dadd(total, sums.unsafe_load(b))
    var a1 = D64_ONE
    var a2 = D64_ONE
    var b1 = D64_ONE
    var b2 = D64_ONE
    for c in range(d):  # the coordinates
        if c == k:
            continue
        var u = _at(x, one * d + c)
        var v = _at(x, two * d + c)
        a1 = dmul(a1, cd_own(u))
        a2 = dmul(a2, cd_own(v))
        b1 = dmul(b1, cd_pair(u, u))
        b2 = dmul(b2, cd_pair(v, v))
    var x1 = _at(x, one * d + k)
    var x2 = _at(x, two * d + k)
    var change = dadd(dmul(D64_TWO, total), dmul(dsub(b1, b2), dsub(cd_pair(x2, x2), cd_pair(x1, x1))))
    change = dsub(change, dmul(dfrom_int(2 * n), dmul(dsub(a1, a2), dsub(cd_own(x2), cd_own(x1)))))
    return dlt(change, dneg(dmul(_CD_NOISE, dfrom_int(n))))


@always_inline
def cd_round_size(state: QiI32P) -> Int:
    """The exchanges this round judges: none once the walk is over. STATE: the exchanges judged so far, how many of the last
    did not help."""
    var left = min(CD_EXCHANGES - Int(state.unsafe_load(0)), CD_UNCHANGED - Int(state.unsafe_load(1)))
    return max(left, 0)


@always_inline
def cd_take(x: QiF32P, n: Int, d: Int, s: RandStream, helps: QiI32P, state: QiI32P):
    """The first exchange of the round that helps is made, and the state moved on past it, or past them all."""
    var size = cd_round_size(state)
    var first = Int(state.unsafe_load(0))
    for u in range(size):  # small-loop(a round's exchanges, at most 100)
        if helps.unsafe_load(u) != 0:
            var p = first + u
            var k = Int(rs_integer_at(s, UInt64(3 * p), Int64(0), UInt64(d)))
            var one = Int(rs_integer_at(s, UInt64(3 * p + 1), Int64(0), UInt64(n))) * d + k
            var two = Int(rs_integer_at(s, UInt64(3 * p + 2), Int64(0), UInt64(n))) * d + k
            var held = x.unsafe_load(one)
            x.unsafe_store(one, x.unsafe_load(two))
            x.unsafe_store(two, held)
            state.unsafe_store(0, Int32(p + 1))
            state.unsafe_store(1, Int32(0))
            return
    state.unsafe_store(0, Int32(first + size))
    state.unsafe_store(1, state.unsafe_load(1) + Int32(size))


def _improve_cd_host(x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64):
    var s = rs_stream(seed, RS_TAG_IMPROVE + call)
    var blocks = (n + CD_BLOCK - 1) // CD_BLOCK
    var sums = List[UInt64](length=CD_UNCHANGED * blocks, fill=UInt64(0))
    var helps = List[Int32](length=CD_UNCHANGED, fill=Int32(0))
    var state = List[Int32](length=2, fill=Int32(0))
    var sp = QiU64P(unsafe_from_address=Int(sums.unsafe_ptr()))
    var hp = QiI32P(unsafe_from_address=Int(helps.unsafe_ptr()))
    var tp = QiI32P(unsafe_from_address=Int(state.unsafe_ptr()))
    while True:  # driver-loop: over the rounds (each judges an exchange at least, 10,000 in all)
        var size = cd_round_size(tp)
        if size == 0:
            break
        var units = size * blocks
        var first = Int(state[0])
        var tasks = max(host_predict_task_count_work(units, size * n * d * 16), 1)
        var chunk = host_predict_chunk(units, tasks)

        def task(t: Int) {imm x, imm sp, imm n, imm d, imm s, imm first, imm blocks, imm units, imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, units)):  # this task's blocks
                var u = e // blocks
                var b = e - u * blocks
                sp.unsafe_store(e, cd_sum_at(x, n, d, s, first + u, b * CD_BLOCK, min(n, (b + 1) * CD_BLOCK)))

        host_parallelize(task, tasks)
        for u in range(size):  # small-loop(a round's exchanges)
            hp.unsafe_store(u, Int32(1 if cd_helps(x, n, d, s, first + u, sp + u * blocks, blocks) else 0))
        cd_take(x, n, d, s, hp, tp)
    _ = len(sums) + len(helps) + len(state)  # read through their pointers


def cd_sum_kernel(x: QiF32P, sums: QiU64P, state: QiI32P, n: Int32, d: Int32, seed_lo: UInt32, seed_hi: UInt32,
                  call: Int64, blocks: Int32):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var u = e // Int(blocks)
    if u >= cd_round_size(state):
        return
    var b = e - u * Int(blocks)
    var s = _drawn(seed_lo, seed_hi, RS_TAG_IMPROVE + call.cast[DType.uint64]())
    sums.unsafe_store(e, cd_sum_at(x, Int(n), Int(d), s, Int(state.unsafe_load(0)) + u, b * CD_BLOCK,
                                   min(Int(n), (b + 1) * CD_BLOCK)))


def cd_help_kernel(x: QiF32P, sums: QiU64P, state: QiI32P, helps: QiI32P, n: Int32, d: Int32, seed_lo: UInt32,
                   seed_hi: UInt32, call: Int64, blocks: Int32):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u >= cd_round_size(state):
        return
    var s = _drawn(seed_lo, seed_hi, RS_TAG_IMPROVE + call.cast[DType.uint64]())
    var good = cd_helps(x, Int(n), Int(d), s, Int(state.unsafe_load(0)) + u, sums + u * Int(blocks), Int(blocks))
    helps.unsafe_store(u, Int32(1 if good else 0))


def cd_take_kernel(x: QiF32P, state: QiI32P, helps: QiI32P, n: Int32, d: Int32, seed_lo: UInt32, seed_hi: UInt32,
                   call: Int64):
    if Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x) != 0:
        return
    var s = _drawn(seed_lo, seed_hi, RS_TAG_IMPROVE + call.cast[DType.uint64]())
    cd_take(x, Int(n), Int(d), s, helps, state)


def _improve_cd_device(ctx: DeviceContext, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64) raises:
    var blocks = (n + CD_BLOCK - 1) // CD_BLOCK
    var units = CD_UNCHANGED * blocks
    var sums = ctx.enqueue_create_buffer[DType.uint64](units)
    var helps = ctx.enqueue_create_buffer[DType.int32](CD_UNCHANGED)
    var state = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_memset(state, Int32(0))
    var lo = UInt32(seed & 0xFFFFFFFF)
    var hi = UInt32(seed >> 32)
    var at = call.cast[DType.int64]()
    var seen = List[Int32](length=2, fill=Int32(0))
    while True:  # driver-loop: over the groups of rounds between two reads of the state (two words)
        for _ in range(CD_ROUNDS):  # driver-loop: over the rounds (a round of a walk that is over does nothing)
            ctx.enqueue_function[cd_sum_kernel](
                x, sums.unsafe_ptr(), state.unsafe_ptr(), Int32(n), Int32(d), lo, hi, at, Int32(blocks),
                grid_dim=((units + QI_TPB - 1) // QI_TPB, 1, 1), block_dim=(QI_TPB, 1, 1))
            ctx.enqueue_function[cd_help_kernel](
                x, sums.unsafe_ptr(), state.unsafe_ptr(), helps.unsafe_ptr(), Int32(n), Int32(d), lo, hi, at, Int32(blocks),
                grid_dim=((CD_UNCHANGED + QI_TPB - 1) // QI_TPB, 1, 1), block_dim=(QI_TPB, 1, 1))
            ctx.enqueue_function[cd_take_kernel](
                x, state.unsafe_ptr(), helps.unsafe_ptr(), Int32(n), Int32(d), lo, hi, at,
                grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(seen.unsafe_ptr())),
                         src_buf=state)
        ctx.synchronize()
        if Int(seen[0]) >= CD_EXCHANGES or Int(seen[1]) >= CD_UNCHANGED:
            break
    _ = sums^
    _ = helps^
    _ = state^


# ---------------------------------------------------------------- lloyd


@always_inline
def lloyd_corners(d: Int) -> Int:
    """The corners one cell may hold while it is cut (a cell of a random sample has 6, 27, 159 in 2, 3, 4 dimensions)."""
    return 64 if d == 2 else (512 if d == 3 else 4096)


@always_inline
def lloyd_words(d: Int) -> Int:
    """The 64-bit words of one cell's workspace: its corners' coordinates and heights over the plane, and their planes' ids
    (two int32 a word)."""
    return lloyd_corners(d) * (d + 1) + lloyd_corners(d) * ((d + 1) // 2)


@always_inline
def _jogged(x: QiF32P, d: Int, s: RandStream, i: Int, c: Int) -> D64:
    """Coordinate c of point i, shifted by less than 1e-9 (module note)."""
    var u = ddiv(dfrom_int(Int(rs_u32_at(s, UInt64(i * d + c)))), dfrom_int(4294967296))
    return dadd(_at(x, i * d + c), dmul(_JOG, dsub(dmul(D64_TWO, u), D64_ONE)))


@always_inline
def _shared(ids: QiI32P, d: Int, a: Int, b: Int, kept: Int) -> Int:
    """How many planes corners a and b both lie on; they are written as corner `kept`'s first ones (kept below 0: not)."""
    var many = 0
    for u in range(d):  # small-loop(at most four planes)
        var plane = ids.unsafe_load(a * d + u)
        for v in range(d):  # small-loop(at most four planes)
            if ids.unsafe_load(b * d + v) == plane:
                if kept >= 0 and many < d:
                    ids.unsafe_store(kept * d + many, plane)
                many += 1
                break
    return many


@always_inline
def lloyd_move_at(x: QiF32P, n: Int, d: Int, i: Int, s: RandStream, step: D64, room: QiU64P, dst: QiF32P):
    """Point i moved `step` of the way to the mean of its cell's corners, into dst; where it stands if the cell has no corner,
    too many of them, or the move leaves the unit cube."""
    var cap = lloyd_corners(d)
    var spots = room  # d coordinates a corner, about the point
    var heights = room + cap * d
    var ids = (room + cap * (d + 1)).bitcast[Int32]()  # d planes a corner: a point's number, or below 0 a side of the cube
    var count = 1 << d
    for v in range(count):  # small-loop(the cube's corners, at most 16)
        for c in range(d):  # small-loop(the coordinates)
            var up = (v >> c) & 1
            spots.unsafe_store(v * d + c, _FAR if up == 1 else dneg(_FAR))
            ids.unsafe_store(v * d + c, Int32(-1 - 2 * c - up))
    var whole = True
    var mine = SIMD[DType.uint64, 4](0)
    for c in range(d):  # small-loop(the coordinates)
        mine[c] = _jogged(x, d, s, i, c)
    for j in range(n):  # the other points, a cut each
        if j == i or not whole:
            continue
        # the bisector: gap . y = |gap|^2 / 2
        var gap = SIMD[DType.uint64, 4](0)
        var half = D64_ZERO
        for c in range(d):  # small-loop(the coordinates)
            gap[c] = dsub(_jogged(x, d, s, j, c), mine[c])
            half = dadd(half, dmul(gap[c], gap[c]))
        half = ddiv(half, D64_TWO)
        var lost = 0
        for v in range(count):  # the corners
            var h = dneg(half)
            for c in range(d):  # small-loop(the coordinates)
                h = dadd(h, dmul(gap[c], spots.unsafe_load(v * d + c)))
            heights.unsafe_store(v, h)
            if dgt(h, D64_ZERO):
                lost += 1
        if lost == 0:
            continue
        # a corner on every edge from a corner lost to one kept, after the others
        var more = count
        for a in range(count):  # the corners lost
            var ha = heights.unsafe_load(a)
            if not dgt(ha, D64_ZERO):
                continue
            for b in range(count):  # the corners kept
                var hb = heights.unsafe_load(b)
                if dgt(hb, D64_ZERO) or _shared(ids, d, a, b, -1) != d - 1:
                    continue
                if more == cap:
                    whole = False
                    break
                _ = _shared(ids, d, a, b, more)
                ids.unsafe_store(more * d + d - 1, Int32(j))
                var part = ddiv(ha, dsub(ha, hb))
                for c in range(d):  # small-loop(the coordinates)
                    var from_ = spots.unsafe_load(a * d + c)
                    spots.unsafe_store(more * d + c, dadd(from_, dmul(part, dsub(spots.unsafe_load(b * d + c), from_))))
                heights.unsafe_store(more, dneg(D64_ONE))
                more += 1
            if not whole:
                break
        # the corners kept moved up
        var to = 0
        for v in range(more):  # the corners
            if dgt(heights.unsafe_load(v), D64_ZERO):
                continue
            if to != v:
                for c in range(d):  # small-loop(the coordinates)
                    spots.unsafe_store(to * d + c, spots.unsafe_load(v * d + c))
                    ids.unsafe_store(to * d + c, ids.unsafe_load(v * d + c))
            to += 1
        count = to
    # the mean of the corners that lie on no side of the cube
    var finite = 0
    for v in range(count):  # the corners
        var inner = True
        for c in range(d):  # small-loop(the planes)
            inner = inner and ids.unsafe_load(v * d + c) >= 0
        heights.unsafe_store(v, D64_ONE if inner else D64_ZERO)
        finite += 1 if inner else 0
    var inside = whole and finite > 0
    for c in range(d):  # small-loop(the coordinates)
        var mean = D64_ZERO
        for v in range(count):  # the corners
            if deq(heights.unsafe_load(v), D64_ONE):
                mean = dadd(mean, spots.unsafe_load(v * d + c))
        var at = _at(x, i * d + c)
        if finite > 0:
            at = dadd(at, dmul(step, ddiv(mean, dfrom_int(finite))))
        inside = inside and not dlt(at, D64_ZERO) and dle(at, D64_ONE)
        dst.unsafe_store(i * d + c, dto_f32(at))
    if not inside:
        for c in range(d):  # small-loop(the coordinates)
            dst.unsafe_store(i * d + c, x.unsafe_load(i * d + c))


@always_inline
def lloyd_near_at(x: QiF32P, n: Int, d: Int, i: Int) -> D64:
    """The least city-block distance of point i from the points after it."""
    var least = D64_INF
    for j in range(i + 1, n):  # the points after it
        var s = D64_ZERO
        for c in range(d):  # small-loop(the coordinates)
            s = dadd(s, dabs(dsub(_at(x, i * d + c), _at(x, j * d + c))))
        least = dmin(least, s)
    return least


@always_inline
def _step(t: Int) -> D64:
    """The part of the way move t takes: 10^(-t / 10) + 0.9."""
    return dadd(dexp(dneg(dmul(dfrom_int(t), _LOG_TEN_TENTH))), _NINE_TENTHS)


def _improve_lloyd_host(x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64):
    var s = rs_stream(seed, RS_TAG_JOG + call)
    var rows = List[UInt64](length=n, fill=UInt64(0))
    var moved = List[Float32](length=n * d, fill=Float32(0))
    var rp = QiU64P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var mp = QiF32P(unsafe_from_address=Int(moved.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(n, n * n * d * 16), 1)
    var words = lloyd_words(d)

    def near_task(t: Int) {imm x, imm rp, imm n, imm d, imm tasks}:
        for i in range(t, n, tasks):  # this task's points, dealt round: a later one has fewer after it
            rp.unsafe_store(i, lloyd_near_at(x, n, d, i))

    var before = D64_INF
    for t in range(LLOYD_MOVES + 1):  # driver-loop: over the moves (ten at most)
        host_parallelize(near_task, tasks)
        var least = D64_INF
        for i in range(n):  # driver-loop: over the points' least distances
            least = dmin(least, rows[i])
        if t > 0 and dlt(dabs(dsub(least, before)), LLOYD_TOLERANCE):
            break
        before = least
        if t == LLOYD_MOVES:
            break
        var step = _step(t)

        def move_task(u: Int) {imm x, imm mp, imm n, imm d, imm s, imm step, imm tasks, imm words}:
            var room = List[UInt64](length=words, fill=UInt64(0))
            var wp = QiU64P(unsafe_from_address=Int(room.unsafe_ptr()))
            for i in range(u, n, tasks):  # this task's points
                lloyd_move_at(x, n, d, i, s, step, wp, mp)
            _ = len(room)  # written through its pointer

        host_parallelize(move_task, tasks)
        for e in range(n * d):  # driver-loop: over the coordinates moved
            x.unsafe_store(e, moved[e])
    _ = len(rows) + len(moved)  # written through their pointers


def lloyd_near_kernel(x: QiF32P, rows: QiU64P, n: Int32, d: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    rows.unsafe_store(i, lloyd_near_at(x, Int(n), Int(d), i))


def lloyd_least_kernel(rows: QiU64P, dst: QiU64P, n: Int32):
    """The least of 256 rows a thread."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g * 256 >= Int(n):
        return
    var least = D64_INF
    for i in range(g * 256, min(Int(n), (g + 1) * 256)):  # the thread's rows
        least = dmin(least, rows.unsafe_load(i))
    dst.unsafe_store(g, least)


def lloyd_move_kernel(x: QiF32P, dst: QiF32P, room: QiU64P, n: Int32, d: Int32, seed_lo: UInt32, seed_hi: UInt32,
                      call: Int64, step: UInt64, first: Int32, count: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    var s = _drawn(seed_lo, seed_hi, RS_TAG_JOG + call.cast[DType.uint64]())
    lloyd_move_at(x, Int(n), Int(d), Int(first) + t, s, step, room + t * lloyd_words(Int(d)), dst)


def _improve_lloyd_device(ctx: DeviceContext, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64) raises:
    """The moves in kernels, the points of one read and those of the next in two buffers that take turns; one number is read a
    move, the least distance."""
    var words = lloyd_words(d)
    var span = min(n, max(_LLOYD_ROOM // words, 1))
    var room = ctx.enqueue_create_buffer[DType.uint64](span * words)
    var rows = ctx.enqueue_create_buffer[DType.uint64](n)
    var groups = (n + 255) // 256
    var some = ctx.enqueue_create_buffer[DType.uint64](groups)
    var one = ctx.enqueue_create_buffer[DType.uint64](1)
    var other = ctx.enqueue_create_buffer[DType.float32](n * d)
    var lo = UInt32(seed & 0xFFFFFFFF)
    var hi = UInt32(seed >> 32)
    var at = call.cast[DType.int64]()
    var seen = List[UInt64](length=1, fill=UInt64(0))
    var here = x
    var there = QiF32P(unsafe_from_address=Int(other.unsafe_ptr()))
    var before = D64_INF
    for t in range(LLOYD_MOVES + 1):  # driver-loop: over the moves (ten at most)
        ctx.enqueue_function[lloyd_near_kernel](
            here, rows.unsafe_ptr(), Int32(n), Int32(d), grid_dim=((n + QI_TPB - 1) // QI_TPB, 1, 1),
            block_dim=(QI_TPB, 1, 1))
        # (at most 65,536 points: two folds of 256)
        ctx.enqueue_function[lloyd_least_kernel](
            rows.unsafe_ptr(), some.unsafe_ptr(), Int32(n), grid_dim=((groups + QI_TPB - 1) // QI_TPB, 1, 1),
            block_dim=(QI_TPB, 1, 1))
        ctx.enqueue_function[lloyd_least_kernel](
            some.unsafe_ptr(), one.unsafe_ptr(), Int32(groups), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(seen.unsafe_ptr())),
                         src_buf=one)
        ctx.synchronize()
        var least = seen[0]
        if t > 0 and dlt(dabs(dsub(least, before)), LLOYD_TOLERANCE):
            break
        before = least
        if t == LLOYD_MOVES:
            break
        var first = 0
        while first < n:  # driver-loop: over the launches the cells' workspace allows
            var count = min(span, n - first)
            ctx.enqueue_function[lloyd_move_kernel](
                here, there, room.unsafe_ptr(), Int32(n), Int32(d), lo, hi, at, _step(t), Int32(first), Int32(count),
                grid_dim=((count + QI_TPB - 1) // QI_TPB, 1, 1), block_dim=(QI_TPB, 1, 1))
            first += count
        var held = here
        here = there
        there = held
    if Int(here) != Int(x):
        ctx.enqueue_function[lloyd_copy_kernel](
            here, x, Int32(n * d), grid_dim=((n * d + QI_TPB - 1) // QI_TPB, 1, 1), block_dim=(QI_TPB, 1, 1))
        ctx.synchronize()
    _ = room^
    _ = rows^
    _ = some^
    _ = one^
    _ = other^


def lloyd_copy_kernel(src: QiF32P, dst: QiF32P, count: Int32):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(count):
        dst.unsafe_store(e, src.unsafe_load(e))


# ---------------------------------------------------------------- the two columns


def qmc_improve_admit(word: Int, n: Int, d: Int) raises:
    """What 'lloyd' is served for, SciPy's refusal of one dimension among it. Host side, once per draw."""
    if word != QMC_LLOYD or n == 0:
        return
    if d < 2:
        raise Error("ValueError: `sample` dimension is not >= 2")
    if d > LLOYD_MAX_DIM or n > LLOYD_MAX_POINTS:
        raise Error("ValueError: optimization='lloyd' serves samples of 2 to " + String(LLOYD_MAX_DIM) + " dimensions and at "
                    + "most " + String(LLOYD_MAX_POINTS) + " points, got " + String(n) + " points of " + String(d)
                    + ": a Voronoi cell has some thousand corners in five dimensions; use 'random-cd'")


def qmc_improve_host(word: Int, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64):
    """The n x d points at x improved in place on the host's cores; `call` the engine's point count before the draw."""
    if n < 2:
        return
    if word == QMC_LLOYD:
        _improve_lloyd_host(x, n, d, seed, call)
    elif d > 1:  # (one coordinate's discrepancy does not see its order)
        _improve_cd_host(x, n, d, seed, call)


def qmc_improve_device(ctx: DeviceContext, word: Int, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64) raises:
    """The same on the device words at x, finished when this returns."""
    if n < 2:
        return
    if word == QMC_LLOYD:
        _improve_lloyd_device(ctx, x, n, d, seed, call)
    elif d > 1:
        _improve_cd_device(ctx, x, n, d, seed, call)
