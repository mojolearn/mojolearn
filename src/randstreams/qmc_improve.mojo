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
alone, so several that follow (a kernel's round all 100, the host's a batch: `_improve_cd_host`) are judged at once against the
points as they stand: the first that helps is made and the rest are judged again, which is the serial walk's order and its
answer. With q the pair's factor, s the point's own, and
products over the other coordinates R, B, A of points 1 and 2, n^2 times the change is
  2 sum_j (R_1j - R_2j) (q(x_2k, x_jk) - q(x_1k, x_jk)) + (B_1 - B_2) (q(x_2k, x_2k) - q(x_1k, x_1k))
  - 2 n (A_1 - A_2) (s(x_2k) - s(x_1k)),  j over the other points.
LLOYD. Ten times at most every point is moved toward the mean of the corners of its Voronoi cell by 10^(-t / 10) + 0.9 of the
way, unless that takes it out of the unit cube; it ends where the least city-block distance of two points changes by less
than 1e-5. A cell is a great cube cut by the bisector of each other point (`lloyd_move_at`, THE CUT). Corners at infinity (on
the cube) are left out, as SciPy leaves them out. Points in special position (a lattice's) are told apart by shifts of 1e-9
from the counter stream, as Qhull's option QJ does.

CAPS. The exchanges end at 10,000; the moves at 10; a cell holds `lloyd_corners` corners, seven times a random sample's and
more, and a point whose cell has more stays where it is. Two to six dimensions: a cell of seven has near a hundred thousand
corners, some hundred megabytes for each core and for each kernel's thread. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_f32, dfrom_int, dgt, dle, dlt, dmax, dmin,
    dmul, dneg, dsub, dto_f32, dw,
)
from core.discrepancy_d64 import cd_own, cd_pair
from core.host_parallel import host_nested_units, host_parallelize
from core.host_predict_threads import (
    HOST_MIN_TASK_WORK, host_predict_chunk, host_predict_task_count_work, host_predict_workers,
)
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
comptime LLOYD_MAX_DIM = 6
comptime LLOYD_MAX_POINTS = 1048576
#: pairs of points one launch looks at, at most
comptime _LLOYD_PAIRS = 4294967296
comptime _JOG = dw(1e-9)
#: half the side of the cube every cell begins as
comptime _FAR = dw(1024.0)
#: the new number of a corner cut off
comptime _GONE = UInt64(0xFFFFFFFFFFFFFFFF)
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
def cd_take(x: QiF32P, n: Int, d: Int, s: RandStream, helps: QiI32P, state: QiI32P, size: Int):
    """The first exchange that helps of the `size` judged (at most cd_round_size(state)) is made, and the state moved on past
    it, or past them all. An exchange judged after it is judged again, by its own number, so `size` moves no bit."""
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


def _improve_cd_host[counted: Bool = False](x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64) -> Int:
    """The walk on the host. Answers how many exchanges it judged, the ones thrown away among them, where `counted` (a check's
    question; else 0, and nothing is counted)."""
    var s = rs_stream(seed, RS_TAG_IMPROVE + call)
    var blocks = (n + CD_BLOCK - 1) // CD_BLOCK
    var sums = List[UInt64](length=CD_UNCHANGED * blocks, fill=UInt64(0))
    var helps = List[Int32](length=CD_UNCHANGED, fill=Int32(0))
    var state = List[Int32](length=2, fill=Int32(0))
    var sp = QiU64P(unsafe_from_address=Int(sums.unsafe_ptr()))
    var hp = QiI32P(unsafe_from_address=Int(helps.unsafe_ptr()))
    var tp = QiI32P(unsafe_from_address=Int(state.unsafe_ptr()))
    # THE BATCH. What is judged after an exchange that helps is thrown away, so exchanges are judged at once only where the
    # grain rule runs them side by side. With `work` one exchange's operations and G the least a task is given:
    #   least  the tasks a round of one exchange a worker is split into; a round after a help judges that many
    #   forks  the fewest exchanges that are split at all (2 G operations); a smaller round would judge them one after another
    #          on this thread, so it judges one, the serial walk's own count, on a machine of any core count
    #   most   one exchange a worker, or one G a worker where an exchange is less: a larger round has no more tasks, only longer
    #          ones. (The rule's task count itself is no cap: under G an exchange it is below every batch, so nothing would fork.)
    # Between them a round judges as many as have failed since the last help, and `least` more: twice as many each time.
    # The walk is the serial one whatever the batches: exchange p's draws are the stream's numbers 3p to 3p + 2, it is judged
    # against the points every earlier help left, the state counts exchanges and no rounds, and the sums' blocks are cut by
    # CD_BLOCK alone. So neither the batches nor the worker count moves a bit.
    # `work`: n points of d coordinates, each two pair factors, two products and three widenings that run side by side, taken as
    # 16 of the grain rule's operations (an estimate; it moves threads, never a bit).
    var work = n * d * 16
    var workers = host_nested_units(host_predict_workers())  # (one inside another split's task)
    var least = host_predict_task_count_work(workers, workers * work)
    var forks = (2 * HOST_MIN_TASK_WORK + work - 1) // work if workers > 1 else CD_UNCHANGED + 1
    var most = workers * ((HOST_MIN_TASK_WORK + work - 1) // work)
    var judged = 0
    while True:  # driver-loop: over the rounds (each judges an exchange at least, 10,000 in all)
        var left = cd_round_size(tp)
        if left == 0:
            break
        var size = min(left, min(Int(tp.unsafe_load(1)) + least, most))
        var tasks = 1
        if size < forks:
            size = 1
        else:
            tasks = host_predict_task_count_work(size * blocks, size * work)
        comptime if counted:
            judged += size
        var units = size * blocks
        var first = Int(tp.unsafe_load(0))
        var chunk = host_predict_chunk(units, tasks)

        def task(t: Int) {imm x, imm sp, imm n, imm d, imm s, imm first, imm blocks, imm units, imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, units)):  # this task's blocks
                var u = e // blocks
                var b = e - u * blocks
                sp.unsafe_store(e, cd_sum_at(x, n, d, s, first + u, b * CD_BLOCK, min(n, (b + 1) * CD_BLOCK)))

        if tasks == 1:
            task(0)
        else:
            host_parallelize(task, tasks)
        for u in range(size):  # small-loop(a round's exchanges)
            hp.unsafe_store(u, Int32(1 if cd_helps(x, n, d, s, first + u, sp.unsafe_offset(u * blocks), blocks) else 0))
        cd_take(x, n, d, s, hp, tp, size)
    _ = len(sums) + len(helps) + len(state)  # read through their pointers
    return judged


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
    var good = cd_helps(x, Int(n), Int(d), s, Int(state.unsafe_load(0)) + u, sums.unsafe_offset(u * Int(blocks)), Int(blocks))
    helps.unsafe_store(u, Int32(1 if good else 0))


def cd_take_kernel(x: QiF32P, state: QiI32P, helps: QiI32P, n: Int32, d: Int32, seed_lo: UInt32, seed_hi: UInt32,
                   call: Int64):
    if Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x) != 0:
        return
    var s = _drawn(seed_lo, seed_hi, RS_TAG_IMPROVE + call.cast[DType.uint64]())
    cd_take(x, Int(n), Int(d), s, helps, state, cd_round_size(state))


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
    """The corners one cell may hold while it is cut (a cell of a random sample has some 6, 27, 159, 1,120 and 9,075 of them in
    2, 3, 4, 5 and 6 dimensions)."""
    return 64 if d == 2 else (512 if d == 3 else (4096 if d == 4 else (16384 if d == 5 else 65536)))


@always_inline
def lloyd_words(d: Int) -> Int:
    """The 64-bit words of one cell's workspace: its corners' coordinates (d a corner) and heights over the plane (one), their
    planes and their neighbours (d int32 each)."""
    return lloyd_corners(d) * (2 * d + 1)


@always_inline
def _jogged(x: QiF32P, d: Int, s: RandStream, i: Int, c: Int) -> D64:
    """Coordinate c of point i, shifted by less than 1e-9 (module note)."""
    var u = ddiv(dfrom_int(Int(rs_u32_at(s, UInt64(i * d + c)))), dfrom_int(4294967296))
    return dadd(_at(x, i * d + c), dmul(_JOG, dsub(dmul(D64_TWO, u), D64_ONE)))


@always_inline
def lloyd_move_at(x: QiF32P, n: Int, d: Int, i: Int, jogged: QiU64P, step: D64, room: QiU64P, dst: QiF32P):
    """Point i moved `step` of the way to the mean of its cell's corners, into dst; where it stands if the cell has no corner,
    too many of them, or the move leaves the unit cube. JOGGED: every point's coordinates as `_jogged` shifts them, made once a
    move (each cell reads all of them).

    THE CUT. A corner lies on d planes and ends d edges, edge u the one that leaves plane u; its neighbour along each is kept
    beside the plane. A bisector takes the corners above it away and puts a new one on every edge from a corner lost to one
    kept, on the lost one's planes but the edge's and on the bisector. The new corners' edges in the bisector are found by
    going round a face of the cell: from a corner lost, along the face's corners lost, to the next edge that leaves them. So
    a cut costs its corners and those walks, no search among pairs of corners. A bisector farther off than the cell's farthest
    corner cuts nothing and is passed over."""
    var cap = lloyd_corners(d)
    var spots = room  # d coordinates a corner, about the point
    var heights = room.unsafe_offset(cap * d)
    var ids = (room.unsafe_offset(cap * (d + 1))).unsafe_bitcast[Int32]()  # d planes a corner: a point's number, or below 0 a side of the cube
    var ways = ids.unsafe_offset(cap * d)  # d neighbours a corner; while a cut is made, below 0 at a corner lost: -1 less the new corner there
    var count = 1 << d
    for v in range(count):  # small-loop(the cube's corners, at most 64)
        for c in range(d):  # small-loop(the coordinates)
            var up = (v >> c) & 1
            spots.unsafe_store(v * d + c, _FAR if up == 1 else dneg(_FAR))
            ids.unsafe_store(v * d + c, Int32(-1 - 2 * c - up))
            ways.unsafe_store(v * d + c, Int32(v ^ (1 << c)))
    var whole = True
    var reach = dmul(dmul(dfrom_int(2 * d), _FAR), _FAR)  # twice the square of the farthest corner's distance
    # (arrays, not vectors: a coordinate's word is chosen by the loop's variable, at run time; lane w952, AGENTS.md part 6.
    # `gap` is made once: every word that is read is written first for each other point)
    var mine = Array[UInt64, 8](fill=D64_ZERO)
    var gap = Array[UInt64, 8](fill=D64_ZERO)
    for c in range(d):  # small-loop(the coordinates)
        mine[c] = jogged.unsafe_load(i * d + c)
    for j in range(n):  # the other points, a cut each
        if j == i:
            continue
        # the bisector: gap . y = |gap|^2 / 2
        var half = D64_ZERO
        for c in range(d):  # small-loop(the coordinates)
            gap[c] = dsub(jogged.unsafe_load(j * d + c), mine[c])
            half = dadd(half, dmul(gap[c], gap[c]))
        half = ddiv(half, D64_TWO)
        if dgt(half, reach):  # (its distance is |gap| / 2)
            continue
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
            for u in range(d):  # small-loop(its edges)
                var b = Int(ways.unsafe_load(a * d + u))
                var hb = heights.unsafe_load(b)
                if dgt(hb, D64_ZERO):
                    continue
                if more == cap:
                    whole = False
                    break
                var part = ddiv(ha, dsub(ha, hb))
                for c in range(d):  # small-loop(the coordinates, the planes)
                    var from_ = spots.unsafe_load(a * d + c)
                    spots.unsafe_store(more * d + c, dadd(from_, dmul(part, dsub(spots.unsafe_load(b * d + c), from_))))
                    ids.unsafe_store(more * d + c, ids.unsafe_load(a * d + c))
                ids.unsafe_store(more * d + u, Int32(j))
                ways.unsafe_store(more * d + u, Int32(b))
                for c in range(d):  # small-loop(the edges of the corner kept)
                    if Int(ways.unsafe_load(b * d + c)) == a:
                        ways.unsafe_store(b * d + c, Int32(more))
                        break
                ways.unsafe_store(a * d + u, Int32(-1 - more))
                heights.unsafe_store(more, dneg(D64_ONE))
                more += 1
            if not whole:
                break
        # the new corners' edges within the bisector: edge w of the one on edge u of corner a, round the face that leaves a's
        # planes u and w
        for a in range(count):  # the corners lost
            if not whole:
                break
            if not dgt(heights.unsafe_load(a), D64_ZERO):
                continue
            for e in range(d * d):  # small-loop(the pairs of edges)
                var u = e // d
                var w = e - u * d
                var cut = Int(ways.unsafe_load(a * d + u))
                if u == w or cut >= 0:
                    continue
                var at = a
                var along = w  # the edge taken from `at`
                var plane = ids.unsafe_load(a * d + u)  # the plane, not of the face, that this edge lies on
                var met = 0
                for _ in range(count):  # the face's corners lost
                    var next_ = Int(ways.unsafe_load(at * d + along))
                    if next_ < 0:
                        met = next_
                        break
                    var turn = 0
                    var back = 0
                    for c in range(d):  # small-loop(the planes)
                        if ids.unsafe_load(next_ * d + c) == plane:
                            turn = c
                        elif Int(ways.unsafe_load(next_ * d + c)) == at:
                            back = c
                    plane = ids.unsafe_load(next_ * d + back)
                    at = next_
                    along = turn
                if met == 0:  # (no way out: the cell's rounding does not hold together)
                    whole = False
                    break
                ways.unsafe_store((-1 - cut) * d + w, Int32(-1 - met))
        if not whole:
            break
        # the corners kept moved up, each neighbour by its new number
        var to = 0
        for v in range(more):  # the corners
            var gone = dgt(heights.unsafe_load(v), D64_ZERO)
            heights.unsafe_store(v, _GONE if gone else UInt64(to))
            to += 0 if gone else 1
        reach = D64_ZERO
        for v in range(more):  # the corners
            var number = heights.unsafe_load(v)
            if number == _GONE:
                continue
            var k = Int(number)
            var square = D64_ZERO
            for c in range(d):  # small-loop(the coordinates, the planes)
                var y = spots.unsafe_load(v * d + c)
                square = dadd(square, dmul(y, y))
                spots.unsafe_store(k * d + c, y)
                ids.unsafe_store(k * d + c, ids.unsafe_load(v * d + c))
                ways.unsafe_store(k * d + c, Int32(Int(heights.unsafe_load(Int(ways.unsafe_load(v * d + c))))))
            reach = dmax(reach, square)
        reach = dmul(D64_TWO, reach)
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
    var jogged = List[UInt64](length=n * d, fill=UInt64(0))
    var jp = QiU64P(unsafe_from_address=Int(jogged.unsafe_ptr()))

    def jog_task(u: Int) {imm x, imm jp, imm n, imm d, imm s, imm tasks}:
        for i in range(u, n, tasks):  # this task's points
            for c in range(d):  # small-loop(the coordinates)
                jp.unsafe_store(i * d + c, _jogged(x, d, s, i, c))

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

        host_parallelize(jog_task, tasks)

        def move_task(u: Int) {imm x, imm mp, imm n, imm d, imm jp, imm step, imm tasks, imm words}:
            var room = List[UInt64](length=words, fill=UInt64(0))
            var wp = QiU64P(unsafe_from_address=Int(room.unsafe_ptr()))
            for i in range(u, n, tasks):  # this task's points
                lloyd_move_at(x, n, d, i, jp, step, wp, mp)
            _ = len(room)  # written through its pointer

        host_parallelize(move_task, tasks)
        for e in range(n * d):  # driver-loop: over the coordinates moved
            x.unsafe_store(e, moved[e])
    _ = len(rows) + len(moved) + len(jogged)  # written through their pointers


def lloyd_near_kernel(x: QiF32P, rows: QiU64P, n: Int32, d: Int32, first: Int32, count: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    var i = Int(first) + t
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


def lloyd_jog_kernel(x: QiF32P, jogged: QiU64P, count: Int32, d: Int32, seed_lo: UInt32, seed_hi: UInt32, call: Int64):
    """One coordinate of one point, shifted, a thread."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    var s = _drawn(seed_lo, seed_hi, RS_TAG_JOG + call.cast[DType.uint64]())
    var i = e // Int(d)
    jogged.unsafe_store(e, _jogged(x, Int(d), s, i, e - i * Int(d)))


def lloyd_move_kernel(x: QiF32P, jogged: QiU64P, dst: QiF32P, room: QiU64P, n: Int32, d: Int32, step: UInt64, first: Int32,
                      count: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    lloyd_move_at(x, Int(n), Int(d), Int(first) + t, jogged, step, room.unsafe_offset(t * lloyd_words(Int(d))), dst)


def _improve_lloyd_device(ctx: DeviceContext, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64) raises:
    """The moves in kernels, the points of one read and those of the next in two buffers that take turns; one number is read a
    move, the least distance."""
    var words = lloyd_words(d)
    var most = max(_LLOYD_PAIRS // n, 1)  # (a launch's points: 65,536 of 65,536, 4,096 of a million)
    var span = min(min(n, most), max(_LLOYD_ROOM // words, 1))
    var room = ctx.enqueue_create_buffer[DType.uint64](span * words)
    var rows = ctx.enqueue_create_buffer[DType.uint64](n)
    var groups = (n + 255) // 256
    var fewer = (groups + 255) // 256
    var some = ctx.enqueue_create_buffer[DType.uint64](groups)
    var few = ctx.enqueue_create_buffer[DType.uint64](fewer)
    var one = ctx.enqueue_create_buffer[DType.uint64](1)
    var other = ctx.enqueue_create_buffer[DType.float32](n * d)
    var jogged = ctx.enqueue_create_buffer[DType.uint64](n * d)
    var lo = UInt32(seed & 0xFFFFFFFF)
    var hi = UInt32(seed >> 32)
    var at = call.cast[DType.int64]()
    var seen = List[UInt64](length=1, fill=UInt64(0))
    var here = x
    var there = QiF32P(unsafe_from_address=Int(other.unsafe_ptr()))
    var before = D64_INF
    for t in range(LLOYD_MOVES + 1):  # driver-loop: over the moves (ten at most)
        var begun = 0
        while begun < n:  # driver-loop: over the launches of at most _LLOYD_PAIRS pairs (one up to 65,536 points)
            var rows_now = min(most, n - begun)
            ctx.enqueue_function[lloyd_near_kernel](
                here, rows.unsafe_ptr(), Int32(n), Int32(d), Int32(begun), Int32(rows_now),
                grid_dim=((rows_now + QI_TPB - 1) // QI_TPB, 1, 1), block_dim=(QI_TPB, 1, 1))
            begun += rows_now
        # (two folds of 256 up to 65,536 points, three above)
        ctx.enqueue_function[lloyd_least_kernel](
            rows.unsafe_ptr(), some.unsafe_ptr(), Int32(n), grid_dim=((groups + QI_TPB - 1) // QI_TPB, 1, 1),
            block_dim=(QI_TPB, 1, 1))
        if fewer == 1:
            ctx.enqueue_function[lloyd_least_kernel](
                some.unsafe_ptr(), one.unsafe_ptr(), Int32(groups), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        else:
            ctx.enqueue_function[lloyd_least_kernel](
                some.unsafe_ptr(), few.unsafe_ptr(), Int32(groups), grid_dim=((fewer + QI_TPB - 1) // QI_TPB, 1, 1),
                block_dim=(QI_TPB, 1, 1))
            ctx.enqueue_function[lloyd_least_kernel](
                few.unsafe_ptr(), one.unsafe_ptr(), Int32(fewer), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(seen.unsafe_ptr())),
                         src_buf=one)
        ctx.synchronize()
        var least = seen[0]
        if t > 0 and dlt(dabs(dsub(least, before)), LLOYD_TOLERANCE):
            break
        before = least
        if t == LLOYD_MOVES:
            break
        ctx.enqueue_function[lloyd_jog_kernel](
            here, jogged.unsafe_ptr(), Int32(n * d), Int32(d), lo, hi, at,
            grid_dim=((n * d + QI_TPB - 1) // QI_TPB, 1, 1), block_dim=(QI_TPB, 1, 1))
        var first = 0
        while first < n:  # driver-loop: over the launches the cells' workspace allows
            var count = min(span, n - first)
            ctx.enqueue_function[lloyd_move_kernel](
                here, jogged.unsafe_ptr(), there, room.unsafe_ptr(), Int32(n), Int32(d), _step(t), Int32(first), Int32(count),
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
    _ = few^
    _ = one^
    _ = other^
    _ = jogged^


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
    if d > LLOYD_MAX_DIM:
        raise Error("ValueError: optimization='lloyd' serves samples of 2 to " + String(LLOYD_MAX_DIM) + " dimensions, got "
                    + String(d) + ": a Voronoi cell of seven has near a hundred thousand corners, which every core would hold; "
                    + "use 'random-cd'")
    if n > LLOYD_MAX_POINTS:
        raise Error("ValueError: optimization='lloyd' serves at most " + String(LLOYD_MAX_POINTS) + " points, got " + String(n)
                    + ": each of its ten moves looks at every pair of points; use 'random-cd'")


def qmc_improve_host(word: Int, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64):
    """The n x d points at x improved in place on the host's cores; `call` the engine's point count before the draw."""
    if n < 2:
        return
    if word == QMC_LLOYD:
        _improve_lloyd_host(x, n, d, seed, call)
    elif d > 1:  # (one coordinate's discrepancy does not see its order)
        _ = _improve_cd_host(x, n, d, seed, call)


def qmc_improve_device(ctx: DeviceContext, word: Int, x: QiF32P, n: Int, d: Int, seed: UInt64, call: UInt64) raises:
    """The same on the device words at x, finished when this returns."""
    if n < 2:
        return
    if word == QMC_LLOYD:
        _improve_lloyd_device(ctx, x, n, d, seed, call)
    elif d > 1:
        _improve_cd_device(ctx, x, n, d, seed, call)
