# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""POISSON DISK SAMPLING (audit w769, 2026-12-23): scipy.stats.qmc.PoissonDisk (scipy/stats/_qmc.py; R. Bridson, Fast Poisson
disk sampling in arbitrary dimensions, 2007): points of a box, no two nearer than a radius, each one drawn around another.
randstreams/stream_member.mojo holds the class; this is one call of its `random` or `fill_space`, on the host's cores or in
kernels by the same bodies.

THE ROUNDS. SciPy takes one point of the pool at a time and tries its candidates one after the other. Here a round takes the
first DISK_CENTERS points of the pool (fewer where fewer points are asked for) and draws `ncandidates` candidates around each.
A candidate outside the box, or nearer than the radius to a point of the sample, is dropped; of the others, in the order of
their numbers, each one is kept unless it is near one kept before it: the walk's rule. That set is found without a walk: a
candidate is kept once every earlier one near it is dropped, and dropped once one of them is kept, and passes of this rule over
all candidates end at the one set the walk gives. So the sample is a function of the seed and the calls alone. A point whose
candidates have been tried leaves the pool; one whose kept candidates were more than were asked for stays in it.

A CANDIDATE. Normal draws give the direction; the distance is 2 radius U^(1/d), uniform in the ball ('volume'), or 1.001 radius
('surface'), SciPy's two methods.
WHO IS NEAR. Of a grid whose cells hold one point at most (side radius / sqrt d, a billionth less, so two points of one cell are
nearer than the radius) the cells within reach are looked through, as far as the radius reaches; SciPy looks two cells away,
which misses points from five dimensions on, so its sample can hold two points nearer than the radius. Where the grid would
cost more than it saves (few points, many dimensions) every point is looked at. The answer is the same.

THE HOST reads, once a round, how many candidates each of the round's points kept (256 numbers at most) and whether all
are settled; it writes where each one's go. CAPS: DISK_MAX_POINTS points. No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import (
    D64, D64_ZERO, dadd, ddiv, dexp, dfloor, dfrom_int, dgt, dlog, dlt, dmul, dsqrt, dsub, dto_int, dv, dw,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.special_d64 import sd_ndtri
from randstreams.stream import RandStream, rs_stream, rs_u32_at

comptime RS_TAG_DISK: UInt64 = 0xD15C000000000001
#: points of the pool one round takes, and candidates one round has at most (but for one point's)
comptime DISK_CENTERS = 256
comptime DISK_CANDIDATES = 16384
comptime DISK_MAX_POINTS = 16777216
#: the points a call's device buffer begins with room for, at most
comptime DISK_ROOM = 65536.0
#: passes of the rule between two reads
comptime DISK_PASSES = 8
#: the most dimensions and cells of a grid
comptime _GRID_DIMS = 8
comptime _GRID_CELLS = 67108864.0
comptime _CELL_LESS = dw(0.999999999)
comptime DISK_TPB = 64

comptime DkU64P = MutPointer[UInt64, MutAnyOrigin]
comptime DkI32P = MutPointer[Int32, MutAnyOrigin]

#: a candidate's state
comptime _OPEN = Int32(0)
comptime _KEPT = Int32(1)
comptime _DROPPED = Int32(2)


struct DiskState(Copyable, Movable, Defaultable):
    """What an engine keeps between two calls: its points (binary64 words by rows), the numbers of those whose candidates are
    still to be tried, and how many points' candidates were."""
    var points: List[UInt64]
    var pool: List[Int32]  # (its first `gone` numbers have left it)
    var gone: Int
    var tried: UInt64

    def __init__(out self):
        self.points = List[UInt64]()
        self.pool = List[Int32]()
        self.gone = 0
        self.tried = 0

    def waiting(self) -> Int:
        """The points of the pool."""
        return len(self.pool) - self.gone

    def back_to(mut self, points: Int, pool: Int, gone: Int, tried: UInt64):
        """The state a run that failed began from: so many words of points and numbers in the pool. A run adds at their ends; it
        writes among the pool's older numbers in its last round only, which refuses before it writes."""
        self.points.resize(points, UInt64(0))
        self.pool.resize(pool, Int32(0))
        self.gone = gone
        self.tried = tried


struct DiskPlan(Copyable, Movable):
    """The engine's parameters, and what a call derives from them."""
    var d: Int
    var tries: Int
    var surface: Int
    var seed: UInt64
    #: words: the box's lower corner (d), its upper one (d), the grid's cell side, the radius squared, the candidates' reach
    var words: List[UInt64]
    #: the grid: the cells of each axis, how many cells the radius reaches, 1 where it is used
    var extents: List[Int32]
    var cells: Int
    var span: Int
    var gridded: Int
    #: the most points the grid's cells could hold, a double
    var room: Float64

    def __init__(out self, d: Int, radius: D64, surface: Bool, tries: Int, seed: UInt64, lower: List[D64], upper: List[D64]):
        self.d = d
        self.tries = tries
        self.surface = 1 if surface else 0
        self.seed = seed
        self.words = List[UInt64](capacity=2 * d + 3)
        for j in range(d):  # driver-loop: over the box's axes
            self.words.append(lower[j])
        for j in range(d):  # driver-loop: over the box's axes
            self.words.append(upper[j])
        var root = dsqrt(dfrom_int(d))
        var side = dmul(ddiv(radius, root), _CELL_LESS)
        self.words.append(side)
        self.words.append(dmul(radius, radius))
        self.words.append(dmul(radius, dw(1.001) if surface else dw(2.0)))
        self.extents = List[Int32](capacity=d)
        self.room = 1.0
        for j in range(d):  # driver-loop: over the box's axes
            var along = dv(ddiv(dsub(upper[j], lower[j]), side))
            self.room *= along + 1.0
            self.extents.append(Int32(Int(along) + 1) if along < 1.0e9 else Int32(0))
        self.span = Int(dv(ddiv(radius, side))) + 1
        self.gridded = 0
        self.cells = 1

    def choose(mut self, have: Int, want: Float64):
        """Whether this call's tests look through the grid (module note, WHO IS NEAR): what each way costs, in points looked
        at."""
        self.gridded = 0
        self.cells = 1
        if self.d > _GRID_DIMS or self.room > _GRID_CELLS:
            return
        var more = min(want, self.room)
        var box = 1.0
        for _ in range(self.d):  # driver-loop: over the box's axes
            box *= Float64(2 * self.span + 1)
        var tests = more * Float64(self.tries)
        if tests * (Float64(have) + more) <= self.room + tests * box:
            return
        self.gridded = 1
        for j in range(self.d):  # driver-loop: over the box's axes
            self.cells *= Int(self.extents[j])

    def centers(self, pool: Int, left: Float64) -> Int:
        """The points of the pool the next round takes."""
        var most = min(DISK_CENTERS, max(DISK_CANDIDATES // self.tries, 1))
        if left < Float64(most):
            most = Int(left)
        return min(most, pool)


# ---------------------------------------------------------------- the bodies


@always_inline
def disk_uniform(s: RandStream, i: UInt64) -> D64:
    """Uniform i of a stream: 52 bits k, (2 k + 1) / 2^53, never 0 or 1."""
    var k = (UInt64(rs_u32_at(s, 2 * i)) << 20) | (UInt64(rs_u32_at(s, 2 * i + 1)) >> 12)
    return ddiv(dfrom_int(Int(2 * k + 1)), dfrom_int(9007199254740992))


@always_inline
def _close(a: DkU64P, i: Int, b: DkU64P, j: Int, d: Int, square: D64) -> Bool:
    """Rows i of a and j of b are nearer than the radius."""
    var s = D64_ZERO
    for c in range(d):  # the coordinates
        var e = dsub(a.unsafe_load(i * d + c), b.unsafe_load(j * d + c))
        s = dadd(s, dmul(e, e))
    return dlt(s, square)


@always_inline
def _cell_of(x: D64, lower: D64, side: D64, extent: Int) -> Int:
    return min(max(dto_int(dfloor(ddiv(dsub(x, lower), side))), 0), extent - 1)


@always_inline
def disk_cell(points: DkU64P, i: Int, words: DkU64P, extents: DkI32P, d: Int) -> Int:
    """The grid's cell of row i."""
    var at = 0
    for c in range(d):  # the coordinates
        var extent = Int(extents.unsafe_load(c))
        at = at * extent + _cell_of(points.unsafe_load(i * d + c), words.unsafe_load(c), words.unsafe_load(2 * d), extent)
    return at


@always_inline
def _taken(points: DkU64P, have: Int, grid: DkI32P, gridded: Bool, words: DkU64P, extents: DkI32P, span: Int, d: Int,
           tries: DkU64P, m: Int) -> Bool:
    """Candidate m is nearer than the radius to a point of the sample."""
    var square = words.unsafe_load(2 * d + 1)
    if not gridded:
        for i in range(have):  # the sample's points
            if _close(points, i, tries, m, d, square):
                return True
        return False
    var own = SIMD[DType.int32, 8](0)
    for c in range(d):  # the coordinates, eight at most
        own[c] = Int32(_cell_of(tries.unsafe_load(m * d + c), words.unsafe_load(c), words.unsafe_load(2 * d),
                                Int(extents.unsafe_load(c))))
    var width = 2 * span + 1
    var box = 1
    for _ in range(d):  # the coordinates
        box *= width
    for v in range(box):  # the cells within reach
        var rest = v
        var at = 0
        var inside = True
        for c in range(d):  # the coordinates
            var extent = Int(extents.unsafe_load(c))
            var cell = Int(own[c]) + rest % width - span
            rest //= width
            if cell < 0 or cell >= extent:
                inside = False
                break
            at = at * extent + cell
        if not inside:
            continue
        var held = Int(grid.unsafe_load(at))
        if held > 0 and _close(points, held - 1, tries, m, d, square):
            return True
    return False


@always_inline
def disk_draw_at(points: DkU64P, have: Int, grid: DkI32P, gridded: Bool, words: DkU64P, extents: DkI32P, span: Int, d: Int,
                 per: Int, surface: Bool, seed: UInt64, first: UInt64, centers: DkI32P, tries: DkU64P, state: DkI32P, m: Int):
    """Candidate m, the (m mod per)-th of center m // per (module note), and its state: open, or dropped by the box or the
    sample."""
    var c = m // per
    var s = rs_stream(seed, RS_TAG_DISK + first + UInt64(c))
    var base = UInt64(m - c * per) * UInt64(d + 1)
    var sum_ = D64_ZERO
    for j in range(d):  # the coordinates
        var g = sd_ndtri(disk_uniform(s, base + UInt64(j)))
        tries.unsafe_store(m * d + j, g)
        sum_ = dadd(sum_, dmul(g, g))
    var scale = ddiv(words.unsafe_load(2 * d + 2), dsqrt(sum_))
    if not surface:
        scale = dmul(scale, dexp(ddiv(dlog(disk_uniform(s, base + UInt64(d))), dfrom_int(d))))
    var center = Int(centers.unsafe_load(c))
    var inside = True
    for j in range(d):  # the coordinates
        var x = dadd(points.unsafe_load(center * d + j), dmul(scale, tries.unsafe_load(m * d + j)))
        tries.unsafe_store(m * d + j, x)
        if dlt(x, words.unsafe_load(j)) or dgt(x, words.unsafe_load(d + j)):
            inside = False
    if not inside or _taken(points, have, grid, gridded, words, extents, span, d, tries, m):
        state.unsafe_store(m, _DROPPED)
    else:
        state.unsafe_store(m, _OPEN)


@always_inline
def disk_settle_at(tries: DkU64P, state: DkI32P, square: D64, d: Int, m: Int) -> Int32:
    """Candidate m's state after one more pass of the rule."""
    var now = state.unsafe_load(m)
    if now != _OPEN:
        return now
    var waits = False
    for j in range(m):  # the candidates before
        var other = state.unsafe_load(j)
        if other == _DROPPED or not _close(tries, j, tries, m, d, square):
            continue
        if other == _KEPT:
            return _DROPPED
        waits = True
    return _OPEN if waits else _KEPT


@always_inline
def disk_count_at(state: DkI32P, counts: DkI32P, per: Int, c: Int):
    """Center c's candidates kept (counts[2 c]) and still open (counts[2 c + 1])."""
    var kept = 0
    var unsettled = 0
    for m in range(c * per, (c + 1) * per):  # the center's candidates
        var now = state.unsafe_load(m)
        kept += 1 if now == _KEPT else 0
        unsettled += 1 if now == _OPEN else 0
    counts.unsafe_store(2 * c, Int32(kept))
    counts.unsafe_store(2 * c + 1, Int32(unsettled))


@always_inline
def disk_place_at(points: DkU64P, grid: DkI32P, gridded: Bool, words: DkU64P, extents: DkI32P, d: Int, per: Int, tries: DkU64P,
                  state: DkI32P, places: DkI32P, c: Int):
    """Center c's first places[2 c + 1] kept candidates become the points from places[2 c] on, each in its cell."""
    var at = Int(places.unsafe_load(2 * c))
    var left = Int(places.unsafe_load(2 * c + 1))
    for m in range(c * per, (c + 1) * per):  # the center's candidates
        if left == 0:
            break
        if state.unsafe_load(m) != _KEPT:
            continue
        for j in range(d):  # the coordinates
            points.unsafe_store(at * d + j, tries.unsafe_load(m * d + j))
        if gridded:
            grid.unsafe_store(disk_cell(points, at, words, extents, d), Int32(at + 1))
        at += 1
        left -= 1


# ---------------------------------------------------------------- the rounds' host part


def _begin(plan: DiskPlan, mut state: DiskState):
    """The first point, uniform in the box, for an engine that has none."""
    if len(state.points) > 0:
        return
    var s = rs_stream(plan.seed, RS_TAG_DISK - 1)
    for j in range(plan.d):  # driver-loop: over the box's axes
        var u = disk_uniform(s, UInt64(j))
        state.points.append(dadd(plan.words[j], dmul(u, dsub(plan.words[plan.d + j], plan.words[j]))))
    state.pool.append(Int32(0))


def _round_centers(state: DiskState, count: Int) -> List[Int32]:
    """The pool's first `count` points."""
    var centers = List[Int32](capacity=count)
    for c in range(count):  # driver-loop: over the round's centers, 256 at most
        centers.append(state.pool[state.gone + c])
    return centers^


def _shared_out(counts: List[Int32], centers: List[Int32], have: Int, left: Float64, d: Int,
                mut state: DiskState) raises -> List[Int32]:
    """Where each center's kept candidates go (its first place, how many), `left` at most in all. The centers leave the pool,
    but for those with more than their places, which stay at its head; the new points join its end. A sample past the cap is
    refused before the state changes."""
    var count = len(centers)
    var places = List[Int32](capacity=2 * count)
    var back = List[Int32]()
    var total = 0
    for c in range(count):  # driver-loop: over the round's centers, 256 at most
        var kept = Int(counts[2 * c])
        var take = kept
        if Float64(total + kept) > left:
            take = Int(left) - total
            back.append(centers[c])
        places.append(Int32(have + total))
        places.append(Int32(take))
        total += take
    _enough(have + total, d)
    state.tried += UInt64(count)
    state.gone += count - len(back)
    for c in range(len(back)):  # driver-loop: over the round's centers, 256 at most
        state.pool[state.gone + c] = back[c]
    for i in range(total):  # driver-loop: over the round's new points, in the pool's list of numbers
        state.pool.append(Int32(have + i))
    return places^


def _added(places: List[Int32]) -> Int:
    """The points a round added."""
    var last = len(places) - 2
    return Int(places[last]) + Int(places[last + 1]) - Int(places[0])


def _enough(have: Int, d: Int) raises:
    if have > DISK_MAX_POINTS:
        raise Error("ValueError: PoissonDisk: a sample of more than " + String(DISK_MAX_POINTS) + " points is not served (radius "
                    + "is small for " + String(d) + " dimensions); take a larger radius, or fewer points with random(n)")


# ---------------------------------------------------------------- the host's cores


def disk_run_host(plan: DiskPlan, mut state: DiskState, want: Float64) raises:
    """Up to `want` points more in `state` (infinite: until the pool is empty)."""
    var d = plan.d
    var start = len(state.points) // d
    _begin(plan, state)
    var have = len(state.points) // d
    var grid = List[Int32](length=plan.cells, fill=Int32(0))
    var gp = DkI32P(unsafe_from_address=Int(grid.unsafe_ptr()))
    var words = DkU64P(unsafe_from_address=Int(plan.words.unsafe_ptr()))
    var extents = DkI32P(unsafe_from_address=Int(plan.extents.unsafe_ptr()))
    var gridded = plan.gridded != 0
    var span = plan.span
    var per = plan.tries
    var surface = plan.surface != 0
    var seed = plan.seed
    var square = plan.words[2 * d + 1]
    if gridded:
        var held = DkU64P(unsafe_from_address=Int(state.points.unsafe_ptr()))
        for i in range(have):  # one cell a point
            gp.unsafe_store(disk_cell(held, i, words, extents, d), Int32(i + 1))
    while state.waiting() > 0 and Float64(have - start) < want:  # driver-loop: over the rounds
        var left = want - Float64(have - start)
        var centers = _round_centers(state, plan.centers(state.waiting(), left))
        var count = len(centers) * per
        var tries = List[UInt64](unsafe_uninit_length=count * d)
        var now = List[Int32](unsafe_uninit_length=count)
        var then = List[Int32](unsafe_uninit_length=count)
        var pp = DkU64P(unsafe_from_address=Int(state.points.unsafe_ptr()))
        var cp = DkI32P(unsafe_from_address=Int(centers.unsafe_ptr()))
        var tp = DkU64P(unsafe_from_address=Int(tries.unsafe_ptr()))
        var np = DkI32P(unsafe_from_address=Int(now.unsafe_ptr()))
        var op = DkI32P(unsafe_from_address=Int(then.unsafe_ptr()))
        var first = state.tried
        var tasks = max(host_predict_task_count_work(count, count * 4096), 1)
        var chunk = host_predict_chunk(count, tasks)

        def draw(t: Int) {imm pp, imm have, imm gp, imm gridded, imm words, imm extents, imm span, imm d, imm per, imm surface,
                          imm seed, imm first, imm cp, imm tp, imm np, imm count, imm chunk}:
            for m in range(t * chunk, min((t + 1) * chunk, count)):  # this task's candidates
                disk_draw_at(pp, have, gp, gridded, words, extents, span, d, per, surface, seed, first, cp, tp, np, m)

        host_parallelize(draw, tasks)
        var counts = List[Int32](length=2 * len(centers), fill=Int32(0))
        var kp = DkI32P(unsafe_from_address=Int(counts.unsafe_ptr()))
        while True:  # driver-loop: over the passes, until every candidate is settled

            def settle(t: Int) {imm tp, imm np, imm op, imm square, imm d, imm count, imm chunk}:
                for m in range(t * chunk, min((t + 1) * chunk, count)):  # this task's candidates
                    op.unsafe_store(m, disk_settle_at(tp, np, square, d, m))

            host_parallelize(settle, tasks)
            var held = np
            np = op
            op = held
            var unsettled = 0
            for c in range(len(centers)):  # driver-loop: over the round's centers, 256 at most
                disk_count_at(np, kp, per, c)
                unsettled += Int(counts[2 * c + 1])
            if unsettled == 0:
                break
        var places = _shared_out(counts, centers, have, left, d, state)
        var more = _added(places)
        state.points.resize((have + more) * d, UInt64(0))
        pp = DkU64P(unsafe_from_address=Int(state.points.unsafe_ptr()))
        var lp = DkI32P(unsafe_from_address=Int(places.unsafe_ptr()))
        for c in range(len(centers)):  # driver-loop: over the round's centers, 256 at most
            disk_place_at(pp, gp, gridded, words, extents, d, per, tp, np, lp, c)
        have += more
        _ = len(tries) + len(now) + len(then) + len(centers) + len(places) + len(counts)  # read through their pointers
    _ = len(grid) + len(plan.words) + len(plan.extents)  # read through their pointers


# ---------------------------------------------------------------- the device


def disk_cell_kernel(points: DkU64P, grid: DkI32P, words: DkU64P, extents: DkI32P, d: Int32, have: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(have):
        return
    grid.unsafe_store(disk_cell(points, i, words, extents, Int(d)), Int32(i + 1))


def disk_draw_kernel(points: DkU64P, grid: DkI32P, words: DkU64P, extents: DkI32P, centers: DkI32P, tries: DkU64P,
                     state: DkI32P, have: Int64, gridded: Int32, span: Int32, d: Int32, per: Int32, surface: Int32, seed: UInt64,
                     first: UInt64, count: Int32):
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if m >= Int(count):
        return
    disk_draw_at(points, Int(have), grid, gridded != 0, words, extents, Int(span), Int(d), Int(per), surface != 0, seed, first,
                 centers, tries, state, m)


def disk_settle_kernel(tries: DkU64P, states: DkI32P, before: Int32, after: Int32, square: UInt64, d: Int32, count: Int32):
    """One pass from the states at `before` to those at `after` (one buffer: a launch takes no buffer twice)."""
    var m = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if m >= Int(count):
        return
    states.unsafe_store(Int(after) + m, disk_settle_at(tries, states + Int(before), square, Int(d), m))


def disk_count_kernel(state: DkI32P, counts: DkI32P, per: Int32, centers: Int32):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= Int(centers):
        return
    disk_count_at(state, counts, Int(per), c)


def disk_place_kernel(points: DkU64P, grid: DkI32P, words: DkU64P, extents: DkI32P, tries: DkU64P, state: DkI32P,
                      places: DkI32P, gridded: Int32, d: Int32, per: Int32, centers: Int32):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= Int(centers):
        return
    disk_place_at(points, grid, gridded != 0, words, extents, Int(d), Int(per), tries, state, places, c)


def disk_copy_kernel(src: DkU64P, dst: DkU64P, count: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    dst.unsafe_store(i, src.unsafe_load(i))


@always_inline
def _groups(count: Int) -> Int:
    return max((count + DISK_TPB - 1) // DISK_TPB, 1)


def _up_i32(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], words: List[Int32]) raises:
    """The words at the start of the buffer (which has room for them)."""
    var view = buf.create_sub_buffer[DType.int32](0, len(words))
    ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())))
    ctx.synchronize()
    _ = view^


def disk_run_device(ctx: DeviceContext, plan: DiskPlan, mut state: DiskState, want: Float64) raises:
    """`disk_run_host` in kernels: the sample goes up once, the new points come back once."""
    var d = plan.d
    var start = len(state.points) // d
    _begin(plan, state)
    var have = len(state.points) // d
    var per = plan.tries
    # (what is asked for, or what the box has cells for; past DISK_ROOM the buffer grows as the points come)
    var room = have + Int(min(min(want, plan.room), Float64(DISK_ROOM))) + 1
    var points = ctx.enqueue_create_buffer[DType.uint64](room * d)
    var known = points.create_sub_buffer[DType.uint64](0, have * d)
    ctx.enqueue_copy(dst_buf=known, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(state.points.unsafe_ptr())))
    var words = ctx.enqueue_create_buffer[DType.uint64](len(plan.words))
    ctx.enqueue_copy(dst_buf=words, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(plan.words.unsafe_ptr())))
    var extents = ctx.enqueue_create_buffer[DType.int32](d)
    _up_i32(ctx, extents, plan.extents)  # (waits: the sample's copy is done too)
    _ = known^  # (a view of the first buffer, which a larger one may take the place of)
    var grid = ctx.enqueue_create_buffer[DType.int32](plan.cells)
    ctx.enqueue_memset(grid, Int32(0))
    if plan.gridded != 0:
        ctx.enqueue_function[disk_cell_kernel](
            points.unsafe_ptr(), grid.unsafe_ptr(), words.unsafe_ptr(), extents.unsafe_ptr(), Int32(d), Int64(have),
            grid_dim=(_groups(have), 1, 1), block_dim=(DISK_TPB, 1, 1))
    var most = plan.centers(DISK_CENTERS, Float64(DISK_CENTERS)) * per
    var tries = ctx.enqueue_create_buffer[DType.uint64](most * d)
    var states = ctx.enqueue_create_buffer[DType.int32](2 * most)
    var centers_up = ctx.enqueue_create_buffer[DType.int32](DISK_CENTERS)
    var places_up = ctx.enqueue_create_buffer[DType.int32](2 * DISK_CENTERS)
    var counts_up = ctx.enqueue_create_buffer[DType.int32](2 * DISK_CENTERS)
    var counts = List[Int32](length=2 * DISK_CENTERS, fill=Int32(0))
    while state.waiting() > 0 and Float64(have - start) < want:  # driver-loop: over the rounds
        var left = want - Float64(have - start)
        var centers = _round_centers(state, plan.centers(state.waiting(), left))
        var count = len(centers) * per
        _up_i32(ctx, centers_up, centers)
        var here = 0  # where the candidates' states stand in their buffer: at 0 or at `most`
        ctx.enqueue_function[disk_draw_kernel](
            points.unsafe_ptr(), grid.unsafe_ptr(), words.unsafe_ptr(), extents.unsafe_ptr(), centers_up.unsafe_ptr(),
            tries.unsafe_ptr(), states.unsafe_ptr(), Int64(have), Int32(plan.gridded), Int32(plan.span), Int32(d), Int32(per),
            Int32(plan.surface), plan.seed, state.tried, Int32(count),
            grid_dim=(_groups(count), 1, 1), block_dim=(DISK_TPB, 1, 1))
        while True:  # driver-loop: over the groups of passes, until every candidate is settled
            for _ in range(DISK_PASSES):  # driver-loop: over the passes between two reads
                ctx.enqueue_function[disk_settle_kernel](
                    tries.unsafe_ptr(), states.unsafe_ptr(), Int32(here), Int32(most - here), plan.words[2 * d + 1], Int32(d),
                    Int32(count), grid_dim=(_groups(count), 1, 1), block_dim=(DISK_TPB, 1, 1))
                here = most - here
            ctx.enqueue_function[disk_count_kernel](
                states.unsafe_ptr() + here, counts_up.unsafe_ptr(), Int32(per), Int32(len(centers)),
                grid_dim=(_groups(len(centers)), 1, 1), block_dim=(DISK_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr())),
                             src_buf=counts_up)
            ctx.synchronize()
            var unsettled = 0
            for c in range(len(centers)):  # driver-loop: over the round's centers, 256 at most
                unsettled += Int(counts[2 * c + 1])
            if unsettled == 0:
                break
        var places = _shared_out(counts, centers, have, left, d, state)
        var more = _added(places)
        if have + more > room:
            room = 2 * (have + more)
            var wider = ctx.enqueue_create_buffer[DType.uint64](room * d)
            ctx.enqueue_function[disk_copy_kernel](
                points.unsafe_ptr(), wider.unsafe_ptr(), Int64(have * d),
                grid_dim=(_groups(have * d), 1, 1), block_dim=(DISK_TPB, 1, 1))
            ctx.synchronize()
            swap(points, wider)
            _ = wider^
        _up_i32(ctx, places_up, places)
        ctx.enqueue_function[disk_place_kernel](
            points.unsafe_ptr(), grid.unsafe_ptr(), words.unsafe_ptr(), extents.unsafe_ptr(), tries.unsafe_ptr(),
            states.unsafe_ptr() + here, places_up.unsafe_ptr(), Int32(plan.gridded), Int32(d), Int32(per), Int32(len(centers)),
            grid_dim=(_groups(len(centers)), 1, 1), block_dim=(DISK_TPB, 1, 1))
        have += more
    var before = len(state.points)
    if have * d > before:
        state.points.resize(have * d, UInt64(0))
        var fresh = points.create_sub_buffer[DType.uint64](before, have * d - before)
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(state.points.unsafe_ptr()) + 8 * before), src_buf=fresh)
        ctx.synchronize()
        _ = fresh^
    else:
        ctx.synchronize()
    _ = points^
    _ = words^
    _ = extents^
    _ = grid^
    _ = tries^
    _ = states^
    _ = centers_up^
    _ = places_up^
    _ = counts_up^
    _ = len(counts)
