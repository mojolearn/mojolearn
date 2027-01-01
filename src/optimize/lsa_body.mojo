# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR SUM ASSIGNMENT, ONE BODY (lane w550-a6, 2026-12-20; audit w550-a6a: moved here from metrics/ and made
public as `optimize.linear_sum_assignment`, operation 4 of optimize/optimize_fn_entry.mojo).

`lsa_min` is SciPy's `linear_sum_assignment(cost_matrix, maximize)` (scipy/optimize/rectangular_lsap/
rectangular_lsap.cpp `solve` and `augmenting_path`, Crouse's shortest augmenting path with dual variables, the
modified Jonker-Volgenant algorithm SciPy names), step for step: a tall matrix is transposed, `maximize` negates the
copy, a NaN or -inf entry is refused ("matrix contains invalid numeric entries"), every row is augmented in order (the
remaining columns walked from the last, the first lowest reduced cost taken, a free column preferred on a tie), the duals
updated and the path flipped; a row that no finite path reaches is refused ("cost matrix is infeasible"); the pairs come
back ordered by the original row.

SAME ANSWER EVERYWHERE: the costs are binary64 values used as given (the C call widens float32 and integer input to
binary64 exactly), and every floating operation is one IEEE add, subtract, negation or compare (core/d64_words.mojo): no
product, no division, no fused operation, no reduction whose order could vary. The control flow is the comparisons'. So
every column returns the same pairs, ties included: the tie rule is the algorithm's own (SciPy's: the remaining columns
are walked from the last, a strictly lower reduced cost wins and an equal one wins only when its column is free). That
rule joins blocks as it joins columns: of two blocks the later one's pick wins when it is lower, or equal and free.

THE STEPS (lane w842, 2026-12-24; before, one host thread for every column). The chain of the algorithm, a path after the
paths before it and a step of a path after the step before it, is the driver's, and it is taken without reading anything
back: what a tick does is decided by one word on the column (`AT_PHASE`). A tick is
  L_RELAX   the remaining columns against the row reached, LSA_BLOCK of them an item, and the pick of each block
  L_JOIN    the blocks' picks into one, LSA_JOIN of them an item, as often as needed
  L_REACH   the column picked: a free one ends the path, another's row is reached next
  L_DUALS   the end of a path: a row's or a column's dual variable
  L_FLIP    the path turned over, and the next row
  L_CLEAR   the marks of a new path
and a step whose word is not up does nothing. The driver looks at the count of rows done after LSA_TICKS ticks. No state."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.cast_in import f32_to_f64_bits
from core.device_lent import device_view
from core.d64_words import D64_ZERO, dadd, deq, disnan, dlt, dneg, dsub, dw
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_run import StepBody, StepInts, StepRun

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _INF = UInt64(0x7FF0000000000000)

comptime LSA_TPB = 256
comptime LSA_BLOCK = 16
comptime LSA_JOIN = 64
#: the ticks queued before the driver looks (a tick takes a column; a call takes at least one a row)
comptime LSA_TICKS = 64

comptime L_COPY = 0  # an entry of the matrix as the algorithm reads it: a0 rows given, a1 columns given, a2 maximize
comptime L_START = 1  # the first path's words
comptime L_RELAX = 2
comptime L_JOIN = 3  # a3 the picks read, a4 how many, a5 the picks written
comptime L_REACH = 4  # a3 the one pick's place
comptime L_DUALS = 5
comptime L_FLIP = 6
comptime L_CLEAR = 7

comptime PHASE_PATH = Int32(0)
comptime PHASE_END = Int32(1)  # a path has found a free column
comptime PHASE_NEXT = Int32(2)  # the next row's path begins
comptime PHASE_DONE = Int32(3)
comptime PHASE_LOST = Int32(4)  # no finite path

comptime AT_PHASE = 0
comptime AT_ROW = 1  # the row whose path it is
comptime AT_REACHED = 2  # the row the path has reached
comptime AT_LEFT = 3  # the remaining columns
comptime AT_SINK = 4
comptime AT_BAD = 5  # a NaN or -inf entry
comptime AT_WORDS = 6


struct LsaAt(ImplicitlyCopyable, Movable):
    """The places of the arrays, for nr <= nc."""
    var nr: Int
    var nc: Int
    var path: Int
    var col_of: Int
    var row_of: Int
    var met_row: Int
    var met_col: Int
    var remaining: Int
    var picks: Int
    var ints: Int
    var u: Int  # after the matrix as given and as read
    var v: Int
    var shortest: Int
    var least: Int
    var words: Int

    @always_inline
    def __init__(out self, nr: Int, nc: Int):
        self.nr = nr
        self.nc = nc
        self.path = AT_WORDS
        self.col_of = self.path + nc
        self.row_of = self.col_of + nr
        self.met_row = self.row_of + nc
        self.met_col = self.met_row + nr
        self.remaining = self.met_col + nc
        self.picks = self.remaining + nc
        self.ints = self.picks + nc + 8
        self.u = 2 * nr * nc
        self.v = self.u + nr
        self.shortest = self.v + nc
        self.least = self.shortest + nc
        self.words = self.least + 1


@always_inline
def _better[oi: MutOrigin, ou: MutOrigin, //](
    at: LsaAt, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou], held: Int32, later: Int32
) -> Int32:
    """The pick of two, places among the remaining columns, `later` behind `held`; -1 none."""
    if later < 0:
        return held
    var j = Int(i[unsafe_offset=at.remaining + Int(later)])
    if held < 0:
        return later
    var mine = u[unsafe_offset=at.shortest + j]
    var other = u[unsafe_offset=at.shortest + Int(i[unsafe_offset=at.remaining + Int(held)])]
    if dlt(mine, other) or (deq(mine, other) and i[unsafe_offset=at.row_of + j] == -1):
        return later
    return held


struct LsaBody(StepBody):
    """a0 the rows and a1 the columns (nr <= nc), but for L_COPY."""

    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        comptime if STEP == L_COPY:
            var row = t // q.a1
            var v = u[unsafe_offset=t]
            if q.a2 != 0:
                v = dneg(v)
            if disnan(v) or v == dneg(_INF):
                i[unsafe_offset=AT_BAD] = Int32(1)
            u[unsafe_offset=q.a0 * q.a1 + (t if q.a0 <= q.a1 else (t - row * q.a1) * q.a0 + row)] = v
        else:
            Self.path_item[STEP](t, q, i, u)

    @staticmethod
    @always_inline
    def path_item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """The steps of the paths (the module note)."""
        var at = LsaAt(q.a0, q.a1)
        var phase = i[unsafe_offset=AT_PHASE]
        comptime if STEP == L_START:
            if t < at.nr:
                i[unsafe_offset=at.col_of + t] = Int32(-1)
                i[unsafe_offset=at.met_row + t] = Int32(0)
                u[unsafe_offset=at.u + t] = D64_ZERO
            i[unsafe_offset=at.row_of + t] = Int32(-1)
            i[unsafe_offset=at.met_col + t] = Int32(0)
            i[unsafe_offset=at.path + t] = Int32(-1)
            i[unsafe_offset=at.remaining + t] = Int32(at.nc - 1 - t)
            u[unsafe_offset=at.v + t] = D64_ZERO
            u[unsafe_offset=at.shortest + t] = _INF
            if t == 0:
                i[unsafe_offset=AT_PHASE] = PHASE_NEXT
                i[unsafe_offset=AT_ROW] = Int32(0)
                i[unsafe_offset=AT_REACHED] = Int32(0)
                i[unsafe_offset=AT_LEFT] = Int32(at.nc)
                u[unsafe_offset=at.least] = D64_ZERO
        elif STEP == L_RELAX:
            if phase != PHASE_PATH and phase != PHASE_NEXT:
                return
            var row = Int(i[unsafe_offset=AT_REACHED])
            if t == 0:
                i[unsafe_offset=at.met_row + row] = Int32(1)
            var least = u[unsafe_offset=at.least]
            var mine = u[unsafe_offset=at.u + row]
            var pick = Int32(-1)
            for k in range(t * LSA_BLOCK, min((t + 1) * LSA_BLOCK, Int(i[unsafe_offset=AT_LEFT]))):  # the block's columns
                var j = Int(i[unsafe_offset=at.remaining + k])
                var r = dsub(dsub(dadd(least, u[unsafe_offset=at.nr * at.nc + row * at.nc + j]), mine), u[unsafe_offset=at.v + j])
                if dlt(r, u[unsafe_offset=at.shortest + j]):
                    i[unsafe_offset=at.path + j] = Int32(row)
                    u[unsafe_offset=at.shortest + j] = r
                if dlt(u[unsafe_offset=at.shortest + j], _INF):
                    pick = _better(at, i, u, pick, Int32(k))
            i[unsafe_offset=at.picks + t] = pick
        elif STEP == L_JOIN:
            if phase != PHASE_PATH and phase != PHASE_NEXT:
                return
            var pick = Int32(-1)
            for k in range(t * LSA_JOIN, min((t + 1) * LSA_JOIN, q.a4)):
                pick = _better(at, i, u, pick, i[unsafe_offset=q.a3 + k])
            i[unsafe_offset=q.a5 + t] = pick
        elif STEP == L_REACH:
            if phase != PHASE_PATH and phase != PHASE_NEXT:
                return
            var pick = Int(i[unsafe_offset=q.a3])
            if pick < 0:
                i[unsafe_offset=AT_PHASE] = PHASE_LOST
                return
            var j = Int(i[unsafe_offset=at.remaining + pick])
            u[unsafe_offset=at.least] = u[unsafe_offset=at.shortest + j]
            i[unsafe_offset=at.met_col + j] = Int32(1)
            var left = Int(i[unsafe_offset=AT_LEFT]) - 1
            i[unsafe_offset=AT_LEFT] = Int32(left)
            i[unsafe_offset=at.remaining + pick] = i[unsafe_offset=at.remaining + left]
            if i[unsafe_offset=at.row_of + j] == -1:
                i[unsafe_offset=AT_SINK] = Int32(j)
                i[unsafe_offset=AT_PHASE] = PHASE_END
            else:
                i[unsafe_offset=AT_REACHED] = i[unsafe_offset=at.row_of + j]
                i[unsafe_offset=AT_PHASE] = PHASE_PATH
        elif STEP == L_DUALS:
            if phase != PHASE_END:
                return
            var least = u[unsafe_offset=at.least]
            if t < at.nc:
                if i[unsafe_offset=at.met_col + t] != 0:
                    u[unsafe_offset=at.v + t] = dsub(u[unsafe_offset=at.v + t], dsub(least, u[unsafe_offset=at.shortest + t]))
                return
            var row = t - at.nc
            if row == Int(i[unsafe_offset=AT_ROW]):
                u[unsafe_offset=at.u + row] = dadd(u[unsafe_offset=at.u + row], least)
            elif i[unsafe_offset=at.met_row + row] != 0:
                u[unsafe_offset=at.u + row] = dadd(u[unsafe_offset=at.u + row], dsub(least, u[unsafe_offset=at.shortest + Int(i[unsafe_offset=at.col_of + row])]))
        elif STEP == L_FLIP:
            if phase != PHASE_END:
                return
            var first = Int(i[unsafe_offset=AT_ROW])
            var j = Int(i[unsafe_offset=AT_SINK])
            while True:  # back along the path
                var row = Int(i[unsafe_offset=at.path + j])
                i[unsafe_offset=at.row_of + j] = Int32(row)
                var before = Int(i[unsafe_offset=at.col_of + row])
                i[unsafe_offset=at.col_of + row] = Int32(j)
                j = before
                if row == first:
                    break
            i[unsafe_offset=AT_ROW] = Int32(first + 1)
            i[unsafe_offset=AT_REACHED] = Int32(first + 1)
            i[unsafe_offset=AT_LEFT] = Int32(at.nc)
            u[unsafe_offset=at.least] = D64_ZERO
            i[unsafe_offset=AT_PHASE] = PHASE_DONE if first + 1 == at.nr else PHASE_NEXT
        else:
            comptime assert STEP == L_CLEAR
            if phase != PHASE_NEXT:
                return
            if t < at.nr:
                i[unsafe_offset=at.met_row + t] = Int32(0)
            i[unsafe_offset=at.met_col + t] = Int32(0)
            i[unsafe_offset=at.remaining + t] = Int32(at.nc - 1 - t)
            u[unsafe_offset=at.shortest + t] = _INF


def _tick[DEVICE: Bool](mut run: StepRun[LsaBody, DEVICE], at: LsaAt) raises:
    """One step of a path, and what follows its end."""
    var args = StepInts(at.nr, at.nc)
    var count = (at.nc + LSA_BLOCK - 1) // LSA_BLOCK
    run.run[L_RELAX](count, 6 * at.nc, args)
    var src = at.picks
    while count > 1:  # driver-loop: over the joins of the blocks' picks
        var made = (count + LSA_JOIN - 1) // LSA_JOIN
        run.run[L_JOIN](made, 4 * count, StepInts(at.nr, at.nc, 0, src, count, src + count))
        src += count
        count = made
    run.run[L_REACH](1, 1, StepInts(at.nr, at.nc, 0, src))
    run.run[L_DUALS](at.nr + at.nc, 4 * at.nc, args)
    run.run[L_FLIP](1, 1, args)
    run.run[L_CLEAR](at.nc, 4 * at.nc, args)


def lsa_min(var ctx: List[DeviceContext], cost_at: Int, nr_in: Int, nc_in: Int, maximize: Bool, mut rows: List[Int],
            mut cols: List[Int]) raises:
    """SciPy's `linear_sum_assignment(cost_matrix, maximize)` of the row-major nr x nc binary64 matrix at address
    `cost_at` (read, never written): `rows` (ascending) and `cols` the min(nr, nc) assigned pairs (module note). `ctx`: the
    caller's one context in a GPU library, none in a CPU one."""
    rows = List[Int]()
    cols = List[Int]()
    if nr_in == 0 or nc_in == 0:
        return
    var cells = nr_in * nc_in
    var src = _F64P(unsafe_from_address=cost_at)
    var given = List[UInt64](capacity=cells)
    for k in range(cells):  # PACK: the matrix's words
        given.append(dw(src[unsafe_offset=k]))
    var at = LsaAt(min(nr_in, nc_in), max(nr_in, nc_in))
    var run = StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST](ctx^, List[Int32](length=AT_WORDS, fill=Int32(0)), at.ints,
                                                             given^, at.words)
    _paths(run, at, nr_in, nc_in, maximize)
    var made = run.ints(at.col_of, at.nr)
    if nc_in < nr_in:
        # argsort(col4row): the pairs ordered by the original row (col4row's values are distinct original rows)
        var by_row = List[Int](length=nr_in, fill=-1)
        for k in range(at.nr):  # small-loop(one word a pair, once per call)
            by_row[Int(made[k])] = k
        for orig in range(nr_in):  # small-loop(the original rows, ascending, once per call)
            if by_row[orig] >= 0:
                rows.append(orig)
                cols.append(by_row[orig])
    else:
        for k in range(at.nr):  # small-loop(one word a pair, once per call)
            rows.append(k)
            cols.append(Int(made[k]))


def lsa_widen_kernel(src: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[UInt64, MutAnyOrigin], count: Int64):
    """Thread t: number t of a float32 matrix as its binary64 words, exactly."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst[unsafe_offset=t] = f32_to_f64_bits(UInt64(bitcast[DType.uint32](src[unsafe_offset=t])))


def lsa_pairs_kernel[N: DType](made: MutPointer[Int32, MutAnyOrigin], rows: MutPointer[Scalar[N], MutAnyOrigin],
                               cols: MutPointer[Scalar[N], MutAnyOrigin], pairs: Int64, tall: Int32):
    """Thread t: the pair of the algorithm's row t in its place among the pairs ordered by the original row. `made`: each
    row's column; a tall matrix was transposed, so there `made` holds the original rows, all different, and a pair's place is
    the count of the smaller ones. N int64: both fields; float32: the columns alone, as numbers (`rows` is not written)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(pairs):
        return
    var place = t
    var row = Int(t)
    var col = Int(made[unsafe_offset=t])
    if tall != 0:
        row = col
        col = t
        place = 0
        for j in range(Int(pairs)):  # the other pairs: a count, in any order
            if Int(made[unsafe_offset=j]) < row:
                place += 1
    comptime if N == DType.int64:
        rows[unsafe_offset=place] = Scalar[N](row)
    cols[unsafe_offset=place] = Scalar[N](col)


def lsa_where_it_lies[WIDE: Bool, INDEX: Bool](ctx: DeviceContext, cost_at: Int, nr_in: Int, nc_in: Int, maximize: Bool,
                                               rows_at: Int, cols_at: Int) raises:
    """`lsa_min` of a matrix that lies at device address `cost_at` on `ctx` (binary64 words, or with WIDE False float32
    ones, widened exactly), its pairs written into device memory: int64 at `rows_at` and `cols_at`, or with INDEX False the
    columns alone, float32 at `cols_at` (lane w922). Neither the matrix nor a pair comes to the host. Waits."""
    if nr_in * nc_in == 0:
        return
    var run = lsa_room(ctx, nr_in, nc_in)
    lsa_in_room[WIDE, INDEX](run, cost_at, nr_in, nc_in, maximize, rows_at, cols_at)
    ctx.synchronize()
    _ = len(run.on_u)  # the run's words are read by the launches above: named after the wait


def lsa_room(ctx: DeviceContext, nr_in: Int, nc_in: Int) raises -> StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST]:
    """The device words of the assignments of nr x nc matrices, one after another (`lsa_in_room`), on `ctx`. Made once by a
    caller that solves one a step of its own."""
    var at = LsaAt(min(nr_in, nc_in), max(nr_in, nc_in))
    var own = List[DeviceContext]()
    own.append(ctx.copy())
    return StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST](
        own^, List[Int32](length=AT_WORDS, fill=Int32(0)), at.ints, List[UInt64](length=1, fill=UInt64(0)), at.words)


def lsa_in_room[WIDE: Bool, INDEX: Bool](mut run: StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST], cost_at: Int, nr_in: Int,
                                         nc_in: Int, maximize: Bool, rows_at: Int, cols_at: Int) raises:
    """`lsa_where_it_lies` in the words of `run` (`lsa_room` of the same sizes, at least one cell). The pairs' launch is
    QUEUED: the caller holds `run` and the answer's words to its next wait. What a solve before left in `run` is not read:
    L_COPY and L_START write every word the paths read, and AT_BAD is 0 after a solve that did not raise."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var cells = nr_in * nc_in
        var at = LsaAt(min(nr_in, nc_in), max(nr_in, nc_in))
        var ctx = run.ctx[0].copy()
        comptime if WIDE:
            var source = device_view[DType.uint64](ctx, cost_at, cells)
            var given = run.on_u[0].create_sub_buffer[DType.uint64](0, cells)
            ctx.enqueue_copy(dst_buf=given, src_buf=source)
            _ = given^  # views: the run's words, and the lender's, outlive the waits below
            _ = source^
        else:
            var source = device_view[DType.float32](ctx, cost_at, cells)
            ctx.enqueue_function[lsa_widen_kernel](source.unsafe_ptr(), run.on_u[0].unsafe_ptr(), Int64(cells),
                                                   grid_dim=(cells + LSA_TPB - 1) // LSA_TPB, block_dim=LSA_TPB)
            _ = source^
        _paths(run, at, nr_in, nc_in, maximize)
        comptime N = DType.int64 if INDEX else DType.float32
        var made = run.on_i[0].create_sub_buffer[DType.int32](at.col_of, at.nr)
        var rows = device_view[N](ctx, rows_at, at.nr)
        var cols = device_view[N](ctx, cols_at, at.nr)
        ctx.enqueue_function[lsa_pairs_kernel[N]](
            made.unsafe_ptr(), rows.unsafe_ptr(), cols.unsafe_ptr(), Int64(at.nr), Int32(1 if nc_in < nr_in else 0),
            grid_dim=(at.nr + LSA_TPB - 1) // LSA_TPB, block_dim=LSA_TPB)
        _ = made^  # views: the run's words and the answer's, which the caller holds to its wait
        _ = rows^
        _ = cols^


def _invalid() -> Error:
    return Error("ValueError: matrix contains invalid numeric entries")


def _paths(mut run: StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST], at: LsaAt, nr_in: Int, nc_in: Int,
           maximize: Bool) raises:
    """Every row's path over the matrix as given, the first nr_in x nc_in words of `run`: `col_of` holds the answer."""
    var cells = nr_in * nc_in
    run.run[L_COPY](cells, 2 * cells, StepInts(nr_in, nc_in, 1 if maximize else 0))
    run.run[L_START](at.nc, 8 * at.nc, StepInts(at.nr, at.nc))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if run.i[AT_BAD] != 0:
            raise _invalid()
        _by_words(run, at)
    else:
        # (AT_BAD comes home with the first look at the phase, no wait of its own: over an entry that is NaN or -inf a step still ends, for a
        # path only goes back over columns that its own search has reached)
        var phase = PHASE_NEXT
        while phase != PHASE_DONE and phase != PHASE_LOST:  # driver-loop: over the looks at the rows done
            for _ in range(LSA_TICKS):  # driver-loop: over the paths' steps
                _tick(run, at)
            var told = run.ints(AT_PHASE, AT_WORDS)
            if told[AT_BAD - AT_PHASE] != 0:
                raise _invalid()
            phase = told[0]
        if phase == PHASE_LOST:
            raise Error("ValueError: cost matrix is infeasible")


def _by_words(mut run: StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST], at: LsaAt) raises:
    """The host's driver: the same steps, a step skipped where its word is not up (the word costs nothing to read here)."""
    var args = StepInts(at.nr, at.nc)
    while True:  # driver-loop: over the paths' steps
        var count = (Int(run.i[AT_LEFT]) + LSA_BLOCK - 1) // LSA_BLOCK
        run.run[L_RELAX](count, 6 * at.nc, args)
        var src = at.picks
        while count > 1:  # driver-loop: over the joins of the blocks' picks
            var made = (count + LSA_JOIN - 1) // LSA_JOIN
            run.run[L_JOIN](made, 4 * count, StepInts(at.nr, at.nc, 0, src, count, src + count))
            src += count
            count = made
        run.run[L_REACH](1, 1, StepInts(at.nr, at.nc, 0, src))
        if run.i[AT_PHASE] == PHASE_LOST:
            raise Error("ValueError: cost matrix is infeasible")
        if run.i[AT_PHASE] == PHASE_END:
            run.run[L_DUALS](at.nr + at.nc, 4 * at.nc, args)
            run.run[L_FLIP](1, 1, args)
            if run.i[AT_PHASE] == PHASE_DONE:
                return
            run.run[L_CLEAR](at.nc, 4 * at.nc, args)
