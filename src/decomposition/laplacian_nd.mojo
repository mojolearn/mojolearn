# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAPLACIAN OF A RECTANGULAR GRID (lane w804, 2026-12-23; on both columns: lane w809): scipy.sparse.linalg's LaplacianNd.
Its rows, its product with a block of vectors, and its eigenvalues and eigenvectors from their formulas.

A row has -2 an axis on its diagonal and 1 for each neighbour along it. Past an end: 'dirichlet' has nothing there, 'neumann'
the point itself (1 back on the diagonal), 'periodic' the point at the other end. An axis of one point with the last two
therefore adds nothing, and one of two points with 'periodic' has its neighbour twice, a 2. (SciPy 1.18's product and
eigenvalues say so too; its toarray and tosparse leave -1 on the diagonal of an axis of one point.)

ONE BODY. `grid_cell[STEP, ENDS]` is one row, one number of the product, one eigenvalue or one entry of an eigenvector: a
unit of the host's tasks, or a thread of a launch on a GPU column, each from the grid's few integers alone. The matrix'
entries are whole numbers (int32) until the answer's dtype; the rest is float64 words (core/d64_words.mojo), so every column
makes the same ones. The sines are those of core/d64_math.mojo at an angle reduced as a whole number, so a zero is a zero.
The caller's thread keeps the grid's axes and packs the answer. No state."""
from core.d64_math import dcospi, dsinpi
from core.d64_words import D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dfrom_int, dmul, dneg, dsqrt, dv, dw
from core.device_fold import device_exclusive_scan_total_from, scan_total_blocks
from core.device_sort64 import device_sort_ids64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from core.member_dtypes import MEMBER_F32, MEMBER_I8, MEMBER_I32, MEMBER_I64
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_matrix64 import sp_fetched, sp_sent, sp_sent64, sp_tasks, sp_words
from decomposition.sparse_sides import sides_in, sides_out
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

comptime GRID_DIRICHLET = 0
comptime GRID_NEUMANN = 1
comptime GRID_PERIODIC = 2

comptime GR_ROW = 0  # a row's entries, the columns rising, into its own places; their count
comptime GR_PACK = 1  # and from there to its place among all rows'
comptime GR_DENSE = 2  # a row of the dense matrix
comptime GR_APPLY = 3  # a number of the product
comptime GR_AXIS = 4  # an eigenvalue of an axis
comptime GR_TOTAL = 5  # an eigenvalue of the grid: the sum of its axes'
comptime GR_PICK = 6  # one of the eigenvalues asked for
comptime GR_VECTOR = 7  # an entry of an eigenvector: the product of its axes'

#: the ints of an axis: its points, its step in the flat order; of the eigenvalues: how many of its own can be among those
#: asked for, their step in the flat order, and where they begin in the table of all axes'
comptime AX_POINTS = 0
comptime AX_STEP = 1
comptime AX_COUNT = 2
comptime AX_PLACE = 3
comptime AX_TABLE = 4
comptime AX_WORDS = 5


# ---------------------------------------------------------------- the cells


struct GridAt(Copyable, Movable):
    """What a cell knows beside the axes: their number, the ends' rule, the most entries of a row, the width of a block (or
    how many eigenvalues), and the first place of the ones asked for."""
    var d: Int
    var ends: Int
    var room: Int
    var width: Int
    var first: Int

    @always_inline
    def __init__(out self, d: Int, ends: Int, room: Int, width: Int, first: Int):
        self.d = d
        self.ends = ends
        self.room = room
        self.width = width
        self.first = first


@always_inline
def _axis(axes: I32Ptr, e: Int, k: Int) -> Int:
    return Int(axes.unsafe_load(AX_WORDS * e + k))


@always_inline
def _beside(axes: I32Ptr, e: Int, r: Int, side: Int, ends: Int) -> Int:
    """The neighbour of point r along axis e, before it (side 0) or after it; r itself where the ends' rule gives it back, -1
    for none."""
    var points = _axis(axes, e, AX_POINTS)
    var step = _axis(axes, e, AX_STEP)
    var at = (r // step) % points
    var by = -step if side == 0 else step
    if at != (0 if side == 0 else points - 1):
        return r + by
    if ends == GRID_NEUMANN:
        return r
    if ends == GRID_PERIODIC:
        return r - by * (points - 1)
    return -1


@always_inline
def _add(cols: I32Ptr, vals: I32Ptr, base: Int, mut count: Int, column: Int, value: Int32):
    """value to the entry of `column` among the `count` from `base` on, put in its place where there is none."""
    var at = 0
    while at < count and Int(cols.unsafe_load(base + at)) < column:  # a row's entries
        at += 1
    if at < count and Int(cols.unsafe_load(base + at)) == column:
        vals.unsafe_store(base + at, vals.unsafe_load(base + at) + value)
        return
    for k in range(count, at, -1):  # the later ones make room
        cols.unsafe_store(base + k, cols.unsafe_load(base + k - 1))
        vals.unsafe_store(base + k, vals.unsafe_load(base + k - 1))
    cols.unsafe_store(base + at, Int32(column))
    vals.unsafe_store(base + at, value)
    count += 1


@always_inline
def _row(r: Int, g: GridAt, axes: I32Ptr, cols: I32Ptr, vals: I32Ptr) -> Int:
    """Row r's entries at its own `room` places; how many."""
    var count = 0
    _add(cols, vals, r * g.room, count, r, Int32(-2 * g.d))
    for e in range(g.d):  # the axes
        for side in range(2):
            var c = _beside(axes, e, r, side, g.ends)
            if c >= 0:
                _add(cols, vals, r * g.room, count, c, Int32(1))
    return count


@always_inline
def _axis_value[ENDS: Int](j: Int, n: Int) -> UInt64:
    """Eigenvalue j of an axis of n points, 0 the largest: -4 sin^2 of its angle."""
    var angle: UInt64
    comptime if ENDS == GRID_DIRICHLET:
        angle = ddiv(dfrom_int(j + 1), dfrom_int(2 * (n + 1)))
    elif ENDS == GRID_NEUMANN:
        angle = ddiv(dfrom_int(j), dfrom_int(2 * n))
    else:
        angle = ddiv(dfrom_int((j + 1) // 2), dfrom_int(n))
    var s = dsinpi(angle)
    return dneg(dmul(dfrom_int(4), dmul(s, s)))


@always_inline
def _axis_vector[ENDS: Int](j: Int, n: Int, x: Int, even: UInt64, wave: UInt64) -> UInt64:
    """Entry x of that eigenvalue's unit vector; `even` and `wave` the sizes of a constant vector and of a wave."""
    comptime if ENDS == GRID_DIRICHLET:
        var turn = ((x + 1) * (j + 1)) % (2 * (n + 1))
        return dmul(wave, dsinpi(ddiv(dfrom_int(turn), dfrom_int(n + 1))))
    else:
        if j == 0:
            return even
        comptime if ENDS == GRID_PERIODIC:
            if j + 1 == n and n % 2 == 0:
                return even if x % 2 == 0 else dneg(even)
            if j % 2 == 1:
                var turn = ((2 * x + 1) * (j + 1)) % (4 * n)
                return dmul(wave, dsinpi(ddiv(dfrom_int(turn), dfrom_int(2 * n))))
        var turn = ((2 * x + 1) * j) % (4 * n)
        return dmul(wave, dcospi(ddiv(dfrom_int(turn), dfrom_int(2 * n))))


@always_inline
def grid_cell[STEP: Int, ENDS: Int](
    t: Int, g: GridAt, axes: I32Ptr, cols: I32Ptr, vals: I32Ptr, i: I32Ptr, j: I32Ptr, k: I32Ptr, p: StPtr, q: StPtr
):
    """Unit t of a step (the GR_* words above). `cols` and `vals` hold the rows' entries, `room` a row."""
    comptime if STEP == GR_ROW:  # i: the counts
        i.unsafe_store(t, Int32(_row(t, g, axes, cols, vals)))
    elif STEP == GR_PACK:  # i: the offsets; j, k: the columns and values
        var at = Int(i.unsafe_load(t))
        for e in range(Int(i.unsafe_load(t + 1)) - at):  # the row's entries
            j.unsafe_store(at + e, cols.unsafe_load(t * g.room + e))
            k.unsafe_store(at + e, vals.unsafe_load(t * g.room + e))
    elif STEP == GR_DENSE:  # i: the matrix, zeros
        var count = _row(t, g, axes, cols, vals)
        for e in range(count):  # the row's entries
            i.unsafe_store(t * g.width + Int(cols.unsafe_load(t * g.room + e)), vals.unsafe_load(t * g.room + e))
    elif STEP == GR_APPLY:  # p: the block; q: the product. The diagonal first, then the axes' neighbours in their order
        var r = t // g.width
        var c = t - r * g.width
        var own = -2 * g.d
        for e in range(g.d):  # the axes
            for side in range(2):
                if _beside(axes, e, r, side, g.ends) == r:
                    own += 1
        var total = dmul(dfrom_int(own), p.unsafe_load(t))
        for e in range(g.d):  # the axes
            for side in range(2):
                var other = _beside(axes, e, r, side, g.ends)
                if other >= 0 and other != r:
                    total = dadd(total, p.unsafe_load(other * g.width + c))
        q.unsafe_store(t, total)
    elif STEP == GR_AXIS:  # p: the table
        var e = 0
        while e + 1 < g.d and t >= _axis(axes, e + 1, AX_TABLE):  # the axes
            e += 1
        p.unsafe_store(t, _axis_value[ENDS](t - _axis(axes, e, AX_TABLE), _axis(axes, e, AX_POINTS)))
    elif STEP == GR_TOTAL:  # p: the table; q: the sums
        var total = D64_ZERO
        for back in range(g.d):  # the axes, the last first
            var e = g.d - 1 - back
            total = dadd(total, p.unsafe_load(_axis(axes, e, AX_TABLE) + (t // _axis(axes, e, AX_PLACE)) % _axis(axes, e, AX_COUNT)))
        q.unsafe_store(t, total)
    elif STEP == GR_PICK:  # i: the order; j: the places asked for; p: the sums; q: their values
        var place = i.unsafe_load(g.first + t)
        j.unsafe_store(t, place)
        q.unsafe_store(t, p.unsafe_load(Int(place)))
    else:
        comptime assert STEP == GR_VECTOR  # i: the places; p: each axis' two sizes; q: the entries
        var r = t // g.width
        var place = Int(i.unsafe_load(t - r * g.width))
        var value = D64_ONE
        for e in range(g.d):  # the axes
            var points = _axis(axes, e, AX_POINTS)
            value = dmul(value, _axis_vector[ENDS](
                (place // _axis(axes, e, AX_PLACE)) % _axis(axes, e, AX_COUNT), points,
                (r // _axis(axes, e, AX_STEP)) % points, p.unsafe_load(2 * e), p.unsafe_load(2 * e + 1)))
        q.unsafe_store(t, value)


def grk_kernel[STEP: Int, ENDS: Int](axes: I32Ptr, cols: I32Ptr, vals: I32Ptr, i: I32Ptr, j: I32Ptr, k: I32Ptr, p: StPtr,
                                     q: StPtr, units: Int64, d: Int32, ends: Int32, room: Int32, width: Int64, first: Int64):
    """Unit t of the step on thread t."""
    var t = _gid()
    if t < Int(units):
        grid_cell[STEP, ENDS](t, GridAt(Int(d), Int(ends), Int(room), Int(width), Int(first)), axes, cols, vals, i, j, k, p, q)


# ---------------------------------------------------------------- the grid


struct Grid(Movable):
    """The grid's axes as `grid_cell` reads them, the ends' rule and the number of points."""
    var axes: List[Int32]
    var d: Int
    var ends: Int
    var n: Int

    def __init__(out self, dims: List[Int], ends: Int) raises:
        self.ends = ends
        self.d = len(dims)
        self.axes = List[Int32](length=AX_WORDS * len(dims), fill=Int32(0))
        self.n = 1
        for back in range(len(dims)):  # small-loop(the grid's axes)
            var e = len(dims) - 1 - back
            if dims[e] < 1:
                raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: grid_shape takes numbers of points from 1 on, got "
                            + String(dims[e]))
            self.axes[AX_WORDS * e + AX_STEP] = Int32(self.n)
            if self.n > 2147483647 // dims[e]:
                raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: the grid has more than 2**31 - 1 points")
            self.axes[AX_WORDS * e + AX_POINTS] = Int32(dims[e])
            self.n *= dims[e]

    def points(self, e: Int) -> Int:
        return Int(self.axes[AX_WORDS * e + AX_POINTS])

    def room(self) -> Int:
        """The most entries of a row."""
        return 2 * self.d + 1


struct GridWords[DEVICE: Bool](Movable):
    """The axes on the run's column, and two words no unit reads for a step's absent operands."""
    var axes: StWords[DType.int32, Self.DEVICE]
    var no_place: StWords[DType.int32, Self.DEVICE]
    var no_word: StWords[DType.uint64, Self.DEVICE]

    def __init__(out self, grid: Grid) raises:
        """The grid's axes uploaded; the caller names the grid after the next wait."""
        self.axes = sp_sent[DType.int32, Self.DEVICE](grid.axes, len(grid.axes))
        self.no_place = StWords[DType.int32, Self.DEVICE](1)
        self.no_word = StWords[DType.uint64, Self.DEVICE](1)

    def launch[STEP: Int, ENDS: Int](self, units: Int, work: Int, g: GridAt, cols: I32Ptr, vals: I32Ptr, i: I32Ptr, j: I32Ptr,
                                     k: I32Ptr, p: StPtr, q: StPtr) raises:
        """The units of STEP, each of about `work` operations."""
        if units <= 0:
            return
        var axes = self.axes.at()
        comptime if Self.DEVICE:
            process_ctx[TD_CTX_SLOT]().enqueue_function[grk_kernel[STEP, ENDS]](
                axes, cols, vals, i, j, k, p, q, Int64(units), Int32(g.d), Int32(g.ends), Int32(g.room), Int64(g.width),
                Int64(g.first), grid_dim=_grid(units), block_dim=GE_TPB)
        else:
            var tasks = sp_tasks(units, units * work)
            var chunk = host_predict_chunk(units, tasks)

            def task(s: Int) {imm g, imm axes, imm cols, imm vals, imm i, imm j, imm k, imm p, imm q, imm units, imm chunk}:
                for t in range(s * chunk, min((s + 1) * chunk, units)):  # parallel: this task's units
                    grid_cell[STEP, ENDS](t, g, axes, cols, vals, i, j, k, p, q)

            host_parallelize(task, tasks, units * work)

    def formula[STEP: Int](self, units: Int, work: Int, g: GridAt, i: I32Ptr, p: StPtr, q: StPtr) raises:
        """A step whose formula is the ends' own: chosen here, once a launch."""
        var none = self.no_place.at()
        if g.ends == GRID_DIRICHLET:
            self.launch[STEP, GRID_DIRICHLET](units, work, g, none, none, i, none, none, p, q)
        elif g.ends == GRID_NEUMANN:
            self.launch[STEP, GRID_NEUMANN](units, work, g, none, none, i, none, none, p, q)
        else:
            self.launch[STEP, GRID_PERIODIC](units, work, g, none, none, i, none, none, p, q)

    def keep(self):
        """Named after the wait."""
        pass


# ---------------------------------------------------------------- the matrix


struct GridCsr(Movable):
    """The matrix in rows, its whole numbers as they are: offsets, columns, values."""
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Int32]

    def __init__(out self, var ptr: List[Int32], var idx: List[Int32], var val: List[Int32]):
        self.ptr = ptr^
        self.idx = idx^
        self.val = val^


struct GridRows[DEVICE: Bool](Movable):
    """The matrix' rows on the run's column, the last launch enqueued: its words, named after the caller's wait (`keep`), how many
    entries, and the offsets on the host where the caller reads them there."""
    var run: GridWords[Self.DEVICE]
    var cols: StWords[DType.int32, Self.DEVICE]
    var vals: StWords[DType.int32, Self.DEVICE]
    var counts: StWords[DType.int32, Self.DEVICE]
    var ptr: StWords[DType.int32, Self.DEVICE]
    var idx: StWords[DType.int32, Self.DEVICE]
    var val: StWords[DType.int32, Self.DEVICE]
    var starts: List[Int32]
    var entries: Int

    def __init__(out self, grid: Grid, stays: Bool) raises:
        """`stays`: the answer's words stay on the device, so of the offsets the last alone, the count, is read."""
        var n = grid.n
        var room = grid.room()
        if n > 2147483647 // room:
            raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: the matrix has more than 2**31 - 1 entries")
        var run = GridWords[Self.DEVICE](grid)
        var cols = StWords[DType.int32, Self.DEVICE](n * room, 0, False)
        var vals = StWords[DType.int32, Self.DEVICE](n * room, 0, False)
        var counts = StWords[DType.int32, Self.DEVICE](n, 0, False)
        var ptr = StWords[DType.int32, Self.DEVICE](n + 1, 0, False)
        var g = GridAt(grid.d, grid.ends, room, 1, 0)
        var none = run.no_place.at()
        var nothing = run.no_word.at()
        run.launch[GR_ROW, 0](n, 16 * room, g, cols.at(), vals.at(), counts.at(), none, none, nothing, nothing)
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(n))
            device_exclusive_scan_total_from(ctx, counts.held[0], ptr.held[0], n, sums)
            ctx.synchronize()
            _ = sums^
        else:
            var total = Int32(0)
            for r in range(n):  # the running sum (serial by nature on the host)
                ptr.host[r] = total
                total += counts.host[r]
            ptr.host[n] = total
        var starts = List[Int32](length=1 if stays else n + 1, fill=Int32(0))
        if stays:
            comptime if Self.DEVICE:
                var ctx = process_ctx[TD_CTX_SLOT]()
                var last = ptr.held[0].create_sub_buffer[DType.int32](n, 1)
                ctx.enqueue_copy(dst_ptr=starts.unsafe_ptr(), src_buf=last)
                ctx.synchronize()
                _ = last^  # read by the copy the wait ended
        else:
            sp_fetched[DType.int32, Self.DEVICE](ptr, starts, n + 1)
            st_wait[Self.DEVICE]()
        _ = len(grid.axes)  # read by the upload the wait ended
        var entries = Int(starts[len(starts) - 1])
        var idx = StWords[DType.int32, Self.DEVICE](entries, 0, False)
        var val = StWords[DType.int32, Self.DEVICE](entries, 0, False)
        run.launch[GR_PACK, 0](n, 2 * room, g, cols.at(), vals.at(), ptr.at(), idx.at(), val.at(), nothing, nothing)
        self.run = run^
        self.cols = cols^
        self.vals = vals^
        self.counts = counts^
        self.ptr = ptr^
        self.idx = idx^
        self.val = val^
        self.starts = starts^
        self.entries = entries

    def keep(self):
        """Named after the wait."""
        pass


def grid_csr[DEVICE: Bool](grid: Grid) raises -> GridCsr:
    """The matrix, its diagonal always stored."""
    var rows = GridRows[DEVICE](grid, False)
    var columns = List[Int32](length=rows.entries, fill=Int32(0))
    var values = List[Int32](length=rows.entries, fill=Int32(0))
    sp_fetched[DType.int32, DEVICE](rows.idx, columns, rows.entries)
    sp_fetched[DType.int32, DEVICE](rows.val, values, rows.entries)
    st_wait[DEVICE]()
    var starts = List[Int32]()
    swap(starts, rows.starts)
    rows.keep()
    return GridCsr(starts^, columns^, values^)


struct GridTable[DEVICE: Bool](Movable):
    """The matrix, (n, n), on the run's column, its launch enqueued: its words, named after the caller's wait (`keep`), as the grid's."""
    var run: GridWords[Self.DEVICE]
    var cols: StWords[DType.int32, Self.DEVICE]
    var vals: StWords[DType.int32, Self.DEVICE]
    var table: StWords[DType.int32, Self.DEVICE]

    def __init__(out self, grid: Grid) raises:
        var n = grid.n
        var room = grid.room()
        var run = GridWords[Self.DEVICE](grid)
        var cols = StWords[DType.int32, Self.DEVICE](n * room, 0, False)
        var vals = StWords[DType.int32, Self.DEVICE](n * room, 0, False)
        var table = StWords[DType.int32, Self.DEVICE](n * n)
        var none = run.no_place.at()
        var nothing = run.no_word.at()
        run.launch[GR_DENSE, 0](n, 16 * room, GridAt(grid.d, grid.ends, room, n, 0), cols.at(), vals.at(), table.at(), none, none,
                                nothing, nothing)
        self.run = run^
        self.cols = cols^
        self.vals = vals^
        self.table = table^

    def keep(self):
        """Named after the wait."""
        pass


def grid_dense_fits(n: Int) raises:
    if n > 46340:
        raise Error("MemoryError: mojolearn.sparse.linalg.LaplacianNd: the dense matrix of " + String(n)
                    + " points has more than 2**31 numbers; tosparse() holds it")


def grid_dense[DEVICE: Bool](grid: Grid) raises -> List[Int32]:
    """The matrix, (n, n)."""
    var n = grid.n
    grid_dense_fits(n)
    var whole = GridTable[DEVICE](grid)
    var made = List[Int32](length=n * n, fill=Int32(0))
    sp_fetched[DType.int32, DEVICE](whole.table, made, n * n)
    st_wait[DEVICE]()
    _ = len(grid.axes)  # read by the upload the wait ended
    whole.keep()
    return made^


def grid_dense_there[DEVICE: Bool](grid: Grid, dst: Int, dtype: Int) raises:
    """`grid_dense` (its `grid_dense_fits` asked) to the answer's own words of `dtype` at device `dst`. A GPU run's; waits."""
    var whole = GridTable[DEVICE](grid)
    whole_out(whole.table.at(), grid.n * grid.n, dst, dtype)
    _ = len(grid.axes)  # read by the upload the wait ended
    whole.keep()


def whole_out_kernel[T: DType](src: I32Ptr, dst: MutPointer[Scalar[T], MutAnyOrigin], count: Int64):
    """A whole number of the matrix in the answer's type, exactly; uint64 is a float64's word."""
    var t = _gid()
    if t < Int(count):
        comptime if T == DType.uint64:
            dst.unsafe_store(t, rebind[Scalar[T]](dfrom_int(Int(src.unsafe_load(t)))))
        else:
            dst.unsafe_store(t, src.unsafe_load(t).cast[T]())


def _whole_launch[T: DType](src: I32Ptr, count: Int, dst: Int) raises:
    process_ctx[TD_CTX_SLOT]().enqueue_function[whole_out_kernel[T]](
        src, MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst), Int64(count), grid_dim=_grid(count), block_dim=GE_TPB)


def whole_out(src: I32Ptr, count: Int, dst: Int, dtype: Int) raises:
    """`count` >= 1 whole numbers of a GPU run to the answer's words of member dtype `dtype` (int8, int32, int64, float32 or float64) at
    device `dst`: the casts of the host's packing (decomposition/sparse_direct_fn_entry.mojo `_store_as`). Waits."""
    if dtype == MEMBER_I8:
        _whole_launch[DType.int8](src, count, dst)
    elif dtype == MEMBER_I32:
        _whole_launch[DType.int32](src, count, dst)
    elif dtype == MEMBER_I64:
        _whole_launch[DType.int64](src, count, dst)
    elif dtype == MEMBER_F32:
        _whole_launch[DType.float32](src, count, dst)
    else:
        _whole_launch[DType.uint64](src, count, dst)
    process_ctx[TD_CTX_SLOT]().synchronize()


def grid_product[DEVICE: Bool](grid: Grid, x: List[Float64], k: Int, dst: Int, single: Bool) raises:
    """The matrix times x, (n, k), to `dst`, one unit a number, each its point's own term first and then its neighbours' in
    the axes' order."""
    var n = grid.n
    var run = GridWords[DEVICE](grid)
    var given = sp_sent64[DEVICE](x, n * k)
    var made = StWords[DType.uint64, DEVICE](n * k, 0, False)
    var none = run.no_place.at()
    run.launch[GR_APPLY, 0](n * k, 8 * grid.room(), GridAt(grid.d, grid.ends, 0, k, 0), none, none, none, none, none,
                            given.at(), made.at())
    sp_words(made, n * k, dst, single)  # (waits)
    _ = len(grid.axes) + len(x)  # read by the uploads the wait ended
    run.keep()
    given.keep()


def grid_product_there[DEVICE: Bool](grid: Grid, x: Int, wide: Bool, k: Int, dst: Int, single: Bool) raises:
    """`grid_product` of x on the device (`wide`: float64 numbers), the answer on the device too. A GPU run's."""
    comptime if DEVICE:
        var n = grid.n
        var run = GridWords[DEVICE](grid)
        var given = StWords[DType.uint64, DEVICE](n * k, 0, False)
        sides_in(x, wide, given.at(), n, k)
        var made = StWords[DType.uint64, DEVICE](n * k, 0, False)
        var none = run.no_place.at()
        run.launch[GR_APPLY, 0](n * k, 8 * grid.room(), GridAt(grid.d, grid.ends, 0, k, 0), none, none, none, none, none,
                                given.at(), made.at())
        sides_out(made.at(), dst, single, n, k)  # (waits)
        _ = len(grid.axes)  # read by the upload the wait ended
        run.keep()
        given.keep()
        made.keep()


# ---------------------------------------------------------------- the eigenvalues


struct GridModes[DEVICE: Bool](Movable):
    """The m largest eigenvalues, rising, and of each its place among the sums of the axes' own; equal ones in the order of
    their places."""
    var values: StWords[DType.uint64, Self.DEVICE]
    var places: StWords[DType.int32, Self.DEVICE]
    var run: GridWords[Self.DEVICE]
    var m: Int

    def __init__(out self, mut grid: Grid, m: Int) raises:
        """m from 1 to the number of points. Only the first min(m, points) of each axis can be among them: the grid's axes
        say so from here on."""
        self.m = m
        var d = grid.d
        var count = 1
        var table = 0
        for back in range(d):  # small-loop(the grid's axes)
            var e = d - 1 - back
            var own = min(m, grid.points(e))
            grid.axes[AX_WORDS * e + AX_COUNT] = Int32(own)
            grid.axes[AX_WORDS * e + AX_PLACE] = Int32(count)
            count *= own
        for e in range(d):  # small-loop(the grid's axes)
            grid.axes[AX_WORDS * e + AX_TABLE] = Int32(table)
            table += Int(grid.axes[AX_WORDS * e + AX_COUNT])
        self.run = GridWords[Self.DEVICE](grid)
        self.values = StWords[DType.uint64, Self.DEVICE](m, 0, False)
        self.places = StWords[DType.int32, Self.DEVICE](m, 0, False)
        var own = StWords[DType.uint64, Self.DEVICE](table, 0, False)
        var sums = StWords[DType.uint64, Self.DEVICE](count, 0, False)
        var order = StWords[DType.int32, Self.DEVICE](count, 0, False)
        var none = self.run.no_place.at()
        var nothing = self.run.no_word.at()
        var g = GridAt(d, grid.ends, 0, m, count - m)
        self.run.formula[GR_AXIS](table, 64, g, none, own.at(), nothing)
        self.run.launch[GR_TOTAL, 0](count, 4 * d, g, none, none, none, none, none, own.at(), sums.at())
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var ids = ctx.enqueue_create_buffer[DType.uint32](count)
            device_sort_ids64(ctx, sums.held[0], count, ids)
            ctx.enqueue_function[gro_kernel](ids.unsafe_ptr(), order.at(), Int64(count), grid_dim=_grid(count), block_dim=GE_TPB)
            ctx.synchronize()
            _ = ids^
        else:
            var wide = List[Float64](capacity=count)
            for k in range(count):  # small-loop(one word each, once per call)
                wide.append(dv(sums.host[k]))
            var ids = host_sort_ids64(wide.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), count)
            _ = len(wide)  # the sort read it through its address
            for k in range(count):  # small-loop(one word each, once per call)
                order.host[k] = Int32(ids[k])
        self.run.launch[GR_PICK, 0](m, 2, g, none, none, order.at(), self.places.at(), none, sums.at(), self.values.at())
        st_wait[Self.DEVICE]()
        _ = len(grid.axes)  # read by the upload the wait ended
        own.keep()
        sums.keep()
        order.keep()


def gro_kernel(ids: MutPointer[UInt32, MutAnyOrigin], order: I32Ptr, count: Int64):
    """The sort's places as the cells read them."""
    var t = _gid()
    if t < Int(count):
        order.unsafe_store(t, Int32(ids.unsafe_load(t)))


def grid_values[DEVICE: Bool](modes: GridModes[DEVICE], dst: Int, there: Bool = False) raises:
    """The eigenvalues to `dst` (there: the answer's own device memory), float64."""
    sp_words(modes.values, modes.m, dst, False, there)  # (waits)


def grid_vectors[DEVICE: Bool](grid: Grid, modes: GridModes[DEVICE], dst: Int, there: Bool = False) raises:
    """The unit eigenvectors of `modes` as columns, (n, m), to `dst` (as `grid_values`'), float64: each entry the product of
    its axes'."""
    var n = grid.n
    var m = modes.m
    var sizes = List[Float64](capacity=2 * grid.d)
    for e in range(grid.d):  # small-loop(the axes' two sizes: sqrt(1 / n), and of a wave sqrt(2 / n) or sqrt(2 / (n + 1)))
        var points = grid.points(e)
        sizes.append(dv(dsqrt(ddiv(D64_ONE, dfrom_int(points)))))
        sizes.append(dv(dsqrt(ddiv(D64_TWO, dfrom_int(points + 1 if grid.ends == GRID_DIRICHLET else points)))))
    var given = sp_sent64[DEVICE](sizes, len(sizes))
    var made = StWords[DType.uint64, DEVICE](n * m, 0, False)
    modes.run.formula[GR_VECTOR](n * m, 64 * grid.d, GridAt(grid.d, grid.ends, 0, m, 0), modes.places.at(), given.at(), made.at())
    sp_words(made, n * m, dst, False, there)  # (waits)
    _ = len(sizes)
    given.keep()
    modes.places.keep()


def grid_fits(n: Int, m: Int) raises:
    if n > 2147483647 // m:
        raise Error("MemoryError: mojolearn.sparse.linalg.LaplacianNd: the eigenvectors have more than 2**31 - 1 numbers; pass m")
