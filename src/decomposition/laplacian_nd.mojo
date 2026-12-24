# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAPLACIAN OF A RECTANGULAR GRID (lane w804, 2026-12-23): scipy.sparse.linalg's LaplacianNd. Its rows, its product with a
block of vectors, and its eigenvalues and eigenvectors from their formulas.

A row has -2 an axis on its diagonal and 1 for each neighbour along it. Past an end: 'dirichlet' has nothing there, 'neumann'
the point itself (1 back on the diagonal), 'periodic' the point at the other end. An axis of one point with the last two
therefore adds nothing, and one of two points with 'periodic' has its neighbour twice, a 2. (SciPy 1.18's product and
eigenvalues say so too; its toarray and tosparse leave -1 on the diagonal of an axis of one point.)

Every number is float64. The product runs on the column asked for. The matrix itself, its eigenvalues and its eigenvectors are
each a short formula of its place, written into the caller's host memory by the host's cores in every library (a launch would
make the same words and send them back), and a GPU library reports it; the eigenvalues' order is one sort. The sines are those of core/d64_math.mojo at an angle reduced as a whole number, so a zero
is a zero. No state."""
from std.builtin.sort import sort
from std.math import sqrt
from checks.numerics import identical_mul64
from core.d64_math import dcospi, dsinpi
from core.d64_words import dv, dw
from core.host_parallel import host_parallelize
from decomposition.sparse_matrix64 import SpCsr, sp_sent64, sp_words
from decomposition.sparse_work_cells import SM_MUL, WkArgs
from decomposition.sparse_work_run import WkWords
from decomposition.structured_run import StWords

comptime GRID_DIRICHLET = 0
comptime GRID_NEUMANN = 1
comptime GRID_PERIODIC = 2


struct Grid(Movable):
    """The grid's extents, each axis' step in the flat order (row-major), the ends' rule and the number of points."""
    var dims: List[Int]
    var steps: List[Int]
    var ends: Int
    var n: Int

    def __init__(out self, var dims: List[Int], ends: Int) raises:
        self.ends = ends
        self.steps = List[Int](length=len(dims), fill=1)
        self.n = 1
        for back in range(len(dims)):  # small-loop(the grid's axes)
            var e = len(dims) - 1 - back
            if dims[e] < 1:
                raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: grid_shape takes numbers of points from 1 on, got "
                            + String(dims[e]))
            self.steps[e] = self.n
            if self.n > 2147483647 // dims[e]:
                raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: the grid has more than 2**31 - 1 points")
            self.n *= dims[e]
        self.dims = dims^

    def most(self) -> Int:
        """The most entries of a row."""
        return 2 * len(self.dims) + 1

    def row(self, r: Int, mut columns: List[Int], mut values: List[Float64]):
        """Row r's entries, the columns rising."""
        columns.clear()
        values.clear()
        _add(columns, values, r, -2.0 * Float64(len(self.dims)))
        for e in range(len(self.dims)):  # small-loop(the grid's axes)
            var step = self.steps[e]
            var at = (r // step) % self.dims[e]
            for side in range(2):  # small-loop(the neighbour before and the one after)
                var beyond = at == 0 if side == 0 else at == self.dims[e] - 1
                var by = -step if side == 0 else step
                if not beyond:
                    _add(columns, values, r + by, 1.0)
                elif self.ends == GRID_NEUMANN:
                    _add(columns, values, r, 1.0)
                elif self.ends == GRID_PERIODIC:
                    _add(columns, values, r - by * (self.dims[e] - 1), 1.0)


def _add(mut columns: List[Int], mut values: List[Float64], column: Int, value: Float64):
    """value to the entry of `column`, put in its place where there is none."""
    var at = 0
    while at < len(columns) and columns[at] < column:  # small-loop(a row's entries)
        at += 1
    if at < len(columns) and columns[at] == column:
        values[at] += value
        return
    columns.insert(at, column)
    values.insert(at, value)


def grid_csr(grid: Grid) raises -> SpCsr:
    """The matrix, its diagonal always stored."""
    var n = grid.n
    var room = grid.most()
    var counts = List[Int32](length=n, fill=0)

    def count(r: Int) {mut counts, imm grid}:
        var columns = List[Int]()
        var values = List[Float64]()
        grid.row(r, columns, values)
        counts[r] = Int32(len(columns))

    host_parallelize(count, n, n * room * 8)
    var entries = 0
    for r in range(n):  # small-loop(one sum a row: the offsets)
        entries += Int(counts[r])
    if entries > 2147483647:
        raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: the matrix has more than 2**31 - 1 entries")
    var made = SpCsr(n, n, entries)
    for r in range(n):  # small-loop(one sum a row: the offsets)
        made.ptr.host[r + 1] = made.ptr.host[r] + counts[r]

    def fill(r: Int) {mut made, imm grid}:
        var columns = List[Int]()
        var values = List[Float64]()
        grid.row(r, columns, values)
        var at = Int(made.ptr.host[r])
        for k in range(len(columns)):
            made.idx.host[at + k] = Int32(columns[k])
            made.val.host[at + k] = dw(values[k])

    host_parallelize(fill, n, n * room * 8)
    return made^


def grid_dense(grid: Grid) raises -> List[Float64]:
    """The matrix, (n, n)."""
    var n = grid.n
    if n > 46340:
        raise Error("MemoryError: mojolearn.sparse.linalg.LaplacianNd: the dense matrix of " + String(n)
                    + " points has more than 2**31 numbers; tosparse() holds it")
    var table = List[Float64](length=n * n, fill=0.0)

    def fill(r: Int) {mut table, imm grid, imm n}:
        var columns = List[Int]()
        var values = List[Float64]()
        grid.row(r, columns, values)
        for k in range(len(columns)):
            table[r * n + columns[k]] = values[k]

    host_parallelize(fill, n, n * n)
    return table^


def grid_product[DEVICE: Bool](grid: Grid, x: List[Float64], k: Int, dst: Int, single: Bool) raises:
    """The matrix times x, (n, k), to `dst`, one unit a number on the column: the product of a sparse matrix and a block
    (decomposition/sparse_work_cells.mojo SM_MUL), each number its row's entries in the columns' order."""
    var n = grid.n
    var matrix = grid_csr(grid)
    var run = WkWords[DEVICE](matrix)
    var given = sp_sent64[DEVICE](x, n * k)
    var made = StWords[DType.uint64, DEVICE](n * k, 0, False)
    var plain: List[Float64] = [1.0, 0.0]  # 1 (A x - 0 x)
    var scale = sp_sent64[DEVICE](plain, 2)
    run.words[SM_MUL](n * k, grid.most(), WkArgs(width=k), given.at(), made.at(), scale.at())
    sp_words(made, n * k, dst, single)  # (waits)
    matrix.ptr.keep()  # read by the uploads the wait ended
    matrix.idx.keep()
    matrix.val.keep()
    given.keep()
    scale.keep()
    _ = len(x) + len(plain)


def _axis_value(ends: Int, j: Int, n: Int) -> Float64:
    """Eigenvalue j of an axis of n points, 0 the largest: -4 sin^2 of its angle."""
    var angle: Float64
    if ends == GRID_DIRICHLET:
        angle = Float64(j + 1) / Float64(2 * (n + 1))
    elif ends == GRID_NEUMANN:
        angle = Float64(j) / Float64(2 * n)
    else:
        angle = Float64((j + 1) // 2) / Float64(n)
    var s = dv(dsinpi(dw(angle)))
    return -4.0 * identical_mul64(s, s)


def _axis_vector(ends: Int, j: Int, n: Int, x: Int) -> Float64:
    """Entry x of that eigenvalue's unit vector."""
    if ends == GRID_DIRICHLET:
        var turn = ((x + 1) * (j + 1)) % (2 * (n + 1))
        return identical_mul64(sqrt(2.0 / Float64(n + 1)), dv(dsinpi(dw(Float64(turn) / Float64(n + 1)))))
    if j == 0:
        return sqrt(1.0 / Float64(n))
    if ends == GRID_PERIODIC and j + 1 == n and n % 2 == 0:
        return sqrt(1.0 / Float64(n)) if x % 2 == 0 else -sqrt(1.0 / Float64(n))
    var size = sqrt(2.0 / Float64(n))
    if ends == GRID_PERIODIC and j % 2 == 1:
        var turn = ((2 * x + 1) * (j + 1)) % (4 * n)
        return identical_mul64(size, dv(dsinpi(dw(Float64(turn) / Float64(2 * n)))))
    var turn = ((2 * x + 1) * j) % (4 * n)
    return identical_mul64(size, dv(dcospi(dw(Float64(turn) / Float64(2 * n)))))


struct GridModes(Movable):
    """The m largest eigenvalues, rising, and of each its index along every axis."""
    var values: List[Float64]
    var places: List[List[Int]]

    def __init__(out self, grid: Grid, m: Int):
        """m at least 1. Only the first min(m, points) of each axis can be among them."""
        var d = len(grid.dims)
        var tables = List[List[Float64]]()
        var lengths = List[Int]()
        var count = 1
        for e in range(d):  # small-loop(the grid's axes)
            var length = min(m, grid.dims[e])
            var table = List[Float64](capacity=length)
            for j in range(length):  # small-loop(one axis' eigenvalues)
                table.append(_axis_value(grid.ends, j, grid.dims[e]))
            tables.append(table^)
            lengths.append(length)
            count *= length
        var totals = List[Float64](length=count, fill=0.0)

        def one(k: Int) {mut totals, imm tables, imm lengths, imm d}:
            var rest = k
            var total = 0.0
            for back in range(d):
                var e = d - 1 - back
                total += tables[e][rest % lengths[e]]
                rest //= lengths[e]
            totals[k] = total

        host_parallelize(one, count, count * d * 4)
        var order = List[Int](capacity=count)
        for k in range(count):  # small-loop(the sort's places)
            order.append(k)

        def before(a: Int, b: Int) {imm totals} -> Bool:  # equal ones in the order of their indices
            return totals[a] < totals[b] or (totals[a] == totals[b] and a < b)

        sort(Span(order), before)
        self.values = List[Float64]()
        self.places = List[List[Int]]()
        for k in range(max(count - m, 0), count):  # small-loop(the eigenvalues asked for)
            self.values.append(totals[order[k]])
            var place = List[Int](length=d, fill=0)
            var rest = order[k]
            for back in range(d):
                var e = d - 1 - back
                place[e] = rest % lengths[e]
                rest //= lengths[e]
            self.places.append(place^)


def grid_vectors(grid: Grid, modes: GridModes) raises -> List[Float64]:
    """The unit eigenvectors of `modes` as columns, (n, m): each entry the product of its axes'."""
    var n = grid.n
    var m = len(modes.places)
    if n > 2147483647 // m:
        raise Error("MemoryError: mojolearn.sparse.linalg.LaplacianNd: the eigenvectors have more than 2**31 - 1 numbers; pass m")
    var table = List[Float64](length=n * m, fill=0.0)

    def fill(r: Int) {mut table, imm grid, imm modes, imm m}:
        for v in range(m):
            var value = 1.0
            for e in range(len(grid.dims)):
                var x = (r // grid.steps[e]) % grid.dims[e]
                value = identical_mul64(value, _axis_vector(grid.ends, modes.places[v][e], grid.dims[e], x))
            table[r * m + v] = value

    host_parallelize(fill, n, n * m * len(grid.dims) * 64)
    return table^
