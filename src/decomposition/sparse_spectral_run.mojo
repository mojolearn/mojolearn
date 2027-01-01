# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LARGEST AND THE SMALLEST SINGULAR VALUE OF A SPARSE MATRIX IN FLOAT64 (lane w791, 2026-12-23): sparse.linalg.norm's ord
2 and -2 on the host column or this library's GPU. Every number is a float64 word (core/d64_words.mojo: integer
arithmetic where a GPU has no double), so every column makes the same words. (sparse.linalg.svds is float32.)

ONE ITERATION FOR BOTH: Lanczos on a symmetric operator M, every new vector made orthogonal to the whole basis twice, and
from a full basis begun again with the best vector in it. The largest eigenvalue of M is
  ord 2   sigma^2, M = A^T A, two products a step
  ord -2  alpha / sigma^2, M = alpha (A^T A)^-1, one solve a step with [[alpha I, A], [A^T, 0]] (Bjorck 1967), whose LU
          (decomposition/sparse_square_run.mojo) never squares A. alpha near sigma makes that matrix as well conditioned
          as A lets it be, so it is factored again until alpha is within 4 of the sigma found
A is taken times the power of two that brings its largest entry to 1/2 .. 1, so no square overflows, and turned when it is
wide, so A^T A is the smaller of the two products.

THE END: the residual of the best vector, or its value's growth over a whole basis, is at rounding level; or the basis
is the whole space. HOST READS: a step's two numbers of the tridiagonal, whose largest eigenvalue the host finds.

LIFETIMES. A list a queued copy reads is named after the wait that follows it. No state: a second binary compiling this
file holds nothing."""
from checks.numerics import identical_mul64
from core.d64_words import dmul, dsqrt64, dv, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_lu_order import PERMC_AUTO
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST, LuRules
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_sent, sp_tasks
from decomposition.sparse_series import turned_there
from decomposition.sparse_square_run import SquareSolver
from decomposition.sparse_work_cells import (
    FD_MOST, LN_MOST, LZ_LESS, LZ_LIFT, LZ_LOWER, LZ_MUL, LZ_PART, LZ_PUT, LZ_START, OE_COLUMN, WK_RUN, WkArgs,
)
from decomposition.sparse_work_run import WkFold, WkWords
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

#: vectors of a basis
comptime LZ_BASIS = 32
#: rounding level of a float64 eigenvalue: 4 units in its last place
comptime _LEVEL = 8.881784197001252e-16
#: bases an iteration may take; a value still growing after them is refused
comptime _MOST_BASES = 4096


def _largest(diagonal: List[Float64], beside: List[Float64], count: Int, mut last: Float64,
             mut vector: List[Float64]) -> Float64:
    """The largest eigenvalue of the tridiagonal matrix of order `count` (beside[i] between i and i + 1), its unit vector
    and that vector's last element. Bisection on the pivots of T - x I: all are negative above the largest."""
    var lo = diagonal[0]
    var hi = diagonal[0]
    for i in range(count):  # small-loop(at most LZ_BASIS numbers, here and below)
        lo = max(lo, diagonal[i])
        var reach = diagonal[i]
        if i > 0:
            reach += abs(beside[i - 1])
        if i + 1 < count:
            reach += abs(beside[i])
        hi = max(hi, reach)
    hi += identical_mul64(_LEVEL, abs(hi))
    while True:  # driver-loop: over the bits of the eigenvalue
        var middle = lo + identical_mul64(0.5, hi - lo)
        if not (lo < middle and middle < hi):
            break
        var below = True  # every pivot is negative: the largest is below `middle`
        var pivot = diagonal[0] - middle
        for i in range(1, count):
            if not (pivot < 0.0):
                below = False
                break
            pivot = (diagonal[i] - middle) - identical_mul64(beside[i - 1], beside[i - 1]) / pivot
        if not (pivot < 0.0):
            below = False
        if below:
            hi = middle
        else:
            lo = middle
    # (T - hi I) s = 0 from its last element down: the pivots are negative, so every ratio keeps its digits
    var pivots = List[Float64](length=count, fill=0.0)
    pivots[0] = diagonal[0] - hi
    for i in range(1, count):
        pivots[i] = (diagonal[i] - hi) - identical_mul64(beside[i - 1], beside[i - 1]) / pivots[i - 1]
    vector[count - 1] = 1.0
    for back in range(1, count):
        var i = count - 1 - back
        vector[i] = -(identical_mul64(beside[i], vector[i + 1]) / pivots[i])
        if abs(vector[i]) > 1e100:
            for k in range(i, count):
                vector[k] = identical_mul64(vector[k], 1e-100)
    var square = 0.0
    for i in range(count):
        square += identical_mul64(vector[i], vector[i])
    var length = dsqrt64(square)
    for i in range(count):
        vector[i] = vector[i] / length
    last = vector[count - 1]
    return hi


struct _Operator[DEVICE: Bool](Movable):
    """M of the module note: the products of A^T A, or the solves of alpha (A^T A)^-1."""
    var m: Int  # A's rows and columns, m >= n
    var n: Int
    var a: WkWords[Self.DEVICE]
    var back: WkWords[Self.DEVICE]  # A^T
    var scale: StWords[DType.uint64, Self.DEVICE]
    var between: StWords[DType.uint64, Self.DEVICE]
    var solver: List[SquareSolver[Self.DEVICE]]  # none: the products
    var work: Int

    def __init__(out self, a: SpCsr, turned: SpCsr, scale: SpD64) raises:
        """The caller names the three after the next wait."""
        self.m = a.rows
        self.n = a.cols
        self.a = WkWords[Self.DEVICE](a)
        self.back = WkWords[Self.DEVICE](turned)
        self.scale = sp_sent[DType.uint64, Self.DEVICE](scale.host, 1)
        self.between = StWords[DType.uint64, Self.DEVICE](a.rows, 0, False)
        self.solver = List[SquareSolver[Self.DEVICE]]()
        self.work = a.nnz() // a.cols + 1

    def apply(mut self, x: StPtr, y: StPtr) raises:
        """y = M x."""
        var none = self.a.no_word.at()
        if len(self.solver) == 0:
            self.a.words[LZ_MUL](self.m, self.work, WkArgs(), x, self.between.at(), self.scale.at())
            self.back.words[LZ_MUL](self.n, self.work, WkArgs(), self.between.at(), y, self.scale.at())
            return
        self.a.words[LZ_LIFT](self.m + self.n, 1, WkArgs(self.m), x, self.solver[0].y_at(), none)
        self.solver[0].solve(1)
        self.a.words[LZ_LOWER](self.n, 1, WkArgs(self.m), self.solver[0].y_at(), y, none)


struct _Basis[DEVICE: Bool](Movable):
    """The room of the iteration: the basis by rows of `width` vectors, the new vector, dot products."""
    var n: Int
    var width: Int
    var runs: Int
    var block: StWords[DType.uint64, Self.DEVICE]
    var x: StWords[DType.uint64, Self.DEVICE]
    var y: StWords[DType.uint64, Self.DEVICE]
    var parts: StWords[DType.uint64, Self.DEVICE]
    var dots: StWords[DType.uint64, Self.DEVICE]
    var got: SpD64

    def __init__(out self, n: Int) raises:
        self.n = n
        self.width = min(n, LZ_BASIS)
        self.runs = (n + WK_RUN - 1) // WK_RUN
        self.block = StWords[DType.uint64, Self.DEVICE](n * self.width, 0, False)
        self.x = StWords[DType.uint64, Self.DEVICE](n, 0, False)
        self.y = StWords[DType.uint64, Self.DEVICE](n, 0, False)
        self.parts = StWords[DType.uint64, Self.DEVICE](self.runs * self.width, 0, False)
        self.dots = StWords[DType.uint64, Self.DEVICE](self.width, 0, False)
        self.got = SpD64(self.width)

    def dot(mut self, mut run: WkWords[Self.DEVICE], block: StPtr, width: Int, count: Int, y: StPtr) raises:
        """The dot products of the first `count` columns of `block` (`width` wide) with y, to `dots`."""
        var none = run.no_word.at()
        run.words[LZ_PART](self.runs * count, WK_RUN, WkArgs(0, self.n, self.runs, 0, width), block, y, self.parts.at())
        run.words[OE_COLUMN](count, self.runs, WkArgs(0, 0, self.runs), self.parts.at(), self.dots.at(), none)

    def number(mut self, which: Int) raises -> Float64:
        """dots[which] on the host. Waits."""
        sp_fetched(self.dots, self.got.host, which + 1)
        st_wait[Self.DEVICE]()
        return dv(self.got.host[which])

    def length(mut self, mut run: WkWords[Self.DEVICE]) raises -> Float64:
        """The length of y. Waits."""
        var y = self.y.at()
        self.dot(run, y, 1, 1, y)
        return dsqrt64(self.number(0))

    def put(mut self, mut run: WkWords[Self.DEVICE], j: Int, length: Float64) raises:
        """y / length as vector j of the basis, and as x. Waits."""
        var word = SpD64(1)
        word.host[0] = dw(length)
        var sent = sp_sent[DType.uint64, Self.DEVICE](word.host, 1)
        run.words[LZ_PUT](self.n, 1, WkArgs(j, width=self.width), self.block.at(), self.y.at(), sent.at())
        run.words[LZ_PUT](self.n, 1, WkArgs(0, width=1), self.x.at(), self.y.at(), sent.at())
        st_wait[Self.DEVICE]()
        word.keep()  # read by the upload the wait ended, and by the launches
        sent.keep()


def _top[DEVICE: Bool](mut m: _Operator[DEVICE], n: Int) raises -> Float64:
    """The largest eigenvalue of M, of order n."""
    var b = _Basis[DEVICE](n)
    var none = m.a.no_word.at()
    m.a.words[LZ_START](n, 1, WkArgs(), none, b.y.at(), none)
    var before = -1.0
    var diagonal = List[Float64](length=b.width, fill=0.0)
    var beside = List[Float64](length=b.width, fill=0.0)
    var vector = List[Float64](length=b.width, fill=0.0)
    # (the basis' words stay where they are from here to its end)
    var width = b.width
    var block = b.block.at()
    var x = b.x.at()
    var y = b.y.at()
    var dots = b.dots.at()
    for _ in range(_MOST_BASES):  # driver-loop: over the bases
        var length = b.length(m.a)
        b.put(m.a, 0, length)
        var theta = 0.0
        for j in range(width):  # driver-loop: over the vectors of a basis
            m.apply(x, y)
            b.dot(m.a, block, width, j + 1, y)
            m.a.words[LZ_LESS](n, j + 1, WkArgs(j + 1, width=width), block, y, dots)
            diagonal[j] = b.number(j)
            b.dot(m.a, block, width, j + 1, y)  # (once more: orthogonal to rounding)
            m.a.words[LZ_LESS](n, j + 1, WkArgs(j + 1, width=width), block, y, dots)
            beside[j] = b.length(m.a)
            var last = 0.0
            theta = _largest(diagonal, beside, j + 1, last, vector)
            if j + 1 == n or identical_mul64(beside[j], abs(last)) <= identical_mul64(_LEVEL, theta):
                return theta
            if j + 1 < width:
                b.put(m.a, j + 1, beside[j])
        if theta - before <= identical_mul64(_LEVEL, theta):
            return theta
        before = theta
        # the best vector of the basis is the first of the next: y = V s, as 0 - V (-s)
        var turned = SpD64(width)
        for j in range(width):  # small-loop(one number a vector)
            turned.host[j] = dw(-vector[j])
        var sent = sp_sent[DType.uint64, DEVICE](turned.host, width)
        m.a.words[LZ_LIFT](n, 1, WkArgs(n), x, y, none)
        m.a.words[LZ_LESS](n, width, WkArgs(width, width=width), block, y, sent.at())
        st_wait[DEVICE]()
        turned.keep()  # read by the upload the wait ended
        sent.keep()
    b.block.keep()  # (its words were read through the pointers above)
    raise Error("RuntimeError: mojolearn.sparse.linalg.norm: the singular value did not settle: its neighbours are too close")


def spk_augmented_kernel(pa: I32Ptr, va: StPtr, pt: I32Ptr, vt: StPtr, dst: StPtr, rows: Int64, cols: Int64, alpha: UInt64,
                         scale: UInt64):
    """The values of row r of `_augmented`'s matrix, each at the place its structure gives it: A's row after alpha, then those of
    A^T. pa and pt: the two matrices' offsets."""
    var r = _gid()
    var m = Int(rows)
    if r < m:
        var first = Int(pa.unsafe_load(r))
        dst.unsafe_store(first + r, alpha)
        for e in range(first, Int(pa.unsafe_load(r + 1))):  # the row's entries
            dst.unsafe_store(e + r + 1, dmul(scale, va.unsafe_load(e)))
    elif r < m + Int(cols):
        var first = Int(pa.unsafe_load(m)) + m
        for e in range(Int(pt.unsafe_load(r - m)), Int(pt.unsafe_load(r - m + 1))):  # the row's entries
            dst.unsafe_store(first + e, dmul(scale, vt.unsafe_load(e)))


def _augmented_there[DEVICE: Bool](mut whole: SpCsr, a: WkWords[DEVICE], back: WkWords[DEVICE], m: Int, n: Int, scale: Float64,
                                   alpha: Float64) raises:
    """The values of `whole`, `_augmented`'s structure, made on the device of A's and A^T's there, in the place of the ones it has.
    The matrix is its own transpose, entry for entry. Waits."""
    comptime if DEVICE:
        var entries = whole.nnz()
        var values = StWords[DType.uint64, DEVICE](entries, 0, False)
        process_ctx[TD_CTX_SLOT]().enqueue_function[spk_augmented_kernel](
            a.ptr.at(), a.val.at(), back.ptr.at(), back.val.at(), values.at(), Int64(m), Int64(n), dw(alpha), dw(scale),
            grid_dim=_grid(m + n), block_dim=GE_TPB)
        whole.there.clear()
        whole.there.append(values.held[0])
        if len(whole.sources) == entries:  # (a later shift: the structure's own, made with the first)
            st_wait[DEVICE]()
            return
        whole.sources = List[Int32](length=entries, fill=Int32(0))
        var tasks = sp_tasks(entries, entries)
        var chunk = host_predict_chunk(entries, tasks)

        def part(t: Int) {mut whole, imm entries, imm chunk}:
            for e in range(t * chunk, min((t + 1) * chunk, entries)):  # parallel: this task's entries, each its own place
                whole.sources[e] = Int32(e)

        host_parallelize(part, tasks)
        st_wait[DEVICE]()


def _augmented(a: SpCsr, turned: SpCsr, scale: Float64, alpha: Float64) raises -> SpCsr:
    """[[alpha I, c A], [c A^T, 0]], c = `scale` a power of two; of a matrix whose values lie on the device the structure alone
    (`_augmented_there` makes the values)."""
    var m = a.rows
    var n = a.cols
    var entries = a.nnz()
    if 2 * entries + m > 2147483647:
        raise Error("MemoryError: mojolearn.sparse.linalg.norm: ord=-2 factors a matrix of twice x's entries and its rows, "
            + "more than 2^31 - 1 here")
    var valued = len(a.there) == 0
    var made = SpCsr(m + n, m + n, 2 * entries + m if valued else 0)
    if not valued:
        var idx = SpI32(2 * entries + m, 0, False)
        swap(made.idx, idx)
    var tasks = sp_tasks(m + n, 2 * entries + m)
    var chunk = host_predict_chunk(m + n, tasks)

    def part(t: Int) {mut made, imm a, imm turned, imm scale, imm alpha, imm entries, imm m, imm n, imm chunk, imm valued}:
        for r in range(t * chunk, min((t + 1) * chunk, m + n)):  # parallel: this task's rows, each at its own place
            if r < m:
                var at = Int(a.ptr.host[r]) + r
                made.idx.host[at] = Int32(r)
                for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                    made.idx.host[e + r + 1] = Int32(m) + a.idx.host[e]
                if valued:
                    made.val.host[at] = dw(alpha)
                    for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                        made.val.host[e + r + 1] = dw(identical_mul64(scale, dv(a.val.host[e])))
                made.ptr.host[r + 1] = a.ptr.host[r + 1] + Int32(r + 1)
            else:
                var first = entries + m
                for e in range(Int(turned.ptr.host[r - m]), Int(turned.ptr.host[r - m + 1])):
                    made.idx.host[first + e] = turned.idx.host[e]
                if valued:
                    for e in range(Int(turned.ptr.host[r - m]), Int(turned.ptr.host[r - m + 1])):
                        made.val.host[first + e] = dw(identical_mul64(scale, dv(turned.val.host[e])))
                made.ptr.host[r + 1] = Int32(first) + turned.ptr.host[r - m + 1]

    host_parallelize(part, tasks)
    return made^


def _shifted(mut whole: SpCsr, a: SpCsr, alpha: Float64):
    """`_augmented`'s matrix of host values with another alpha: one word a row of A, the rest of it stands."""
    var m = a.rows
    var tasks = sp_tasks(m, m)
    var chunk = host_predict_chunk(m, tasks)

    def part(t: Int) {mut whole, imm a, imm alpha, imm m, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, m)):  # parallel: this task's rows, each its own word
            whole.val.host[Int(a.ptr.host[r]) + r] = dw(alpha)

    host_parallelize(part, tasks)


def singular_value[DEVICE: Bool](var a: SpCsr, largest: Bool, mut ran: Int) raises -> Float64:
    """The largest singular value of A, or the smallest of its min(rows, columns); at least 1 x 1. A's values may lie on the device
    (`SpCsr.there`): none of them is read on the host. Waits."""
    ran = LU_RAN_DEVICE if DEVICE else LU_RAN_HOST
    if a.nnz() == 0:
        return 0.0
    var turned = turned_there[DEVICE](a)
    if a.rows < a.cols:
        swap(a, turned)
    var n = a.cols
    # the power of two that brings the largest entry to 1/2 .. 1
    var run = WkWords[DEVICE](a)
    var line = StWords[DType.uint64, DEVICE](a.rows, 0, False)
    var fold = WkFold[DEVICE](a.rows)
    var none = run.no_word.at()
    run.words[LN_MOST](a.rows, a.nnz() // a.rows + 1, WkArgs(), none, line.at(), none)
    var most = dv(fold.fold[FD_MOST](run, line.at(), a.rows))
    a.val.keep()  # read by the upload the wait ended
    line.keep()  # and by the launches
    if most == 0.0:
        return 0.0
    var scale = 1.0
    while identical_mul64(most, scale) >= 1.0:  # small-loop(the halvings of a power of two)
        scale *= 0.5
    while identical_mul64(most, scale) < 0.5 and scale < 1e300:
        scale *= 2.0
    var factor = SpD64(1)
    factor.host[0] = dw(scale)
    var m = _Operator[DEVICE](a, turned, factor)
    st_wait[DEVICE]()
    turned.val.keep()  # read by the uploads the wait ended
    factor.keep()
    if largest:
        return dsqrt64(_top[DEVICE](m, n)) / scale
    var alpha = 1.0
    var sigma = 0.0
    var whole = _augmented(a, turned, scale, alpha)
    for shift in range(6):  # driver-loop: over the shifts
        if shift > 0 and len(a.there) == 0:
            _shifted(whole, a, alpha)
        if len(a.there) > 0:
            _augmented_there[DEVICE](whole, m.a, m.back, a.rows, n, scale, alpha)
        if shift == 0:
            var solver = SquareSolver[DEVICE](whole, whole, LuRules(PERMC_AUTO))
            if solver.singular:
                return 0.0
            solver.open_sides(1)
            m.solver.append(solver^)
        else:  # (every shift has the first one's structure: its plan is made once)
            m.solver[0].remake(whole, whole)
            if m.solver[0].singular:
                return 0.0
        sigma = dsqrt64(alpha / _top[DEVICE](m, n))
        # (below 2^-50 the entries' own rounding decides the value, whatever the shift)
        if (alpha <= 4.0 * sigma and sigma <= 4.0 * alpha) or sigma < 8.881784197001252e-16:
            break
        alpha = sigma
    return sigma / scale
