# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SHIFT-INVERT OPERATOR OF sparse.linalg.eigsh AND eigs on the host column or this library's GPU (lane w990): what ARPACK's
modes 2 to 5 iterate on (scipy/sparse/linalg/_eigen/arpack/arpack.py: M^-1 A, (A - sigma M)^-1 M, its buckling and
Cayley forms, and the two parts of a complex shift), with the sparse LU that splu has. The words of a request are
decomposition/sparse_shift_words.mojo's; the iteration is the caller's (spectral/krylov.mojo), which asks for one product a
step through the entry below.

EVERY NUMBER BETWEEN THE TWO float32 VECTORS IS A float64 WORD (core/d64_words.mojo): the shifted matrix, its factors, the
solve and the products, so an eigenvalue far below the norm of A keeps the digits that A - sigma M has. The matrices are
taken as they are given: no scale is needed, float32 entries and their products being far inside float64's range. The answer
is scaled by the caller's power of two as it is rounded to float32.

A COMPLEX SHIFT p + i q of a real pencil: (A - p M - i q M) (X + i Y) = b is the real system of twice the order
[[C, -q M], [q M, C]] [Y; X] = [0; b], C = A - p M, factored once.

ON THE HOST, once a call: the admission of the matrices, the sum A - sigma M (a pass over the entries on every core) and
the factorization's ordering. On a GPU every number of a step is made there and nothing crosses. A matrix that lies on the
device comes home for this once a call. The passes over its rows are driver loops over the structure of the factorization:
the ordering, the tree of the columns and the fronts are planned from the union of the two patterns (decomposition/
sparse_lu_run.mojo), a walk of host lists, and each entry's number is the sum met on that same walk. The union made on the
device would come home for the plan all the same, 4 bytes an entry, after both matrices had gone up, 12 bytes an entry of
each, in place of the 12 of their union that go up now.

A handle is the address of an operator this file allocated and its close frees. No module state: a second binary
compiling this file holds nothing."""
from std.memory.alloc import unsafe_alloc
from checks.numerics import identical_mul64
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dfma, dfrom_f32, dmul, dneg, dsqrt64, dto_f32, dv, dw
from core.fn_entry_kit import fn_lent
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_lu_order import PERMC_SHALLOW
from decomposition.sparse_lu_plan import LU_SINGULAR
from decomposition.sparse_lu_run import LuRules
from decomposition.sparse_matrix64 import SpCsr, SpD64, sp_admit, sp_fetched, sp_identity, sp_sent, sp_tasks, sp_turned
from decomposition.sparse_shift_words import (
    SHIFT_APPLY, SHIFT_CLOSE, SHIFT_FACTOR_M, SHIFT_OPEN, SHIFT_OPERATION_COUNT, SHIFT_PART_IMAGINARY, SHIFT_PART_WHOLE,
    SHIFT_RIGHT_A, SHIFT_RIGHT_NONE, SHIFT_RIGHT_SUM,
)
from decomposition.sparse_square_run import SquareSolver
from decomposition.sparse_work_cells import LZ_LIFT, LZ_MUL, LZ_PART, LZ_PUT, LZ_START, OE_COLUMN, WK_COPY, WK_RUN, WkArgs
from decomposition.sparse_work_run import WkWords
from decomposition.structured_cells import StPtr
from decomposition.structured_fn_entry import SfArray
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr

#: the steps of the power iteration that finds the operator's scale. A step multiplies the share of the largest eigenvalue
#: by its lead over the others, so a few reach the norm's size from a start that has a part 1 / sqrt(n) of it
comptime _NORM_STEPS = 6
comptime _I32_MAX = 2147483647
comptime _HUGE = 1.7e308


# ---------------------------------------------------------------- the matrices


def sp_plus(a: SpCsr, b: SpCsr, c: Float64) raises -> SpCsr:
    """a + c b, two matrices of one shape whose rows' columns ascend: every place either holds."""
    var rows = a.rows
    if a.nnz() + b.nnz() > _I32_MAX:
        raise Error("MemoryError: mojolearn.sparse.linalg: a shifted matrix has more than 2^31 - 1 entries")
    var made = SpCsr(rows, a.cols, a.nnz() + b.nnz())
    var tasks = sp_tasks(rows, a.nnz() + b.nnz() + rows)
    var chunk = host_predict_chunk(rows, tasks)

    def count(t: Int) {mut made, imm a, imm b, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # driver-loop: over the shifted matrix's structure (this task's rows)
            var i = Int(a.ptr.host[r])
            var j = Int(b.ptr.host[r])
            var i_end = Int(a.ptr.host[r + 1])
            var j_end = Int(b.ptr.host[r + 1])
            var kept = 0
            while i < i_end and j < j_end:
                var ca = a.idx.host[i]
                var cb = b.idx.host[j]
                if ca <= cb:
                    i += 1
                if cb <= ca:
                    j += 1
                kept += 1
            made.ptr.host[r + 1] = Int32(kept + (i_end - i) + (j_end - j))

    host_parallelize(count, tasks)
    for r in range(rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
        made.ptr.host[r + 1] += made.ptr.host[r]

    def fill(t: Int) {mut made, imm a, imm b, imm c, imm rows, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # driver-loop: over the shifted matrix's structure (this task's rows)
            var i = Int(a.ptr.host[r])
            var j = Int(b.ptr.host[r])
            var i_end = Int(a.ptr.host[r + 1])
            var j_end = Int(b.ptr.host[r + 1])
            var at = Int(made.ptr.host[r])
            while i < i_end or j < j_end:
                var from_a = i < i_end and (j >= j_end or a.idx.host[i] <= b.idx.host[j])
                var from_b = j < j_end and (i >= i_end or b.idx.host[j] <= a.idx.host[i])
                var value = dw(0.0)
                var column = Int32(0)
                if from_b:
                    column = b.idx.host[j]
                    value = dw(identical_mul64(c, dv(b.val.host[j])))
                    j += 1
                if from_a:
                    column = a.idx.host[i]
                    value = dadd(a.val.host[i], value) if from_b else a.val.host[i]
                    i += 1
                made.idx.host[at] = column
                made.val.host[at] = value
                at += 1

    host_parallelize(fill, tasks)
    return made^


def _paired(c: SpCsr, m: SpCsr, q: Float64) raises -> SpCsr:
    """[[c, -q m], [q m, c]], twice the order."""
    var n = c.rows
    var first = c.nnz()
    var half = first + m.nnz()
    if half > _I32_MAX // 2 or n > _I32_MAX // 2:
        raise Error("MemoryError: mojolearn.sparse.linalg.eigs: a complex sigma factors a real matrix of twice the order and "
            + "twice the entries, more than 2^31 - 1 here")
    var made = SpCsr(2 * n, 2 * n, 2 * half)
    var tasks = sp_tasks(2 * n, 2 * half + 2 * n)
    var chunk = host_predict_chunk(2 * n, tasks)

    def part(t: Int) {mut made, imm c, imm m, imm q, imm n, imm half, imm chunk}:
        for row in range(t * chunk, min((t + 1) * chunk, 2 * n)):  # driver-loop: over the real system's structure (this task's rows)
            var low = row >= n
            var r = row - n if low else row
            var at = Int(c.ptr.host[r]) + Int(m.ptr.host[r]) + (half if low else 0)
            for block in range(2):  # small-loop(the row's two blocks, the left one first)
                var shift = Int32(n) if block == 1 else Int32(0)
                if (block == 1) == low:
                    for e in range(Int(c.ptr.host[r]), Int(c.ptr.host[r + 1])):
                        made.idx.host[at] = c.idx.host[e] + shift
                        made.val.host[at] = c.val.host[e]
                        at += 1
                else:
                    for e in range(Int(m.ptr.host[r]), Int(m.ptr.host[r + 1])):
                        var turn = dw(identical_mul64(q, dv(m.val.host[e])))
                        made.idx.host[at] = m.idx.host[e] + shift
                        made.val.host[at] = turn if low else dneg(turn)
                        at += 1
            made.ptr.host[row + 1] = Int32(at)

    host_parallelize(part, tasks)
    return made^


# ---------------------------------------------------------------- the two ends of a product: float32 vectors, float64 words

#: words = the vector
comptime _SH_WIDE = 0
#: words = R times the vector
comptime _SH_RIGHT = 1
#: the answer = the scale times the words from `first` on
comptime _SH_NARROW = 2
#: the answer = the scale times L (a matrix given) times the words
comptime _SH_LEFT = 3
#: the answer = the scale times a factorization's solution, each word to its column's place less `first`, of `count`
comptime _SH_ORDER = 4


@always_inline
def shift_cell[CELL: Int](u: Int, ptr: I32Ptr, idx: I32Ptr, val: StPtr, src: F32Ptr, words: StPtr, dst: F32Ptr, scale: D64,
                          first: Int, count: Int):
    """Unit u of the launch CELL, a word of its answer. A row of a matrix takes its entries ascending, one rounding each, as
    decomposition/sparse_work_cells.mojo LZ_MUL does."""
    comptime if CELL == _SH_WIDE:
        words[unsafe_offset=u] = dfrom_f32(src[unsafe_offset=u])
    elif CELL == _SH_NARROW:
        dst[unsafe_offset=u] = dto_f32(dmul(words[unsafe_offset=first + u], scale))
    elif CELL == _SH_ORDER:
        var at = Int(idx[unsafe_offset=u]) - first
        if at >= 0 and at < count:
            dst[unsafe_offset=at] = dto_f32(dmul(words[unsafe_offset=u], scale))
    else:
        var held = D64_ZERO
        for e in range(Int(ptr[unsafe_offset=u]), Int(ptr[unsafe_offset=u + 1])):  # the row's entries
            var c = Int(idx[unsafe_offset=e])
            comptime if CELL == _SH_RIGHT:
                held = dfma(val[unsafe_offset=e], dfrom_f32(src[unsafe_offset=c]), held)
            else:
                held = dfma(val[unsafe_offset=e], words[unsafe_offset=c], held)
        comptime if CELL == _SH_RIGHT:
            words[unsafe_offset=u] = held
        else:
            dst[unsafe_offset=u] = dto_f32(dmul(held, scale))


def shift_kernel[CELL: Int](ptr: I32Ptr, idx: I32Ptr, val: StPtr, src: F32Ptr, words: StPtr, dst: F32Ptr, scale: UInt64,
                            first: Int64, count: Int64, units: Int64):
    var u = _gid()
    if u < Int(units):
        shift_cell[CELL](u, ptr, idx, val, src, words, dst, scale, Int(first), Int(count))


def _shift_launch[CELL: Int, DEVICE: Bool](units: Int, work: Int, ptr: I32Ptr, idx: I32Ptr, val: StPtr, src: F32Ptr,
                                           words: StPtr, dst: F32Ptr, scale: D64, first: Int, count: Int) raises:
    """The units of CELL, each of about `work` operations. Nothing waits."""
    comptime if DEVICE:
        process_ctx[TD_CTX_SLOT]().enqueue_function[shift_kernel[CELL]](
            ptr, idx, val, src, words, dst, scale, Int64(first), Int64(count), Int64(units), grid_dim=_grid(units),
            block_dim=GE_TPB)
    else:
        var tasks = sp_tasks(units, units * work)
        var chunk = host_predict_chunk(units, tasks)

        def part(t: Int) {imm ptr, imm idx, imm val, imm src, imm words, imm dst, imm scale, imm first, imm count, imm units,
                          imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's units
                shift_cell[CELL](u, ptr, idx, val, src, words, dst, scale, first, count)

        host_parallelize(part, tasks)


# ---------------------------------------------------------------- the operator


struct ShiftOperator[DEVICE: Bool](Movable):
    """L R of the words' note, its matrices and the room of one product on the library's column."""
    var n: Int
    var solver: List[SquareSolver[Self.DEVICE]]  # F's, or none: `left`
    var left: List[WkWords[Self.DEVICE]]
    var right: List[WkWords[Self.DEVICE]]  # R, or none
    var left_work: Int
    var right_work: Int
    var part: Int
    var run: WkWords[Self.DEVICE]  # for the cells that read no matrix
    var x: StWords[DType.uint64, Self.DEVICE]
    var between: StWords[DType.uint64, Self.DEVICE]
    var y: StWords[DType.uint64, Self.DEVICE]
    var one: StWords[DType.uint64, Self.DEVICE]

    def __init__(out self, n: Int, a: SfArray, m: SfArray, given: SfArray, factor: Int, right: Int, part: Int,
                 sigma: Float64, sigma_im: Float64) raises:
        """Waits."""
        var who = String("sparse.linalg")  # (eigsh and eigs ask alike; A's own refusals named the function before)
        self.n = n
        self.part = part
        self.solver = List[SquareSolver[Self.DEVICE]]()
        self.left = List[WkWords[Self.DEVICE]]()
        self.right = List[WkWords[Self.DEVICE]]()
        self.left_work = 1
        self.right_work = 1
        var blank = SpCsr(1, 1, 0)
        self.run = WkWords[Self.DEVICE](blank)
        self.x = StWords[DType.uint64, Self.DEVICE](n, 0, False)
        self.between = StWords[DType.uint64, Self.DEVICE](n, 0, False)
        self.y = StWords[DType.uint64, Self.DEVICE](n, 0, False)
        var unit = SpD64(1)
        unit.host[0] = D64_ONE
        self.one = sp_sent[DType.uint64, Self.DEVICE](unit.host, 1)
        var mass = sp_admit(m, who) if m.address != 0 else sp_identity(n)
        var matrix = sp_admit(a, who)
        if given.address != 0:
            var made = sp_admit(given, who)
            self.left.append(WkWords[Self.DEVICE](made))
            self.left_work = made.nnz() // n + 1
            st_wait[Self.DEVICE]()
            made.val.keep()  # read by the uploads the wait ended
        else:
            var whole: SpCsr
            if factor == SHIFT_FACTOR_M:
                whole = sp_plus(mass, SpCsr(n, n, 0), 0.0)
            else:
                whole = sp_plus(matrix, mass, -sigma)
            if part != SHIFT_PART_WHOLE:
                whole = _paired(whole, mass, sigma_im)
            # (an ordering whose tree is shallow: every product of the iteration walks the tree's levels up and down)
            var made = SquareSolver[Self.DEVICE](whole, sp_turned(whole), LuRules(PERMC_SHALLOW))
            if made.singular:
                raise Error(LU_SINGULAR)
            made.open_sides(1)
            self.solver.append(made^)
            whole.val.keep()
        if right != SHIFT_RIGHT_NONE:
            var product: SpCsr
            if right == SHIFT_RIGHT_SUM:
                product = sp_plus(matrix, mass, sigma)
            elif right == SHIFT_RIGHT_A:
                product = matrix^
            else:
                product = mass^
            self.right.append(WkWords[Self.DEVICE](product))
            self.right_work = product.nnz() // n + 1
            st_wait[Self.DEVICE]()
            product.val.keep()  # read by the uploads the wait ended
        st_wait[Self.DEVICE]()
        blank.val.keep()  # likewise
        unit.keep()

    def _target(self) -> StPtr:
        """Where R x goes: the solver's right side, or, when something stands before the solve, `between`."""
        if len(self.solver) > 0 and self.part == SHIFT_PART_WHOLE:
            return self.solver[0].y_at()
        return self.between.at()

    def _first(self) -> Int:
        """The solution's first word that is the operator's (the unknowns of a complex shift are the imaginary part, then the
        real one)."""
        return self.n if self.part != SHIFT_PART_WHOLE and self.part != SHIFT_PART_IMAGINARY else 0

    def _lifted(mut self) raises:
        """The right side of a complex shift's real system: n zeros, then R x."""
        if self.part != SHIFT_PART_WHOLE:
            self.run.words[LZ_LIFT](2 * self.n, 1, WkArgs(self.n), self.between.at(), self.solver[0].y_at(),
                                    self.run.no_word.at())

    def _image(mut self) raises -> StPtr:
        """L R x of the float64 words in `x`: where its n words are, until the next product (`norm`'s; the iteration's
        products are `apply`)."""
        var target = self._target()
        if len(self.right) > 0:
            self.right[0].words[LZ_MUL](self.n, self.right_work, WkArgs(), self.x.at(), target, self.one.at())
        else:
            self.run.words[WK_COPY](self.n, 1, WkArgs(), self.x.at(), target, self.run.no_word.at())
        if len(self.solver) == 0:
            self.left[0].words[LZ_MUL](self.n, self.left_work, WkArgs(), target, self.y.at(), self.one.at())
            return self.y.at()
        self._lifted()
        self.solver[0].solve(1)
        return self.solver[0].y_at().unsafe_offset(self._first())

    def apply(mut self, src: Int, dst: Int, exponent: Int) raises:
        """dst = 2^exponent L R src, float32 words of the library's column; nothing waits but the first solve by columns.

        LAUNCHES: one reads src, as R's product or as it is; one, for a complex shift, sets the right side above zeros; the
        solve's sweeps (decomposition/sparse_lu_run.mojo THE SOLVES); one writes dst, from the solution's own order. With a
        matrix given for L, two in all."""
        var n = self.n
        var given = F32Ptr(unsafe_from_address=src)
        var answer = F32Ptr(unsafe_from_address=dst)
        # 2^exponent: the exponent's own bits
        var scale = UInt64(1023 + max(min(exponent, 1023), -1022)) << 52
        var no_place = self.run.no_place.at()
        var no_word = self.run.no_word.at()
        var target = self._target()
        if len(self.right) > 0:
            _shift_launch[_SH_RIGHT, Self.DEVICE](n, self.right_work, self.right[0].ptr.at(), self.right[0].idx.at(),
                                                  self.right[0].val.at(), given, target, answer, scale, 0, n)
        else:
            _shift_launch[_SH_WIDE, Self.DEVICE](n, 1, no_place, no_place, no_word, given, target, answer, scale, 0, n)
        if len(self.solver) == 0:
            _shift_launch[_SH_LEFT, Self.DEVICE](n, self.left_work, self.left[0].ptr.at(), self.left[0].idx.at(),
                                                 self.left[0].val.at(), given, target, answer, scale, 0, n)
            return
        self._lifted()
        var first = self._first()
        if self.solver[0].by_columns:
            self.solver[0].solve(1)
            _shift_launch[_SH_NARROW, Self.DEVICE](n, 1, no_place, no_place, no_word, given, self.solver[0].y_at(), answer,
                                                   scale, first, n)
            return
        self.solver[0].fronts.sweep(1)
        var columns = self.solver[0].fronts.x.at().unsafe_offset(self.solver[0].fronts.plan.fronts)
        _shift_launch[_SH_ORDER, Self.DEVICE](self.solver[0].n, 1, no_place, columns, no_word, given,
                                              self.solver[0].fronts.s.at(), answer, scale, first, n)

    def _length(mut self, v: StPtr, mut parts: StWords[DType.uint64, Self.DEVICE],
                mut total: StWords[DType.uint64, Self.DEVICE]) raises -> Float64:
        """The length of the n words v. Waits."""
        var runs = (self.n + WK_RUN - 1) // WK_RUN
        self.run.words[LZ_PART](runs, WK_RUN, WkArgs(0, self.n, runs, 0, 1), v, v, parts.at())
        self.run.words[OE_COLUMN](1, runs, WkArgs(0, 0, runs), parts.at(), total.at(), self.run.no_word.at())
        var word = SpD64(1)
        sp_fetched(total, word.host, 1)
        st_wait[Self.DEVICE]()
        return dsqrt64(dv(word.host[0]))

    def _unit(mut self, v: StPtr, length: Float64) raises:
        """x = v / length. Waits."""
        var word = SpD64(1)
        word.host[0] = dw(length)
        var sent = sp_sent[DType.uint64, Self.DEVICE](word.host, 1)
        self.run.words[LZ_PUT](self.n, 1, WkArgs(0, width=1), self.x.at(), v, sent.at())
        st_wait[Self.DEVICE]()
        word.keep()  # read by the upload the wait ended, and by the launch
        sent.keep()

    def norm(mut self) raises -> Float64:
        """The operator's norm to within a small factor: the largest growth of a vector over a few steps of the power
        iteration. Two reads a step, once a call."""
        var runs = (self.n + WK_RUN - 1) // WK_RUN
        var parts = StWords[DType.uint64, Self.DEVICE](runs, 0, False)
        var total = StWords[DType.uint64, Self.DEVICE](1)
        var none = self.run.no_word.at()
        self.run.words[LZ_START](self.n, 1, WkArgs(), none, self.between.at(), none)
        var start = self.between.at()
        var first = self._length(start, parts, total)
        self._unit(start, first)
        var most = 0.0
        for _ in range(_NORM_STEPS):  # driver-loop: over the steps of the power iteration
            var image = self._image()
            var grown = self._length(image, parts, total)
            if not (grown <= _HUGE):
                raise Error(LU_SINGULAR)  # (a pivot of rounding alone: the solve left float64's range)
            most = max(most, grown)
            if grown == 0.0:
                break
            self._unit(image, grown)
        parts.keep()  # read and written by launches the last wait ended
        total.keep()
        return most


# ---------------------------------------------------------------- the entry


def _operator[DEVICE: Bool](handle: Int) raises -> MutPointer[ShiftOperator[DEVICE], MutUntrackedOrigin]:
    if handle == 0:
        raise Error("RuntimeError: mojolearn.sparse.linalg: no shift-invert operator is open")
    return MutPointer[ShiftOperator[DEVICE], MutUntrackedOrigin](unsafe_from_address=handle)


def _open[DEVICE: Bool](a: MutPointer[Int, MutUntrackedOrigin], q: MutPointer[Int, MutUntrackedOrigin], ff: Int) raises -> Int:
    """A handle's one allocation: the operator outlives this call and is used from another unit through numbers alone, so its
    memory is taken here and given back by SHIFT_CLOSE, which the asker's owner calls (spectral/sparse_shift_solve.mojo
    ShiftHandle). Once an eigsh or eigs call."""
    var f = fn_lent[DType.float64](ff, 2)
    var n = q[unsafe_offset=0]
    var made = ShiftOperator[DEVICE](
        n, SfArray(a[unsafe_offset=0], q[unsafe_offset=1], [n, n]), SfArray(a[unsafe_offset=1], q[unsafe_offset=2], [n, n]),
        SfArray(a[unsafe_offset=2], q[unsafe_offset=3], [n, n]), q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6],
        f[0], f[1])
    var norm = fn_lent[DType.float64](a[unsafe_offset=3], 1)
    norm[0] = made.norm()
    # (nothing below raises: a refusal above ends `made`, and the memory taken here always has an owner)
    var owner = unsafe_alloc[ShiftOperator[DEVICE]](1)
    owner.unsafe_write(made^)
    return Int(owner)


def sparse_shift_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The operator's three operations (decomposition/sparse_shift_words.mojo) on the column DEVICE names."""
    try:
        if operation < 0 or operation >= SHIFT_OPERATION_COUNT or not pp or not result:
            raise Error("RuntimeError: mojolearn.sparse.linalg: unknown shift-invert request " + String(operation))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var answer = 0
        if operation == SHIFT_APPLY:
            if na != 2 or np != 2:
                raise Error("RuntimeError: mojolearn.sparse.linalg: the shift-invert request layout differs")
            _operator[DEVICE](q[unsafe_offset=0])[].apply(a[unsafe_offset=0], a[unsafe_offset=1], q[unsafe_offset=1])
        elif operation == SHIFT_OPEN:
            if na != 4 or np != 7 or nf != 2:
                raise Error("RuntimeError: mojolearn.sparse.linalg: the shift-invert request layout differs")
            answer = _open[DEVICE](a, q, ff)
        else:
            var owner = _operator[DEVICE](q[unsafe_offset=0])
            try:
                st_wait[DEVICE]()  # no launch reads the operator's words
            finally:  # (a wait that fails is a queue that runs nothing more: the words are given back all the same)
                owner.unsafe_deinit_pointee()
                owner.unsafe_free()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = answer
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
