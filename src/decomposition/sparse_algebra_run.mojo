# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PRODUCTS, SUMS, POWERS AND THE EXPONENTIAL OF SPARSE MATRICES (lane w791, 2026-12-23) on the host column or this library's
GPU, over the cells of decomposition/sparse_algebra_cells.mojo. A launch is one GPU thread a row on the linalg functions'
process context, or one split of the rows across the host's cores. A matrix stays on its column from one operation to the
next; the host reads a count a row, once for a sum and twice for a product, to give the rows their places.

  sp_product  A B, a run of rows at a time (the rows' tables together hold at most AL_TABLE words)
  sp_plus     alpha A + beta B
  sp_power    A^p by squaring, as scipy.sparse.linalg.matrix_power
  sp_expm     exp(A) by scipy.sparse.linalg.expm's algorithm: Al-Mohy and Higham 2009 (algorithm 5.1), the Pade degree and
              the scaling from the 1-norms of A's powers, exact for an order below 200, else estimated (Higham and
              Tisseur's block estimator over the products, no power formed for it), the rational approximant by a sparse
              LU, repeated squaring, and for an upper triangular A the diagonals recomputed at every squaring (code
              fragment 2.1). No dense matrix is made: the order is bounded by the answer's entries alone

THE EXPONENTIAL IS MADE OF A^T: every matrix in it is a polynomial in A, the transpose of a CSR matrix' powers are the
powers of its transpose, a column sum of A is a row sum of A^T, and the solve answers X^T. Only the answer is turned.

LIFETIMES. A list a queued copy reads is named after the wait that follows it. No state: a second binary compiling this
file holds nothing."""
from std.math import inf
from checks.numerics import identical_mul64, identical_pow64
from core.d64_words import D64, D64_ONE, dabs, dv, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_algebra_cells import (
    AL_BAND, AL_BOUND, AL_CORNERS, AL_COUNT, AL_FILL, AL_MOVE, AL_NORM, AL_PACK, AL_ROW, AlArgs, al_cell,
)
from decomposition.sparse_lu_order import PERMC_AUTO
from decomposition.sparse_lu_plan import LU_SINGULAR
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST, LuRules
from decomposition.sparse_matrix64 import (
    SpCsr, SpD64, SpI32, sp_fetched, sp_identity, sp_send, sp_sent, sp_tasks, sp_turned, sp_values,
)
from decomposition.sparse_series import turned_there
from decomposition.sparse_sides import words_upper
from decomposition.sparse_square_run import SquareSolver
from decomposition.sparse_work_cells import FD_MOST, SM_SIZES, WkArgs
from decomposition.sparse_work_run import WkFold, WkWords, onenorm_estimate
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

#: places of the tables of the rows multiplied together (12 bytes each: 192 MiB); a row whose own is larger goes alone
comptime AL_TABLE = 1 << 24
comptime _MOST_ENTRIES = 2147483647
#: SciPy's: below this order the 1-norms are exact
comptime _EXACT_BELOW = 200
comptime _OVERFLOW = "ValueError: mojolearn.sparse.linalg.expm: the powers of A overflow float64"


def alk_kernel[CELL: Int](ap: I32Ptr, ai: I32Ptr, av: StPtr, bp: I32Ptr, bi: I32Ptr, bv: StPtr, at: I32Ptr, count: I32Ptr,
                          keys: I32Ptr, sums: StPtr, ci: I32Ptr, cv: StPtr, units: Int64, first: Int64, cols: Int64,
                          alpha: UInt64, beta: UInt64):
    """Unit u of the launch on thread u."""
    var u = _gid()
    if u < Int(units):
        al_cell[CELL](u, AlArgs(Int(first), Int(cols), alpha, beta), ap, ai, av, bp, bi, bv, at, count, keys, sums, ci, cv)


def al_launch[CELL: Int, DEVICE: Bool](units: Int, work: Int, a: AlArgs, ap: I32Ptr, ai: I32Ptr, av: StPtr, bp: I32Ptr,
                                       bi: I32Ptr, bv: StPtr, at: I32Ptr, count: I32Ptr, keys: I32Ptr, sums: StPtr,
                                       ci: I32Ptr, cv: StPtr) raises:
    """The units of CELL, each of about `work` operations."""
    if units <= 0:
        return
    comptime if DEVICE:
        process_ctx[TD_CTX_SLOT]().enqueue_function[alk_kernel[CELL]](
            ap, ai, av, bp, bi, bv, at, count, keys, sums, ci, cv, Int64(units), Int64(a.first), Int64(a.cols), a.alpha,
            a.beta, grid_dim=_grid(units), block_dim=GE_TPB)
    else:
        var total = units * max(work, 1)
        var tasks = sp_tasks(units, total)
        var chunk = host_predict_chunk(units, tasks)

        def task(t: Int) {imm a, imm ap, imm ai, imm av, imm bp, imm bi, imm bv, imm at, imm count, imm keys, imm sums,
                          imm ci, imm cv, imm units, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's rows
                al_cell[CELL](u, a, ap, ai, av, bp, bi, bv, at, count, keys, sums, ci, cv)

        host_parallelize(task, tasks, total)


struct SpMat[DEVICE: Bool](Movable):
    """A CSR matrix on its column, every row's columns ascending."""
    var rows: Int
    var cols: Int
    var entries: Int
    var ptr: StWords[DType.int32, Self.DEVICE]
    var idx: StWords[DType.int32, Self.DEVICE]
    var val: StWords[DType.uint64, Self.DEVICE]

    def __init__(out self, a: SpCsr) raises:
        """`a` on the column. Waits."""
        self.rows = a.rows
        self.cols = a.cols
        self.entries = a.nnz()
        self.ptr = sp_sent[DType.int32, Self.DEVICE](a.ptr.host, a.rows + 1)
        self.idx = sp_sent[DType.int32, Self.DEVICE](a.idx.host, self.entries)
        self.val = sp_values[Self.DEVICE](a)
        st_wait[Self.DEVICE]()

    def __init__(out self, rows: Int, cols: Int, offsets: SpI32, entries: Int) raises:
        """Room for `entries` entries whose rows begin at `offsets`. Waits."""
        self.rows = rows
        self.cols = cols
        self.entries = entries
        self.ptr = sp_sent[DType.int32, Self.DEVICE](offsets.host, rows + 1)
        self.idx = StWords[DType.int32, Self.DEVICE](entries, 0, False)
        self.val = StWords[DType.uint64, Self.DEVICE](entries, 0, False)
        st_wait[Self.DEVICE]()

    def __init__(out self, a: WkWords[Self.DEVICE], n: Int, entries: Int):
        """The n x n matrix of a run on the device: its words, not a copy of them, which no product writes."""
        self.rows = n
        self.cols = n
        self.entries = entries
        self.ptr = StWords[DType.int32, Self.DEVICE](a.ptr.held[0])
        self.idx = StWords[DType.int32, Self.DEVICE](a.idx.held[0])
        self.val = StWords[DType.uint64, Self.DEVICE](a.val.held[0])

    def __init__(out self, rows: Int, cols: Int, entries: Int, var ptr: StWords[DType.int32, Self.DEVICE],
                 var idx: StWords[DType.int32, Self.DEVICE], var val: StWords[DType.uint64, Self.DEVICE]):
        """Of its three arrays."""
        self.rows = rows
        self.cols = cols
        self.entries = entries
        self.ptr = ptr^
        self.idx = idx^
        self.val = val^

    def work(self) -> Int:
        """A row's entries, about."""
        return self.entries // max(self.rows, 1) + 1

    def on_host(mut self) raises -> SpCsr:
        """The matrix on the host. Waits."""
        var made = SpCsr(self.rows, self.cols, self.entries)
        sp_fetched(self.ptr, made.ptr.host, self.rows + 1)
        if self.entries > 0:
            sp_fetched(self.idx, made.idx.host, self.entries)
            sp_fetched(self.val, made.val.host, self.entries)
        st_wait[Self.DEVICE]()
        return made^

    def structure(mut self) raises -> SpCsr:
        """`on_host` for a reader of the structure alone: on a GPU the values stay there (`SpCsr.there`), in this matrix' own words,
        which nothing may write from here on. Waits."""
        comptime if Self.DEVICE:
            var made = SpCsr(self.rows, self.cols, 0)
            sp_fetched(self.ptr, made.ptr.host, self.rows + 1)
            if self.entries > 0:
                var idx = SpI32(self.entries, 0, False)
                sp_fetched(self.idx, idx.host, self.entries)
                st_wait[Self.DEVICE]()
                swap(made.idx, idx)
                made.there.append(self.val.held[0])
            else:
                st_wait[Self.DEVICE]()
            return made^
        else:
            return self.on_host()


def _placed(counts: SpI32, first: Int, rows: Int, mut offsets: SpI32) raises:
    """offsets[first + 1 ..]: where the rows after `first` begin, from their counts (serial by nature)."""
    var at = Int(offsets.host[first])
    for r in range(rows):  # driver-loop: prefix sum over rows
        at += Int(counts.host[r])
        if at > _MOST_ENTRIES:
            raise Error("MemoryError: mojolearn.sparse.linalg: a matrix would have more than 2^31 - 1 entries")
        offsets.host[first + r + 1] = Int32(at)


def sp_product[DEVICE: Bool](a: SpMat[DEVICE], b: SpMat[DEVICE]) raises -> SpMat[DEVICE]:
    """A B without the entries that come to zero. Waits."""
    var rows = a.rows
    var none = StWords[DType.int32, DEVICE](1)
    var word = StWords[DType.uint64, DEVICE](1)
    var n = none.at()
    var d = word.at()
    var count = StWords[DType.int32, DEVICE](rows, 0, False)
    al_launch[AL_BOUND, DEVICE](rows, a.work(), AlArgs(0, b.cols), a.ptr.at(), a.idx.at(), a.val.at(), b.ptr.at(),
                                b.idx.at(), b.val.at(), n, count.at(), n, d, n, d)
    var bound = SpI32(rows)
    sp_fetched(count, bound.host, rows)
    st_wait[DEVICE]()
    # a row's table: a place a column when it may fill half of them, else a power of two at least twice its bound
    var tables = SpI32(rows + 1)
    var largest = 0
    var hoped = 0
    for r in range(rows):  # small-loop(one size a row; the runs of rows are cut from them)
        var room = 0
        if bound.host[r] > Int32(0):
            room = 1
            while room < 2 * Int(bound.host[r]) and room < b.cols:
                room *= 2
            room = min(room, b.cols)
        tables.host[r + 1] = Int32(room)
        largest = max(largest, room)
        hoped += Int(bound.host[r])
    var slots = 0  # the most places a run of rows takes
    var starts = List[Int]()
    starts.append(0)
    var here = 0
    for r in range(rows):
        if here > 0 and here + Int(tables.host[r + 1]) > AL_TABLE:
            starts.append(r)
            here = 0
        here += Int(tables.host[r + 1])
        slots = max(slots, here)
    starts.append(rows)
    var keys = StWords[DType.int32, DEVICE](slots, 0, False)
    var sums = StWords[DType.uint64, DEVICE](slots, 0, False)
    var at = StWords[DType.int32, DEVICE](rows + 1, 0, False)
    var place = StWords[DType.int32, DEVICE](rows, 0, False)
    var idx = StWords[DType.int32, DEVICE](min(hoped, AL_TABLE), 0, False)
    var val = StWords[DType.uint64, DEVICE](min(hoped, AL_TABLE), 0, False)
    var offsets = SpI32(rows + 1)
    var work = 4 * (a.work() * b.work() + largest)
    for run in range(len(starts) - 1):  # driver-loop: over the runs of rows
        var first = starts[run]
        var here_rows = starts[run + 1] - first
        var offset = SpI32(here_rows + 1)  # the tables of the run's rows
        for r in range(here_rows):
            offset.host[r + 1] = offset.host[r] + tables.host[first + r + 1]
        sp_send(at, offset.host, here_rows + 1)
        al_launch[AL_ROW, DEVICE](here_rows, work, AlArgs(first, b.cols), a.ptr.at(), a.idx.at(), a.val.at(), b.ptr.at(),
                                  b.idx.at(), b.val.at(), at.at(), count.at(), keys.at(), sums.at(), n, d)
        var counts = SpI32(here_rows)
        sp_fetched(count, counts.host, here_rows)
        st_wait[DEVICE]()
        offset.keep()  # read by the upload the wait ended
        _placed(counts, first, here_rows, offsets)
        var held = Int(offsets.host[first])
        var needed = Int(offsets.host[starts[run + 1]])
        if needed > idx.count:
            var most = min(max(needed, idx.count + idx.count // 2), _MOST_ENTRIES)
            var more_idx = StWords[DType.int32, DEVICE](most, 0, False)
            var more_val = StWords[DType.uint64, DEVICE](most, 0, False)
            al_launch[AL_MOVE, DEVICE](held, 1, AlArgs(), n, idx.at(), val.at(), n, n, d, n, n, n, d, more_idx.at(),
                                       more_val.at())
            st_wait[DEVICE]()
            swap(idx, more_idx)
            swap(val, more_val)
        var to = SpI32(here_rows)
        for r in range(here_rows):  # small-loop(one offset a row)
            to.host[r] = offsets.host[first + r]
        sp_send(place, to.host, here_rows)
        al_launch[AL_PACK, DEVICE](here_rows, (needed - held) // here_rows + 1, AlArgs(first, b.cols), n, n, d, place.at(), n,
                                   d, at.at(), count.at(), keys.at(), sums.at(), idx.at(), val.at())
        st_wait[DEVICE]()
        to.keep()  # read by the upload the wait ended
    var made = SpMat[DEVICE](rows, b.cols, offsets, 0)
    made.entries = Int(offsets.host[rows])
    swap(made.idx, idx)
    swap(made.val, val)
    none.keep()  # read by launches the waits ended
    word.keep()
    return made^


def sp_plus[DEVICE: Bool](alpha: Float64, a: SpMat[DEVICE], beta: Float64, b: SpMat[DEVICE]) raises -> SpMat[DEVICE]:
    """alpha A + beta B without the entries that come to zero. Waits."""
    var rows = a.rows
    var none = StWords[DType.int32, DEVICE](1)
    var word = StWords[DType.uint64, DEVICE](1)
    var n = none.at()
    var d = word.at()
    var args = AlArgs(0, a.cols, dw(alpha), dw(beta))
    var work = 2 * (a.work() + b.work())
    var count = StWords[DType.int32, DEVICE](rows, 0, False)
    al_launch[AL_COUNT, DEVICE](rows, work, args, a.ptr.at(), a.idx.at(), a.val.at(), b.ptr.at(), b.idx.at(), b.val.at(), n,
                                count.at(), n, d, n, d)
    var counts = SpI32(rows)
    sp_fetched(count, counts.host, rows)
    st_wait[DEVICE]()
    var offsets = SpI32(rows + 1)
    _placed(counts, 0, rows, offsets)
    var made = SpMat[DEVICE](rows, a.cols, offsets, Int(offsets.host[rows]))
    al_launch[AL_FILL, DEVICE](rows, work, args, a.ptr.at(), a.idx.at(), a.val.at(), b.ptr.at(), b.idx.at(), b.val.at(),
                               made.ptr.at(), n, n, d, made.idx.at(), made.val.at())
    st_wait[DEVICE]()
    none.keep()  # read by launches the wait ended
    word.keep()
    count.keep()
    return made^


def sp_power[DEVICE: Bool](a: SpCsr, power: Int, mut ran: Int) raises -> SpCsr:
    """A^power, power >= 0: for 2 h and 2 h + 1 the square of A^h, then A (A^h A^h) as SciPy multiplies it, A A^h A^h."""
    ran = LU_RAN_DEVICE if DEVICE else LU_RAN_HOST
    if power == 0:
        return sp_identity(a.rows)
    var made = sp_power_of[DEVICE](SpMat[DEVICE](a), SpMat[DEVICE](a), power)
    return made.on_host()


def sp_power_of[DEVICE: Bool](base: SpMat[DEVICE], var made: SpMat[DEVICE], power: Int) raises -> SpMat[DEVICE]:
    """A^power, power >= 1, for A given twice, `base` and `made`, on its column, where the answer is. Waits."""
    var bit = 1
    while 2 * bit <= power:  # small-loop(the power's bits)
        bit *= 2
    bit //= 2
    while bit > 0:  # driver-loop: over the power's bits, the second highest first
        if power & bit != 0:
            var more = sp_product[DEVICE](base, made)
            var square = sp_product[DEVICE](more, made)
            swap(made, square)
        else:
            var square = sp_product[DEVICE](made, made)
            swap(made, square)
        bit //= 2
    return made^


# ---------------------------------------------------------------- the exponential


struct _Powers[DEVICE: Bool](Movable):
    """T = A^T and its even powers, each made when it is first asked for, with SciPy's d_k = norm(A^k, 1)^(1 / k)."""
    var n: Int
    var exact: Bool
    var base: SpMat[Self.DEVICE]
    var even: List[SpMat[Self.DEVICE]]  # T^2, T^4, .. T^10
    var words: WkWords[Self.DEVICE]     # T again, with the room of the folds
    var fold: WkFold[Self.DEVICE]
    var line: StWords[DType.uint64, Self.DEVICE]
    var tight: List[Float64]            # d_4 .. d_10 from the powers themselves (below 0: not made)
    var loose: List[Float64]            # the same estimated
    var second: SpCsr                   # A^2 and T^2 for the estimates (on a GPU their structure, the values there)
    var second_turned: SpCsr

    def __init__(out self, turned: SpCsr) raises:
        self.n = turned.rows
        self.exact = turned.rows < _EXACT_BELOW
        self.base = SpMat[Self.DEVICE](turned)
        self.even = List[SpMat[Self.DEVICE]]()
        self.words = WkWords[Self.DEVICE](turned)
        self.fold = WkFold[Self.DEVICE](turned.rows)
        self.line = StWords[DType.uint64, Self.DEVICE](turned.rows, 0, False)
        self.tight = List[Float64](length=4, fill=-1.0)
        self.loose = List[Float64](length=4, fill=-1.0)
        self.second = SpCsr(1, 1, 0)
        self.second_turned = SpCsr(1, 1, 0)
        st_wait[Self.DEVICE]()  # (the caller names T after this)

    def need(mut self, k: Int) raises:
        """T^2 .. T^(2 k)."""
        while len(self.even) < k:  # driver-loop: over the powers not made yet
            var held = len(self.even)
            if held == 0:
                var made = sp_product[Self.DEVICE](self.base, self.base)
                self.even.append(made^)
            elif held == 4:  # (T^4 T^6, as SciPy; the others are one more T^2)
                var made = sp_product[Self.DEVICE](self.even[1], self.even[2])
                self.even.append(made^)
            else:
                var made = sp_product[Self.DEVICE](self.even[held - 1], self.even[0])
                self.even.append(made^)

    def norm(mut self, which: Int) raises -> Float64:
        """The 1-norm of A (which 0) or of A^(2 which): the largest row sum of the transpose."""
        var none = self.words.no_place.at()
        var word = self.words.no_word.at()
        if which == 0:
            al_launch[AL_NORM, Self.DEVICE](self.n, self.base.work(), AlArgs(), self.base.ptr.at(), self.base.idx.at(),
                                            self.base.val.at(), none, none, word, none, none, none, self.line.at(), none,
                                            word)
        else:
            self.need(which)
            al_launch[AL_NORM, Self.DEVICE](self.n, self.even[which - 1].work(), AlArgs(), self.even[which - 1].ptr.at(),
                                            self.even[which - 1].idx.at(), self.even[which - 1].val.at(), none, none, word,
                                            none, none, none, self.line.at(), none, word)
        return dv(self.fold.fold[FD_MOST](self.words, self.line.at(), self.n))

    def d_tight(mut self, k: Int) raises -> Float64:
        """d_2k from the power itself, k 2 .. 5."""
        if self.tight[k - 2] < 0.0:
            self.tight[k - 2] = identical_pow64(self.norm(k), 1.0 / Float64(2 * k))
        return self.tight[k - 2]

    def d_loose(mut self, k: Int) raises -> Float64:
        """d_2k from the power when it is there or the order is small, else from an estimate over k products of A^2."""
        if self.exact or self.tight[k - 2] >= 0.0:
            return self.d_tight(k)
        if self.loose[k - 2] < 0.0:
            if self.second.rows != self.n:
                self.need(1)
                self.second_turned = self.even[0].structure()
                self.second = turned_there[Self.DEVICE](self.second_turned)
            var found = onenorm_estimate[Self.DEVICE](self.second, self.second_turned, 2, 5, k)
            self.loose[k - 2] = identical_pow64(found.estimate, 1.0 / Float64(2 * k))
        return self.loose[k - 2]

    def ell(mut self, scale: Float64, m: Int) raises -> Int:
        """How many more halvings the backward error of degree m asks of scale A (SciPy's _ell; the function of that name
        in the paper), from the 1-norm of |scale A|^(2 m + 1)."""
        var ones = SpD64(self.n)
        for r in range(self.n):  # small-loop(one word a row)
            ones.host[r] = D64_ONE
        var factor = SpD64(1)
        factor.host[0] = dw(scale)
        var x = sp_sent[DType.uint64, Self.DEVICE](ones.host, self.n)
        var y = StWords[DType.uint64, Self.DEVICE](self.n, 0, False)
        var w = sp_sent[DType.uint64, Self.DEVICE](factor.host, 1)
        for _ in range(2 * m + 1):  # driver-loop: over the factors of the power
            self.words.words[SM_SIZES](self.n, self.base.work(), WkArgs(), x.at(), y.at(), w.at())
            swap(x, y)
        var most = dv(self.fold.fold[FD_MOST](self.words, x.at(), self.n))
        ones.keep()  # read by the uploads the wait ended
        factor.keep()
        w.keep()
        y.keep()
        if most == 0.0:
            return 0
        # abs(c_{2 m + 1}) of the backward error's series, inverted
        var inverse = 113250775606021113483283660800000000.0
        if m == 3:
            inverse = 100800.0
        elif m == 5:
            inverse = 10059033600.0
        elif m == 7:
            inverse = 4487938430976000.0
        elif m == 9:
            inverse = 5914384781877411840000.0
        var alpha = most / identical_mul64(identical_mul64(self.norm(0), scale), inverse)
        # the least v >= 0 with alpha 2^53 <= 2^(2 m v)
        var over = identical_mul64(alpha, 9007199254740992.0)
        if not (over < inf[DType.float64]()):
            raise Error(_OVERFLOW)
        var step = 1.0
        for _ in range(2 * m):  # small-loop(a power of two)
            step *= 2.0
        var v = 0
        var reach = 1.0
        while over > reach:  # small-loop(at most 1100 / 2 m halvings)
            reach *= step
            v += 1
        return v

    def polynomial(mut self, c: List[Float64]) raises -> SpMat[Self.DEVICE]:
        """c[0] I + c[1] T^2 + c[2] T^4 + .., the highest power first, as SciPy adds them."""
        var top = len(c) - 1
        self.need(top)
        var one = SpMat[Self.DEVICE](sp_identity(self.n))
        if top == 1:
            return sp_plus[Self.DEVICE](c[1], self.even[0], c[0], one)
        var sum = sp_plus[Self.DEVICE](c[top], self.even[top - 1], c[top - 1], self.even[top - 2])
        for back in range(2, top):  # driver-loop: over the powers
            var more = sp_plus[Self.DEVICE](1.0, sum, c[top - back], self.even[top - back - 1])
            swap(sum, more)
        return sp_plus[Self.DEVICE](1.0, sum, c[0], one)


def _halved(x: Float64, times: Int) -> Float64:
    """x 2^-times."""
    var made = x
    for _ in range(times):  # small-loop(the halvings: a thousand at most)
        made *= 0.5
    return made


def _approximant[DEVICE: Bool](u: SpMat[DEVICE], v: SpMat[DEVICE]) raises -> SpMat[DEVICE]:
    """X^T of (V - U) X = V + U, U^T and V^T given."""
    var p = sp_plus[DEVICE](1.0, u, 1.0, v)
    var q = sp_plus[DEVICE](-1.0, u, 1.0, v)
    var q_turned = q.structure()
    var whole = turned_there[DEVICE](q_turned)
    comptime if DEVICE:
        q_turned = sp_turned(whole)  # (the same structure, with the places of `whole`'s values that the factorization reads)
    var lu = SquareSolver[DEVICE](whole, q_turned, LuRules(PERMC_AUTO))
    if lu.singular:
        raise Error(LU_SINGULAR)
    return SpMat[DEVICE](lu.solve_turned(p.structure()))


def _corners[DEVICE: Bool](mut x: SpMat[DEVICE], band: StWords[DType.uint64, DEVICE], scale: Float64) raises:
    """The diagonal of X^T, X = exp(scale A) with A upper triangular, and the entries before it, from A's own."""
    var none = StWords[DType.int32, DEVICE](1)
    var word = StWords[DType.uint64, DEVICE](1)
    var n = none.at()
    var d = word.at()
    al_launch[AL_CORNERS, DEVICE](x.rows, 64, AlArgs(0, x.cols, dw(scale)), x.ptr.at(), x.idx.at(), d, n, n, d, n, n, n,
                                  band.at(), n, x.val.at())
    st_wait[DEVICE]()
    none.keep()  # read by the launch the wait ended
    word.keep()


def _upper(a: SpCsr) -> Bool:
    """A holds no nonzero below its diagonal."""
    for r in range(a.rows):  # small-loop(it stops at the first row with one)
        for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
            if Int(a.idx.host[e]) >= r:
                break
            if dabs(a.val.host[e]) != D64(0):
                return False
    return True


def sp_expm[DEVICE: Bool](a: SpCsr, mut ran: Int) raises -> SpCsr:
    """exp(A) of the square A of order at least 1, without its zeros (module note)."""
    var made = sp_expm_turned[DEVICE](sp_turned(a), _upper(a), ran)
    return sp_turned(made.on_host())


def sp_expm_there[DEVICE: Bool](a: SpCsr, mut ran: Int) raises -> SpMat[DEVICE]:
    """`sp_expm` of a matrix whose values lie on the device (`SpCsr.there`), where the answer's stay: the host orders the entries of
    the answer's transpose by their places alone."""
    var words = WkWords[DEVICE](a)
    var upper = words_upper(words.ptr.at(), words.idx.at(), words.val.at(), a.rows)
    words.ptr.keep()  # read by the launch the wait ended
    var made = sp_expm_turned[DEVICE](turned_there[DEVICE](a), upper, ran)
    return SpMat[DEVICE](turned_there[DEVICE](made.structure()))


def sp_expm_turned[DEVICE: Bool](turned: SpCsr, upper: Bool, mut ran: Int) raises -> SpMat[DEVICE]:
    """The transpose of exp(A), on the run's column, A given as its transpose; `upper`: A has no nonzero below its diagonal."""
    ran = LU_RAN_DEVICE if DEVICE else LU_RAN_HOST
    var n = turned.rows
    var t = _Powers[DEVICE](turned)
    var none = StWords[DType.int32, DEVICE](1)
    var word = StWords[DType.uint64, DEVICE](1)
    var band = StWords[DType.uint64, DEVICE](2 * n if upper else 1, 0, False)
    if upper:
        al_launch[AL_BAND, DEVICE](n, t.base.work(), AlArgs(), t.base.ptr.at(), t.base.idx.at(), t.base.val.at(), none.at(),
                                   none.at(), word.at(), none.at(), none.at(), none.at(), band.at(), none.at(), word.at())
        st_wait[DEVICE]()
        none.keep()  # read by the launch the wait ended
        word.keep()
    turned.val.keep()
    if n == 1:
        var one = SpMat[DEVICE](sp_identity(1))
        _corners[DEVICE](one, band, 1.0)
        return one^
    # degrees 3 to 9, unscaled: the coefficients of the even part b_0, b_2, .. and of the odd one b_1, b_3, ..
    var even = List[Float64]()
    var odd = List[Float64]()
    if max(t.d_loose(2), t.d_loose(3)) < 1.495585217958292e-2 and t.ell(1.0, 3) == 0:
        even = [120.0, 12.0]
        odd = [60.0, 1.0]
    elif max(t.d_tight(2), t.d_loose(3)) < 2.539398330063230e-1 and t.ell(1.0, 5) == 0:
        even = [30240.0, 3360.0, 30.0]
        odd = [15120.0, 420.0, 1.0]
    var eta_3 = 0.0
    if len(even) == 0:
        eta_3 = max(t.d_tight(3), t.d_loose(4))
        if eta_3 < 9.504178996162932e-1 and t.ell(1.0, 7) == 0:
            even = [17297280.0, 1995840.0, 25200.0, 56.0]
            odd = [8648640.0, 277200.0, 1512.0, 1.0]
        elif eta_3 < 2.097847961257068 and t.ell(1.0, 9) == 0:
            even = [17643225600.0, 2075673600.0, 30270240.0, 110880.0, 90.0]
            odd = [8821612800.0, 302702400.0, 2162160.0, 3960.0, 1.0]
    if len(even) > 0:
        var inner = t.polynomial(odd)
        var u = sp_product[DEVICE](t.base, inner)
        var v = t.polynomial(even)
        return _approximant[DEVICE](u, v)
    # degree 13 of 2^-s A: the least s with 2^-s eta_5 at most theta_13, and what the backward error asks beside
    var eta_5 = min(eta_3, max(t.d_loose(4), t.d_loose(5)))
    if not (eta_5 < inf[DType.float64]()):
        raise Error(_OVERFLOW)
    var s = 0
    var scaled = eta_5
    while scaled > 4.25:  # small-loop(the halvings)
        scaled *= 0.5
        s += 1
    s += t.ell(_halved(1.0, s), 13)
    var two = 2 * s
    var four = 4 * s
    var six = 6 * s
    t.need(3)
    # (a power's scale goes into its coefficient: a power of two moves no digit)
    var w = sp_plus[DEVICE](_halved(1.0, six), t.even[2], _halved(16380.0, four), t.even[1])
    var w_odd = sp_plus[DEVICE](1.0, w, _halved(40840800.0, two), t.even[0])
    var z = sp_plus[DEVICE](_halved(182.0, six), t.even[2], _halved(960960.0, four), t.even[1])
    var z_even = sp_plus[DEVICE](1.0, z, _halved(1323241920.0, two), t.even[0])
    var u_high = sp_product[DEVICE](t.even[2], w_odd)
    var v_high = sp_product[DEVICE](t.even[2], z_even)
    var odd_low: List[Float64] = [32382376266240000.0, _halved(1187353796428800.0, two), _halved(10559470521600.0, four),
                                  _halved(33522128640.0, six)]
    var even_low: List[Float64] = [64764752532480000.0, _halved(7771770303897600.0, two), _halved(129060195264000.0, four),
                                   _halved(670442572800.0, six)]
    var low = t.polynomial(odd_low)
    var inner = sp_plus[DEVICE](_halved(1.0, six), u_high, 1.0, low)
    var low_even = t.polynomial(even_low)
    var v = sp_plus[DEVICE](_halved(1.0, six), v_high, 1.0, low_even)
    var whole = sp_product[DEVICE](t.base, inner)
    var u = sp_plus[DEVICE](_halved(1.0, s), whole, 0.0, t.base)
    var x = _approximant[DEVICE](u, v)
    if upper:
        _corners[DEVICE](x, band, _halved(1.0, s))
    for back in range(s):  # driver-loop: over the squarings
        var square = sp_product[DEVICE](x, x)
        swap(x, square)
        if upper:
            _corners[DEVICE](x, band, _halved(1.0, s - 1 - back))
    return x^
