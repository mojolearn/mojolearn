# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUNS OF sparse.linalg's TRIANGULAR SOLVES, NORMS, 1-NORM ESTIMATE AND EXPONENTIAL ACTION (lane w786, 2026-12-23) on
the host column or this library's GPU, over the cells of decomposition/sparse_work_cells.mojo. A launch is one GPU thread
a unit on the linalg functions' process context, or one split of its units across the host's cores.

  tri_solve         a block of right sides through one triangle, by the levels of its rows (`TriPlan`: kept for more blocks)
  line_norms        one norm a row of the matrix
  WkFold            a list folded to one number, read by the host (the end of a norm; a stopping test)
  onenorm_estimate  algorithm 2.4 of Higham and Tisseur (2000)
  expm_action       algorithm 3.2 of Al-Mohy and Higham (2011): exp(t A) B by a truncated Taylor series

HOST READS: a fold's one number, an estimator's few integers, once an iteration, each for the test that ends it; and where
each level of a triangle begins, which is the driver's list of launches.

THE LEVELS OF A TRIANGLE ARE RIGHT (lane w798's reading). Row r of a lower triangle reads the solved words of the rows j
< r it holds an entry of, stored zeros among them; its level is one more than the largest of theirs, 0 with none (an
upper triangle the same from the last row, with j > r). So every row a row reads is in an earlier level: the rows of
one level read none of each other and are one launch; the levels in order are a valid order of the substitution. The
diagonal entry is no dependency: it divides at the end, and with `unit` it is not read at all, whatever it holds. A
bidiagonal triangle is the worst case, n levels of one row: narrow levels are walked in order by one unit a right side
(TR_CHAIN), so a chain costs one launch a TR_WALK entries and not one a row. A row's steps are in one order,
a lower row's columns ascending and an upper row's descending (decomposition/sparse_work_cells.mojo `_solve_row`),
whichever way its level is run, so both ways and every column of the library make the same words.

LIFETIMES. A list a queued copy reads is named after the wait that follows it. No state: a second binary compiling this
file holds nothing."""
from std.math import ceil, inf
from checks.numerics import identical_exp64, identical_mul64
from core.d64_words import D64, D64_ONE, D64_ZERO, dgt, dto_int, dv, dw
from core.device_sort64 import device_sort_ids64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.operator_times import OperatorTimes
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_send, sp_sent, sp_tasks, sp_values
from decomposition.sparse_work_cells import (
    FD_LEAST, FD_MOST, FD_SUM, LN_ABOVE, LN_BELOW, LN_COUNT, LN_DIAGONAL, LN_LEAST, LN_MOST, LN_POWER_ROOT, LN_POWERS,
    LN_ROOT, LN_SHIFTED, LN_SQUARES, LN_SUM,
    OE_AGREE, OE_AGREED, OE_BEST, OE_BEST_OF, OE_COLUMN, OE_DRAW, OE_PART, OE_SIGN, OE_START, OE_TAKE, OE_UNIT,
    OE_WIDEST, PT_PUT, PT_TAKE, SM_ADD, SM_MUL, SM_ROW, SM_STEP, TR_CHAIN, TR_LEVEL, TR_OPENING, TR_ROW, WK_COPY, WK_RUN, WkArgs, wk_cell,
)
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from operators.measure import operator_dense_device, operator_dense_host
from operators.words import OperatorView
from x_decomp.cells import I32Ptr

#: a level of fewer rows is walked by one unit a right side: a launch costs more than its rows
comptime TR_WIDE = 64
#: entries of the rows one launch walks, at most: it stays short of a display GPU's time limit
comptime TR_WALK = 1 << 18
#: steps of the exponential's scaling past which the call is refused (each is up to 55 products)
comptime EXPM_STEPS = 1 << 31


def wkk_kernel[CELL: Int](ptr: I32Ptr, idx: I32Ptr, list: I32Ptr, mark: I32Ptr, val: StPtr, p: StPtr, q: StPtr, w: StPtr,
                          units: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, width: Int64):
    """Unit u of the launch on thread u."""
    var u = _gid()
    if u < Int(units):
        wk_cell[CELL](u, WkArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(width)), ptr, idx, list, mark, val, p, q, w)


struct WkWords[DEVICE: Bool](Movable):
    """The matrix of a run on its column, two words no launch reads for a cell's absent operands, and where the run's
    launches were made."""
    var ptr: StWords[DType.int32, Self.DEVICE]
    var idx: StWords[DType.int32, Self.DEVICE]
    var val: StWords[DType.uint64, Self.DEVICE]
    var no_place: StWords[DType.int32, Self.DEVICE]
    var no_word: StWords[DType.uint64, Self.DEVICE]
    var ran: Int
    #: one where the run's matrix is a linear operator (lane w1188): `times` asks it, and the words above hold no entry
    var acting: List[OperatorTimes[Self.DEVICE]]

    def __init__(out self, a: SpCsr) raises:
        """`a` uploaded, or its structure alone where its values are on the device; the caller names it after the next wait."""
        self.acting = List[OperatorTimes[Self.DEVICE]]()
        self.ptr = sp_sent[DType.int32, Self.DEVICE](a.ptr.host, a.rows + 1)
        self.idx = sp_sent[DType.int32, Self.DEVICE](a.idx.host, a.nnz())
        self.val = sp_values[Self.DEVICE](a)
        self.no_place = StWords[DType.int32, Self.DEVICE](1)
        self.no_word = StWords[DType.uint64, Self.DEVICE](1)
        self.ran = LU_RAN_DEVICE if Self.DEVICE else LU_RAN_HOST

    def __init__(out self, var ptr: StWords[DType.int32, Self.DEVICE], var idx: StWords[DType.int32, Self.DEVICE],
                 var val: StWords[DType.uint64, Self.DEVICE]) raises:
        """A matrix whose words are on the column already."""
        self.acting = List[OperatorTimes[Self.DEVICE]]()
        self.ptr = ptr^
        self.idx = idx^
        self.val = val^
        self.no_place = StWords[DType.int32, Self.DEVICE](1)
        self.no_word = StWords[DType.uint64, Self.DEVICE](1)
        self.ran = LU_RAN_DEVICE if Self.DEVICE else LU_RAN_HOST

    def launch[CELL: Int](mut self, units: Int, work: Int, a: WkArgs, list: I32Ptr, mark: I32Ptr, p: StPtr, q: StPtr,
                          w: StPtr, answer: I32Ptr) raises:
        """The units of CELL, each of about `work` operations. `answer`: what a cell sees as the columns `idx` when it
        reads no matrix."""
        if units <= 0:
            return
        var ptr = self.ptr.at()
        var idx = answer
        comptime if CELL != OE_BEST_OF:
            idx = self.idx.at()
        var val = self.val.at()
        comptime if Self.DEVICE:
            process_ctx[TD_CTX_SLOT]().enqueue_function[wkk_kernel[CELL]](
                ptr, idx, list, mark, val, p, q, w, Int64(units), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3),
                Int64(a.width), grid_dim=_grid(units), block_dim=GE_TPB)
            self.ran = LU_RAN_DEVICE
        else:
            var total = units * max(work, 1)
            var tasks = sp_tasks(units, total)
            var chunk = host_predict_chunk(units, tasks)

            def task(k: Int) {imm a, imm ptr, imm idx, imm list, imm mark, imm val, imm p, imm q, imm w, imm units,
                              imm chunk}:
                for u in range(k * chunk, min((k + 1) * chunk, units)):  # parallel: this task's units
                    wk_cell[CELL](u, a, ptr, idx, list, mark, val, p, q, w)

            host_parallelize(task, tasks, total)
            self.ran = LU_RAN_HOST

    def words[CELL: Int](mut self, units: Int, work: Int, a: WkArgs, p: StPtr, q: StPtr, w: StPtr) raises:
        """A cell of words alone."""
        var none = self.no_place.at()
        self.launch[CELL](units, work, a, none, none, p, q, w, none)

    def times(mut self, units: Int, work: Int, width: Int, p: StPtr, q: StPtr, w: StPtr) raises:
        """q = w[0] (A p - w[1] p) of blocks of `width` columns: one launch over the matrix' rows, or a linear operator's
        product (decomposition/operator_times.mojo). A matrix pays one test of a length beside its launch."""
        if len(self.acting) == 0:
            self.words[SM_MUL](units, work, WkArgs(width=width), p, q, w)
        else:
            self.acting[0].times(p, q, w)


# ---------------------------------------------------------------- triangles


def tri_solve[DEVICE: Bool](a: SpCsr, lower: Bool, unit: Bool, mut y: StWords[DType.uint64, DEVICE],
                            width: Int) raises -> Int:
    """The `width` right sides y (n rows) become the solutions of the triangle of A below (`lower`) or above its
    diagonal; its other entries are not read, nor with `unit` the diagonal. Where it ran. Waits."""
    var plan = TriPlan[DEVICE](a, lower, unit)
    plan.solve(y, width)
    st_wait[DEVICE]()
    return plan.run.ran  # (its words were read by the launches the wait ended)


struct TriPlan[DEVICE: Bool](Movable):
    """One triangle kept for block after block of right sides: its words on the run's column and its rows by level, once.
    The rows' levels are whole numbers that the triangle's structure fixes; each column finds them its own way
    (`_levels_device`, `_levels_host`: a pass over the entries), and both make the same lists."""
    var run: WkWords[Self.DEVICE]
    var list: StWords[DType.int32, Self.DEVICE]
    var level_at: List[Int]
    var entries: List[Int]  # a level's entries, about: what the work of a launch is reckoned by
    var lower: Bool
    var unit: Bool

    def __init__(out self, a: SpCsr, lower: Bool, unit: Bool) raises:
        """The triangle of A below (`lower`) or above its diagonal (`tri_solve`). Waits."""
        var run = WkWords[Self.DEVICE](a)
        var level_at = List[Int]()
        var entries = List[Int]()
        var list: StWords[DType.int32, Self.DEVICE]
        comptime if Self.DEVICE:
            list = _levels_device[Self.DEVICE](run, a.rows, a.nnz(), lower, level_at, entries)
        else:
            list = _levels_host[Self.DEVICE](a, lower, level_at, entries)
        a.val.keep()  # read by the upload the levels' wait ended
        self.run = run^
        self.list = list^
        self.level_at = level_at^
        self.entries = entries^
        self.lower = lower
        self.unit = unit

    def solve(mut self, mut y: StWords[DType.uint64, Self.DEVICE], width: Int) raises:
        """The `width` right sides y become the solutions. Enqueued: the caller names the plan after the next wait."""
        _tri_rounds[Self.DEVICE](self.run, self.list, self.level_at, self.entries, self.lower, self.unit, y, width)


def tri_solve_there[DEVICE: Bool](mut run: WkWords[DEVICE], n: Int, nnz: Int, lower: Bool, unit: Bool,
                                  mut y: StWords[DType.uint64, DEVICE], width: Int) raises -> Int:
    """`tri_solve` with a matrix of n rows and `nnz` entries whose words are on the device already."""
    var level_at = List[Int]()
    var entries = List[Int]()
    var list = _levels_device[DEVICE](run, n, nnz, lower, level_at, entries)
    _tri_rounds[DEVICE](run, list, level_at, entries, lower, unit, y, width)
    st_wait[DEVICE]()
    list.keep()  # read by the launches the wait ended
    return run.ran


def _tri_rounds[DEVICE: Bool](mut run: WkWords[DEVICE], list: StWords[DType.int32, DEVICE], level_at: List[Int],
                              entries: List[Int], lower: Bool, unit: Bool, mut y: StWords[DType.uint64, DEVICE],
                              width: Int) raises:
    """The launches of `tri_solve` over its levels, enqueued."""
    var levels = len(entries)
    var none = run.no_place.at()
    var rest = run.no_word.at()
    var down = 1 if lower else 0
    var ones = 1 if unit else 0
    var l = 0
    while l < levels:  # driver-loop: over the levels, a run of narrow ones at a time
        var first = level_at[l]
        if level_at[l + 1] - first >= TR_WIDE:
            var rows = level_at[l + 1] - first
            run.launch[TR_ROW](rows * width, entries[l] // rows + 1, WkArgs(first, 0, down, ones, width), list.at(), none,
                               y.at(), rest, rest, none)
            l += 1
            continue
        var walked = 0
        while l < levels and level_at[l + 1] - level_at[l] < TR_WIDE and (walked == 0 or walked < TR_WALK):
            walked += entries[l] + 1
            l += 1
        run.launch[TR_CHAIN](width, walked, WkArgs(first, level_at[l], down, ones, width), list.at(), none, y.at(), rest,
                             rest, none)


def _levels_device[DEVICE: Bool](mut run: WkWords[DEVICE], n: Int, nnz: Int, lower: Bool, mut level_at: List[Int],
                                 mut entries: List[Int]) raises -> StWords[DType.int32, DEVICE]:
    """The rows by level, each level's ascending, on the GPU: rounds of TR_LEVEL until every row has its level, a sort of
    the rows by it, and where each level begins (level_at, the driver's list of launches). Waits."""
    var none = run.no_place.at()
    var rest = run.no_word.at()
    var level = StWords[DType.uint64, DEVICE](n)
    var marks = StWords[DType.int32, DEVICE](2 * n)
    var folder = WkFold[DEVICE](n)
    var down = 1 if lower else 0
    var round = 0
    var several = 1
    var least = D64_ZERO
    while least == D64_ZERO:  # driver-loop: over the looks at the levels, twice as many rounds before each
        for _ in range(several):  # driver-loop: over the rounds, no more of them than levels
            round += 1
            run.launch[TR_LEVEL](n, nnz // max(n, 1) + 1, WkArgs(n, round, down), marks.at(), none, level.at(), rest,
                                 rest, none)
        several = min(2 * several, 64)
        least = folder.fold[FD_LEAST](run, level.at(), n)
    var levels = dto_int(folder.fold[FD_MOST](run, level.at(), n))
    var order = StWords[DType.int32, DEVICE](n, 0, False)
    comptime if DEVICE:
        var ids = order.held[0].create_sub_buffer[DType.uint32](0, n)
        device_sort_ids64(process_ctx[TD_CTX_SLOT](), level.held[0], n, ids)
        _ = ids^  # (read by the sort's launches, which it waits for)
    var opening = StWords[DType.int32, DEVICE](levels + 1, 0, False)
    run.launch[TR_OPENING](levels + 1, 32, WkArgs(n), order.at(), opening.at(), level.at(), rest, rest, none)
    var begins = List[Int32](length=levels + 1, fill=Int32(0))
    sp_fetched(opening, begins, levels + 1)
    st_wait[DEVICE]()
    level.keep()  # read by launches the wait ended
    marks.keep()
    opening.keep()
    var each = nnz // max(n, 1) + 1
    for l in range(levels):  # driver-loop: over the levels
        level_at.append(Int(begins[l]))
        entries.append((Int(begins[l + 1]) - Int(begins[l])) * each)
    level_at.append(n)
    return order^


def _levels_host[DEVICE: Bool](a: SpCsr, lower: Bool, mut level_at: List[Int], mut entries: List[Int]) raises -> StWords[
    DType.int32, DEVICE
]:
    """The same lists on the CPU column: one pass over the entries, each row after the rows it reads."""
    var n = a.rows
    var level = List[Int](length=n, fill=0)
    var levels = 0
    for k in range(n):  # driver-loop: over the triangle's structure (a row's level follows those of the rows it reads)
        var r = k if lower else n - 1 - k
        var above = 0
        for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
            var j = Int(a.idx.host[e])
            if j != r and (j < r) == lower:
                above = max(above, level[j] + 1)
        level[r] = above
        levels = max(levels, above + 1)
    level_at = List[Int](length=levels + 1, fill=0)
    entries = List[Int](length=levels, fill=0)
    for r in range(n):
        level_at[level[r] + 1] += 1
        entries[level[r]] += Int(a.ptr.host[r + 1] - a.ptr.host[r])
    for l in range(levels):
        level_at[l + 1] += level_at[l]
    var order = SpI32(n)
    var taken = level_at.copy()
    for r in range(n):
        order.host[taken[level[r]]] = Int32(r)
        taken[level[r]] += 1
    return sp_sent[DType.int32, DEVICE](order.host, n)  # (the host's words: a copy, made here)


def permuted[PUT: Bool, DEVICE: Bool](mut run: WkWords[DEVICE], places: SpI32, mut src: StWords[DType.uint64, DEVICE],
                                      width: Int) raises -> StWords[DType.uint64, DEVICE]:
    """The rows of a block: row k of src to row places[k] (PUT), or row places[k] of src to row k. Waits."""
    var n = places.count
    var made = StWords[DType.uint64, DEVICE](src.count, 0, False)
    var list = sp_sent[DType.int32, DEVICE](places.host, n)
    var none = run.no_place.at()
    var rest = run.no_word.at()
    comptime CELL = PT_PUT if PUT else PT_TAKE
    run.launch[CELL](n * width, 1, WkArgs(width=width), list.at(), none, src.at(), made.at(), rest, none)
    st_wait[DEVICE]()
    places.keep()  # read by the upload the wait ended
    list.keep()
    return made^


# ---------------------------------------------------------------- folds and norms


struct WkFold[DEVICE: Bool](Movable):
    """The room to fold a list of at most `most` words, made once and used by every fold of a run."""
    var parts: StWords[DType.uint64, Self.DEVICE]
    var answer: StWords[DType.uint64, Self.DEVICE]
    var word: SpD64

    def __init__(out self, most: Int) raises:
        self.parts = StWords[DType.uint64, Self.DEVICE](most // (WK_RUN - 1) + 64, 0, False)
        self.answer = StWords[DType.uint64, Self.DEVICE](1)
        self.word = SpD64(1)

    def fold[KIND: Int](mut self, mut run: WkWords[Self.DEVICE], src: StPtr, count: Int) raises -> D64:
        """The `count` >= 1 words at src under KIND (FD_*), by runs of neighbours. Waits."""
        var none = run.no_word.at()
        var here = src
        var at = 0
        var left = count
        var free = 0
        while left > 1:  # driver-loop: over the fold's rounds (three for sixteen million words)
            var units = (left + WK_RUN - 1) // WK_RUN
            run.words[KIND](units, WK_RUN, WkArgs(at, left, free), here, self.parts.at(), none)
            here = self.parts.at()
            at = free
            free += units
            left = units
        run.words[WK_COPY](1, 1, WkArgs(at), here, self.answer.at(), none)
        sp_fetched(self.answer, self.word.host, 1)
        st_wait[Self.DEVICE]()
        return self.word.host[0]


def line_norms[DEVICE: Bool](mut run: WkWords[DEVICE], a: SpCsr, order: Float64) raises -> StWords[DType.uint64, DEVICE]:
    """The vector norm of `order` of every row of A (numpy.linalg.norm's: infinities, 0 the count of nonzeros)."""
    var rows = a.rows
    var work = a.nnz() // max(rows, 1) + 1
    var made = StWords[DType.uint64, DEVICE](rows, 0, False)
    var none = run.no_word.at()
    var out = made.at()
    if order == inf[DType.float64]():
        run.words[LN_MOST](rows, work, WkArgs(), none, out, none)
    elif order == -inf[DType.float64]():
        run.words[LN_LEAST](rows, work, WkArgs(a.cols), none, out, none)
    elif order == 0.0:
        run.words[LN_COUNT](rows, work, WkArgs(), none, out, none)
    elif order == 1.0:
        run.words[LN_SUM](rows, work, WkArgs(), none, out, none)
    elif order == 2.0:
        run.words[LN_SQUARES](rows, work, WkArgs(), none, out, none)
        run.words[LN_ROOT](rows, 8, WkArgs(), none, out, none)
    else:
        var powers = SpD64(2)
        powers.host[0] = dw(order)
        powers.host[1] = dw(1.0 / order)
        var held = sp_sent[DType.uint64, DEVICE](powers.host, 2)
        run.words[LN_POWERS](rows, work * 32, WkArgs(), none, out, held.at())
        run.words[LN_POWER_ROOT](rows, 32, WkArgs(a.cols, 1 if order < 0.0 else 0), none, out, held.at())
        st_wait[DEVICE]()
        powers.keep()  # read by the upload the wait ended
        held.keep()
    return made^


def frobenius[DEVICE: Bool](mut run: WkWords[DEVICE], a: SpCsr) raises -> Float64:
    """The square root of the sum of A's squares, by rows."""
    if a.nnz() == 0:
        return 0.0
    var word = SpD64(1)
    var total = frobenius_word[DEVICE](run, a, word)
    var root = SpD64(1)
    sp_fetched(total, root.host, 1)
    st_wait[DEVICE]()
    word.keep()  # read by the upload the wait ended
    return dv(root.host[0])


def frobenius_word[DEVICE: Bool](mut run: WkWords[DEVICE], a: SpCsr, mut word: SpD64) raises -> StWords[DType.uint64, DEVICE]:
    """`frobenius` of a matrix with an entry, as one word on the run's column, its last launch enqueued. `word`: the host's word of
    the sum, which the upload reads: the caller names it after the next wait."""
    var none = run.no_word.at()
    var squares = StWords[DType.uint64, DEVICE](a.rows, 0, False)
    run.words[LN_SQUARES](a.rows, a.nnz() // a.rows + 1, WkArgs(), none, squares.at(), none)
    var folder = WkFold[DEVICE](a.rows)
    var total = StWords[DType.uint64, DEVICE](1)
    word.host[0] = folder.fold[FD_SUM](run, squares.at(), a.rows)
    squares.keep()  # read by launches the fold's wait ended
    sp_send(total, word.host, 1)
    run.words[LN_ROOT](1, 1, WkArgs(), none, total.at(), none)
    return total^


def reach[DEVICE: Bool](mut run: WkWords[DEVICE], a: SpCsr, below: Bool) raises -> Int:
    """How far A's entries, stored zeros among them, lie from its diagonal: below it, or above. Waits."""
    if a.nnz() == 0:
        return 0
    var none = run.no_word.at()
    var line = StWords[DType.uint64, DEVICE](a.rows, 0, False)
    if below:
        run.words[LN_BELOW](a.rows, 1, WkArgs(), none, line.at(), none)
    else:
        run.words[LN_ABOVE](a.rows, 1, WkArgs(), none, line.at(), none)
    var folder = WkFold[DEVICE](a.rows)
    var most = dv(folder.fold[FD_MOST](run, line.at(), a.rows))
    line.keep()  # read by launches the wait ended
    return Int(most)


# ---------------------------------------------------------------- the 1-norm's estimate


struct OneNorm(Movable):
    """An estimate: norm(w, 1) = estimate * norm(v, 1), w = A v."""
    var estimate: Float64
    var v: SpD64
    var w: SpD64
    var ran: Int

    def __init__(out self, n: Int) raises:
        self.estimate = 0.0
        self.v = SpD64(n)
        self.w = SpD64(n)
        self.ran = 0


struct _Estimator[DEVICE: Bool](Movable):
    """The buffers of one estimate."""
    var n: Int
    var t: Int
    var runs: Int
    var a: WkWords[Self.DEVICE]
    var back: WkWords[Self.DEVICE]  # A^T
    var fold: WkFold[Self.DEVICE]
    var x: StWords[DType.uint64, Self.DEVICE]
    var y: StWords[DType.uint64, Self.DEVICE]
    var signs: StWords[DType.uint64, Self.DEVICE]
    var before: StWords[DType.uint64, Self.DEVICE]
    var parts: StWords[DType.uint64, Self.DEVICE]
    var sums: StWords[DType.uint64, Self.DEVICE]
    var widest: StWords[DType.uint64, Self.DEVICE]
    var scale: StWords[DType.uint64, Self.DEVICE]
    var agree: StWords[DType.int32, Self.DEVICE]
    var agreed: StWords[DType.int32, Self.DEVICE]
    var mark: StWords[DType.int32, Self.DEVICE]
    var best: StWords[DType.int32, Self.DEVICE]
    var picked: StWords[DType.int32, Self.DEVICE]
    var draws: Int
    #: the power of A that is estimated, and the block between two of its products (one word for the first power)
    var power: Int
    var between: StWords[DType.uint64, Self.DEVICE]

    def __init__(out self, a: SpCsr, turned: SpCsr, t: Int, power: Int = 1) raises:
        """The caller names the matrices after the next wait."""
        self = Self(WkWords[Self.DEVICE](a), WkWords[Self.DEVICE](turned), a.rows, t, power)

    def __init__(out self, var a: WkWords[Self.DEVICE], var turned: WkWords[Self.DEVICE], n: Int, t: Int, power: Int = 1) raises:
        """Of the matrix of n rows and its transpose as a run's words."""
        self.power = power
        self.between = StWords[DType.uint64, Self.DEVICE](n * t if power > 1 else 1, 0, False)
        self.n = n
        self.t = t
        self.runs = (n + WK_RUN - 1) // WK_RUN
        self.a = a^
        self.back = turned^
        self.fold = WkFold[Self.DEVICE](n)
        self.x = StWords[DType.uint64, Self.DEVICE](n * t, 0, False)
        self.y = StWords[DType.uint64, Self.DEVICE](n * t, 0, False)
        self.signs = StWords[DType.uint64, Self.DEVICE](n * t)
        self.before = StWords[DType.uint64, Self.DEVICE](n * t)
        self.parts = StWords[DType.uint64, Self.DEVICE](self.runs * t, 0, False)
        self.sums = StWords[DType.uint64, Self.DEVICE](t, 0, False)
        self.widest = StWords[DType.uint64, Self.DEVICE](n, 0, False)
        self.scale = StWords[DType.uint64, Self.DEVICE](2)
        self.agree = StWords[DType.int32, Self.DEVICE](2 * t * t * self.runs, 0, False)
        self.agreed = StWords[DType.int32, Self.DEVICE](2 * t * t, 0, False)
        self.mark = StWords[DType.int32, Self.DEVICE](n)
        self.best = StWords[DType.int32, Self.DEVICE](max(self.runs, t), 0, False)
        self.picked = StWords[DType.int32, Self.DEVICE](1, 0, False)
        self.draws = 0

    def product[TURNED: Bool](mut self, work: Int) raises:
        """y = A^power x, or (TURNED) (A^T)^power of the signs: one product after the other, A^power is never formed."""
        var units = self.n * self.t
        comptime if TURNED:
            self.back.times(units, work, self.t, self.signs.at(), self.y.at(), self.scale.at())
        else:
            self.a.times(units, work, self.t, self.x.at(), self.y.at(), self.scale.at())
        for _ in range(self.power - 1):  # driver-loop: over the factors of the power
            swap(self.y, self.between)
            comptime if TURNED:
                self.back.times(units, work, self.t, self.between.at(), self.y.at(), self.scale.at())
            else:
                self.a.times(units, work, self.t, self.between.at(), self.y.at(), self.scale.at())

    def _agreements(mut self) raises -> SpI32:
        """How many rows agree, for each column of the signs with each of them and of the signs before. Waits."""
        var pairs = 2 * self.t * self.t
        var none = self.a.no_place.at()
        var rest = self.a.no_word.at()
        var args = WkArgs(0, self.n, self.runs, 0, self.t)
        self.a.launch[OE_AGREE](pairs * self.runs, WK_RUN, args, none, self.agree.at(), self.signs.at(), self.before.at(),
                                rest, none)
        self.a.launch[OE_AGREED](pairs, self.runs, args, self.agreed.at(), self.agree.at(), rest, rest, rest, none)
        var found = SpI32(pairs)
        sp_fetched(self.agreed, found.host, pairs)
        st_wait[Self.DEVICE]()
        return found^

    def _parallel(self, found: SpI32, c: Int, d: Int) -> Bool:
        """Column c of the signs is column d's, or its negative."""
        var same = Int(found.host[c * 2 * self.t + d])
        return same == self.n or same == 0

    def _draw(mut self, c: Int) raises:
        self.draws += 1
        var none = self.a.no_word.at()
        self.a.words[OE_DRAW](self.n, 4, WkArgs(c, self.draws, width=self.t), none, self.signs.at(), none)

    def fresh(mut self, first: Bool) raises:
        """The columns of the signs that are parallel to one before them, or (not `first`) to a column of the signs of
        the step before, drawn anew until none is (a hundred draws at most: a very small n has few sign vectors)."""
        if self.t == 1:
            return
        for c in range(1 if first else 0, self.t):  # driver-loop: over the block's columns
            for _ in range(100):  # driver-loop: over the draws of one column
                var found = self._agreements()
                var again = False
                for d in range(self.t if first else 2 * self.t):  # small-loop(the columns it is compared with)
                    if (d < c or d >= self.t) and self._parallel(found, c, d):
                        again = True
                if not again:
                    break
                self._draw(c)

    def nothing_new(mut self) raises -> Bool:
        """Every column of the signs is parallel to one of the signs of the step before."""
        var found = self._agreements()
        for c in range(self.t):  # small-loop(the block's columns)
            var one = False
            for d in range(self.t, 2 * self.t):
                if self._parallel(found, c, d):
                    one = True
            if not one:
                return False
        return True

    def pick(mut self, level: Int) raises -> Int:
        """The place of the largest word of `widest` whose mark is below `level`, now its mark; -1: none. Waits."""
        var none = self.a.no_place.at()
        var rest = self.a.no_word.at()
        self.a.launch[OE_BEST](self.runs, WK_RUN, WkArgs(level, self.n), self.best.at(), self.mark.at(), self.widest.at(),
                               rest, rest, none)
        self.a.launch[OE_BEST_OF](1, self.runs, WkArgs(level, self.n, self.runs), self.best.at(), self.mark.at(),
                                  self.widest.at(), rest, rest, self.picked.at())
        var found = SpI32(1)
        sp_fetched(self.picked, found.host, 1)
        st_wait[Self.DEVICE]()
        return Int(found.host[0])


def onenorm_exact[DEVICE: Bool](a: SpCsr, turned: SpCsr) raises -> OneNorm:
    """The 1-norm of a square A of order at most t (turned = A^T), which SciPy too answers exactly: the first column of
    the largest sum, its unit vector and itself."""
    var n = a.rows
    var made = OneNorm(n)
    var e = _Estimator[DEVICE](a, turned, 1)
    var rest = e.a.no_word.at()
    e.back.words[LN_SUM](n, turned.nnz() // n + 1, WkArgs(), rest, e.widest.at(), rest)
    var k = e.pick(1)
    made.estimate = dv(e.fold.fold[FD_MOST](e.a, e.widest.at().unsafe_offset(k), 1))
    a.val.keep()  # read by the uploads the wait ended
    turned.val.keep()
    made.v.host[k] = D64_ONE
    for at in range(Int(turned.ptr.host[k]), Int(turned.ptr.host[k + 1])):  # small-loop(one column of a small matrix)
        made.w.host[Int(turned.idx.host[at])] = turned.val.host[at]
    made.ran = e.a.ran
    return made^


def onenorm_estimate[DEVICE: Bool](a: SpCsr, turned: SpCsr, t: Int, itmax: Int, power: Int = 1) raises -> OneNorm:
    """scipy.sparse.linalg.onenormest of the square A of order n > t (turned = A^T), or of A^power. The signs drawn are a
    fixed hash of their number and place. The answer's v and w are the block's column that attained the estimate, so they
    certify it (SciPy's may be a later, smaller column's)."""
    var e = _Estimator[DEVICE](a, turned, t, power)
    var made = _estimated(e, a.nnz() // a.rows + 2, itmax)
    a.val.keep()  # read by the uploads a wait of the estimate ended
    turned.val.keep()
    return made^


def onenorm_there[DEVICE: Bool](var a: WkWords[DEVICE], var turned: WkWords[DEVICE], n: Int, entries: Int, t: Int, itmax: Int,
                                want_w: Bool) raises -> OneNorm:
    """`onenorm_exact` (n at most t) or `onenorm_estimate` of a matrix of n rows and its transpose that lie on the device.
    `w` of the exact one, a column of A, comes home when it is asked for."""
    if n > t:
        var e = _Estimator[DEVICE](a^, turned^, n, t)
        return _estimated(e, entries // n + 2, itmax)
    var made = OneNorm(n)
    var e = _Estimator[DEVICE](a^, turned^, n, 1)
    var rest = e.a.no_word.at()
    e.back.words[LN_SUM](n, entries // n + 1, WkArgs(), rest, e.widest.at(), rest)
    var k = e.pick(1)
    made.estimate = dv(e.fold.fold[FD_MOST](e.a, e.widest.at().unsafe_offset(k), 1))
    made.v.host[k] = D64_ONE
    if want_w and entries > 0:
        var ptr = SpI32(n + 1)
        var idx = SpI32(entries)
        var val = SpD64(entries)
        sp_fetched(e.back.ptr, ptr.host, n + 1)
        sp_fetched(e.back.idx, idx.host, entries)
        sp_fetched(e.back.val, val.host, entries)
        st_wait[DEVICE]()
        for at in range(Int(ptr.host[k]), Int(ptr.host[k + 1])):  # small-loop(one column of a matrix of order at most t)
            made.w.host[Int(idx.host[at])] = val.host[at]
    made.ran = e.a.ran
    return made^


def onenorm_of_operator[DEVICE: Bool](a: OperatorView, t: Int, itmax: Int, who: String) raises -> OneNorm:
    """`onenorm_estimate` of a square linear operator with both products (lane w1188). One of order at most t is laid out by its
    products and summed column by column, which is exact, as `onenorm_exact` is of a matrix."""
    var n = a.rows
    if n > t:
        var none = SpCsr(n, n, 0)
        var e = _Estimator[DEVICE](none, none, t)
        e.a.acting.append(OperatorTimes[DEVICE](a, False, t, who))
        e.back.acting.append(OperatorTimes[DEVICE](a, True, t, who))
        var made = _estimated(e, 2, itmax)
        none.val.keep()  # read by the uploads a wait of the estimate ended
        return made^
    var words = List[Float32](unsafe_uninit_length=n * n)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var laid = operator_dense_device(ctx, a, who)
        ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=laid)
        ctx.synchronize()
        _ = laid^
    else:
        words = operator_dense_host(a, who)
    var made = OneNorm(n)
    var best = 0
    var most = -1.0
    for c in range(n):  # small-loop(the columns of an operator of at most t)
        var sum = 0.0
        for r in range(n):  # small-loop(as above)
            sum += abs(Float64(words[r * n + c]))
        if sum > most:
            most = sum
            best = c
    made.estimate = most
    made.v.host[best] = D64_ONE
    for r in range(n):  # small-loop(as above)
        made.w.host[r] = dw(Float64(words[r * n + best]))
    made.ran = LU_RAN_DEVICE if DEVICE else LU_RAN_HOST
    return made^


def _estimated[DEVICE: Bool](mut e: _Estimator[DEVICE], work: Int, itmax: Int) raises -> OneNorm:
    """The iteration of the estimate; `work`: the operations of an element of a product, for the host's split."""
    var n = e.n
    var t = e.t
    var made = OneNorm(n)
    var rest = e.a.no_word.at()
    var none = e.a.no_place.at()
    var product = SpD64(2)  # c = 1 and no shift
    product.host[0] = D64_ONE
    var start = SpD64(1)
    start.host[0] = dw(1.0 / Float64(n))
    var level = sp_sent[DType.uint64, DEVICE](start.host, 1)
    sp_send(e.scale, product.host, 2)
    e.a.words[OE_SIGN](n * t, 1, WkArgs(width=t), e.before.at(), e.signs.at(), rest)  # (of zeros: a column of ones)
    for c in range(1, t):  # driver-loop: over the block's columns
        e._draw(c)
    e.fresh(True)
    e.a.words[OE_START](n * t, 1, WkArgs(width=t), e.x.at(), e.signs.at(), level.at())
    st_wait[DEVICE]()
    product.keep()  # read by the uploads the wait ended, as the matrices are
    start.keep()
    level.keep()
    var old = D64_ZERO
    var visited = List[Int]()
    var columns = List[Int]()
    var at_best = -1
    var step = 1
    while True:  # driver-loop: over the estimator's steps
        e.product[False](work)
        e.a.words[OE_PART](t * e.runs, WK_RUN, WkArgs(0, n, e.runs, 0, t), e.y.at(), e.parts.at(), rest)
        e.a.words[OE_COLUMN](t, e.runs, WkArgs(0, 0, e.runs), e.parts.at(), e.sums.at(), rest)
        var sums = SpD64(t)
        sp_fetched(e.sums, sums.host, t)
        st_wait[DEVICE]()
        var best = 0
        for c in range(1, t):  # small-loop(the block's columns)
            if dgt(sums.host[c], sums.host[best]):
                best = c
        if step == 1 or dgt(sums.host[best], old):
            var taken = StWords[DType.uint64, DEVICE](n, 0, False)
            e.a.words[OE_TAKE](n, 1, WkArgs(best, width=t), e.y.at(), taken.at(), rest)
            sp_fetched(taken, made.w.host, n)
            var given = StWords[DType.uint64, DEVICE](n, 0, False)
            e.a.words[OE_TAKE](n, 1, WkArgs(best, width=t), e.x.at(), given.at(), rest)
            sp_fetched(given, made.v.host, n)
            st_wait[DEVICE]()
            taken.keep()
            given.keep()
            if step > 1:
                at_best = columns[best]
        else:
            break
        old = sums.host[best]
        if step > itmax:
            break
        swap(e.signs, e.before)
        e.a.words[OE_SIGN](n * t, 1, WkArgs(width=t), e.y.at(), e.signs.at(), rest)
        if step > 1 and e.nothing_new():
            break
        e.fresh(step == 1)  # (the first signs have none before them)
        e.product[True](work)
        e.a.words[OE_WIDEST](n, t, WkArgs(width=t), e.y.at(), e.widest.at(), rest)
        if step > 1:
            # the best unit vector's own row is the widest: no other column can do better
            var most = e.fold.fold[FD_MOST](e.a, e.widest.at(), n)
            var own = e.fold.fold[FD_MOST](e.a, e.widest.at().unsafe_offset(at_best), 1)
            if own == most:
                break
        # the widest rows, those not visited first
        var fresh = List[Int]()
        for _ in range(t):  # driver-loop: over the block's columns
            var k = e.pick(step + 1)
            var seen = False
            for v in range(len(visited)):  # small-loop(at most t places a step)
                if visited[v] == k:
                    seen = True
            if not seen:
                fresh.append(k)
        if len(fresh) == 0:
            break
        while len(fresh) < t:  # driver-loop: over the block's columns
            var k = e.pick(1)
            if k < 0:
                break
            fresh.append(k)
        while len(fresh) < t:  # fewer rows than columns are left: the first again
            fresh.append(fresh[0])
        columns = fresh.copy()
        visited.extend(fresh.copy())
        var list = SpI32(t)
        for c in range(t):  # small-loop(the block's columns)
            list.host[c] = Int32(columns[c])
        sp_send(e.best, list.host, t)
        e.a.launch[OE_UNIT](n * t, 1, WkArgs(width=t), e.best.at(), none, e.x.at(), rest, rest, none)
        st_wait[DEVICE]()
        list.keep()
        step += 1
    made.estimate = dv(old)
    made.ran = e.a.ran
    return made^


# ---------------------------------------------------------------- the action of the exponential


def _degrees(norm: Float64, mut degree: Int, mut steps: Int):
    """The degree m of the series and the steps s of least cost m s with norm / s at most theta_m (Al-Mohy and Higham,
    tables A.3 of Higham's Functions of Matrices and 3.1: the backward error is then at most 2^-53)."""
    var degrees: List[Int] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 35,
        40, 45, 50, 55,
    ]
    var thetas: List[Float64] = [
        2.29e-16, 2.58e-8, 1.39e-5, 3.40e-4, 2.40e-3, 9.07e-3, 2.38e-2, 5.00e-2, 8.96e-2, 1.44e-1, 2.14e-1, 3.00e-1,
        4.00e-1, 5.14e-1, 6.41e-1, 7.81e-1, 9.31e-1, 1.09, 1.26, 1.44, 1.62, 1.82, 2.01, 2.22, 2.43, 2.64, 2.86, 3.08,
        3.31, 3.54, 4.7, 6.0, 7.2, 8.5, 9.9,
    ]
    degree = 0
    steps = 1
    if norm == 0.0:
        return
    var least = inf[DType.float64]()
    for k in range(len(degrees)):  # small-loop(the table)
        var s = max(ceil(norm / thetas[k]), 1.0)
        var cost = identical_mul64(Float64(degrees[k]), s)
        if cost < least:
            least = cost
            degree = degrees[k]
            steps = Int(min(s, 1e18))


def _series_terms(rho: Float64, degree: Int) -> Int:
    """How many terms of a step's series are added, at most `degree`, chosen BEFORE the series from rho = |t| |A - m I|_1
    / steps alone (lane w1376): the first j, with j + 1 >= 2 rho, at which the bounds of two terms in a row,
    rho^(j-1) / (j-1)! + rho^j / j!, are under 2^-53 e^-rho. WHY THAT IS ENOUGH: term i of a step is at most rho^i / i!
    times |B|; from j on each bound is at most half the one before (rho / (j + 1) <= 1/2), so everything left out is
    under the last bound, 2^-53 e^-rho |B|; and |exp(A) B| >= e^-rho |B|, so it is under 2^-53 of the step's answer: the
    test the series used to make on the numbers themselves (two terms in a row under 2^-53 of the sum), made on their
    bounds. So no term is computed that the norm already says is nothing, and none is read home to find out. The degree
    of `_degrees` stays the cap: its own bound holds whatever this answers. Host words, Float64, each product by
    `identical_mul64`: the same count on every machine. Once a call."""
    var least = identical_mul64(1.1102230246251565e-16, identical_exp64(-rho))
    var before = 1.0
    for j in range(1, degree + 1):  # small-loop(at most 55 terms)
        var bound = identical_mul64(before, rho) / Float64(j)
        if Float64(j + 1) >= identical_mul64(2.0, rho) and before + bound <= least:
            return j
        before = bound
    return degree


def expm_shift[DEVICE: Bool](mut run: WkWords[DEVICE], n: Int, entries: Int, mut norm: Float64) raises -> Float64:
    """m, the mean of the diagonal of A (run: A^T, n x n), and the 1-norm of A - m I. Waits."""
    var none = run.no_word.at()
    var work = entries // n + 1
    var rows = StWords[DType.uint64, DEVICE](n, 0, False)
    var fold = WkFold[DEVICE](n)
    run.words[LN_DIAGONAL](n, work, WkArgs(), none, rows.at(), none)
    var mean = dv(fold.fold[FD_SUM](run, rows.at(), n)) / Float64(n)
    var word = SpD64(1)
    word.host[0] = dw(mean)
    var shift = sp_sent[DType.uint64, DEVICE](word.host, 1)
    run.words[LN_SHIFTED](n, work, WkArgs(), none, rows.at(), shift.at())
    norm = dv(fold.fold[FD_MOST](run, rows.at(), n))
    word.keep()  # read by the uploads and the launches the waits ended
    shift.keep()
    rows.keep()
    return mean


def expm_action[DEVICE: Bool](mut run: WkWords[DEVICE], n: Int, entries: Int, norm: Float64, mean: Float64, t: Float64,
                              b: StWords[DType.uint64, DEVICE], width: Int, mut f: StWords[DType.uint64, DEVICE]) raises -> Int:
    """f = exp(t A) B for the n x n A of the run, m = `mean` and `norm` as `expm_shift` finds them, B n x width words of the
    run, which are only read. Waits. Where it ran. One call a time: the matrix and B go up once for all of them.

    The degree and the steps come from the 1-norm of A - m I alone (m the mean of its diagonal): SciPy also tries the
    norms of A's powers, which can save steps for a matrix far from normal and never makes the answer less exact.

    THE COUNT OF TERMS IS CHOSEN BEFORE THE SERIES, AND NOTHING COMES HOME INSIDE IT (lane w1376, 2026-12-31; AGENTS.md
    Care). Before, each term was followed by two row sums and two folds read on the host (the sizes of the term and of
    the sum) to end a step early where two terms in a row were under 2^-53 of the sum: four launches, two waits and two
    downloads a term. Now the same test is made once, on the terms' bounds from the norm that `expm_shift` already
    found (`_series_terms`), so a term is its product and its sum, two launches queued behind each other, and the one
    wait is the call's own. The degree `_degrees` chose is the cap. BITS CHANGE where the count differs from where the
    numbers' own test ended a step (a B whose terms fall faster than their bounds used to end sooner), on the host
    column and every device together: this is the one body of both."""
    var degree = 0
    var steps = 1
    _degrees(identical_mul64(abs(t), norm), degree, steps)
    if steps > EXPM_STEPS:
        raise Error("ValueError: mojolearn.sparse.linalg.expm_multiply: the norm of t A is too large for the series (it "
            + "would take " + String(steps) + " steps)")
    var count = n * width
    var none = run.no_word.at()
    var p = StWords[DType.uint64, DEVICE](count, 0, False)
    var q = StWords[DType.uint64, DEVICE](count, 0, False)
    run.words[WK_COPY](count, 1, WkArgs(0), b.at(), p.at(), none)
    run.words[WK_COPY](count, 1, WkArgs(0), b.at(), f.at(), none)
    # every term's factors, uploaded once: t / (s j), the mean, and the end of a step's exp(t m / s)
    var terms = max(degree, 1)
    var factors = SpD64(3 * terms)
    for j in range(terms):  # small-loop(at most 55 terms)
        factors.host[3 * j] = dw(t / identical_mul64(Float64(steps), Float64(j + 1)))
        factors.host[3 * j + 1] = dw(mean)
        factors.host[3 * j + 2] = dw(identical_exp64(identical_mul64(t, mean) / Float64(steps)))
    var w = sp_sent[DType.uint64, DEVICE](factors.host, 3 * terms)
    var work = entries // n + 2
    var added = _series_terms(identical_mul64(abs(t), norm) / Float64(steps), degree)
    for _ in range(steps):  # driver-loop: over the steps of the scaling
        for j in range(added):  # driver-loop: over the terms of the series: a product and a sum each, nothing read home
            run.times(count, work, width, p.at(), q.at(), w.at().unsafe_offset(3 * j))
            swap(p, q)
            run.words[SM_ADD](count, 1, WkArgs(), p.at(), f.at(), none)
        run.words[SM_STEP](count, 1, WkArgs(), p.at(), f.at(), w.at())
    st_wait[DEVICE]()
    factors.keep()  # read by the upload the wait ended
    b.keep()
    p.keep()  # read by the last step's launch
    q.keep()
    w.keep()
    return run.ran
