# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE LU BY COLUMNS ON ONE COLUMN OF THE LIBRARY (lane w791, 2026-12-23): `column_lu[DEVICE]` runs the launches of
decomposition/sparse_column_lu_cells.mojo over the levels of a matrix' elimination tree: spilu, and a complete
factorization whose fronts would be too large. DEVICE: one GPU thread a column, on the linalg functions' process context;
else a level is one split of its columns across the host's cores. One body, so every column makes the same words.

THE STORAGE is what the factors keep: their entries, five words a row of work, and never a column's structure before it
is dropped. A level's columns are finished in the work array, the host reads how many entries each kept (two numbers a
column, the level's one read), gives them their places and the next level its rooms.

THE DROP RULES. The seven words are SciPy's (spilu's drop_rule, scipy/sparse/linalg/_dsolve/linsolve.py, which names
them and no formula). THE FORMULAS BELOW ARE THIS LIBRARY'S: they were written after SuperLU's incomplete factorization
(Li and Shao 2011) as recalled, and were not checked against SuperLU's source, which the pinned SciPy holds only as a
binary; nothing here promises SuperLU's kept entries. m the order, j a column's place in the order the columns are taken
in, A_j its entries in A, S_j the entries of A in the columns up to place j, gamma fill_factor, floor() a whole number
from 0 to m:
  basic     a multiplier l is dropped when |l| < tol_l; an entry u of U when |u| < tol_u max |A_j|; tol_l = tol_u =
            drop_tol (without the word: 0, nothing is dropped by size)
  prows     room of L floor(gamma nnz(A) / m (m - j) / m), of U floor(gamma nnz(A) / m j / m)
  column    room of L floor(gamma nnz(A_j) (m - j) / m), of U floor(gamma nnz(A_j) (j + 1) / m)
  area      room of L floor(gamma S_j (1 - (j + 1) / 2 m) - the entries L has), of U floor(0.9 gamma S_j / 2 - the
            entries U has above its diagonal)
  secondary prows, column and area; of several given, prows counts before column before area
  dynamic   after a level: tol_l = min(1, 2 tol_l) when L holds more than gamma S_j (1 - (j + 1) / 2 m), else
            max(drop_tol, tol_l / 2); tol_u the same against 0.9 gamma S_j / 2
  interp    of a column's c entries that passed the tolerance, with room r < c: those above 1 / (1 / most + (1 / least -
            1 / most) r / c) stay, most and least their largest and least magnitude; without the word those above the
            entry of rank r (the largest is rank 0), so entries equal to the cut go together
L's room counts the pivot, which is always kept, as U's diagonal is. The columns of one level are finished side by
side, so 'area' shares what it leaves the level among them by their entries of A (a column's part: floor of the level's
room times nnz(A_j) over the level's entries), and 'dynamic' moves once a level.

THE BOUND OF fill_factor (lane w798). Under a word that gives rooms (prows, column, area, secondary) it is kept whatever
the matrix: the entries of L below its diagonal and of U above its own are together at most gamma nnz(A); with the 2 m
diagonal entries, nnz(L) + nnz(U) <= gamma nnz(A) + 2 m. Two things hold it. A room is a most: where 'interp' would leave
more than a column's room above its line, the rank cuts (decomposition/sparse_column_lu_cells.mojo `_line`). And a
level's rooms are cut, column by column in the level's order, to what is left of gamma nnz(A) after the entries kept so
far (`_Rooms.level`): the area formula alone allows L up to gamma nnz(A) at an early column and U 0.45 gamma nnz(A)
beside it. Without such a word ('basic', 'dynamic', 'interp' alone) nothing bounds a column; the entry then says so when
the factors hold more (a notice), and never in silence.

A zero pivot ends the factorization: `singular` (SciPy refuses it for splu and spilu alike).

LIFETIMES. A list a queued copy reads is named after the wait that follows it. No state: a second binary compiling this
file holds nothing."""
from checks.numerics import identical_mul64
from core.d64_words import D64, D64_ONE, D64_ZERO, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_column_lu_cells import (
    CL_COLUMN, CL_COLUMN_INTERP, CL_MOVE, CL_PACK, CW_PIVOT, CW_TABLES, CX_BASE, CX_DIAGONAL, CX_END, CX_NAME, CX_OFFSETS,
    CX_ORDER, CZ_TABLES, CZ_TAKEN, ClArgs, cl_cell,
)
from decomposition.sparse_lu_plan import ColumnTree, column_tree
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_send, sp_sent, sp_tasks, sp_turned
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

comptime DROP_NONE = 0
comptime DROP_PROWS = 1
comptime DROP_COLUMN = 2
comptime DROP_AREA = 3
#: the most entries of a factor (int32 offsets, as SuperLU's)
comptime _MOST_ENTRIES = 2147483647


struct ColumnRules(Copyable, Movable):
    """What a factorization by columns is asked: the ordering, the pivot's threshold and what is dropped."""
    var spec: Int
    var threshold: Float64
    var drop_tol: Float64     # 0: 'basic' is not asked
    var share: Int            # DROP_*: what sets a column's room
    var dynamic: Bool
    var interp: Bool
    var fill_factor: Float64

    def __init__(out self, spec: Int, threshold: Float64):
        """A complete factorization."""
        self.spec = spec
        self.threshold = threshold
        self.drop_tol = 0.0
        self.share = DROP_NONE
        self.dynamic = False
        self.interp = False
        self.fill_factor = 1.0


struct ColumnFactors(Movable):
    """L (its ones stored) and U as CSR matrices, SciPy's permutations, where the work ran and the levels it took."""
    var low: SpCsr
    var up: SpCsr
    var perm_r: SpI32
    var perm_c: SpI32
    var singular: Bool
    var ran: Int
    var levels: Int

    def __init__(out self, n: Int) raises:
        self.low = SpCsr(1, 1, 0)
        self.up = SpCsr(1, 1, 0)
        self.perm_r = SpI32(n)
        self.perm_c = SpI32(n)
        self.singular = True
        self.ran = 0
        self.levels = 0


def clk_kernel[CELL: Int](x: I32Ptr, z: I32Ptr, li: I32Ptr, lv: StPtr, ui: I32Ptr, uv: StPtr, c: StPtr, w: StPtr,
                          room: I32Ptr, count: I32Ptr, units: Int64, n: Int64, o1: Int64, threshold: UInt64,
                          tol_l: UInt64, tol_u: UInt64):
    """Unit u of the launch on thread u."""
    var u = _gid()
    if u < Int(units):
        cl_cell[CELL](u, ClArgs(Int(n), Int(o1), threshold, tol_l, tol_u), x, z, li, lv, ui, uv, c, w, room, count)


struct _Schedule(Movable):
    """The columns by level: `order` the column at each place, level l at places at[l] .. at[l + 1] - 1."""
    var order: List[Int]
    var at: List[Int]

    def __init__(out self, tree: ColumnTree):
        var n = tree.n
        var level = List[Int](length=n, fill=0)
        self.at = List[Int]()
        self.at.append(0)
        for k in range(n):  # serial by nature: a column's level is one more than its children's
            while len(self.at) < level[k] + 2:
                self.at.append(0)
            self.at[level[k] + 1] += 1
            if tree.parent[k] >= 0:
                level[tree.parent[k]] = max(level[tree.parent[k]], level[k] + 1)
        for l in range(len(self.at) - 1):
            self.at[l + 1] += self.at[l]
        var taken = self.at.copy()
        self.order = List[Int](length=n, fill=0)
        for k in range(n):
            self.order[taken[level[k]]] = k
            taken[level[k]] += 1


struct _Rooms(Movable):
    """The rooms and the tolerances of the levels, from what the levels before kept. Host numbers, one rounding each."""
    var rules: ColumnRules
    var m: Float64
    var nnz: Float64
    var seen: Float64     # A's entries in the columns up to this level's last
    var in_l: Float64     # the entries L and U have
    var in_u: Float64
    var tol_l: Float64
    var tol_u: Float64
    #: gamma nnz(A): the most entries of L and U beside their diagonals (module note THE BOUND)
    var bound: Float64

    def __init__(out self, rules: ColumnRules, n: Int, nnz: Int):
        self.rules = rules.copy()
        self.m = Float64(n)
        self.nnz = Float64(nnz)
        self.bound = identical_mul64(rules.fill_factor, Float64(nnz))
        self.seen = 0.0
        self.in_l = 0.0
        self.in_u = 0.0
        self.tol_l = rules.drop_tol
        self.tol_u = rules.drop_tol

    def _area_l(self, end: Int) -> Float64:
        """What 'area' allows L when the columns before place `end` are done."""
        return identical_mul64(identical_mul64(self.rules.fill_factor, self.seen),
                               1.0 - identical_mul64(0.5, Float64(end)) / self.m)

    def _area_u(self) -> Float64:
        return identical_mul64(identical_mul64(identical_mul64(self.rules.fill_factor, 0.9), self.seen), 0.5)

    def _whole(self, room: Float64) -> Int:
        """A room as a count: a whole number from 0 to m."""
        if not (room > 0.0):
            return 0
        return Int(min(room, self.m))

    def level(mut self, o1: Int, entries: List[Int], mut room: List[Int32]):
        """The rooms of the columns at places o1 .., `entries[u]` A's entries in each: L's beside the pivot, then U's."""
        # what is left of the bound: L's entries count their o1 pivots, which the bound leaves out
        var left = self.bound - (self.in_l + self.in_u - Float64(o1))
        var width = len(entries)
        var here = 0
        for u in range(width):  # small-loop(two numbers a column of the level)
            here += entries[u]
        self.seen += Float64(here)
        var gamma = self.rules.fill_factor
        var left_l = self._area_l(o1 + width) - self.in_l
        var left_u = self._area_u() - self.in_u
        for u in range(width):
            var j = Float64(o1 + u)
            var own = Float64(entries[u])
            var l = self.m
            var up = self.m
            if self.rules.share == DROP_PROWS:
                var row = identical_mul64(gamma, self.nnz) / self.m
                l = identical_mul64(row, self.m - j) / self.m
                up = identical_mul64(row, j) / self.m
            elif self.rules.share == DROP_COLUMN:
                var most = identical_mul64(gamma, own)
                l = identical_mul64(most, self.m - j) / self.m
                up = identical_mul64(most, j + 1.0) / self.m
            elif self.rules.share == DROP_AREA:
                l = identical_mul64(left_l, own / Float64(max(here, 1)))
                up = identical_mul64(left_u, own / Float64(max(here, 1)))
            if self.rules.share == DROP_NONE:
                room[2 * u] = Int32(self._whole(l))
                room[2 * u + 1] = Int32(self._whole(up))
            else:
                # (the same one test of the rule as before; a room is cut to what the bound has left. A column's
                # entries of U lie in the pivot rows of its descendants, which are among the o1 columns before this
                # level: no more is taken off the bound for it, so a level of leaves is charged for L alone)
                var keep_l = min(max(self._whole(l) - 1, 0), self._whole(left))
                left -= Float64(keep_l)
                var keep_u = min(min(self._whole(up), o1), self._whole(left))
                left -= Float64(keep_u)
                room[2 * u] = Int32(keep_l)
                room[2 * u + 1] = Int32(keep_u)

    def done(mut self, end: Int, more_l: Int, more_u: Int):
        """A level whose columns kept `more_l` entries of L (the pivots among them) and `more_u` of U."""
        self.in_l += Float64(more_l)
        self.in_u += Float64(more_u)
        if self.rules.dynamic:
            self.tol_l = (min(1.0, 2.0 * self.tol_l) if self._area_l(end) < self.in_l
                          else max(self.rules.drop_tol, 0.5 * self.tol_l))
            self.tol_u = (min(1.0, 2.0 * self.tol_u) if self._area_u() < self.in_u
                          else max(self.rules.drop_tol, 0.5 * self.tol_u))


struct _ColumnRun[DEVICE: Bool](Movable):
    """The words of one factorization on its column."""
    var n: Int
    var ran: Int
    var x: StWords[DType.int32, Self.DEVICE]
    var z: StWords[DType.int32, Self.DEVICE]
    var li: StWords[DType.int32, Self.DEVICE]
    var lv: StWords[DType.uint64, Self.DEVICE]
    var ui: StWords[DType.int32, Self.DEVICE]
    var uv: StWords[DType.uint64, Self.DEVICE]
    var c: StWords[DType.uint64, Self.DEVICE]
    var w: StWords[DType.uint64, Self.DEVICE]
    var room: StWords[DType.int32, Self.DEVICE]
    var count: StWords[DType.int32, Self.DEVICE]

    def __init__(out self, n: Int, tables: List[Int32], values: SpD64, entries: Int, width: Int, most: Int) raises:
        """`tables` x's words, `values` A's by columns, `width` the widest level, `most` a factor's first storage."""
        self.n = n
        self.ran = LU_RAN_DEVICE if Self.DEVICE else LU_RAN_HOST
        self.x = sp_sent[DType.int32, Self.DEVICE](tables, len(tables))
        self.z = StWords[DType.int32, Self.DEVICE](CZ_TABLES * n)
        self.li = StWords[DType.int32, Self.DEVICE](most, 0, False)
        self.lv = StWords[DType.uint64, Self.DEVICE](most, 0, False)
        self.ui = StWords[DType.int32, Self.DEVICE](most, 0, False)
        self.uv = StWords[DType.uint64, Self.DEVICE](most, 0, False)
        self.c = sp_sent[DType.uint64, Self.DEVICE](values.host, entries)
        self.w = StWords[DType.uint64, Self.DEVICE](CW_TABLES * n, 0, False)
        self.room = StWords[DType.int32, Self.DEVICE](2 * width, 0, False)
        self.count = StWords[DType.int32, Self.DEVICE](2 * width, 0, False)

    def launch[CELL: Int](mut self, units: Int, work: Int, a: ClArgs, li: I32Ptr, lv: StPtr, ui: I32Ptr,
                          uv: StPtr) raises:
        """The units of CELL, each of about `work` operations."""
        if units <= 0:
            return
        var x = self.x.at()
        var z = self.z.at()
        var c = self.c.at()
        var w = self.w.at()
        var room = self.room.at()
        var count = self.count.at()
        comptime if Self.DEVICE:
            process_ctx[TD_CTX_SLOT]().enqueue_function[clk_kernel[CELL]](
                x, z, li, lv, ui, uv, c, w, room, count, Int64(units), Int64(a.n), Int64(a.o1), a.threshold, a.tol_l,
                a.tol_u, grid_dim=_grid(units), block_dim=GE_TPB)
            self.ran = LU_RAN_DEVICE
        else:
            var total = units * max(work, 1)
            var tasks = sp_tasks(units, total)
            var chunk = host_predict_chunk(units, tasks)

            def task(t: Int) {imm a, imm x, imm z, imm li, imm lv, imm ui, imm uv, imm c, imm w, imm room, imm count,
                              imm units, imm chunk}:
                for u in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's columns
                    cl_cell[CELL](u, a, x, z, li, lv, ui, uv, c, w, room, count)

            host_parallelize(task, tasks, total)
            self.ran = LU_RAN_HOST

    def level[CELL: Int](mut self, units: Int, work: Int, a: ClArgs) raises:
        """A launch over the factors as they are."""
        # (the four words are named first: `launch` takes the run mutably, and no argument of it may read the run)
        var li = self.li.at()
        var lv = self.lv.at()
        var ui = self.ui.at()
        var uv = self.uv.at()
        self.launch[CELL](units, work, a, li, lv, ui, uv)


def _grown[DEVICE: Bool](mut run: _ColumnRun[DEVICE], mut idx: StWords[DType.int32, DEVICE],
                         mut val: StWords[DType.uint64, DEVICE], held: Int, needed: Int) raises:
    """Room for `needed` entries of a factor, half as much again as it had or more, its first `held` kept. Waits."""
    if needed > _MOST_ENTRIES:
        raise Error("MemoryError: mojolearn.sparse.linalg: a factor has more than 2^31 - 1 entries")
    var most = min(max(needed, idx.count + idx.count // 2), _MOST_ENTRIES)
    var more_idx = StWords[DType.int32, DEVICE](most, 0, False)
    var more_val = StWords[DType.uint64, DEVICE](most, 0, False)
    run.launch[CL_MOVE](held, 1, ClArgs(run.n, 0, D64_ZERO, D64_ZERO, D64_ZERO), idx.at(), val.at(), more_idx.at(),
                        more_val.at())
    st_wait[DEVICE]()
    swap(idx, more_idx)
    swap(val, more_val)


def _by_columns(turned: SpCsr, tree: ColumnTree, mut tables: List[Int32], mut values: SpD64):
    """A's entries by the columns of the tree: their offsets and rows (by `turn`) to `tables`, their values."""
    var n = tree.n
    var offsets = CX_OFFSETS * n
    for k in range(n):  # driver-loop: prefix sum over columns (serial by nature: each offset needs the previous)
        var one = Int(tree.column[k])
        tables[offsets + k + 1] = tables[offsets + k] + turned.ptr.host[one + 1] - turned.ptr.host[one]
    var tasks = sp_tasks(n, turned.nnz() + n)
    var chunk = host_predict_chunk(n, tasks)

    def part(t: Int) {mut tables, mut values, imm turned, imm tree, imm offsets, imm n, imm chunk}:
        for k in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's columns
            var one = Int(tree.column[k])
            var first = Int(turned.ptr.host[one])
            var at = Int(tables[offsets + k])
            for e in range(Int(turned.ptr.host[one + 1]) - first):
                tables[offsets + n + 1 + at + e] = Int32(tree.turn[Int(turned.idx.host[first + e])])
                values.host[at + e] = turned.val.host[first + e]

    host_parallelize(part, tasks)


def column_lu[DEVICE: Bool](a: SpCsr, turned: SpCsr, rules: ColumnRules) raises -> ColumnFactors:
    """The square A (turned = A^T, no empty matrix) factored by columns under `rules`."""
    return column_lu_on[DEVICE](a, turned, column_tree(a, turned, rules.spec), rules)


def column_lu_on[DEVICE: Bool](a: SpCsr, turned: SpCsr, tree: ColumnTree, rules: ColumnRules) raises -> ColumnFactors:
    """`column_lu` on the elimination tree `tree` of A's columns in the ordering rules.spec, made already (a plan too
    wide for fronts hands its own over: decomposition/sparse_lu_plan.mojo `LuPlan.tree`)."""
    var n = a.rows
    var made = ColumnFactors(n)
    made.ran = LU_RAN_DEVICE if DEVICE else LU_RAN_HOST
    if tree.singular:
        return made^
    var plan = _Schedule(tree)
    var levels = len(plan.at) - 1
    made.levels = levels
    var entries = a.nnz()
    var tables = List[Int32](length=(CX_OFFSETS + 1) * n + 1 + entries, fill=Int32(0))
    for k in range(n):  # small-loop(five numbers a column, beside the symbolic step's)
        tables[CX_BASE * n + k] = Int32(tree.row_at[k - tree.below[k] + 1])
        tables[CX_END * n + k] = Int32(tree.row_at[k + 1])
        tables[CX_DIAGONAL * n + k] = Int32(tree.turn[Int(tree.column[k])])
        tables[CX_ORDER * n + k] = Int32(plan.order[k])
        tables[CX_NAME * n + k] = Int32(tree.row_of[k])
    var values = SpD64(entries, 0, False)
    _by_columns(turned, tree, tables, values)
    var widest = 0
    for l in range(levels):  # small-loop(the levels)
        widest = max(widest, plan.at[l + 1] - plan.at[l])
    var run = _ColumnRun[DEVICE](n, tables, values, entries, widest, entries + n)
    var rooms = _Rooms(rules, n, entries)
    var room = List[Int32](length=2 * widest, fill=Int32(0))
    var starts = List[Int32](length=2 * widest, fill=Int32(0))
    var counts = List[Int32](length=2 * widest, fill=Int32(0))
    var threshold = dw(rules.threshold)
    # where each column's entries begin and how many it has, in L and in U
    var at_l = List[Int](length=n, fill=0)
    var at_u = List[Int](length=n, fill=0)
    var of_l = List[Int](length=n, fill=0)
    var of_u = List[Int](length=n, fill=0)
    var in_l = 0
    var in_u = 0
    for l in range(levels):  # driver-loop: over the levels of the elimination tree
        var o1 = plan.at[l]
        var width = plan.at[l + 1] - o1
        var own = List[Int](capacity=width)
        for u in range(width):  # small-loop(one number a column of the level)
            var at = CX_OFFSETS * n + plan.order[o1 + u]
            own.append(Int(tables[at + 1] - tables[at]))
        rooms.level(o1, own, room)
        sp_send(run.room, room, 2 * width)
        var args = ClArgs(n, o1, threshold, dw(rooms.tol_l), dw(rooms.tol_u))
        var work = 16 * ((in_l + entries) // n + 1)
        if rules.interp:
            run.level[CL_COLUMN_INTERP](width, work, args)
        else:
            run.level[CL_COLUMN](width, work, args)
        sp_fetched(run.count, counts, 2 * width)
        st_wait[DEVICE]()
        var before_l = in_l
        var before_u = in_u
        for u in range(width):  # driver-loop: prefix sums over the level (serial by nature)
            if counts[2 * u] < Int32(0):
                made.ran = run.ran
                return made^
            var k = plan.order[o1 + u]
            at_l[k] = in_l
            at_u[k] = in_u
            of_l[k] = Int(counts[2 * u])
            of_u[k] = Int(counts[2 * u + 1])
            starts[2 * u] = Int32(min(in_l, _MOST_ENTRIES))
            starts[2 * u + 1] = Int32(min(in_u, _MOST_ENTRIES))
            in_l += of_l[k]
            in_u += of_u[k]
        rooms.done(o1 + width, in_l - before_l + width, in_u - before_u)
        if in_l > run.li.count:
            var idx = StWords[DType.int32, DEVICE](1)
            var val = StWords[DType.uint64, DEVICE](1)
            swap(idx, run.li)
            swap(val, run.lv)
            _grown[DEVICE](run, idx, val, before_l, in_l)
            swap(idx, run.li)
            swap(val, run.lv)
        if in_u > run.ui.count:
            var idx = StWords[DType.int32, DEVICE](1)
            var val = StWords[DType.uint64, DEVICE](1)
            swap(idx, run.ui)
            swap(val, run.uv)
            _grown[DEVICE](run, idx, val, before_u, in_u)
            swap(idx, run.ui)
            swap(val, run.uv)
        sp_send(run.room, starts, 2 * width)
        run.level[CL_PACK](width, (in_l + in_u - before_l - before_u) // width + 1, args)
    # the answer
    var li = SpI32(in_l, 0, False)
    var lv = SpD64(in_l, 0, False)
    var ui = SpI32(in_u, 0, False)
    var uv = SpD64(in_u, 0, False)
    var state = SpI32(CZ_TABLES * n, 0, False)
    var words = SpD64(CW_TABLES * n, 0, False)
    if in_l > 0:
        sp_fetched(run.li, li.host, in_l)
        sp_fetched(run.lv, lv.host, in_l)
    if in_u > 0:
        sp_fetched(run.ui, ui.host, in_u)
        sp_fetched(run.uv, uv.host, in_u)
    sp_fetched(run.z, state.host, CZ_TABLES * n)
    sp_fetched(run.w, words.host, CW_TABLES * n)
    st_wait[DEVICE]()
    _ = len(tables)  # read by the uploads the waits ended
    _ = len(starts)
    values.keep()
    made.ran = run.ran
    made.singular = False
    var rows = List[Int32](length=n, fill=Int32(0))  # the row of L U each row's number is
    for r in range(n):  # small-loop(one name a row and a column)
        rows[r] = tree.label[Int(state.host[CZ_TAKEN * n + r]) - 1]
        made.perm_r.host[tree.row_of[r]] = rows[r]
        made.perm_c.host[Int(tree.column[r])] = tree.label[r]
    var ones = SpD64(n)
    var pivots = SpD64(n)
    for k in range(n):  # small-loop(one word a column)
        ones.host[k] = D64_ONE
        pivots.host[k] = words.host[CW_PIVOT * n + k]
    made.low = _factor_of(tree, at_l, of_l, li, lv, rows, ones)
    made.up = _factor_of(tree, at_u, of_u, ui, uv, tree.label, pivots)
    return made^


def _factor_of(tree: ColumnTree, at: List[Int], of: List[Int], idx: SpI32, val: SpD64, names: List[Int32],
               diagonal: SpD64) raises -> SpCsr:
    """A factor as a CSR matrix from its columns: column k's entries idx[at[k]] .., each row given by its name, and its
    diagonal entry. Columns over the host's cores."""
    var n = tree.n
    var total = n
    for k in range(n):  # small-loop(one count a column)
        total += of[k]
    if total > _MOST_ENTRIES:
        raise Error("MemoryError: mojolearn.sparse.linalg: a factor has more than 2^31 - 1 entries")
    var made = SpCsr(n, n, total)
    for k in range(n):
        made.ptr.host[Int(tree.label[k]) + 1] = Int32(of[k] + 1)
    for k in range(n):  # driver-loop: prefix sum over columns (serial by nature: each offset needs the previous)
        made.ptr.host[k + 1] += made.ptr.host[k]
    var tasks = sp_tasks(n, total)
    var chunk = host_predict_chunk(n, tasks)

    def part(t: Int) {mut made, imm tree, imm at, imm of, imm idx, imm val, imm names, imm diagonal, imm n, imm chunk}:
        for k in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's columns
            var dst = Int(made.ptr.host[Int(tree.label[k])])
            made.idx.host[dst] = tree.label[k]
            made.val.host[dst] = diagonal.host[k]
            for e in range(of[k]):
                made.idx.host[dst + 1 + e] = names[Int(idx.host[at[k] + e])]
                made.val.host[dst + 1 + e] = val.host[at[k] + e]

    host_parallelize(part, tasks)
    return sp_turned(made)
