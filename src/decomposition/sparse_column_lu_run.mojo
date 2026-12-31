# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE LU BY COLUMNS ON ONE COLUMN OF THE LIBRARY (lane w791, 2026-12-23): `column_lu[DEVICE]` runs the launches of
decomposition/sparse_column_lu_cells.mojo over the levels of a matrix' elimination tree: spilu, and a complete
factorization whose fronts would be too large. DEVICE: one GPU thread a column, on the linalg functions' process context;
else a level is one split of its columns across the host's cores. One body, so every column makes the same words.

THE STORAGE is what the factors keep: their entries, five words a row of work, and never a column's structure before it
is dropped. A level's columns are finished in the work array, one thread gives them their places from their counts
(CL_PLACE), and they are packed.

NO HOST READ A LEVEL (lane w798). The pivot of a column (the largest candidate under diag_pivot_thresh), the row it
takes, the places of its entries, whether a column had no pivot and whether the storage is full are all the device's:
words of the run (decomposition/sparse_column_lu_cells.mojo CS_*). The host reads those six words and nothing else, once
a SEGMENT of at most CL_SEGMENT = 256 levels, for the two decisions that stop a run: a column without a pivot (the
matrix is singular: the work ends) and a level that does not fit the storage (the host gives room, has that level
placed and packed again, and goes on; the factors' size is not known before they are made, so this cannot wait for
the end without running every later launch for nothing). Once a stop is set every later launch of the segment does
nothing, so a late read loses launches and no word. THE ONE EXCEPTION: under 'area' or 'dynamic' the rooms and the
tolerances of a level are made on the host from the entries the levels before kept (float64 numbers, one rounding each,
`_Rooms`), so a segment is one level there and the state is read after each. The permutation, the pivots and the
factors are read once, at the end.

RUNS OF ONE-COLUMN LEVELS ARE ONE LAUNCH. A matrix with a dense row has a chain as its tree, a column a level. Up to
CL_CHAIN_MOST = 64 consecutive levels of one column each are one launch of one thread, which takes the column, places
and packs it, and goes to the next (CL_CHAIN): each column does CL_COLUMN's steps in CL_COLUMN's order on the factors
the columns before it left, so the words are those of a launch a level. The bound is on what one thread does in one
launch: a column's work grows with the fill it meets, which is not known before, so the run is bounded by its count of
columns and not by an estimate; 64 keeps a launch of columns of some thousand entries each under a display GPU's
limit, and is no size of any matrix (a longer chain is the next run).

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
more than a column's room above its line, the rank cuts (decomposition/sparse_column_lu_cells.mojo `_line`). And the
rooms add up: under prows a column's two rooms are within gamma nnz(A) / m, under column within gamma nnz(A_j) (where
they are more than m, a column has no more than m - 1 entries beside its diagonals), by the formulas alone; under area
a level's rooms are cut, column by column in the level's order, to what is left of gamma nnz(A) after the entries kept
so far (`_Rooms.level`), because the area formula alone allows L up to gamma nnz(A) at an early column and U 0.45 gamma
nnz(A) beside it. That cut binds only where the first columns hold most of A's entries and fill both factors (about
100 columns with a tenth of them dense): no fixture of a verify test's size reaches it, so its test is the native
check of `_Rooms.level` on numbers worked by hand. Without such a word ('basic', 'dynamic', 'interp' alone) nothing
bounds a column; the entry then says so when the factors hold more (a notice), and never in silence.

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
    CL_CHAIN, CL_CHAIN_INTERP, CL_COLUMN, CL_COLUMN_INTERP, CL_MILU, CL_MOVE, CL_PACK, CL_PLACE, CS_DONE, CS_END_L, CS_END_U,
    CS_FULL, CS_NEED_L, CS_NEED_U, CS_SINGULAR, CS_STOP, CS_WORDS, CW_PIVOT, CW_TABLES, CX_BASE, CX_DIAGONAL, CX_END,
    CX_NAME, CX_OFFSETS, CX_ORDER, CZ_TABLES, CZ_TAKEN, ClArgs, cl_cell,
)
from decomposition.sparse_lu_plan import ColumnTree, column_tree
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST, lu_free_bytes
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_send, sp_sent, sp_tasks, sp_turned
from decomposition.sparse_series import values_gathered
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
#: levels of one column each that one thread takes in one launch; levels between two reads of the run's state
#: (module note NO HOST READ A LEVEL, RUNS OF ONE-COLUMN LEVELS)
comptime CL_CHAIN_MOST = 64
comptime CL_SEGMENT = 256
#: an entry of a factor in the run's storage: an int32 row and a float64 value
comptime _ENTRY_BYTES = 12


struct ColumnRules(Copyable, Movable):
    """What a factorization by columns is asked: the ordering, the pivot's threshold and what is dropped."""
    var spec: Int
    var threshold: Float64
    var drop_tol: Float64     # 0: 'basic' is not asked
    var share: Int            # DROP_*: what sets a column's room
    var dynamic: Bool
    var interp: Bool
    var fill_factor: Float64
    var milu: Int             # ILU_MILU: 0 SILU, 1 .. 3 SMILU_1 .. SMILU_3

    def __init__(out self, spec: Int, threshold: Float64):
        """A complete factorization."""
        self.spec = spec
        self.threshold = threshold
        self.drop_tol = 0.0
        self.share = DROP_NONE
        self.dynamic = False
        self.interp = False
        self.fill_factor = 1.0
        self.milu = 0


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
                          tol_l: UInt64, tol_u: UInt64, cap_l: Int64, cap_u: Int64, run: Int64):
    """Unit u of the launch on thread u."""
    var u = _gid()
    if u < Int(units):
        cl_cell[CELL](u, ClArgs(Int(n), Int(o1), threshold, tol_l, tol_u, Int(cap_l), Int(cap_u), Int(run)), x, z, li,
                      lv, ui, uv, c, w, room, count)


struct _Schedule(Movable):
    """The columns by level: `order` the column at each place, level l at places at[l] .. at[l + 1] - 1."""
    var order: List[Int]
    var at: List[Int]

    def __init__(out self, tree: ColumnTree):
        """By the tree's own levels (`ColumnTree.level`: they are found once, with the tree)."""
        var n = tree.n
        self.at = List[Int](length=tree.levels + 1, fill=0)
        for k in range(n):  # small-loop(one count a column)
            self.at[tree.level[k] + 1] += 1
        for l in range(tree.levels):
            self.at[l + 1] += self.at[l]
        var taken = self.at.copy()
        self.order = List[Int](length=n, fill=0)
        for k in range(n):
            self.order[taken[tree.level[k]]] = k
            taken[tree.level[k]] += 1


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

    def level(mut self, o1: Int, entries: List[Int], mut room: List[Int32], at: Int = 0):
        """The rooms of the columns at places o1 .., `entries[u]` A's entries in each: L's beside the pivot, then U's,
        to room[at ..]. Under 'area' they read what the levels before kept (`done`); under no other word."""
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
                room[at + 2 * u] = Int32(self._whole(l))
                room[at + 2 * u + 1] = Int32(self._whole(up))
            elif self.rules.share == DROP_AREA:
                # (a room is cut to what the bound has left. A column's entries of U lie in the pivot rows of its
                # descendants, which are among the o1 columns before this level: no more is taken off the bound for
                # it, so a level of leaves is charged for L alone)
                var keep_l = min(max(self._whole(l) - 1, 0), self._whole(left))
                left -= Float64(keep_l)
                var keep_u = min(min(self._whole(up), o1), self._whole(left))
                left -= Float64(keep_u)
                room[at + 2 * u] = Int32(keep_l)
                room[at + 2 * u + 1] = Int32(keep_u)
            else:
                # (prows and column: a column's two rooms are within gamma nnz(A) / m, or gamma nnz(A_j), by their
                # formulas, so the bound holds with no count read: these rooms are known before a column is taken)
                room[at + 2 * u] = Int32(max(self._whole(l) - 1, 0))
                room[at + 2 * u + 1] = Int32(self._whole(up))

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

    def __init__(out self, n: Int, tables: List[Int32], var values: StWords[DType.uint64, Self.DEVICE], most: Int) raises:
        """`tables` x's words, `values` A's by columns, `most` a factor's first storage. The run's state is zeros: no
        level done, no entry, no stop."""
        self.n = n
        self.ran = LU_RAN_DEVICE if Self.DEVICE else LU_RAN_HOST
        self.x = sp_sent[DType.int32, Self.DEVICE](tables, len(tables))
        self.z = StWords[DType.int32, Self.DEVICE](CZ_TABLES * n)
        self.li = StWords[DType.int32, Self.DEVICE](most, 0, False)
        self.lv = StWords[DType.uint64, Self.DEVICE](most, 0, False)
        self.ui = StWords[DType.int32, Self.DEVICE](most, 0, False)
        self.uv = StWords[DType.uint64, Self.DEVICE](most, 0, False)
        self.c = values^
        self.w = StWords[DType.uint64, Self.DEVICE](CW_TABLES * n, 0, False)
        self.room = StWords[DType.int32, Self.DEVICE](2 * n, 0, False)
        self.count = StWords[DType.int32, Self.DEVICE](CS_WORDS + 4 * n)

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
                a.tol_u, Int64(a.cap_l), Int64(a.cap_u), Int64(a.run), grid_dim=_grid(units), block_dim=GE_TPB)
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
    """Room for `needed` entries of a factor, half as much again as it had or more, its first `held` kept. The new room is
    weighed against the column's memory before it is asked for: half as much again when that fits, else what is needed,
    else a refusal in words. Waits."""
    if needed > _MOST_ENTRIES:
        raise Error("MemoryError: mojolearn.sparse.linalg: a factor has more than 2^31 - 1 entries")
    var most = min(max(needed, idx.count + idx.count // 2), _MOST_ENTRIES)
    var free = lu_free_bytes[DEVICE]()
    if free > 0:
        comptime if not DEVICE:  # (the whole memory: what the run holds of both factors is taken from it)
            free -= _ENTRY_BYTES * (idx.count + run.li.count + run.ui.count)
        if _ENTRY_BYTES * most > free:
            most = needed
        if _ENTRY_BYTES * most > free:
            raise Error("MemoryError: mojolearn.sparse.linalg: the factorization fills in: a factor needs room for "
                + String(needed) + " entries, " + String(_ENTRY_BYTES * needed) + " bytes, and " + String(max(free, 0))
                + " are free; another ordering of the matrix' rows and columns may fill in less")
    var more_idx = StWords[DType.int32, DEVICE](most, 0, False)
    var more_val = StWords[DType.uint64, DEVICE](most, 0, False)
    run.launch[CL_MOVE](held, 1, ClArgs(run.n, 0, D64_ZERO, D64_ZERO, D64_ZERO), idx.at(), val.at(), more_idx.at(),
                        more_val.at())
    st_wait[DEVICE]()
    swap(idx, more_idx)
    swap(val, more_val)


def _by_columns[THERE: Bool](turned: SpCsr, tree: ColumnTree, mut tables: List[Int32], mut values: SpD64,
                             mut sources: List[Int32]):
    """A's entries by the columns of the tree: their offsets and rows (by `turn`) to `tables`, their values; or (THERE: the
    values are on the device) which of A's each is, to `sources`."""
    var n = tree.n
    var offsets = CX_OFFSETS * n
    for k in range(n):  # driver-loop: prefix sum over columns (serial by nature: each offset needs the previous)
        var one = Int(tree.column[k])
        tables[offsets + k + 1] = tables[offsets + k] + turned.ptr.host[one + 1] - turned.ptr.host[one]
    var tasks = sp_tasks(n, turned.nnz() + n)
    var chunk = host_predict_chunk(n, tasks)

    def part(t: Int) {mut tables, mut values, mut sources, imm turned, imm tree, imm offsets, imm n, imm chunk}:
        for k in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's columns
            var one = Int(tree.column[k])
            var first = Int(turned.ptr.host[one])
            var at = Int(tables[offsets + k])
            for e in range(Int(turned.ptr.host[one + 1]) - first):
                tables[offsets + n + 1 + at + e] = Int32(tree.turn[Int(turned.idx.host[first + e])])
                comptime if THERE:
                    sources[at + e] = turned.sources[first + e]
                else:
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
    var levels = tree.levels
    made.levels = levels
    var entries = a.nnz()
    var tables = List[Int32](length=(CX_OFFSETS + 1) * n + 1 + entries, fill=Int32(0))
    for k in range(n):  # small-loop(five numbers a column, beside the symbolic step's)
        tables[CX_BASE * n + k] = Int32(tree.row_at[k - tree.below[k] + 1])
        tables[CX_END * n + k] = Int32(tree.row_at[k + 1])
        tables[CX_DIAGONAL * n + k] = Int32(tree.turn[Int(tree.column[k])])
        tables[CX_ORDER * n + k] = Int32(plan.order[k])
        tables[CX_NAME * n + k] = Int32(tree.row_of[k])
    var there = len(a.there) > 0 and entries > 0  # (A's values lie on the device: they are put in this order there)
    var values = SpD64(1 if there else entries, 0, False)
    var sources = List[Int32](unsafe_uninit_length=entries if there else 0)
    if there:
        _by_columns[True](turned, tree, tables, values, sources)
    else:
        _by_columns[False](turned, tree, tables, values, sources)
    var by_column: StWords[DType.uint64, DEVICE]
    if there:
        by_column = values_gathered[DEVICE](a.there[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](),
                                            sources, entries)
    else:
        by_column = sp_sent[DType.uint64, DEVICE](values.host, entries)
    var run = _ColumnRun[DEVICE](n, tables, by_column^, entries + n)
    var rooms = _Rooms(rules, n, entries)
    # the rooms or the tolerances of a level are made from what the levels before kept: a segment is one level
    var by_counts = rules.share == DROP_AREA or rules.dynamic
    var threshold = dw(rules.threshold)
    var found = SpI32(CS_WORDS)   # the run's state, as the host read it last
    var none: List[Int32] = [Int32(0)]
    var in_l = 0
    var in_u = 0
    var level = 0
    var roomed = 0                # the levels whose rooms the device has
    while level < levels:  # driver-loop: over the segments of the schedule (module note NO HOST READ A LEVEL)
        var last = level + 1 if by_counts else min(levels, level + CL_SEGMENT)
        var room = List[Int32](length=2 * max(plan.at[last] - plan.at[min(roomed, last)], 1), fill=Int32(0))
        if last > roomed:
            var first_place = plan.at[roomed]
            for l in range(roomed, last):  # driver-loop: over the segment's levels (two numbers a column, on the host)
                var o1 = plan.at[l]
                var width = plan.at[l + 1] - o1
                var own = List[Int](capacity=width)
                for u in range(width):  # small-loop(one number a column of the level)
                    var at = CX_OFFSETS * n + plan.order[o1 + u]
                    own.append(Int(tables[at + 1] - tables[at]))
                rooms.level(o1, own, room, 2 * (o1 - first_place))
            sp_send(run.room, room, 2 * (plan.at[last] - first_place), 2 * first_place)
            roomed = last
        var tol_l = dw(rooms.tol_l)
        var tol_u = dw(rooms.tol_u)
        var work = 16 * ((in_l + entries) // n + 1)
        var l = level
        while l < last:  # driver-loop: over the segment's levels, a run of one-column levels at a time
            var o1 = plan.at[l]
            var width = plan.at[l + 1] - o1
            if width == 1:
                var chain = 1
                while l + chain < last and chain < CL_CHAIN_MOST and plan.at[l + chain + 1] - plan.at[l + chain] == 1:
                    chain += 1
                var args = ClArgs(n, o1, threshold, tol_l, tol_u, run.li.count, run.ui.count, chain)
                comptime for m in range(4):
                    if rules.milu == m:
                        if rules.interp:
                            run.level[CL_CHAIN_INTERP + CL_MILU * m](1, work * chain, args)
                        else:
                            run.level[CL_CHAIN + CL_MILU * m](1, work * chain, args)
                l += chain
            else:
                var args = ClArgs(n, o1, threshold, tol_l, tol_u, run.li.count, run.ui.count, width)
                comptime for m in range(4):
                    if rules.milu == m:
                        if rules.interp:
                            run.level[CL_COLUMN_INTERP + CL_MILU * m](width, work, args)
                        else:
                            run.level[CL_COLUMN + CL_MILU * m](width, work, args)
                run.level[CL_PLACE](1, width, args)
                run.level[CL_PACK](width, work, args)
                l += 1
        # the segment's one read: six words
        var before_l = in_l
        var before_u = in_u
        var before = level
        sp_fetched(run.count, found.host, CS_WORDS)
        st_wait[DEVICE]()
        _ = len(room)  # read by the upload the wait ended
        if found.host[CS_STOP] == Int32(CS_FULL):
            # the level after the `CS_DONE` done did not fit: room for it, its columns placed and packed from the
            # work array where they still are, and its state read (rare: the storage grows by half at least)
            var full = Int(found.host[CS_DONE])
            var held_l = Int(found.host[CS_END_L])
            var held_u = Int(found.host[CS_END_U])
            if Int(found.host[CS_NEED_L]) > run.li.count:
                var idx = StWords[DType.int32, DEVICE](1)
                var val = StWords[DType.uint64, DEVICE](1)
                swap(idx, run.li)
                swap(val, run.lv)
                _grown[DEVICE](run, idx, val, held_l, Int(found.host[CS_NEED_L]))
                swap(idx, run.li)
                swap(val, run.lv)
            if Int(found.host[CS_NEED_U]) > run.ui.count:
                var idx = StWords[DType.int32, DEVICE](1)
                var val = StWords[DType.uint64, DEVICE](1)
                swap(idx, run.ui)
                swap(val, run.uv)
                _grown[DEVICE](run, idx, val, held_u, Int(found.host[CS_NEED_U]))
                swap(idx, run.ui)
                swap(val, run.uv)
            sp_send(run.count, none, 1, CS_STOP)
            var o1 = plan.at[full]
            var width = plan.at[full + 1] - o1
            var again = ClArgs(n, o1, threshold, tol_l, tol_u, run.li.count, run.ui.count, width)
            run.level[CL_PLACE](1, width, again)
            run.level[CL_PACK](width, work, again)
            sp_fetched(run.count, found.host, CS_WORDS)
            st_wait[DEVICE]()
            if found.host[CS_STOP] == Int32(CS_FULL):
                raise Error("MemoryError: mojolearn.sparse.linalg: a factor has more than 2^31 - 1 entries")
        if found.host[CS_STOP] == Int32(CS_SINGULAR):
            made.ran = run.ran
            return made^
        level = Int(found.host[CS_DONE])
        in_l = Int(found.host[CS_END_L])
        in_u = Int(found.host[CS_END_U])
        if by_counts:
            rooms.done(plan.at[level], in_l - before_l + plan.at[level] - plan.at[before], in_u - before_u)
    # the answer: the factors, the pivots' rows and words, and every column's places and counts, read once
    var li = SpI32(in_l, 0, False)
    var lv = SpD64(in_l, 0, False)
    var ui = SpI32(in_u, 0, False)
    var uv = SpD64(in_u, 0, False)
    var state = SpI32(CZ_TABLES * n, 0, False)
    var words = SpD64(CW_TABLES * n, 0, False)
    var placed = SpI32(CS_WORDS + 4 * n, 0, False)
    if in_l > 0:
        sp_fetched(run.li, li.host, in_l)
        sp_fetched(run.lv, lv.host, in_l)
    if in_u > 0:
        sp_fetched(run.ui, ui.host, in_u)
        sp_fetched(run.uv, uv.host, in_u)
    sp_fetched(run.z, state.host, CZ_TABLES * n)
    sp_fetched(run.w, words.host, CW_TABLES * n)
    sp_fetched(run.count, placed.host, CS_WORDS + 4 * n)
    st_wait[DEVICE]()
    _ = len(tables)  # read by the uploads the waits ended
    _ = len(none)
    values.keep()
    made.ran = run.ran
    made.singular = False
    # where each column's entries begin and how many it has, in L and in U
    var at_l = List[Int](length=n, fill=0)
    var at_u = List[Int](length=n, fill=0)
    var of_l = List[Int](length=n, fill=0)
    var of_u = List[Int](length=n, fill=0)
    for place in range(n):  # small-loop(four numbers a column, packing the answer)
        var k = plan.order[place]
        of_l[k] = Int(placed.host[CS_WORDS + 2 * place])
        of_u[k] = Int(placed.host[CS_WORDS + 2 * place + 1])
        at_l[k] = Int(placed.host[CS_WORDS + 2 * n + 2 * place])
        at_u[k] = Int(placed.host[CS_WORDS + 2 * n + 2 * place + 1])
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
