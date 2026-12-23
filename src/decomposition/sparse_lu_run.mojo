# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE LU AND ITS SOLVES ON ONE COLUMN (lane w786, 2026-12-23): `SparseLu[DEVICE]` holds the words of one
factorization and runs the launches of decomposition/sparse_lu_cells.mojo over the fronts of a plan
(decomposition/sparse_lu_plan.mojo). DEVICE: one GPU thread a unit, on the linalg functions' process context; else a
launch is one split of its units across the host's cores. One body, so every column makes the same words.

THE FACTORIZATION goes level by level. The small fronts of a level are one launch, a front a unit. The large ones share
their launches: a panel of columns is eliminated step by step (the search in chunks of rows, the choice, the exchange, the
multipliers), then the panel's exchanges and rows of U are taken by the other columns, one unit each, and the update by
tiles. One host read in all, whether a pivot was zero, after the last level. The driver's loops are over levels, panels and
steps: each reads what the one before it wrote.

THE SOLVES go up the levels with L and down them with U, every right side at once, on the fronts where they lie: spsolve
and inv never bring a factor to the host.

LIFETIMES. A list or a word a queued copy or launch reads is a field of the run, or is named after the wait that follows.
No state: a second binary compiling this file holds nothing."""
from checks.numerics import identical_mul64
from core.d64_words import D64_ONE, D64_ZERO, dabs, dmax, dmul, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_lu_cells import (
    F_COLS, F_FACTOR, F_FIRST, F_IDS, F_LIST, F_PIVOTS, F_ROWS, LU_CUT_L, LU_CUT_U, LU_FRONT, LU_GATHER, LU_PIVOT,
    LU_PLACE, LU_PUSH, LU_RANK_L, LU_RANK_U, LU_ROW, LU_SCAN, LU_SMALL, LU_SMALL_WORDS, LU_SWAP, LU_TILE, LU_TRAIL,
    LU_UPDATE, LuArgs, SUM_CHUNKS, SUM_COLS, SUM_PIVOTS, SUM_ROWS, SUM_TILES, SV_DOWN_RECT, SV_DOWN_TRI, SV_ORDER,
    SV_PLACE, SV_UP_RECT, SV_UP_TRI, SV_ZERO, W_COLUMNS, W_DROP, W_PIVOT, lu_cell,
)
from decomposition.sparse_lu_plan import LU_SINGULAR, LuPlan, lu_plan
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_ordered, sp_tasks, sp_turned
from decomposition.structured_cells import StIntPtr, StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

#: where a run's launches were made (the entry compares it with the column it was asked for)
comptime LU_RAN_HOST = 1
comptime LU_RAN_DEVICE = 2
#: columns of a large front eliminated together when panel_size is None: a tile's update is then 32 steps a launch
comptime LU_PANEL = 32
#: columns of a relaxed subtree when relax is None: a leaf's chain of one-pivot fronts becomes one small front
comptime LU_RELAX = 8
#: words of the right sides solved together (128 MiB each of b and x)
comptime LU_SIDE_WORDS = 1 << 24


struct LuRules(Copyable, Movable):
    """What the caller asks of a factorization."""
    var spec: Int
    var threshold: Float64
    var relax: Int
    var panel: Int
    var drop: Int           # 0 a complete LU, 1 'basic', 2 'basic,column' (sparse_lu_cells.mojo DROPPING)
    var drop_tol: Float64
    var fill_factor: Float64
    var singular: String    # what a singular matrix is refused with

    def __init__(out self, spec: Int):
        """splu's defaults."""
        self.spec = spec
        self.singular = String(LU_SINGULAR)
        self.threshold = 1.0
        self.relax = LU_RELAX
        self.panel = LU_PANEL
        self.drop = 0
        self.drop_tol = 0.0
        self.fill_factor = 0.0


def luk_kernel[CELL: Int, DROP: Int](t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr, w: StPtr, y: StPtr, s: StPtr,
                                     units: Int64, o1: Int64, o2: Int64, k0: Int64, k1: Int64, fronts: Int64, n: Int64,
                                     width: Int64, at: Int64):
    """Unit u of the launch on thread u."""
    var u = _gid()
    if u < Int(units):
        lu_cell[CELL, DROP](u, LuArgs(Int(o1), Int(o2), Int(k0), Int(k1), Int(fronts), Int(n), Int(width), Int(at)), t, x,
                            z, v, w, y, s)


def lu_launch[CELL: Int, DROP: Int, DEVICE: Bool](units: Int, work: Int, a: LuArgs, t: StIntPtr, x: I32Ptr, z: I32Ptr,
                                                  v: StPtr, w: StPtr, y: StPtr, s: StPtr) raises -> Int:
    """The units of CELL, each of about `work` operations (it sizes the host's tasks); where they ran."""
    comptime if DEVICE:
        if units > 0:
            process_ctx[TD_CTX_SLOT]().enqueue_function[luk_kernel[CELL, DROP]](
                t, x, z, v, w, y, s, Int64(units), Int64(a.o1), Int64(a.o2), Int64(a.k0), Int64(a.k1), Int64(a.fronts),
                Int64(a.n), Int64(a.width), Int64(a.at), grid_dim=_grid(units), block_dim=GE_TPB)
        return LU_RAN_DEVICE
    else:
        if units > 0:
            var total = units * max(work, 1)
            var tasks = sp_tasks(units, total)
            var chunk = host_predict_chunk(units, tasks)

            def task(k: Int) {imm a, imm t, imm x, imm z, imm v, imm w, imm y, imm s, imm units, imm chunk}:
                for u in range(k * chunk, min((k + 1) * chunk, units)):  # parallel: this task's units
                    lu_cell[CELL, DROP](u, a, t, x, z, v, w, y, s)

            host_parallelize(task, tasks, total)
        return LU_RAN_HOST


struct SparseLu[DEVICE: Bool](Movable):
    var plan: LuPlan
    var rules: LuRules
    var ran: Int
    var quotas: Int  # in x: the entries a column of L and a row of U may keep, two words a pivot column
    var head: List[UInt64]  # the thresholds, kept to the wait that ends their upload
    var t: StWords[DType.int64, Self.DEVICE]
    var x: StWords[DType.int32, Self.DEVICE]
    var z: StWords[DType.int32, Self.DEVICE]
    var v: StWords[DType.uint64, Self.DEVICE]
    var w: StWords[DType.uint64, Self.DEVICE]
    #: the right sides by the rows of A, the solution by the pivot columns; the gathered factors
    var y: StWords[DType.uint64, Self.DEVICE]
    var s: StWords[DType.uint64, Self.DEVICE]

    def __init__(out self, a: SpCsr, turned: SpCsr, rules: LuRules) raises:
        """The square A (turned = A^T) factored; a zero pivot is refused with rules.singular."""
        self.rules = rules.copy()
        self.plan = lu_plan(a, turned, rules.spec, rules.relax, rules.drop == 2, rules.singular)
        self.ran = LU_RAN_DEVICE if Self.DEVICE else LU_RAN_HOST
        var n = self.plan.n
        self.quotas = len(self.plan.x)
        if rules.drop == 2:
            for k in range(n):  # small-loop(two numbers a column, beside the symbolic step's)
                var c = self.plan.column(k)
                var held = Float64(Int(turned.ptr.host[c + 1] - turned.ptr.host[c]))
                var most = Int(min(identical_mul64(rules.fill_factor, held), 2147483647.0))
                var beside = max(most - 1, 0)  # (the pivot is kept beside them)
                self.plan.x.append(Int32((beside + 1) // 2))
                self.plan.x.append(Int32(beside // 2))
        self.head = List[UInt64](length=W_COLUMNS + n, fill=D64_ZERO)
        self.head[W_PIVOT] = dw(rules.threshold)
        self.head[W_DROP] = dw(rules.drop_tol)
        self.t = StWords[DType.int64, Self.DEVICE](self.plan.t.count, Int(self.plan.t.at()))
        self.x = StWords[DType.int32, Self.DEVICE](len(self.plan.x), Int(self.plan.x.unsafe_ptr()))
        self.z = StWords[DType.int32, Self.DEVICE](len(self.plan.z), Int(self.plan.z.unsafe_ptr()))
        self.v = StWords[DType.uint64, Self.DEVICE](self.plan.values)
        self.w = StWords[DType.uint64, Self.DEVICE](W_COLUMNS + n + a.nnz(), 0, False)
        self.y = StWords[DType.uint64, Self.DEVICE](1)
        self.s = StWords[DType.uint64, Self.DEVICE](1)
        if rules.drop > 0:
            self._column_bounds(turned)
        self.w.load(Int(self.head.unsafe_ptr()), W_COLUMNS + n)
        self.w.load(Int(a.val.at()), a.nnz(), W_COLUMNS + n)
        if rules.drop == 0:
            self._factor[0](a.nnz())
        elif rules.drop == 1:
            self._factor[1](a.nnz())
        else:
            self._factor[2](a.nnz())
        var singular = self._singular()
        a.val.keep()  # read by the upload above, which that waited for
        if singular:
            raise Error(rules.singular)

    def _column_bounds(mut self, turned: SpCsr) raises:
        """drop_tol times the largest entry of each column of A, by the pivot columns."""
        var n = self.plan.n
        var bounds = SpD64(n)
        var columns = SpI32(n)
        for k in range(n):  # small-loop(one index a column)
            columns.host[k] = Int32(self.plan.column(k))
        var bp = bounds.at()
        var cp = columns.at()
        var pp = turned.ptr.at()
        var vp = turned.val.at()
        var tol = dw(self.rules.drop_tol)
        var tasks = sp_tasks(n, turned.nnz() + n)
        var chunk = host_predict_chunk(n, tasks)

        def part(task: Int) {imm bp, imm cp, imm pp, imm vp, imm tol, imm n, imm chunk}:
            for k in range(task * chunk, min((task + 1) * chunk, n)):  # parallel: this task's columns
                var top = D64_ZERO
                for e in range(Int(pp[Int(cp[k])]), Int(pp[Int(cp[k]) + 1])):
                    top = dmax(top, dabs(vp[e]))
                bp[k] = dmul(tol, top)

        host_parallelize(part, tasks)
        columns.keep()  # read through its words above
        for k in range(n):  # small-loop(one word a column)
            self.head[W_COLUMNS + k] = bounds.host[k]

    def _sum(self, kind: Int, o1: Int, o2: Int) -> Int:
        """The units of `kind` (SUM_*) in the schedule's fronts o1 .. o2 - 1."""
        var at = self.plan.fronts * LU_FRONT + kind * (self.plan.fronts + 1)
        return Int(self.plan.t.host[at + o2] - self.plan.t.host[at + o1])

    def _run[CELL: Int, DROP: Int = 0](mut self, units: Int, work: Int, a: LuArgs) raises:
        self.ran = lu_launch[CELL, DROP, Self.DEVICE](units, work, a, self.t.at(), self.x.at(), self.z.at(), self.v.at(),
                                                      self.w.at(), self.y.at(), self.s.at())

    def _args(self, o1: Int, o2: Int, k0: Int = 0, k1: Int = 0, width: Int = 1, at: Int = 0) -> LuArgs:
        return LuArgs(o1, o2, k0, k1, self.plan.fronts, self.plan.n, width, at)

    def _factor[DROP: Int](mut self, entries: Int) raises:
        self._run[LU_PLACE](entries, 1, self._args(0, 0, at=self.plan.places))
        for level in range(len(self.plan.small_at)):  # driver-loop: over the levels of the elimination tree
            var o1 = self.plan.level_at[level]
            var middle = self.plan.small_at[level]
            var o2 = self.plan.level_at[level + 1]
            self._run[LU_SMALL, DROP](middle - o1, LU_SMALL_WORDS, self._args(o1, middle, at=self.quotas))
            if middle < o2:
                self._large[DROP](middle, o2)

    def _large[DROP: Int](mut self, o1: Int, o2: Int) raises:
        """The fronts o1 .. o2 - 1 of the schedule, the ones with the most pivots first, and what they leave."""
        # (a quota is taken of a whole row of U, so the panel is then one column)
        var panel = 1 if DROP == 2 else self.rules.panel
        var live = o2
        var k0 = 0
        while live > o1:  # driver-loop: over the panels
            while live > o1 and self.plan.pivots[live - 1] <= k0:
                live -= 1
            if live == o1:
                break
            var k1 = k0 + panel
            var inner = live
            for k in range(k0, k1):  # driver-loop: over the panel's steps
                while inner > o1 and self.plan.pivots[inner - 1] <= k:
                    inner -= 1
                if inner == o1:
                    break
                var step = self._args(o1, inner, k, k1, panel, self.quotas)
                self._run[LU_SCAN](self._sum(SUM_CHUNKS, o1, inner), 128, step)
                self._run[LU_PIVOT](inner - o1, 64, step)
                self._run[LU_SWAP, DROP]((inner - o1) * panel, 8, step)
                self._run[LU_ROW, DROP](self._sum(SUM_ROWS, o1, inner), panel + 8, step)
                comptime if DROP == 2:
                    self._run[LU_RANK_L](self._sum(SUM_ROWS, o1, inner), 64, step)
                    self._run[LU_CUT_L](self._sum(SUM_ROWS, o1, inner), 4, step)
            var whole = self._args(o1, live, k0, k1, panel, self.quotas)
            self._run[LU_TRAIL, DROP](self._sum(SUM_COLS, o1, live), panel * panel // 2 + 8, whole)
            comptime if DROP == 2:
                self._run[LU_RANK_U](self._sum(SUM_COLS, o1, live), 64, whole)
                self._run[LU_CUT_U](self._sum(SUM_COLS, o1, live), 4, whole)
            self._run[LU_UPDATE](self._sum(SUM_TILES, o1, live), panel * LU_TILE, whole)
            k0 = k1
        self._run[LU_PUSH](self._sum(SUM_ROWS, o1, o2), 64, self._args(o1, o2))

    def _singular(mut self) raises -> Bool:
        """Whether a pivot was zero; the wait that ends the factorization."""
        var flag = SpI32(1)
        self.z.store(Int(flag.at()), 1)
        st_wait[Self.DEVICE]()
        return flag.host[0] != Int32(0)

    # ------------------------------------------------------------ the solves

    def sides(self, count: Int) -> Int:
        """How many of `count` right sides are solved together."""
        return max(min(count, LU_SIDE_WORDS // max(self.plan.n, 1)), 1)

    def open_sides(mut self, width: Int) raises:
        """Room for `width` right sides."""
        var y = StWords[DType.uint64, Self.DEVICE](self.plan.n * width, 0, False)
        var s = StWords[DType.uint64, Self.DEVICE](self.plan.n * width, 0, False)
        swap(self.y, y)
        swap(self.s, s)
        st_wait[Self.DEVICE]()  # (no launch reads the words let go)

    def solve(mut self, width: Int) raises:
        """The `width` right sides in y, n rows of them, become the solutions, by the columns of A."""
        var levels = len(self.plan.small_at)
        for level in range(levels):  # driver-loop: over the levels, the children first
            var a = self._args(self.plan.level_at[level], self.plan.level_at[level + 1], width=width)
            self._run[SV_DOWN_TRI]((a.o2 - a.o1) * width, 32, a)
            self._run[SV_DOWN_RECT](self._sum(SUM_ROWS, a.o1, a.o2) * width, 16, a)
        for back in range(levels):  # driver-loop: over the levels, the parents first
            var level = levels - 1 - back
            var a = self._args(self.plan.level_at[level], self.plan.level_at[level + 1], width=width)
            self._run[SV_UP_RECT](self._sum(SUM_PIVOTS, a.o1, a.o2) * width, 16, a)
            self._run[SV_UP_TRI]((a.o2 - a.o1) * width, 32, a)
        self._run[SV_ORDER](self.plan.n * width, 1, self._args(0, 0, width=width))

    # ------------------------------------------------------------ the factors

    def factors(mut self, mut low: SpCsr, mut up: SpCsr, mut perm_r: SpI32, mut perm_c: SpI32) raises:
        """L (its ones stored) and U as CSR matrices without the zeros of the fronts, and SciPy's two permutations: row
        i of A is row perm_r[i] of L U, column j its column perm_c[j]."""
        var n = self.plan.n
        var fronts = self.plan.fronts
        var made = StWords[DType.uint64, Self.DEVICE](self.plan.factors, 0, False)
        swap(self.s, made)
        self._run[LU_GATHER](self._sum(SUM_ROWS, 0, fronts), 32, self._args(0, fronts))
        var words = SpD64(self.plan.factors, 0, False)
        var state = SpI32(len(self.plan.z), 0, False)
        self.s.store(Int(words.at()), self.plan.factors)
        self.z.store(Int(state.at()), len(self.plan.z))
        st_wait[Self.DEVICE]()
        made.keep()
        # packing the answer: every pass is one task a run of fronts
        var labels = SpI32(n, Int(self.plan.label.unsafe_ptr()))
        var lists = SpI32(len(self.plan.x), Int(self.plan.x.unsafe_ptr()))
        var rows = SpI32(n)
        for k in range(n):  # small-loop(one index a column)
            perm_c.host[self.plan.column(k)] = labels.host[k]
        var of_low = SpI32(n + 1)
        var of_up = SpI32(n + 1)
        var tp = self.plan.t.at()
        var xp = lists.at()
        var zp = state.at()
        var gp = words.at()
        var lp = labels.at()
        var rp = rows.at()
        var np_low = of_low.at()
        var np_up = of_up.at()
        var tasks = sp_tasks(fronts, self.plan.factors + n)
        var chunk = host_predict_chunk(fronts, tasks)

        def name(task: Int) {imm tp, imm zp, imm lp, imm rp, imm fronts, imm chunk}:
            for g in range(task * chunk, min((task + 1) * chunk, fronts)):  # parallel: this task's fronts
                var f = tp + g * LU_FRONT
                for k in range(Int(f[F_PIVOTS])):
                    rp[Int(zp[Int(f[F_IDS]) + k])] = lp[Int(f[F_FIRST]) + k]

        host_parallelize(name, tasks)

        def count(task: Int) {imm tp, imm gp, imm lp, imm np_low, imm np_up, imm fronts, imm chunk}:
            for g in range(task * chunk, min((task + 1) * chunk, fronts)):  # parallel: this task's fronts
                var f = tp + g * LU_FRONT
                var np = Int(f[F_PIVOTS])
                var nc = Int(f[F_COLS])
                var b = gp + Int(f[F_FACTOR])
                for k in range(np):
                    var right = 1
                    for j in range(k + 1, nc):
                        if dabs(b[k * nc + j]) != D64_ZERO:
                            right += 1
                    var under = 1
                    for i in range(k + 1, Int(f[F_ROWS])):
                        if dabs(b[_multiplier(i, k, np, nc)]) != D64_ZERO:
                            under += 1
                    var label = Int(lp[Int(f[F_FIRST]) + k])
                    np_up[label + 1] = Int32(right)
                    np_low[label + 1] = Int32(under)

        host_parallelize(count, tasks)
        var total_low = 0
        var total_up = 0
        for k in range(n):  # driver-loop: prefix sums (serial by nature: each offset needs the previous)
            total_low += Int(of_low.host[k + 1])
            total_up += Int(of_up.host[k + 1])
            if max(total_low, total_up) > 2147483647:
                raise Error("MemoryError: mojolearn.sparse.linalg: a factor has more than 2^31 - 1 entries")
            of_low.host[k + 1] = Int32(total_low)
            of_up.host[k + 1] = Int32(total_up)
        var under = SpCsr(n, n, total_low)  # L by its columns
        var right = SpCsr(n, n, total_up)
        var ui = under.idx.at()
        var uv = under.val.at()
        var ri = right.idx.at()
        var rv = right.val.at()

        def fill(task: Int) {imm tp, imm xp, imm zp, imm gp, imm lp, imm rp, imm np_low, imm np_up, imm ui, imm uv,
                             imm ri, imm rv, imm fronts, imm chunk}:
            for g in range(task * chunk, min((task + 1) * chunk, fronts)):  # parallel: this task's fronts
                var f = tp + g * LU_FRONT
                var np = Int(f[F_PIVOTS])
                var nc = Int(f[F_COLS])
                var b = gp + Int(f[F_FACTOR])
                var list = xp + Int(f[F_LIST])
                var ids = zp + Int(f[F_IDS])
                for k in range(np):
                    var label = Int(lp[Int(f[F_FIRST]) + k])
                    var at = Int(np_up[label])
                    for j in range(k, nc):
                        if j == k or dabs(b[k * nc + j]) != D64_ZERO:
                            ri[at] = lp[Int(list[j])]
                            rv[at] = b[k * nc + j]
                            at += 1
                    at = Int(np_low[label])
                    ui[at] = Int32(label)
                    uv[at] = D64_ONE
                    for i in range(k + 1, Int(f[F_ROWS])):
                        var l = b[_multiplier(i, k, np, nc)]
                        if dabs(l) != D64_ZERO:
                            at += 1
                            ui[at] = rp[Int(ids[i])]
                            uv[at] = l

        host_parallelize(fill, tasks)
        swap(under.ptr, of_low)
        swap(right.ptr, of_up)
        low = sp_turned(under)
        up = sp_ordered(right^)
        swap(perm_r, rows)
        words.keep()  # read through their words above
        state.keep()
        labels.keep()
        lists.keep()


@always_inline
def _multiplier(i: Int, k: Int, np: Int, nc: Int) -> Int:
    """Where the gathered factor of a front keeps the multiplier of row i at step k (LU_GATHER)."""
    return i * nc + k if i < np else np * nc + (i - np) * np + k
