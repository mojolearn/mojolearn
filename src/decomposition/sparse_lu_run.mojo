# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE LU BY FRONTS AND ITS SOLVES ON ONE COLUMN (lanes w786 and w791, 2026-12-23): `SparseLu[DEVICE]` holds the
words of one factorization and runs the launches of decomposition/sparse_lu_cells.mojo over the fronts of a plan
(decomposition/sparse_lu_plan.mojo). DEVICE: one GPU thread a unit, on the linalg functions' process context; else a
launch is one split of its units across the host's cores. One body, so every column makes the same words.

THE FACTORIZATION goes level by level. The small fronts of a level are one launch, a front a unit. The large ones share
their launches: a panel of columns is eliminated step by step (the search in chunks of rows, the choice, the exchange, the
multipliers), then the panel's exchanges and rows of U are taken by the other columns, one unit each, and the update by
tiles. One host read in all, whether a pivot was zero, after the last level. The driver's loops are over levels, panels and
steps: each reads what the one before it wrote.

A SINGULAR matrix is said (`singular`), not raised: spsolve warns of it and the factorizations refuse it. A plan too wide
for fronts (`plan.wide`) makes no factorization here: decomposition/sparse_square_run.mojo takes it by columns.

THE SOLVES go up the levels with L and down them with U, every right side at once, on the fronts where they lie: spsolve
and inv never bring a factor to the host. LAUNCHES: the subtrees of few words take one each way whatever their levels; above
them a level takes two (its fronts of few words, down and up), two more when it has other small fronts, and four a block
of columns of its largest front; and one puts the solution in order. A small front is one thread a right side; a large one is solved by blocks of
the panel's columns, a thread a row, with the words one thread would make (decomposition/sparse_lu_cells.mojo ONE ORDER
A ROW): no stage of a solve walks a large front in one thread.

THE PERMUTATIONS ARE SciPy's (its SuperLU object, scipy/sparse/linalg/_dsolve/_add_newdocs.py: Pr = csc((ones, (perm_r,
arange))), Pc = csc((ones, (arange, perm_c))), Pr A Pc = L U): row i of A is row perm_r[i] of L U and column j of A its
column perm_c[j]. So A x = b is L U w = (b by perm_r), x[j] = w[perm_c[j]]; and A^T x = b ('T', and 'H' of a real
matrix) is U^T L^T w = (b by perm_c), x[i] = w[perm_r[i]] (decomposition/sparse_square_run.mojo `FactorPlan`). With
permc_spec='NATURAL' perm_c is the identity, as SciPy's is (it sets SuperLU's SymmetricMode for it, which leaves the
columns unpostordered). `_packed` names a row by the pivot column it was the pivot of; a multiplier's row and an entry
of U's column are of ancestors of the pivot's column, whose names ascend, so L is lower and U upper triangular.

LIFETIMES. A list or a word a queued copy or launch reads is a field of the run, or is named after the wait that follows.
No state: a second binary compiling this file holds nothing."""
from std.ffi import c_int, external_call
from std.sys.info import CompilationTarget
from core.d64_words import D64_ONE, D64_ZERO, dabs, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_lu_cells import (
    F_COLS, F_FACTOR, F_FIRST, F_IDS, F_LIST, F_PIVOTS, F_ROWS, LU_FRONT, LU_GATHER, LU_PIVOT, LU_PLACE, LU_PUSH, LU_ROW,
    LU_RUN_WORDS, LU_SCAN, LU_SMALL, LU_SMALL_WORDS, LU_SWAP, LU_TILE, LU_TRAIL, LU_UPDATE, LuArgs, SUM_CHUNKS, SUM_COLS,
    SUM_ROWS, SUM_TILES, SV_DOWN_BLOCK, SV_DOWN_ONE, SV_DOWN_RECT, SV_DOWN_ROWS, SV_DOWN_RUN, SV_DOWN_TRI, SV_ORDER, SV_UP,
    SV_UP_BLOCK, SV_UP_OUT, SV_UP_ROWS, SV_UP_RUN, W_PIVOT, W_VALUES, lu_cell,
)
from decomposition.sparse_lu_plan import LU_MOST_AUTO, LuPlan, lu_plan
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_ordered, sp_send, sp_sent, sp_tasks, sp_turned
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
#: the parts of a column's memory of which the fronts are one, and the room where no memory is told (`lu_room`)
comptime LU_ROOM_DEVICE = 4
comptime LU_ROOM_HOST = 8
comptime LU_ROOM_UNKNOWN = 1 << 27


struct LuRules(Copyable, Movable):
    """What the caller asks of a factorization."""
    var spec: Int
    var threshold: Float64
    var relax: Int
    var panel: Int
    var most: Int  # the most words of the fronts; past it the factorization is made by columns (below 0: `lu_room`)

    def __init__(out self, spec: Int):
        """splu's defaults."""
        self.spec = spec
        self.threshold = 1.0
        self.relax = LU_RELAX
        self.panel = LU_PANEL
        self.most = LU_MOST_AUTO


def _host_bytes() -> Int:
    """The machine's memory in bytes, POSIX sysconf's pages times its page size (the two names' numbers are the
    system's: 200 and 29 on macOS, 85 and 30 on Linux); 0 where it does not say."""
    var pages: Int
    var size: Int
    comptime if CompilationTarget.is_macos():
        pages = external_call["sysconf", Int](c_int(200))  # macOS <unistd.h>: _SC_PHYS_PAGES = 200
        size = external_call["sysconf", Int](c_int(29))    # macOS <unistd.h>: _SC_PAGESIZE = 29
    else:
        pages = external_call["sysconf", Int](c_int(85))   # Linux <bits/confname.h>: _SC_PHYS_PAGES = 85
        size = external_call["sysconf", Int](c_int(30))    # Linux <bits/confname.h>: _SC_PAGESIZE = 30
    return pages * size if pages > 0 and size > 0 else 0


def lu_room[DEVICE: Bool]() raises -> Int:
    """The most words the fronts of one factorization may hold on the call's column, read once a call.

    THE RULE IS OF MEMORY, NOT OF A SIZE. On a GPU: the context's FREE bytes now (`get_memory_info`, as
    x_decomp/kit_device.mojo sizes its batches), as float64 words, over LU_ROOM_DEVICE = 4: the fronts are one part;
    the factors gathered from them when splu answers them are at most as many words, a second; A's values, the tables
    and the blocks of right sides (LU_SIDE_WORDS each) a third; the fourth is left to whatever else the process holds
    on the device. On the host: the machine's memory over LU_ROOM_HOST = 8, an eighth and not a quarter because the
    number is the whole memory and not what is free, and the host also holds the caller's matrix, the plan and the
    answer. A plan with more words is `wide` and is factored by columns, whose storage is the factors' own, so a
    matrix that fits by columns is not refused for fronts that do not. Neighbouring sizes behave alike: the rule has
    no number of rows or entries in it. Where neither says (0), LU_ROOM_UNKNOWN, 1 GiB of words."""
    var words = _host_bytes() // 8 // LU_ROOM_HOST
    comptime if DEVICE:
        var free = lu_free_bytes[DEVICE]() // 8 // LU_ROOM_DEVICE
        if free > 0:
            words = free
    return words if words > 0 else LU_ROOM_UNKNOWN


def lu_free_bytes[DEVICE: Bool]() raises -> Int:
    """What the call's column can still hold: a GPU context's free bytes now, or the machine's whole memory on the host,
    which tells no free one; 0 where it does not say."""
    comptime if DEVICE:
        var mem = process_ctx[TD_CTX_SLOT]().get_memory_info()
        return Int(mem[0])
    else:
        return _host_bytes()


def luk_kernel[CELL: Int](t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr, w: StPtr, y: StPtr, s: StPtr, units: Int64,
                          o1: Int64, o2: Int64, k0: Int64, k1: Int64, fronts: Int64, n: Int64, width: Int64, at: Int64):
    """Unit u of the launch on thread u."""
    var u = _gid()
    if u < Int(units):
        lu_cell[CELL](u, LuArgs(Int(o1), Int(o2), Int(k0), Int(k1), Int(fronts), Int(n), Int(width), Int(at)), t, x, z, v,
                      w, y, s)


def lu_launch[CELL: Int, DEVICE: Bool](units: Int, work: Int, a: LuArgs, t: StIntPtr, x: I32Ptr, z: I32Ptr, v: StPtr,
                                       w: StPtr, y: StPtr, s: StPtr) raises -> Int:
    """The units of CELL, each of about `work` operations (it sizes the host's tasks); where they ran."""
    comptime if DEVICE:
        if units > 0:
            process_ctx[TD_CTX_SLOT]().enqueue_function[luk_kernel[CELL]](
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
                    lu_cell[CELL](u, a, t, x, z, v, w, y, s)

            host_parallelize(task, tasks, total)
        return LU_RAN_HOST


def _clear[DEVICE: Bool](mut words: StWords[DType.uint64, DEVICE]) raises:
    """Zeros, where the words are: one fill of the buffer, or one split of the host's list."""
    comptime if DEVICE:
        words.held[0].enqueue_fill(UInt64(0))
    else:
        var count = words.count
        var tasks = sp_tasks(count, count)
        var chunk = host_predict_chunk(count, tasks)
        var at = words.at()

        def part(t: Int) {imm at, imm count, imm chunk}:
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
                at[unsafe_offset=k] = UInt64(0)

        host_parallelize(part, tasks)
        _ = len(words.host)  # written through its address above


struct SparseLu[DEVICE: Bool](Movable):
    var plan: LuPlan
    var rules: LuRules
    var ran: Int
    #: no factorization: the matrix is singular, by its structure or by a zero pivot
    var singular: Bool
    var head: List[UInt64]  # the threshold, kept to the wait that ends its upload
    var t: StWords[DType.int64, Self.DEVICE]
    var x: StWords[DType.int32, Self.DEVICE]
    var z: StWords[DType.int32, Self.DEVICE]
    var v: StWords[DType.uint64, Self.DEVICE]
    var w: StWords[DType.uint64, Self.DEVICE]
    #: the right sides by the rows of A, the solution by the pivot columns; the gathered factors
    var y: StWords[DType.uint64, Self.DEVICE]
    var s: StWords[DType.uint64, Self.DEVICE]

    def __init__(out self, a: SpCsr, turned: SpCsr, rules: LuRules) raises:
        """The square A (turned = A^T) factored, unless it is `singular` or its plan `wide`."""
        var own = rules.copy()
        if rules.most < 0:
            own.most = lu_room[Self.DEVICE]()  # (one read of the column's memory a factorization)
        self = Self(a, own, lu_plan(a, turned, rules.spec, rules.relax, own.most))

    def __init__(out self, a: SpCsr, rules: LuRules, var plan: LuPlan) raises:
        """The same on a plan that is there: `lu_plan`'s of A's structure under `rules`."""
        self.rules = rules.copy()
        self.plan = plan^
        self.ran = LU_RAN_DEVICE if Self.DEVICE else LU_RAN_HOST
        self.singular = self.plan.singular
        var made = not (self.plan.singular or self.plan.wide)
        self.head = List[UInt64](length=W_VALUES, fill=D64_ZERO)
        self.head[W_PIVOT] = dw(rules.threshold)
        self.t = sp_sent[DType.int64, Self.DEVICE](self.plan.t.host, self.plan.t.count)
        self.x = sp_sent[DType.int32, Self.DEVICE](self.plan.x, len(self.plan.x))
        self.z = sp_sent[DType.int32, Self.DEVICE](self.plan.z, len(self.plan.z))
        self.v = StWords[DType.uint64, Self.DEVICE](self.plan.values)
        self.w = StWords[DType.uint64, Self.DEVICE](W_VALUES + (a.nnz() if made else 0), 0, False)
        self.y = StWords[DType.uint64, Self.DEVICE](1)
        self.s = StWords[DType.uint64, Self.DEVICE](1)
        if not made:
            st_wait[Self.DEVICE]()  # (the uploads above read the plan)
            return
        sp_send(self.w, self.head, W_VALUES)
        self._numbers(a)

    def remake(mut self, a: SpCsr) raises:
        """The factorization again, of a matrix of the same structure, entry for entry, with other values: the plan, its tables, the
        fronts' room and the right sides stay. Waits."""
        if self.plan.singular or self.plan.wide:
            return
        sp_send(self.z, self.plan.z, len(self.plan.z))  # (the state a factorization starts from)
        _clear(self.v)
        self._numbers(a)

    def _numbers(mut self, a: SpCsr) raises:
        """The values of A to the run, and their factorization from the plan's first state. Waits."""
        if len(a.there) > 0:  # (values on the device: one copy there)
            self.w.load_from(Int(a.there[0].unsafe_ptr()), a.nnz(), W_VALUES, True)
        else:
            sp_send(self.w, a.val.host, a.nnz(), W_VALUES)
        self._factor(a.nnz())
        self.singular = self._zero_pivot()
        a.val.keep()  # read by the upload above, which that waited for, as `there` is
        _ = len(a.there)

    def _sum(self, kind: Int, o1: Int, o2: Int) -> Int:
        """The units of `kind` (SUM_*) in the schedule's fronts o1 .. o2 - 1."""
        var at = self.plan.fronts * LU_FRONT + kind * (self.plan.fronts + 1)
        return Int(self.plan.t.host[at + o2] - self.plan.t.host[at + o1])

    def _run[CELL: Int](mut self, units: Int, work: Int, a: LuArgs) raises:
        self.ran = lu_launch[CELL, Self.DEVICE](units, work, a, self.t.at(), self.x.at(), self.z.at(), self.v.at(),
                                                self.w.at(), self.y.at(), self.s.at())

    def _args(self, o1: Int, o2: Int, k0: Int = 0, k1: Int = 0, width: Int = 1, at: Int = 0) -> LuArgs:
        return LuArgs(o1, o2, k0, k1, self.plan.fronts, self.plan.n, width, at)

    def _factor(mut self, entries: Int) raises:
        self._run[LU_PLACE](entries, 1, self._args(0, 0, at=self.plan.places))
        for level in range(len(self.plan.small_at)):  # driver-loop: over the levels of the elimination tree
            var o1 = self.plan.level_at[level]
            var middle = self.plan.small_at[level]
            var o2 = self.plan.level_at[level + 1]
            self._run[LU_SMALL](middle - o1, LU_SMALL_WORDS, self._args(o1, middle))
            if middle < o2:
                self._large(middle, o2)

    def _large(mut self, o1: Int, o2: Int) raises:
        """The fronts o1 .. o2 - 1 of the schedule, the ones with the most pivots first, and what they leave."""
        var panel = self.rules.panel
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
                var step = self._args(o1, inner, k, k1, panel)
                self._run[LU_SCAN](self._sum(SUM_CHUNKS, o1, inner), 128, step)
                self._run[LU_PIVOT](inner - o1, 64, step)
                self._run[LU_SWAP]((inner - o1) * panel, 8, step)
                self._run[LU_ROW](self._sum(SUM_ROWS, o1, inner), panel + 8, step)
            var whole = self._args(o1, live, k0, k1, panel)
            self._run[LU_TRAIL](self._sum(SUM_COLS, o1, live), panel * panel // 2 + 8, whole)
            self._run[LU_UPDATE](self._sum(SUM_TILES, o1, live), panel * LU_TILE, whole)
            k0 = k1
        self._run[LU_PUSH](self._sum(SUM_ROWS, o1, o2), 64, self._args(o1, o2))

    def _zero_pivot(mut self) raises -> Bool:
        """Whether a pivot was zero; the wait that ends the factorization."""
        var flag = SpI32(1)
        sp_fetched(self.z, flag.host, 1)
        st_wait[Self.DEVICE]()
        return flag.host[0] != Int32(0)

    # ------------------------------------------------------------ the solves

    def open_sides(mut self, width: Int) raises:
        """Room for `width` right sides."""
        var y = StWords[DType.uint64, Self.DEVICE](self.plan.n * width, 0, False)
        var s = StWords[DType.uint64, Self.DEVICE](self.plan.n * width, 0, False)
        swap(self.y, y)
        swap(self.s, s)
        st_wait[Self.DEVICE]()  # (no launch reads the words let go)
        y.keep()
        s.keep()

    def solve(mut self, width: Int) raises:
        """The `width` right sides in y, n rows of them, become the solutions, by the columns of A."""
        self.sweep(width)
        self._run[SV_ORDER](self.plan.n * width, 1, self._args(0, 0, width=width))

    def sweep(mut self, width: Int) raises:
        """The solutions of the `width` right sides in y, in s by the pivot columns: row k of them is that of A's column
        `plan.column(k)`, the word of x at `plan.fronts + k` (y is written over)."""
        var levels = len(self.plan.small_at)
        var panel = self.rules.panel
        # the subtrees of few words, one thread each a right side: every level inside them in this one launch
        var runs = self._args(0, 0, width=width, at=self.plan.runs_at)
        self._run[SV_DOWN_RUN](self.plan.runs * width, LU_RUN_WORDS // 2, runs)
        for level in range(levels):  # driver-loop: over the levels, the children first
            var o1 = self.plan.run_end[level]
            var short = self.plan.short_end[level]
            var middle = self.plan.small_at[level]
            var o2 = self.plan.level_at[level + 1]
            # a front of few words: one thread a right side walks all its rows
            self._run[SV_DOWN_ONE]((short - o1) * width, LU_RUN_WORDS // 4, self._args(o1, short, width=width))
            # a small front: one thread a right side walks its pivot rows, then a thread a row
            var a = self._args(short, middle, width=width)
            self._run[SV_DOWN_TRI]((middle - short) * width, 32, a)
            self._run[SV_DOWN_RECT](self._sum(SUM_ROWS, short, middle) * width, 16, a)
            # the large ones, the most pivots first, by blocks of columns: the block's triangle, then every row below
            var live = o2
            var k0 = 0
            while True:  # driver-loop: over the blocks of columns (each reads what the one before wrote)
                while live > middle and self.plan.pivots[live - 1] <= k0:
                    live -= 1
                if live == middle:
                    break
                var block = self._args(middle, live, k0, k0 + panel, width)
                self._run[SV_DOWN_BLOCK]((live - middle) * width, panel * panel // 2 + 8, block)
                self._run[SV_DOWN_ROWS](self._sum(SUM_ROWS, middle, live) * width, panel + 8, block)
                k0 += panel
        for back in range(levels):  # driver-loop: over the levels, the parents first
            var level = levels - 1 - back
            var o1 = self.plan.run_end[level]
            var middle = self.plan.small_at[level]
            var o2 = self.plan.level_at[level + 1]
            self._run[SV_UP]((middle - o1) * width, 48, self._args(o1, middle, width=width))
            if middle < o2:
                # the large ones: every pivot row's later columns, then the blocks of columns from the last
                self._run[SV_UP_OUT](self._sum(SUM_ROWS, middle, o2) * width, 16, self._args(middle, o2, width=width))
                var live = middle
                var k0 = ((self.plan.pivots[middle] - 1) // panel) * panel
                while k0 >= 0:  # driver-loop: over the blocks of columns, the last first
                    while live < o2 and self.plan.pivots[live] > k0:
                        live += 1
                    var block = self._args(middle, live, k0, k0 + panel, width)
                    self._run[SV_UP_BLOCK]((live - middle) * width, panel * panel // 2 + 8, block)
                    self._run[SV_UP_ROWS](self._sum(SUM_ROWS, middle, live) * width, panel + 8, block)
                    k0 -= panel
        self._run[SV_UP_RUN](self.plan.runs * width, LU_RUN_WORDS // 2, runs)

    # ------------------------------------------------------------ the factors

    def factors(mut self, mut low: SpCsr, mut up: SpCsr, mut perm_r: SpI32, mut perm_c: SpI32) raises:
        """L (its ones stored) and U as CSR matrices without the zeros of the fronts, and SciPy's two permutations: row
        i of A is row perm_r[i] of L U, column j its column perm_c[j]."""
        var fronts = self.plan.fronts
        var made = StWords[DType.uint64, Self.DEVICE](self.plan.factors, 0, False)
        swap(self.s, made)
        self._run[LU_GATHER](self._sum(SUM_ROWS, 0, fronts), 32, self._args(0, fronts))
        var words = SpD64(self.plan.factors, 0, False)
        var state = SpI32(len(self.plan.z), 0, False)
        sp_fetched(self.s, words.host, self.plan.factors)
        sp_fetched(self.z, state.host, len(self.plan.z))
        st_wait[Self.DEVICE]()
        made.keep()
        _packed(self.plan, words, state, low, up, perm_r, perm_c)


def _packed(plan: LuPlan, words: SpD64, state: SpI32, mut low: SpCsr, mut up: SpCsr, mut perm_r: SpI32,
            mut perm_c: SpI32) raises:
    """`SparseLu.factors`' answer from the gathered words and the pivots' rows. Every pass is one task a run of fronts."""
    var n = plan.n
    var fronts = plan.fronts
    for k in range(n):  # small-loop(one index a column)
        perm_c.host[plan.column(k)] = plan.label[k]
    var rows = SpI32(n)
    var tasks = sp_tasks(fronts, plan.factors + n)
    var chunk = host_predict_chunk(fronts, tasks)

    def name(task: Int) {mut rows, imm plan, imm state, imm fronts, imm chunk}:
        for g in range(task * chunk, min((task + 1) * chunk, fronts)):  # parallel: this task's fronts
            var ids = plan.word(g, F_IDS)
            var first = plan.word(g, F_FIRST)
            for k in range(plan.word(g, F_PIVOTS)):
                rows.host[Int(state.host[ids + k])] = plan.label[first + k]

    host_parallelize(name, tasks)
    var under = SpCsr(n, n, 0)  # L by its columns
    var right = SpCsr(n, n, 0)

    def count(task: Int) {mut under, mut right, imm plan, imm words, imm fronts, imm chunk}:
        for g in range(task * chunk, min((task + 1) * chunk, fronts)):  # parallel: this task's fronts
            var np = plan.word(g, F_PIVOTS)
            var nc = plan.word(g, F_COLS)
            var b = plan.word(g, F_FACTOR)
            var first = plan.word(g, F_FIRST)
            var m = plan.word(g, F_ROWS)
            for k in range(np):
                var beside = 1
                for j in range(k + 1, nc):
                    if dabs(words.host[b + k * nc + j]) != D64_ZERO:
                        beside += 1
                var below = 1
                for i in range(k + 1, m):
                    if dabs(words.host[b + _multiplier(i, k, np, nc)]) != D64_ZERO:
                        below += 1
                var label = Int(plan.label[first + k])
                right.ptr.host[label + 1] = Int32(beside)
                under.ptr.host[label + 1] = Int32(below)

    host_parallelize(count, tasks)
    var total_low = 0
    var total_up = 0
    for k in range(n):  # driver-loop: prefix sums (serial by nature: each offset needs the previous)
        total_low += Int(under.ptr.host[k + 1])
        total_up += Int(right.ptr.host[k + 1])
        if max(total_low, total_up) > 2147483647:
            raise Error("MemoryError: mojolearn.sparse.linalg: a factor has more than 2^31 - 1 entries")
        under.ptr.host[k + 1] = Int32(total_low)
        right.ptr.host[k + 1] = Int32(total_up)
    under.idx = SpI32(total_low, 0, False)
    under.val = SpD64(total_low, 0, False)
    right.idx = SpI32(total_up, 0, False)
    right.val = SpD64(total_up, 0, False)

    def fill(task: Int) {mut under, mut right, imm plan, imm words, imm state, imm rows, imm fronts, imm chunk}:
        for g in range(task * chunk, min((task + 1) * chunk, fronts)):  # parallel: this task's fronts
            var np = plan.word(g, F_PIVOTS)
            var nc = plan.word(g, F_COLS)
            var b = plan.word(g, F_FACTOR)
            var list = plan.word(g, F_LIST)
            var ids = plan.word(g, F_IDS)
            var first = plan.word(g, F_FIRST)
            var m = plan.word(g, F_ROWS)
            for k in range(np):
                var label = Int(plan.label[first + k])
                var at = Int(right.ptr.host[label])
                for j in range(k, nc):
                    var u = words.host[b + k * nc + j]
                    if j == k or dabs(u) != D64_ZERO:
                        right.idx.host[at] = plan.label[Int(plan.x[list + j])]
                        right.val.host[at] = u
                        at += 1
                at = Int(under.ptr.host[label])
                under.idx.host[at] = Int32(label)
                under.val.host[at] = D64_ONE
                for i in range(k + 1, m):
                    var l = words.host[b + _multiplier(i, k, np, nc)]
                    if dabs(l) != D64_ZERO:
                        at += 1
                        under.idx.host[at] = rows.host[Int(state.host[ids + i])]
                        under.val.host[at] = l

    host_parallelize(fill, tasks)
    low = sp_turned(under)
    up = sp_ordered(right^)
    swap(perm_r, rows)


@always_inline
def _multiplier(i: Int, k: Int, np: Int, nc: Int) -> Int:
    """Where the gathered factor of a front keeps the multiplier of row i at step k (LU_GATHER)."""
    return i * nc + k if i < np else np * nc + (i - np) * np + k
