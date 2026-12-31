# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SETUP OF AN ALGEBRAIC MULTIGRID HIERARCHY (lane w1204, 2026-12-31): `multigrid_setup` makes, level by level, the
operator words of one cycle (operators/words.mojo ON_CYCLE) from a sparse matrix.

  classical (Ruge and Stueben)   the strong connections, the PMIS splitting, classical or direct interpolation P, R = P^T
  smoothed aggregation           the strong connections, the aggregates of an independent set of distance two, T with
  (Vanek, Mandel, Brezina 1996)  B = T B_c for the near-nullspace B, P = (I - omega / rho D^-1 A) T, R = P^T, or for an
                                 unsymmetric A the transpose of (I - omega / rho D^-1 A^T) T
  the next level's matrix        R (A P)
  rho                            the largest row sum of |D^-1 A|, which no eigenvalue passes: no iteration, no start vector

WHAT RUNS WHERE. Every decision and every number is a step of multigrid/setup_cells.mojo on this library's column
(core/step_run.mojo: a thread a row on the device, the rows over the cores on the host). The products are the library's one
product of sparse matrices (decomposition/seam_sparse_product.mojo) and the coarsest level's inverse its one pseudo-inverse,
linalg.pinvh (decomposition/seam_matrix_fn.mojo), on the same column. A TRANSPOSE is a stable sort of the entries by their
column: on the device the core's radix sort (core/fast_radix_sort.mojo) between the MG_TURN_* steps, on the host the core's
counting sort; the order is the one stable one, so the words are the same. Host loops here are over the levels, and over the
coarsest matrix, at most MG_SOLVED_MOST rows, which is laid out dense for its inverse.

READS a level: one word a round of the splitting (a few, about log n), the counts, then the arrays of P. Between two products a
matrix stands on the host, where the operator's words are: a transfer, no work. The setup runs once a matrix; a cycle reads
nothing.

No state: a second binary compiling this file holds nothing."""
from max.gpu.host import DeviceContext
from checks.numerics import identical_cos
from core.d64_words import D64_ONE, dv, dw
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.decomp_csr_impl import csr_index_words, csr_rows_ascending
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from core.fn_entry_kit import fn_lent
from core.result_store import result_at, result_release
from core.sparse_admit import SPARSE_LAYOUT_BIT, SparseCsr32, sparse_csr_descriptor
from core.sparse_coo_csr_impl import sparse_csc_to_csr
from core.step_run import StepInts, StepRun
from core.structured_context import STRUCTURED_CTX_SLOT
from decomposition.matrix_fn_request import MATRIX_FN_PINVH, matrix_fn_addresses, matrix_fn_floats, matrix_fn_ints
from decomposition.seam_matrix_fn import seam_matrix_fn
from decomposition.seam_sparse_product import seam_sparse_product
from multigrid.setup_cells import (
    MG_CHOSEN, MG_CLASSICAL, MG_DIAGONAL, MG_DRAW, MG_FOLD, MG_GATHER, MG_INFLUENCE, MG_JOIN_NEAREST, MG_JOIN_ROOT, MG_MEMBER,
    MG_MOST, MG_MS_FAR, MG_MS_NEAR, MG_MS_OPEN, MG_MS_SETTLE, MG_NODES, MG_PLACES, MG_PM_OPEN, MG_PM_PICK, MG_PM_SETTLE, MG_PUT,
    MG_P_CLASSICAL, MG_P_COUNT, MG_P_DIRECT, MG_ROW_SIZE, MG_SIZES, MG_SMOOTH, MG_SMOOTH_TURNED, MG_SUM, MG_SYMMETRIC,
    MG_TURN_LINE, MG_TURN_OPEN, MG_TURN_PTR, MG_TURN_VALUE, MG_UNLIKE, MG_WEIGH_JACOBI, MG_WEIGH_L1, MgAt, MgBody, QR_ENTRIES,
    QR_FACTOR, QR_ROWS, QrAt, QrBody, TurnAt,
)
from operators.words import CYCLE_V, operator_cycle, operator_diagonal, operator_matrix

#: the largest coarsest level that is solved: its inverse is a dense matrix, and the inverse of an unsymmetric one is made
#: from a matrix of twice the order
comptime MG_SOLVED_MOST = 1024
comptime _MOST = 2147483647
comptime _WHO = "ValueError: mojolearn.sparse.linalg."

comptime MG_RUGE_STUBEN = 0
comptime MG_AGGREGATION = 1

comptime STRENGTH_CLASSICAL = 0
comptime STRENGTH_SYMMETRIC = 1
comptime INTERPOLATE_CLASSICAL = 0
comptime INTERPOLATE_DIRECT = 1

comptime SMOOTHER_NONE = 0
comptime SMOOTHER_JACOBI = 1
comptime SMOOTHER_L1_JACOBI = 2
comptime SMOOTHER_CHEBYSHEV = 3


struct MgCsr(Copyable, Movable):
    """A CSR matrix on the host, its float32 values as their bits."""
    var rows: Int
    var cols: Int
    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Int32]

    def __init__(out self, rows: Int, cols: Int):
        self.rows = rows
        self.cols = cols
        self.ptr = List[Int32](length=rows + 1, fill=Int32(0))
        self.idx = List[Int32]()
        self.val = List[Int32]()

    def entries(self) -> Int:
        return len(self.idx)

    def words(self) raises -> List[UInt32]:
        """The matrix as a linear operator."""
        var made = operator_matrix(self.rows, self.cols, len(self.idx), Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()),
                                   Int(self.val.unsafe_ptr()))
        _ = len(self.ptr)  # read through their addresses above
        _ = len(self.idx)
        _ = len(self.val)
        return made^


@fieldwise_init
struct MgAsk(Copyable, Movable):
    """What a hierarchy is asked to be, admitted (multigrid/multigrid_fn_entry.mojo)."""
    var who: String
    var method: Int
    var strength: Int
    var theta: Float64
    var interpolation: Int
    var smoothed: Bool  # P of an aggregation
    var turned: Bool  # R of an aggregation from A^T
    var omega: Float64  # of that smoothing
    var block: Int  # the unknowns of a node
    var b: List[UInt64]  # the near-nullspace, by rows of `columns` float64 words
    var columns: Int
    var before: Int  # the smoother before the coarse correction, and after it
    var after: Int
    var iterations: Int
    var degree: Int
    var smoother_omega: Float64
    var max_levels: Int
    var max_coarse: Int
    var seed: Int
    var lin: Int  # the column's linalg, x_decomp and pkpd tables, for the pseudo-inverse
    var xd: Int
    var pkpd: Int


def mg_defaults(method: Int, who: String) -> MgAsk:
    """What the two solvers' own defaults ask (core/schema/functions/sparse_linalg_multigrid.json), for a matrix that comes without
    a hierarchy."""
    var aggregated = method == MG_AGGREGATION
    return MgAsk(who=who.copy(), method=method, strength=STRENGTH_SYMMETRIC if aggregated else STRENGTH_CLASSICAL,
                 theta=0.0 if aggregated else 0.25, interpolation=INTERPOLATE_CLASSICAL, smoothed=True, turned=False,
                 omega=4.0 / 3.0, block=1, b=List[UInt64](), columns=1, before=SMOOTHER_CHEBYSHEV, after=SMOOTHER_CHEBYSHEV,
                 iterations=1, degree=3, smoother_omega=4.0 / 3.0, max_levels=30, max_coarse=10, seed=0, lin=0, xd=0, pkpd=0)


# ---------------------------------------------------------------- matrices


def mg_lent(rows: Int, cols: Int, entries: Int, offsets: Int, columns: Int, values: Int) -> MgCsr:
    """A copy of the CSR matrix at three host addresses (int32, int32, float32)."""
    var made = MgCsr(rows, cols)
    fn_lent[DType.int32](Int(made.ptr.unsafe_ptr()), rows + 1).copy_from(fn_lent[DType.int32](offsets, rows + 1))
    made.idx = List[Int32](capacity=max(entries, 1))
    made.val = List[Int32](capacity=max(entries, 1))
    if entries > 0:
        made.idx.extend(fn_lent[DType.int32](columns, entries))
        made.val.extend(fn_lent[DType.int32](values, entries))
    return made^


def _turn_there[DEVICE: Bool](mut run: StepRun[MgBody, DEVICE], rows: Int, cols: Int, e: Int) raises:
    """The structure of the transpose, on the device, of the rows x cols matrix of e entries whose arrays stand in the run's words
    (`TurnAt`): its offsets, its columns and, in `place`, which entry each of its own is. Waits."""
    comptime if DEVICE:
        var at = TurnAt(rows, cols, e)
        var q = StepInts(rows, e, cols)
        run.run[MG_TURN_OPEN](rows, e + rows, q)
        if e > 0:
            var keys = run.on_i[0].create_sub_buffer[DType.uint32](at.key, e)  # (a column is never negative)
            var places = run.on_i[0].create_sub_buffer[DType.uint32](at.place, e)
            var spare_keys = run.on_i[0].create_sub_buffer[DType.uint32](at.other_key, e)
            var spare = run.on_i[0].create_sub_buffer[DType.uint32](at.other, e)
            var tally = run.on_i[0].create_sub_buffer[DType.int32](at.tally, frs_counts_len(e))
            fast_radix_sort_pairs_u32(run.ctx[0], e, keys, places, spare_keys, spare, tally)
            run.ctx[0].synchronize()
            _ = keys^  # views, read by the sort the wait ended
            _ = places^
            _ = spare_keys^
            _ = spare^
            _ = tally^
        run.run[MG_TURN_PTR](cols + 1, 32 * (cols + 1), q)
        run.run[MG_TURN_LINE](e, e, q)


def mg_turned[DEVICE: Bool](a: MgCsr) raises -> MgCsr:
    """A^T, made on the column; its rows' columns ascend where A's do."""
    var entries = a.entries()
    if entries == 0:
        return MgCsr(a.cols, a.rows)
    comptime if DEVICE:
        var at = TurnAt(a.rows, a.cols, entries)
        var room = at.ints + frs_counts_len(entries)
        if room > _MOST:
            raise Error("ValueError: mojolearn.sparse.linalg: a matrix of " + String(entries)
                + " stored entries passes the words a 32-bit index reaches")
        var ints = List[Int32](capacity=at.t_ptr)
        ints.append(Int32(0))
        ints.extend(Span(a.ptr))
        ints.extend(Span(a.idx))
        ints.extend(Span(a.val))
        var ctx = List[DeviceContext]()
        ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
        var run = StepRun[MgBody, DEVICE](ctx^, ints^, room, List[UInt64](), 1)
        _turn_there[DEVICE](run, a.rows, a.cols, entries)
        run.run[MG_TURN_VALUE](entries, entries, StepInts(a.rows, entries, a.cols))
        var made = MgCsr(a.cols, a.rows)
        made.ptr = run.ints(at.t_ptr, a.cols + 1)
        made.idx = run.ints(at.t_idx, entries)
        made.val = run.ints(at.key, entries)
        return made^
    else:
        var places = List[Int32]()
        return _turned_here(a, places)


def _turned_here(a: MgCsr, mut places: List[Int32]) raises -> MgCsr:
    """A^T by the host's cores, whose entry e is A's entry places[e]."""
    var made = MgCsr(a.cols, a.rows)
    var entries = a.entries()
    if entries == 0:
        return made^
    made.idx = List[Int32](unsafe_uninit_length=entries)
    made.val = List[Int32](unsafe_uninit_length=entries)
    places = List[Int32](unsafe_uninit_length=entries)
    var refused = sparse_csc_to_csr[True](a.cols, a.rows, entries, Int(a.ptr.unsafe_ptr()), Int(a.idx.unsafe_ptr()),
                                          Int(a.val.unsafe_ptr()), Int(made.ptr.unsafe_ptr()), Int(made.idx.unsafe_ptr()),
                                          Int(made.val.unsafe_ptr()), Int(places.unsafe_ptr()))
    _ = a.entries()  # read through its addresses above
    if refused != 0:
        raise Error("ValueError: mojolearn.sparse.linalg: a sparse matrix holds at most 2^31 - 1 stored entries")
    return made^


def mg_canonical(a: MgCsr) -> Bool:
    """Whether every row's columns ascend, none twice."""
    var fine = a.entries() == 0 or csr_rows_ascending(Int(a.ptr.unsafe_ptr()), Int(a.idx.unsafe_ptr()), a.rows)
    _ = a.entries()  # read through its addresses above
    return fine


def mg_described(a: MgCsr) -> List[Int64]:
    """The sparse descriptor of `a`, whose arrays the caller keeps."""
    var held = SparseCsr32()
    held.rows = a.rows
    held.cols = a.cols
    held.nnz = a.entries()
    held.block = [Int(a.ptr.unsafe_ptr()), Int(a.idx.unsafe_ptr()), Int(a.val.unsafe_ptr())]
    var desc = List[Int64]()
    sparse_csr_descriptor(held, desc)
    return desc^


def _times(a: MgCsr, b: MgCsr) raises -> MgCsr:
    """A B, by the library's product of two sparse matrices, each entry folded in float64 and rounded once."""
    var one = mg_described(a)
    var two = mg_described(b)
    var dtype = MEMBER_F32 | SPARSE_LAYOUT_BIT
    var handle = seam_sparse_product(Int(one.unsafe_ptr()), dtype, Int(two.unsafe_ptr()), dtype, a.rows, a.cols, b.cols)
    _ = len(one)  # read through their addresses above, as the matrices they describe
    _ = len(two)
    _ = a.entries()
    _ = b.entries()
    var made = MgCsr(a.rows, b.cols)
    try:
        # (the fields of a sparse answer: int64 offsets, int32 columns, float32 values, the shape)
        var held = result_at(handle)
        if not csr_index_words(Int(held[].arrays[0].data.unsafe_ptr()), 8, 8, True, a.rows + 1, Int(made.ptr.unsafe_ptr())):
            raise Error("ValueError: mojolearn.sparse.linalg: a level's matrix holds at most 2^31 - 1 stored entries")
        var entries = Int(made.ptr[a.rows])
        made.idx = List[Int32](capacity=max(entries, 1))
        made.val = List[Int32](capacity=max(entries, 1))
        if entries > 0:
            made.idx.extend(fn_lent[DType.int32](Int(held[].arrays[1].data.unsafe_ptr()), entries))
            made.val.extend(fn_lent[DType.int32](Int(held[].arrays[2].data.unsafe_ptr()), entries))
    finally:
        result_release(handle)
    return made^


# ---------------------------------------------------------------- a level's run


struct _Level[DEVICE: Bool](Movable):
    """One matrix, its transpose's structure and the words of its steps on the column."""
    var run: StepRun[MgBody, Self.DEVICE]
    var at: MgAt
    var q: StepInts

    def __init__(out self, a: MgCsr, theta: Float64, omega: Float64, who: String) raises:
        var n = a.rows
        var e = a.entries()
        var at = MgAt(n, e)
        var room = at.ints
        comptime if Self.DEVICE:
            room = max(room, TurnAt(n, n, e).ints + frs_counts_len(e))
        if room > _MOST or at.words > _MOST:
            raise Error(String(_WHO) + who + ": a level of " + String(n) + " unknowns and " + String(e)
                + " stored entries passes the words a 32-bit index reaches")
        var ints = List[Int32](capacity=at.strong)
        ints.append(Int32(0))
        ints.extend(Span(a.ptr))
        ints.extend(Span(a.idx))
        ints.extend(Span(a.val))
        var words: List[UInt64] = [dw(theta), dw(omega), UInt64(0)]
        var ctx = List[DeviceContext]()
        comptime if Self.DEVICE:
            ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
        else:
            var places = List[Int32]()
            var turned = _turned_here(a, places)
            ints.extend(Span(turned.ptr))
            ints.extend(Span(turned.idx))
            ints.extend(Span(places))
        self.run = StepRun[MgBody, Self.DEVICE](ctx^, ints^, room, words^, at.words)
        self.at = at
        self.q = StepInts(n, e)
        _turn_there[Self.DEVICE](self.run, n, n, e)

    def rows[STEP: Int](mut self, passes: Int = 1) raises:
        """A step whose items are the rows, each reading `passes` times its entries and its transpose's."""
        self.run.run[STEP](self.at.n, passes * (2 * self.at.e + self.at.n), self.q)

    def _ints(self, a2: Int, a3: Int, a4: Int = 0, a5: Int = 0) -> StepInts:
        return StepInts(self.at.n, self.at.e, a2, a3, a4, a5)

    def _folded(mut self, src: Int, count: Int, mut places: List[Int]) raises:
        """The sums of `count` words from `src` on in runs of MG_FOLD, and of those sums, to one word: where each level
        begins."""
        places.append(src)
        var many = count
        var to = self.at.sums
        while True:  # driver-loop: over the levels of the fold
            var runs = (many + MG_FOLD - 1) // MG_FOLD
            self.run.run[MG_SUM](runs, many, self._ints(places[len(places) - 1], many, to))
            places.append(to)
            to += runs
            many = runs
            if runs == 1:
                return

    def total(mut self, src: Int) raises -> Int:
        """The sum of the n words from `src` on. Reads one word."""
        var places = List[Int]()
        self._folded(src, self.at.n, places)
        return Int(self.run.ints(places[len(places) - 1], 1)[0])

    def numbered(mut self, src: Int, dst: Int) raises -> Int:
        """dst[t] = the sum of the t words from `src` on, t = 0 .. n; the whole sum. Reads one word."""
        var n = self.at.n
        var places = List[Int]()
        self._folded(src, n, places)
        var top = len(places) - 1
        self.run.run[MG_PUT](1, 1, self._ints(dst + n, places[top]))
        var counts: List[Int] = [n]
        for l in range(1, top):  # small-loop(the levels of the fold)
            counts.append((counts[l - 1] + MG_FOLD - 1) // MG_FOLD)
        for back in range(top):  # driver-loop: over the levels of the fold, the topmost first
            var l = top - 1 - back
            var starts = places[l + 1] if l + 1 < top else 0  # (the one block of the topmost level begins at 0)
            self.run.run[MG_PLACES]((counts[l] + MG_FOLD - 1) // MG_FOLD, counts[l],
                                    self._ints(places[l], counts[l], starts, dst if l == 0 else places[l]))
        return Int(self.run.ints(places[top], 1)[0])

    def bound(mut self) raises -> Float64:
        """rho, the largest row sum of |D^-1 A|, on the column and here. Reads one word."""
        self.rows[MG_ROW_SIZE]()
        var src = self.at.size
        var many = self.at.n
        var to = self.at.most
        while True:  # driver-loop: over the levels of the fold
            var runs = (many + MG_FOLD - 1) // MG_FOLD
            var dst = self.at.rho if runs == 1 else to
            self.run.run[MG_MOST](runs, many, self._ints(src, many, dst))
            if runs == 1:
                break
            src = to
            to += runs
            many = runs
        return dv(self.run.words(self.at.rho, 1)[0])

    def strong(mut self, strength: Int) raises:
        if strength == STRENGTH_CLASSICAL:
            self.rows[MG_CLASSICAL](2)
        else:
            self.rows[MG_SYMMETRIC]()

    def draw(mut self, seed: Int, level: Int) raises:
        self.run.run[MG_DRAW](self.at.n, 64 * self.at.n, self._ints(seed & 0xFFFFFFFF, seed >> 32, level))

    def split(mut self) raises -> Int:
        """The coarse points (PMIS): how many, `slot` the number of each. One word read a round."""
        self.rows[MG_INFLUENCE]()
        self.run.run[MG_PM_OPEN](self.at.n, self.at.n, self.q)
        while True:  # driver-loop: over the rounds, each of which decides the greatest open point at least
            self.rows[MG_PM_PICK]()
            self.rows[MG_PM_SETTLE]()
            if self.total(self.at.left) == 0:
                break
        return self._numbered_points()

    def _numbered_points(mut self) raises -> Int:
        self.run.run[MG_CHOSEN](self.at.n, self.at.n, self.q)
        return self.numbered(self.at.left, self.at.slot)

    def aggregates(mut self) raises -> Int:
        """The aggregate of every point (`joined`, below 0: none), how many. One word read a round."""
        self.rows[MG_MS_OPEN]()
        while True:  # driver-loop: over the rounds, each of which decides the greatest open point at least
            self.rows[MG_MS_NEAR]()
            self.rows[MG_MS_FAR]()
            self.run.run[MG_MS_SETTLE](self.at.n, self.at.n, self.q)
            if self.total(self.at.left) == 0:
                break
        var count = self._numbered_points()
        self.rows[MG_JOIN_ROOT]()
        self.rows[MG_JOIN_NEAREST]()
        return count

    def interpolation(mut self, kind: Int, coarse: Int) raises -> MgCsr:
        """P of the splitting."""
        self.rows[MG_P_COUNT]()
        var entries = self.numbered(self.at.left, self.at.p_ptr)
        if kind == INTERPOLATE_CLASSICAL:
            # (a row walks its strong neighbours' rows and looks each column up in its own)
            self.rows[MG_P_CLASSICAL](4 * (self.at.e // self.at.n + 1))
        else:
            self.rows[MG_P_DIRECT](2)
        return self._p(coarse, entries)

    def _p(mut self, cols: Int, entries: Int) raises -> MgCsr:
        """The matrix that stands in the words of P."""
        var made = MgCsr(self.at.n, cols)
        made.ptr = self.run.ints(self.at.p_ptr, self.at.n + 1)
        made.idx = self.run.ints(self.at.p_idx, entries)
        made.val = self.run.ints(self.at.p_val, entries)
        return made^

    def members(mut self, coarse: Int) raises -> MgCsr:
        """After `aggregates`: the points x aggregates matrix with an entry where a point is in one. Its values are no numbers."""
        self.run.run[MG_MEMBER](self.at.n, self.at.n, self.q)
        var entries = self.numbered(self.at.left, self.at.p_ptr)
        self.run.run[MG_GATHER](self.at.n, self.at.n, self.q)
        return self._p(coarse, entries)

    def nodes(mut self, block: Int) raises -> MgCsr:
        """The matrix with a one where unknown i is node i / block's."""
        self.run.run[MG_NODES](self.at.n + 1, self.at.n, self._ints(block, 0))
        return self._p(self.at.n // block, self.at.n)

    def made(mut self) raises -> List[Int32]:
        return self.run.ints(self.at.made, self.at.e)


# ---------------------------------------------------------------- aggregation


def _tentative[DEVICE: Bool](joined: List[Int32], member: MgCsr, ask: MgAsk, block: Int, b: List[UInt64],
                             mut coarse_b: List[UInt64]) raises -> MgCsr:
    """T of the aggregates `joined` of the nodes (`member`: `_Level.members`), B = T B_c."""
    var nodes = member.rows
    var coarse = member.cols
    var k = ask.columns
    var n = nodes * block
    var m = member.entries()
    var of_each = mg_turned[DEVICE](member)  # each aggregate's nodes
    if m > _MOST // (block * k):
        raise Error(String(_WHO) + ask.who + ": the tentative prolongator has more than 2^31 - 1 entries; B has too many columns")
    var made = MgCsr(n, coarse * k)
    var at = QrAt(coarse, m, nodes, block, k)
    if at.ints > _MOST or at.words > _MOST:
        raise Error(String(_WHO) + ask.who + ": the near-nullspace B passes the words a 32-bit index reaches")
    var ints = List[Int32](capacity=at.t_ptr)
    ints.extend(Span(of_each.ptr))
    ints.extend(Span(of_each.idx))
    ints.extend(Span(joined))
    ints.extend(Span(member.ptr))
    var ctx = List[DeviceContext]()
    comptime if DEVICE:
        ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
    var run = StepRun[QrBody, DEVICE](ctx^, ints^, at.ints, b.copy(), at.words)
    var q = StepInts(coarse, m, nodes, block, k)
    run.run[QR_FACTOR](coarse, 8 * m * block * k * k, q)
    run.run[QR_ROWS](n + 1, 4 * n, q)
    run.run[QR_ENTRIES](n, 2 * n * k, q)
    made.ptr = run.ints(at.t_ptr, n + 1)
    made.idx = run.ints(at.t_idx, m * block * k)
    made.val = run.ints(at.t_val, m * block * k)
    coarse_b = run.words(at.r, coarse * k * k)
    return made^


def _aggregated[DEVICE: Bool](mut level: _Level[DEVICE], a: MgCsr, ask: MgAsk, number: Int, block: Int, b: List[UInt64],
                              mut coarse_b: List[UInt64], mut p: MgCsr, mut r: MgCsr) raises -> Int:
    """P and R of one level of an aggregation, and how many unknowns the next has (0: no two are tied)."""
    var joined: List[Int32]
    var member: MgCsr
    var coarse: Int
    if block == 1:
        level.strong(ask.strength)
        level.draw(ask.seed, number)
        coarse = level.aggregates()
        joined = level.run.ints(level.at.joined, level.at.n)
        member = level.members(coarse)
    else:
        # the graph of the nodes: the sum of the sizes of the entries that tie two of them
        level.rows[MG_SIZES]()
        var sizes = MgCsr(a.rows, a.cols)
        sizes.ptr = a.ptr.copy()
        sizes.idx = a.idx.copy()
        sizes.val = level.made()
        var of_node = level.nodes(block)
        var graph = _times(mg_turned[DEVICE](of_node), _times(sizes, of_node))
        var ties = _Level[DEVICE](graph, ask.theta, ask.omega, ask.who)
        ties.rows[MG_DIAGONAL]()
        ties.strong(ask.strength)
        ties.draw(ask.seed, number)
        coarse = ties.aggregates()
        joined = ties.run.ints(ties.at.joined, ties.at.n)
        member = ties.members(coarse)
    if coarse == 0 or coarse * ask.columns >= a.rows:
        return 0
    var tentative = _tentative[DEVICE](joined, member, ask, block, b, coarse_b)
    if not ask.smoothed:
        r = mg_turned[DEVICE](tentative)
        p = tentative^
        return coarse * ask.columns
    var smoother = MgCsr(a.rows, a.cols)
    level.rows[MG_SMOOTH]()
    smoother.ptr = a.ptr.copy()
    smoother.idx = a.idx.copy()
    smoother.val = level.made()
    p = _times(smoother, tentative)
    if ask.turned:
        level.rows[MG_SMOOTH_TURNED]()
        smoother.ptr = level.run.ints(level.at.t_ptr, a.rows + 1)
        smoother.idx = level.run.ints(level.at.t_idx, a.entries())
        smoother.val = level.made()
        r = mg_turned[DEVICE](_times(smoother, tentative))
    else:
        r = mg_turned[DEVICE](p)
    return coarse * ask.columns


# ---------------------------------------------------------------- the smoother and the coarsest level


def mg_factors(kind: Int, iterations: Int, degree: Int, omega: Float64, rho: Float64) -> List[Float32]:
    """The factors of a smoother's sweeps x += factor W (b - A x). Jacobi: omega / rho (of l1_jacobi rho is 1 or less by what W
    is). Chebyshev of degree k: the inverses of the roots of the polynomial that is least on [0.3 rho, rho], the smallest
    factor first, so that the products of the sweeps so far stay small."""
    var made = List[Float32]()
    var top = rho if rho > 0.0 else 1.0
    for _ in range(iterations if kind != SMOOTHER_NONE else 0):  # small-loop(the sweeps)
        if kind != SMOOTHER_CHEBYSHEV:
            made.append(Float32(omega / (top if kind == SMOOTHER_JACOBI else 1.0)))
            continue
        for j in range(degree):  # small-loop(the polynomial's roots)
            var angle = Float32(3.141592653589793 * Float64(2 * j + 1) / Float64(2 * degree))
            made.append(Float32(1.0 / (top * (0.65 + 0.35 * Float64(identical_cos(angle))))))
    return made^


def _inverse(a: MgCsr, symmetric: Bool, ask: MgAsk) raises -> List[UInt32]:
    """The pseudo-inverse of the coarsest matrix as an operator: linalg.pinvh of A, or, for an unsymmetric one, of
    [[0, A], [A^T, 0]], whose lower left block it is (A's condition, not its square)."""
    var n = a.rows
    var order = n if symmetric else 2 * n
    var dense = List[Float32](length=order * order, fill=Float32(0.0))
    var values = a.val.unsafe_ptr().unsafe_bitcast[Float32]()
    for r in range(n):  # small-loop(the coarsest level's entries: at most MG_SOLVED_MOST rows)
        for e in range(Int(a.ptr[r]), Int(a.ptr[r + 1])):
            var c = Int(a.idx[e])
            var x = values[unsafe_offset=e]
            if symmetric:
                dense[r * n + c] = x
            else:
                dense[r * order + n + c] = x
                dense[(n + c) * order + r] = x
    var ints = matrix_fn_ints(0, order)  # (no rank, check_finite)
    ints[2] = 1  # lower
    var handle = seam_matrix_fn(MATRIX_FN_PINVH, matrix_fn_addresses(ask.lin, ask.xd, ask.pkpd, Int(dense.unsafe_ptr())), ints,
                                matrix_fn_floats())
    _ = len(dense)  # read through its address above
    var made = MgCsr(n, n)
    made.val = List[Int32](capacity=n * n)
    made.idx = List[Int32](capacity=n * n)
    try:
        var held = result_at(handle)
        var words = fn_lent[DType.int32](Int(held[].arrays[0].data.unsafe_ptr()), order * order)
        var from_ = 0 if symmetric else n * order
        for r in range(n):  # small-loop(the coarsest level's inverse)
            for c in range(n):
                made.idx.append(Int32(c))
                made.val.append(words[from_ + r * order + c])
            made.ptr[r + 1] = Int32((r + 1) * n)
    finally:
        result_release(handle)
    return made.words()


def multigrid_setup[DEVICE: Bool](var a: MgCsr, ask: MgAsk) raises -> List[UInt32]:
    """The hierarchy of the square matrix `a` (canonical, finite) as the operator words of its V cycle."""
    var nodes = List[List[UInt32]]()
    var factors = List[Float32]()
    var sweeps = len(mg_factors(ask.before, ask.iterations, ask.degree, 1.0, 1.0)) + len(
        mg_factors(ask.after, ask.iterations, ask.degree, 1.0, 1.0))
    var b = ask.b.copy()
    if len(b) == 0:
        b = List[UInt64](length=a.rows * ask.columns, fill=D64_ONE)
    var block = ask.block
    var symmetric = False
    var solved = True
    var number = 0
    while True:  # driver-loop: over the levels
        var n = a.rows
        var last = n <= ask.max_coarse or number == ask.max_levels - 1
        if last and n > MG_SOLVED_MOST:
            raise Error(String(_WHO) + ask.who + ": the coarsest level still has " + String(n) + " unknowns, more than the "
                + String(MG_SOLVED_MOST) + " that are solved directly: raise max_levels")
        if last and number > 0:
            nodes.append(a.words())
            break
        var level = _Level[DEVICE](a, ask.theta, ask.omega, ask.who)
        level.rows[MG_DIAGONAL]()
        if number == 0:
            var zeros = level.total(level.at.left)
            if zeros > 0 and not last:  # (a matrix solved whole has no smoother)
                raise Error(String(_WHO) + ask.who + ": A has " + String(zeros) + " rows whose diagonal entry is zero or not "
                    + "stored; every smoother divides by it")
            level.rows[MG_UNLIKE]()
            symmetric = level.total(level.at.left) == 0
        if last:
            nodes.append(a.words())
            break
        var rho = level.bound()
        var p = MgCsr(0, 0)
        var r = MgCsr(0, 0)
        var coarse = 0
        if ask.method == MG_AGGREGATION:
            var coarse_b = List[UInt64]()
            coarse = _aggregated[DEVICE](level, a, ask, number, block, b, coarse_b, p, r)
            swap(b, coarse_b)
            block = ask.columns
        else:
            level.strong(ask.strength)
            level.draw(ask.seed, number)
            coarse = level.split()
            if coarse > 0 and coarse < n:
                p = level.interpolation(ask.interpolation, coarse)
                r = mg_turned[DEVICE](p)
            else:
                coarse = 0
        if coarse == 0 and n <= MG_SOLVED_MOST:
            nodes.append(a.words())
            break
        # the smoother of this level
        if ask.before == SMOOTHER_L1_JACOBI or ask.after == SMOOTHER_L1_JACOBI:
            level.rows[MG_WEIGH_L1]()
        else:
            level.run.run[MG_WEIGH_JACOBI](n, n, level.q)
        var weights = level.run.ints(level.at.weight, n)
        factors.extend(mg_factors(ask.before, ask.iterations, ask.degree, ask.smoother_omega, rho))
        factors.extend(mg_factors(ask.after, ask.iterations, ask.degree, ask.smoother_omega, rho))
        nodes.append(a.words())
        nodes.append(operator_diagonal(Int(weights.unsafe_ptr()), n))
        _ = len(weights)  # read through its address above
        if coarse == 0:
            # no unknown depends on another enough for a coarser level, and there are too many to solve: the sweeps are the
            # whole cycle, which such a matrix, nearly its own diagonal, needs no more than
            solved = False
            break
        nodes.append(p.words())
        nodes.append(r.words())
        var image = _times(a, p)
        a = _times(r, image)
        number += 1
    if solved:
        nodes.append(_inverse(a, symmetric and not ask.turned, ask))
        for _ in range(sweeps):  # small-loop(the coarsest level's sweeps: none are taken)
            factors.append(Float32(0.0))
    var alike = symmetric and ask.before == ask.after and not ask.turned
    var before = len(mg_factors(ask.before, ask.iterations, ask.degree, 1.0, 1.0))
    return operator_cycle(CYCLE_V, alike, before, sweeps - before, solved, factors, nodes)
