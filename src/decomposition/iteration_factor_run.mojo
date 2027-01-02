# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SPARSE MATRIX FACTORED AGAIN AND AGAIN IN ONE STRUCTURE (lane S11, 2027-01-01), on the host column or this library's GPU: what an
implicit step of a differential equation asks. Its matrix M - c J keeps its places while c and J change, so the ordering, the elimination
tree and the fronts are made once (decomposition/sparse_square_run.mojo `SquareSolver`, `remake`) and only the numbers again. The
words of a request are decomposition/iteration_factor_words.mojo's.

INCOMPLETE: a preconditioner instead of a solve: sparse.linalg.spilu's factorization by columns with its defaults (drop_tol 1e-4,
fill_factor 10, the area rule, pivot threshold 0.1), made on one ordering and elimination tree kept the same way (`tree`), and the two
triangles' plan (`FactorPlan`) of each factorization.

BESIDE ANOTHER (ITER_BESIDE): an exponential step holds a factorization a point of its contour, sixteen of one structure. The second and
later ones take a copy of the first one's plan, so the ordering, which is serial host work, is made once.

MANY RIGHT SIDES (ITER_SOLVE_MANY): the members of a batch that share their matrix share its factorization; their vectors stand one after
another, and the solver's right sides a row of all of them after a row, so a launch on each side turns them.

THE ORDERING is the one whose elimination tree is shallow (PERMC_SHALLOW), as the shift-invert operator's: a solve a Newton step
walks the tree's levels up and down, and a step has many more solves than factorizations.

WHAT CROSSES. The structure, from the host, once. The values are the asker's own words on the column. A complete factorization by
fronts brings home one word, whether a pivot was zero; one by columns (a plan too wide for fronts) and an incomplete one bring home
the levels of their triangles, as sparse.linalg's own do.

A handle is the address of a value this file allocated and ITER_CLOSE frees. No module state: a second binary compiling this file
holds nothing."""
from std.memory.alloc import unsafe_alloc
from core.d64_words import dfrom_f32, dto_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.iteration_factor_words import (
    ITER_BESIDE, ITER_CLOSE, ITER_FACTOR, ITER_OPEN, ITER_OPERATION_COUNT, ITER_SOLVE, ITER_SOLVE_MANY, ITER_SOLVE_WIDE,
)
from decomposition.sparse_column_lu_run import DROP_AREA, ColumnRules, column_lu_on
from decomposition.sparse_lu_order import PERMC_SHALLOW
from decomposition.sparse_lu_plan import ColumnTree, LuPlan, column_tree
from decomposition.sparse_lu_run import LuRules, SparseLu
from decomposition.sparse_matrix64 import SpCsr, SpD64, sp_tasks, sp_turned
from decomposition.sparse_square_run import FactorPlan, SquareSolver
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from max.gpu.host import DeviceBuffer
from core.device_lent import device_view


@always_inline
def side_cell[OUT: Bool, W: DType](u: Int, words: StPtr, vector: MutPointer[Scalar[W], MutAnyOrigin]):
    """A word of a right side widened, or (OUT) of a solution rounded once; of float64 vectors (W uint64) the word itself."""
    comptime if OUT:
        comptime if W == DType.uint64:
            vector[unsafe_offset=u] = rebind[Scalar[W]](words[unsafe_offset=u])
        else:
            vector[unsafe_offset=u] = rebind[Scalar[W]](dto_f32(words[unsafe_offset=u]))
    else:
        comptime if W == DType.uint64:
            words[unsafe_offset=u] = rebind[UInt64](vector[unsafe_offset=u])
        else:
            words[unsafe_offset=u] = dfrom_f32(rebind[Float32](vector[unsafe_offset=u]))


def iteration_side_kernel[OUT: Bool, W: DType](words: StPtr, vector: MutPointer[Scalar[W], MutAnyOrigin], count: Int64):
    var u = _gid()
    if u < Int(count):
        side_cell[OUT, W](u, words, vector)


def _side[OUT: Bool, DEVICE: Bool, W: DType](words: StPtr, vector: MutPointer[Scalar[W], MutAnyOrigin], count: Int) raises:
    """One launch, or one split over the cores. Nothing waits."""
    comptime if DEVICE:
        process_ctx[TD_CTX_SLOT]().enqueue_function[iteration_side_kernel[OUT, W]](words, vector, Int64(count), grid_dim=_grid(count),
                                                                                   block_dim=GE_TPB)
    else:
        var tasks = sp_tasks(count, count)
        var chunk = host_predict_chunk(count, tasks)

        def part(t: Int) {imm words, imm vector, imm count, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
                side_cell[OUT, W](u, words, vector)

        host_parallelize(part, tasks)


@always_inline
def turned_side_cell[OUT: Bool](u: Int, words: StPtr, vector: MutPointer[Float32, MutAnyOrigin], n: Int, width: Int):
    """`side_cell` of `width` float32 vectors of n numbers, one after another: word u of the right sides is number u // width of vector u mod width."""
    var r = u // width
    var at = (u - r * width) * n + r
    comptime if OUT:
        vector[unsafe_offset=at] = dto_f32(words[unsafe_offset=u])
    else:
        words[unsafe_offset=u] = dfrom_f32(vector[unsafe_offset=at])


def iteration_turned_side_kernel[OUT: Bool](words: StPtr, vector: MutPointer[Float32, MutAnyOrigin], n: Int64, width: Int64):
    var u = _gid()
    if u < Int(n) * Int(width):
        turned_side_cell[OUT](u, words, vector, Int(n), Int(width))


def _turned_side[OUT: Bool, DEVICE: Bool](words: StPtr, vector: MutPointer[Float32, MutAnyOrigin], n: Int, width: Int) raises:
    """`_side` of `width` vectors. One launch, or one split over the cores. Nothing waits."""
    comptime if DEVICE:
        process_ctx[TD_CTX_SLOT]().enqueue_function[iteration_turned_side_kernel[OUT]](words, vector, Int64(n), Int64(width),
                                                                                       grid_dim=_grid(n * width), block_dim=GE_TPB)
    else:
        var count = n * width
        var tasks = sp_tasks(count, count)
        var chunk = host_predict_chunk(count, tasks)

        def part(t: Int) {imm words, imm vector, imm n, imm width, imm count, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's words
                turned_side_cell[OUT](u, words, vector, n, width)

        host_parallelize(part, tasks)


struct IterationFactor[DEVICE: Bool](Movable):
    """One structure, and its factorization of the last numbers given."""
    var a: SpCsr  # its values: `there` on the device, else `val`
    var turned: SpCsr
    var mirrored: Bool  # `turned` was made (on the device, once)
    var incomplete: Bool
    var solver: List[SquareSolver[Self.DEVICE]]  # none before the first numbers, as `plan`
    var plan: List[FactorPlan[Self.DEVICE]]
    var fronts: List[LuPlan]  # another's plan, until the first numbers take it
    var tree: List[ColumnTree]  # an incomplete factorization's elimination tree, from the first numbers on
    var y: StWords[DType.uint64, Self.DEVICE]  # an incomplete factorization's right side
    var width: Int  # the right sides `solver` has room for

    def __init__(out self, n: Int, entries: Int, offsets: Int, columns: Int, incomplete: Bool) raises:
        self.a = SpCsr(n, n, entries)
        self.a.ptr.load(offsets, n + 1)
        self.a.idx.load(columns, entries)
        self.turned = SpCsr(1, 1, 0)
        self.mirrored = False
        self.incomplete = incomplete
        self.solver = List[SquareSolver[Self.DEVICE]]()
        self.plan = List[FactorPlan[Self.DEVICE]]()
        self.fronts = List[LuPlan]()
        self.tree = List[ColumnTree]()
        self.y = StWords[DType.uint64, Self.DEVICE](n if incomplete else 1, 0, False)
        self.width = 1

    def beside(self) raises -> Self:
        """One more of this structure, on this one's analysis."""
        var made = Self(self.a.rows, self.a.nnz(), Int(self.a.ptr.host.unsafe_ptr()), Int(self.a.idx.host.unsafe_ptr()), self.incomplete)
        _ = len(self.a.ptr.host)  # read through their addresses above
        _ = len(self.a.idx.host)
        if len(self.solver) > 0:
            made.fronts.append(self.solver[0].fronts.plan.twin())
        if len(self.tree) > 0:
            made.tree.append(self.tree[0].copy())
        return made^

    def factor(mut self, values: Int) raises -> Bool:
        """The numbers at `values` factored; whether the matrix is singular. Waits."""
        var entries = self.a.nnz()
        var first = len(self.solver) == 0
        # (on a plan of another's, fronts read no transpose at all)
        var planned = len(self.fronts) > 0 and not self.fronts[0].wide
        comptime if Self.DEVICE:
            self.a.there.clear()
            self.a.there.append(device_view[DType.uint64](process_ctx[TD_CTX_SLOT](), values, entries))
            if not self.mirrored and not planned:  # (where each entry of the transpose stands: of the structure, so once)
                self.turned = sp_turned(self.a)
                self.mirrored = True
        else:
            self.a.val.load(values, entries)
            # (the factorization by fronts reads the transpose's structure alone, and that once; the one by columns its numbers)
            if self.incomplete or (not planned if first else self.solver[0].by_columns):
                self.turned = sp_turned(self.a)
        if self.incomplete:
            var rules = ColumnRules(PERMC_SHALLOW, 0.1)
            rules.drop_tol = 1e-4
            rules.fill_factor = 10.0
            rules.share = DROP_AREA
            if len(self.tree) == 0:
                self.tree.append(column_tree(self.a, self.turned, rules.spec))
            var made = column_lu_on[Self.DEVICE](self.a, self.turned, self.tree[0], rules)
            st_wait[Self.DEVICE]()  # (no solve reads the plan let go)
            self.plan.clear()
            if made.singular:
                return True
            self.plan.append(FactorPlan[Self.DEVICE](made.low, made.up, made.perm_r, made.perm_c, False))
            st_wait[Self.DEVICE]()  # (the plan's uploads read the factors)
            made.low.val.keep()
            made.up.val.keep()
            return False
        if first:
            if len(self.fronts) > 0:
                var made = SparseLu[Self.DEVICE](self.a, LuRules(PERMC_SHALLOW), self.fronts.pop())
                self.solver.append(SquareSolver[Self.DEVICE](self.a, self.turned, made^))
            else:
                self.solver.append(SquareSolver[Self.DEVICE](self.a, self.turned, LuRules(PERMC_SHALLOW)))
            self.solver[0].open_sides(1)
        else:
            self.solver[0].remake(self.a, self.turned)
        return self.solver[0].singular

    def solve[W: DType](mut self, src: Int, dst: Int) raises:
        """Three launches beside the factors' own sweeps. W: the two vectors' word, float32 or uint64 (a float64's bits)."""
        var n = self.a.rows
        var given = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=src)
        var answer = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=dst)
        if self.incomplete:
            _side[False, Self.DEVICE, W](self.y.at(), given, n)
            _ = self.plan[0].solve(self.y, 1)
            _side[True, Self.DEVICE, W](self.y.at(), answer, n)
            return
        _side[False, Self.DEVICE, W](self.solver[0].y_at(), given, n)
        self.solver[0].solve(1)
        _side[True, Self.DEVICE, W](self.solver[0].y_at(), answer, n)

    def solve_many(mut self, src: Int, dst: Int, k: Int) raises:
        """`solve` of k float32 vectors, one after another: as many together as the solver's room allows (`SquareSolver.sides`)."""
        if self.incomplete or k < 1:
            raise Error("RuntimeError: mojolearn core: the iteration matrix request layout differs")
        var n = self.a.rows
        var most = self.solver[0].sides(k)
        if most > self.width:  # (once for a batch)
            self.solver[0].open_sides(most)
            self.width = most
        for first in range(0, k, most):  # driver-loop: over the blocks of right sides
            var width = min(most, k - first)
            var given = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=src + 4 * first * n)
            var answer = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst + 4 * first * n)
            _turned_side[False, Self.DEVICE](self.solver[0].y_at(), given, n, width)
            self.solver[0].solve(width)
            _turned_side[True, Self.DEVICE](self.solver[0].y_at(), answer, n, width)


# ---------------------------------------------------------------- the entry


def _held[DEVICE: Bool](handle: Int) raises -> MutPointer[IterationFactor[DEVICE], MutUntrackedOrigin]:
    if handle == 0:
        raise Error("RuntimeError: mojolearn core: no iteration matrix is open")
    return MutPointer[IterationFactor[DEVICE], MutUntrackedOrigin](unsafe_from_address=handle)


def _owned[DEVICE: Bool, //](var made: IterationFactor[DEVICE]) -> Int:
    """The value in memory of its own, whose address is its handle. Nothing here raises: that memory always has an owner, which ITER_CLOSE ends."""
    var owner = unsafe_alloc[IterationFactor[DEVICE]](1)
    owner.unsafe_write(made^)
    return Int(owner)


def iteration_factor_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The seven operations (decomposition/iteration_factor_words.mojo) on the column DEVICE names."""
    try:
        if operation < 0 or operation >= ITER_OPERATION_COUNT or not pp or not result:
            raise Error("RuntimeError: mojolearn core: unknown iteration matrix request " + String(operation))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var answer = 0
        if operation == ITER_SOLVE or operation == ITER_SOLVE_WIDE:
            if na != 2 or np != 1:
                raise Error("RuntimeError: mojolearn core: the iteration matrix request layout differs")
            if operation == ITER_SOLVE:
                _held[DEVICE](q[unsafe_offset=0])[].solve[DType.float32](a[unsafe_offset=0], a[unsafe_offset=1])
            else:
                _held[DEVICE](q[unsafe_offset=0])[].solve[DType.uint64](a[unsafe_offset=0], a[unsafe_offset=1])
        elif operation == ITER_SOLVE_MANY:
            if na != 2 or np != 2:
                raise Error("RuntimeError: mojolearn core: the iteration matrix request layout differs")
            _held[DEVICE](q[unsafe_offset=0])[].solve_many(a[unsafe_offset=0], a[unsafe_offset=1], q[unsafe_offset=1])
        elif operation == ITER_FACTOR:
            if na != 1 or np != 1:
                raise Error("RuntimeError: mojolearn core: the iteration matrix request layout differs")
            answer = 1 if _held[DEVICE](q[unsafe_offset=0])[].factor(a[unsafe_offset=0]) else 0
        elif operation == ITER_OPEN:
            if na != 2 or np != 3:
                raise Error("RuntimeError: mojolearn core: the iteration matrix request layout differs")
            var made = IterationFactor[DEVICE](q[unsafe_offset=0], q[unsafe_offset=1], a[unsafe_offset=0], a[unsafe_offset=1],
                                               q[unsafe_offset=2] != 0)
            answer = _owned(made^)
        elif operation == ITER_BESIDE:
            if np != 1:
                raise Error("RuntimeError: mojolearn core: the iteration matrix request layout differs")
            var made = _held[DEVICE](q[unsafe_offset=0])[].beside()
            answer = _owned(made^)
        else:
            var owner = _held[DEVICE](q[unsafe_offset=0])
            try:
                st_wait[DEVICE]()  # no launch reads the factors
            finally:
                owner.unsafe_deinit_pointee()
                owner.unsafe_free()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = answer
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
