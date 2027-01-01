# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SOLVING WITH A SQUARE SPARSE MATRIX (lanes w786 and w791, 2026-12-23): `SquareSolver[DEVICE]` factors A once and solves
A X = B for a dense or a sparse B, a block of right sides at a time. spsolve, inv, expm and norm's ord=-2 share it.

TWO FACTORIZATIONS, ONE ANSWER. By fronts (decomposition/sparse_lu_run.mojo), dense blocks up the elimination tree, unless
the plan is `wide`: a row of A with an entry in most columns would make every front as wide as A, and the fronts would
hold far more than the factors. Then by columns (decomposition/sparse_column_lu_run.mojo), in the storage the factors
take, on the elimination tree the plan was made on.

THE CONTRACT OF THE TWO WAYS (lane w798). Which way is the words of the fronts, a number of the matrix' structure and
the ordering, against the room the memory of the call's column has (decomposition/sparse_lu_run.mojo `lu_room`): no
value enters it, but two machines may take two ways for one matrix. SO BOTH WAYS ANSWER THE SAME WORDS, and the same
bits on every vendor do not depend on the way:
  the factors  Pr A Pc = L U with SuperLU's pivot rule, the same largest candidate, the same tie (the lower row of A),
               each entry's steps in ascending order of the pivot columns, each t - l u in one rounding: the same
               pivots and the same nonzero words. Inside the factorization the sign of a zero can differ (by fronts a
               step is passed over when its multiplier is zero, by columns when the multiplier or the entry of U is,
               and t - l u with t = -0 and l u = -0 makes +0); a zero is never a pivot, never a multiplier that is
               used and never a stored entry of L or U, so no answered word shows it
  a solution   a row of L takes its columns ascending and a row of U descending, by fronts on the fronts (a row a
               thread in a large front: decomposition/sparse_lu_cells.mojo ONE ORDER A ROW) and by columns through
               the two triangles (`FactorPlan`): the same steps in the same order, so the same words; splu
               followed by splu_solve takes them too
  the record   its levels are the column elimination tree's (`LuPlan.tree_levels`), not the fronts'
checks/native_tests/sparse_lu_check.mojo compares the two ways' factors, solutions and records word for word.

LIFETIMES. A list a queued copy reads is named after the wait that follows it. No state: a second binary compiling this
file holds nothing."""
from core.d64_words import D64_ZERO, dabs
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from decomposition.sparse_column_lu_run import ColumnFactors, ColumnRules, column_lu_on
from decomposition.sparse_lu_cells import LuArgs, SV_PLACE, SV_ZERO
from decomposition.sparse_lu_run import LU_SIDE_WORDS, LuRules, SparseLu, lu_launch
from decomposition.sparse_matrix64 import (
    SpCsr, SpD64, SpI32, sp_fetched, sp_send, sp_send64, sp_sent, sp_sent64, sp_tasks, sp_turned, sp_values, sp_words,
)
from decomposition.sparse_sides import sides_in, sides_out
from decomposition.sparse_work_cells import PT_PUT, PT_TAKE, WkArgs
from decomposition.sparse_work_run import TriPlan, WkWords, permuted, tri_solve_there
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords, st_wait


def factor_solve_there[DEVICE: Bool](
    mut low: WkWords[DEVICE], low_entries: Int, mut up: WkWords[DEVICE], up_entries: Int, perm_r: SpI32, perm_c: SpI32,
    turned: Bool, mut y: StWords[DType.uint64, DEVICE], width: Int,
) raises -> Int:
    """`FactorPlan`'s steps with factors whose words are on the device already (`turned`: L^T and U^T as `low` and `up`): the
    `width` right sides y (n rows) become the solutions. Where it ran. Waits."""
    var n = perm_r.count
    var ran: Int
    var last: Int
    if turned:
        var z = permuted[True, DEVICE](low, perm_c, y, width)
        ran = tri_solve_there[DEVICE](up, n, up_entries, True, False, z, width)
        last = tri_solve_there[DEVICE](low, n, low_entries, False, True, z, width)
        var x = permuted[False, DEVICE](low, perm_r, z, width)
        swap(y, x)
    else:
        var z = permuted[True, DEVICE](low, perm_r, y, width)
        ran = tri_solve_there[DEVICE](low, n, low_entries, True, True, z, width)
        last = tri_solve_there[DEVICE](up, n, up_entries, False, False, z, width)
        var x = permuted[False, DEVICE](low, perm_c, z, width)
        swap(y, x)
    return ran if ran == last else 0


struct _SideWords[DEVICE: Bool](Movable):
    """A sparse B^T as a run's words: its structure uploaded, and its values, uploaded or (`SpCsr.there`) the buffer that holds
    them. The caller names it, and the matrix, after the last wait."""
    var ptr: StWords[DType.int32, Self.DEVICE]
    var idx: StWords[DType.int32, Self.DEVICE]
    var val: StWords[DType.uint64, Self.DEVICE]
    var share: Int  # about how many entries a right side has

    def __init__(out self, sides: SpCsr) raises:
        var entries = sides.nnz()
        self.ptr = sp_sent[DType.int32, Self.DEVICE](sides.ptr.host, sides.rows + 1)
        self.idx = sp_sent[DType.int32, Self.DEVICE](sides.idx.host, entries)
        self.val = sp_values[Self.DEVICE](sides)
        self.share = entries // sides.rows + 1

    def keep(self):
        """Named after the wait."""
        pass


struct FactorPlan[DEVICE: Bool](Movable):
    """The two factors of Pr A Pc = L U kept for block after block of right sides: the factors' words, the levels of their rows and
    the two permutations on the run's column once. THE STEPS: a right side goes to the factors' order, through the triangle that is
    solved downwards, through the other, and back. Of A these are Pr, L (its diagonal ones), U, Pc; of A^T = Pc U^T L^T Pr
    (`turned`) the permutations change places, and the triangles their order: Pc, U^T, L^T (its diagonal ones), Pr.

    WHAT IT IS GOOD FOR: these numbers in these places, under these permutations, on this column's context. It holds the values, so
    another matrix of the same structure needs another plan (`SquareSolver.remake` drops it)."""
    var n: Int
    var low: TriPlan[Self.DEVICE]
    var up: TriPlan[Self.DEVICE]
    var rows: StWords[DType.int32, Self.DEVICE]
    var columns: StWords[DType.int32, Self.DEVICE]
    var z: StWords[DType.uint64, Self.DEVICE]  # a block of right sides in the factors' order

    def __init__(out self, low: SpCsr, up: SpCsr, perm_r: SpI32, perm_c: SpI32, turned: Bool) raises:
        """Of L and U. Waits."""
        var n = perm_r.count
        self.n = n
        if turned:
            self.low = TriPlan[Self.DEVICE](sp_turned(up), True, False)
            self.up = TriPlan[Self.DEVICE](sp_turned(low), False, True)
            self.rows = sp_sent[DType.int32, Self.DEVICE](perm_c.host, n)
            self.columns = sp_sent[DType.int32, Self.DEVICE](perm_r.host, n)
        else:
            self.low = TriPlan[Self.DEVICE](low, True, True)
            self.up = TriPlan[Self.DEVICE](up, False, False)
            self.rows = sp_sent[DType.int32, Self.DEVICE](perm_r.host, n)
            self.columns = sp_sent[DType.int32, Self.DEVICE](perm_c.host, n)
        self.z = StWords[DType.uint64, Self.DEVICE](1)
        st_wait[Self.DEVICE]()
        perm_r.keep()  # read by the uploads the wait ended
        perm_c.keep()

    def solve(mut self, mut y: StWords[DType.uint64, Self.DEVICE], width: Int) raises -> Int:
        """The `width` right sides y (n rows) become the solutions. Where it ran. Enqueued, but for the wait that gives a wider block
        its room: the caller names the plan after the next wait."""
        var count = self.n * width
        if self.z.count < count:
            var z = StWords[DType.uint64, Self.DEVICE](count, 0, False)
            swap(self.z, z)
            st_wait[Self.DEVICE]()  # (no launch reads the words let go)
            z.keep()
        var none = self.low.run.no_place.at()
        var rest = self.low.run.no_word.at()
        self.low.run.launch[PT_PUT](count, 1, WkArgs(width=width), self.rows.at(), none, y.at(), self.z.at(), rest, none)
        self.low.solve(self.z, width)
        self.up.solve(self.z, width)
        self.low.run.launch[PT_TAKE](count, 1, WkArgs(width=width), self.columns.at(), none, self.z.at(), y.at(), rest, none)
        return self.low.run.ran if self.low.run.ran == self.up.run.ran else 0


struct SquareSolver[DEVICE: Bool](Movable):
    """A square A factored, unless it is `singular`. Its plan (the ordering, the elimination tree, the fronts) is of A's structure
    alone: `remake` keeps it for other values."""
    var n: Int
    var entries: Int  # of the matrix the plan was made for
    var singular: Bool
    var by_columns: Bool
    #: where the numbers were made, and the levels of independent work they took (the entry's record)
    var ran: Int
    var levels: Int
    var fronts: SparseLu[Self.DEVICE]
    var columns: ColumnFactors
    var kept: List[FactorPlan[Self.DEVICE]]  # by columns: the factors of the solves, from the first solve on
    var y: StWords[DType.uint64, Self.DEVICE]  # the right sides, when by columns (else the fronts' own)

    def __init__(out self, a: SpCsr, turned: SpCsr, rules: LuRules) raises:
        """The square A (turned = A^T, no empty matrix) factored under `rules`."""
        self = Self(a, turned, SparseLu[Self.DEVICE](a, turned, rules))

    def __init__(out self, a: SpCsr, turned: SpCsr, var fronts: SparseLu[Self.DEVICE]) raises:
        """The same, its fronts' factorization made: `turned` is read only where their plan is `wide`."""
        self.n = a.rows
        self.entries = a.nnz()
        self.fronts = fronts^
        self.by_columns = self.fronts.plan.wide
        self.columns = ColumnFactors(1)
        self.kept = List[FactorPlan[Self.DEVICE]]()
        self.y = StWords[DType.uint64, Self.DEVICE](1)
        self.singular = self.fronts.singular
        self.ran = self.fronts.ran
        self.levels = self.fronts.plan.tree_levels  # (the tree's, whichever way: the record is one on every machine)
        if self.by_columns:
            self._columns_made(a, turned)

    def _columns_made(mut self, a: SpCsr, turned: SpCsr) raises:
        """The factorization by columns, on the plan's own tree: the columns are not ordered a second time."""
        var rules = ColumnRules(self.fronts.rules.spec, self.fronts.rules.threshold)
        self.columns = column_lu_on[Self.DEVICE](a, turned, self.fronts.plan.tree, rules)
        self.singular = self.columns.singular
        self.ran = self.columns.ran
        self.levels = self.columns.levels

    def remake(mut self, a: SpCsr, turned: SpCsr) raises:
        """A matrix of the same structure, entry for entry, with other values factored in the first one's place (turned = its
        transpose). The plan stays, and the room of the right sides. Waits.

        WHAT THE KEPT PLAN STANDS ON: A's rows, their columns in their order, stored zeros among them, and the rules (the ordering,
        relax, panel, threshold), which are this solver's own; no value. So the factorization under it takes the same ordering and the
        same search of a pivot as one made anew, and answers its words (checks/native_tests/sparse_lu_check.mojo `_a_plan_is_kept`).
        Another structure or other rules need another solver; the device is DEVICE's one context. A matrix with another number of rows
        or entries is refused; that the entries stand in the same places is the caller's word (the shifts of norm(ord=-2) write
        their values into the first one's arrays)."""
        if a.rows != self.n or a.nnz() != self.entries:
            raise Error("mojolearn: internal error (please report it): a sparse factorization's plan was kept for another structure")
        if self.by_columns:
            st_wait[Self.DEVICE]()  # (no launch reads the factors let go)
            self.kept.clear()
            self._columns_made(a, turned)
        else:
            self.fronts.remake(a)
            self.singular = self.fronts.singular
            self.ran = self.fronts.ran

    def sides(self, count: Int) -> Int:
        """How many of `count` right sides are solved together."""
        return max(min(count, LU_SIDE_WORDS // max(self.n, 1)), 1)

    def open_sides(mut self, width: Int) raises:
        """Room for `width` right sides."""
        if self.by_columns:
            var y = StWords[DType.uint64, Self.DEVICE](self.n * width, 0, False)
            swap(self.y, y)
            st_wait[Self.DEVICE]()  # (no launch reads the words let go)
            y.keep()
        else:
            self.fronts.open_sides(width)

    def y_at(self) -> StPtr:
        """The right sides, and after `solve` the solutions."""
        return self.y.at() if self.by_columns else self.fronts.y.at()

    def solve(mut self, width: Int) raises:
        """The `width` right sides, n rows of them, become the solutions, by the columns of A. Enqueued."""
        if self.by_columns:
            if len(self.kept) == 0:
                self.kept.append(FactorPlan[Self.DEVICE](self.columns.low, self.columns.up, self.columns.perm_r, self.columns.perm_c,
                                                         False))
            self.ran = self.kept[0].solve(self.y, width)
        else:
            self.fronts.solve(width)
            self.ran = self.fronts.ran

    def _sent(mut self, src: SpD64, count: Int) raises:
        if self.by_columns:
            sp_send(self.y, src.host, count)
        else:
            sp_send(self.fronts.y, src.host, count)

    def _fetched(mut self, mut dst: SpD64, count: Int) raises:
        """The solutions on the host. Waits."""
        if self.by_columns:
            sp_fetched(self.y, dst.host, count)
        else:
            sp_fetched(self.fronts.y, dst.host, count)
        st_wait[Self.DEVICE]()

    def solve_words(mut self, b: List[Float64], k: Int, dst: Int, single: Bool) raises:
        """X of A X = B, B n x k by rows, to the answer at dst, each number rounded once to float32 when `single`."""
        var n = self.n
        var most = self.sides(k)
        self.open_sides(most)
        if most == k:
            if self.by_columns:
                sp_send64(self.y, b, n * k)
                self.solve(k)
                sp_words(self.y, n * k, dst, single)
            else:
                sp_send64(self.fronts.y, b, n * k)
                self.solve(k)
                sp_words(self.fronts.y, n * k, dst, single)
            _ = len(b)  # read by the upload the wait ended
            return
        var given = sp_sent64[False](b, n * k)
        var found = SpD64(n * k, 0, False)
        for first in range(0, k, most):  # driver-loop: over the blocks of right sides
            var width = min(most, k - first)
            var block = SpD64(n * width, 0, False)
            var tasks = sp_tasks(n, n * width)
            var chunk = host_predict_chunk(n, tasks)

            def gather(t: Int) {mut block, imm given, imm n, imm k, imm width, imm first, imm chunk}:
                for r in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows of the caller's array
                    for c in range(width):
                        block.host[r * width + c] = given.host[r * k + first + c]

            host_parallelize(gather, tasks)
            self._sent(block, n * width)
            self.solve(width)
            var made = SpD64(n * width, 0, False)
            self._fetched(made, n * width)
            block.keep()  # read by the upload the wait ended

            def scatter(t: Int) {mut found, imm made, imm n, imm k, imm width, imm first, imm chunk}:
                for r in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows of the answer
                    for c in range(width):
                        found.host[r * k + first + c] = made.host[r * width + c]

            host_parallelize(scatter, tasks)
        sp_words(found, n * k, dst, single)

    def solve_there(mut self, b: Int, wide: Bool, k: Int, dst: Int, single: Bool) raises:
        """`solve_words` where B lies on the device (`wide`: float64 numbers) and the answer stays there: the same blocks,
        cut and put back by launches (decomposition/sparse_sides.mojo). A GPU run's."""
        comptime if Self.DEVICE:
            var most = self.sides(k)
            self.open_sides(most)
            for first in range(0, k, most):  # driver-loop: over the blocks of right sides
                var width = min(most, k - first)
                sides_in(b, wide, self.y_at(), self.n, width, k, first)
                self.solve(width)
                sides_out(self.y_at(), dst, single, self.n, width, k, first)  # (waits)

    def _place(self, sides: _SideWords[Self.DEVICE], first: Int, width: Int) raises:
        """Rows `first` .. `first` + `width` - 1 of a sparse B^T scattered into the right sides, enqueued."""
        var a = LuArgs(0, 0, 0, 0, 0, self.n, width, first)
        var y = self.y_at()
        var t = self.fronts.t.at()  # (the two launches read no table, front or solution)
        var v = self.fronts.v.at()
        var s = self.fronts.s.at()
        var idx = sides.idx.at()
        var ptr = sides.ptr.at()
        var val = sides.val.at()
        _ = lu_launch[SV_ZERO, Self.DEVICE](self.n * width, 1, a, t, idx, ptr, v, val, y, s)
        _ = lu_launch[SV_PLACE, Self.DEVICE](width, sides.share, a, t, idx, ptr, v, val, y, s)

    def solve_placed(mut self, sides: SpCsr, dst: Int, single: Bool) raises:
        """`solve_there` of a sparse B whose values lie on the device, given as its transpose `sides`: the dense solutions at the
        answer's own device words `dst`. A GPU run's."""
        comptime if Self.DEVICE:
            var k = sides.rows
            var most = self.sides(k)
            self.open_sides(most)
            var words = _SideWords[Self.DEVICE](sides)
            for first in range(0, k, most):  # driver-loop: over the blocks of right sides
                var width = min(most, k - first)
                self._place(words, first, width)
                self.solve(width)
                sides_out(self.y_at(), dst, single, self.n, width, k, first)  # (waits)
            words.keep()  # read by launches the waits ended, as the host's lists are by its uploads
            _ = sides.nnz()

    def solve_turned(mut self, sides: SpCsr) raises -> SpCsr:
        """X^T of A X = B, B n x k given as its transpose `sides` (k rows; its values on the host or, `sides.there`, on the
        device): the nonzeros of X."""
        var n = self.n
        var k = sides.rows
        var most = self.sides(k)
        self.open_sides(most)
        var given = _SideWords[Self.DEVICE](sides)
        var parts = List[SpCsr]()
        for first in range(0, k, most):  # driver-loop: over the blocks of right sides
            var width = min(most, k - first)
            self._place(given, first, width)
            self.solve(width)
            var words = SpD64(n * width, 0, False)
            self._fetched(words, n * width)
            parts.append(_nonzero_columns(words, n, width))
        given.keep()  # read by launches the waits ended
        sides.val.keep()
        return _joined(parts, n)

    def solve_sparse(mut self, sides: SpCsr) raises -> SpCsr:
        """X of A X = B, `sides` B^T."""
        return sp_turned(self.solve_turned(sides))

    def factors(mut self, mut low: SpCsr, mut up: SpCsr, mut perm_r: SpI32, mut perm_c: SpI32) raises:
        """L and U as CSR matrices and SciPy's two permutations (`SparseLu.factors`); by columns they are handed over."""
        if self.by_columns:
            swap(low, self.columns.low)
            swap(up, self.columns.up)
            swap(perm_r, self.columns.perm_r)
            swap(perm_c, self.columns.perm_c)
        else:
            self.fronts.factors(low, up, perm_r, perm_c)


def _nonzero_columns(words: SpD64, n: Int, width: Int) raises -> SpCsr:
    """The nonzeros of the columns of an n x width block, a column a row of the answer."""
    var held = SpCsr(width, n, 0)
    var tasks = sp_tasks(width, n * width)
    var chunk = host_predict_chunk(width, tasks)

    def count(t: Int) {mut held, imm words, imm n, imm width, imm chunk}:
        for c in range(t * chunk, min((t + 1) * chunk, width)):  # parallel: this task's columns
            var kept = 0
            for r in range(n):
                if dabs(words.host[r * width + c]) != D64_ZERO:
                    kept += 1
            held.ptr.host[c + 1] = Int32(kept)

    host_parallelize(count, tasks)
    for c in range(width):  # driver-loop: prefix sum over columns (serial by nature: each offset needs the previous)
        held.ptr.host[c + 1] += held.ptr.host[c]
    held.idx = SpI32(held.nnz(), 0, False)
    held.val = SpD64(held.nnz(), 0, False)

    def fill(t: Int) {mut held, imm words, imm n, imm width, imm chunk}:
        for c in range(t * chunk, min((t + 1) * chunk, width)):  # parallel: this task's columns
            var at = Int(held.ptr.host[c])
            for r in range(n):
                if dabs(words.host[r * width + c]) != D64_ZERO:
                    held.idx.host[at] = Int32(r)
                    held.val.host[at] = words.host[r * width + c]
                    at += 1

    host_parallelize(fill, tasks)
    return held^


def _joined(mut parts: List[SpCsr], cols: Int) raises -> SpCsr:
    """Matrices of `cols` columns, one under the other."""
    if len(parts) == 1:
        return parts.pop()
    var rows = 0
    var entries = 0
    for k in range(len(parts)):  # small-loop(the blocks of right sides)
        rows += parts[k].rows
        entries += parts[k].nnz()
    if entries > 2147483647:
        raise Error("MemoryError: mojolearn.sparse.linalg: the solution has more than 2^31 - 1 nonzeros")
    var made = SpCsr(rows, cols, entries)
    var row = 0
    var at = 0
    for k in range(len(parts)):  # small-loop(the blocks of right sides)
        var count = parts[k].nnz()
        for r in range(parts[k].rows):  # small-loop(one offset a right side)
            made.ptr.host[row + r + 1] = Int32(at) + parts[k].ptr.host[r + 1]
        if count > 0:
            sp_send(made.idx, parts[k].idx.host, count, at)
            sp_send(made.val, parts[k].val.host, count, at)
        row += parts[k].rows
        at += count
    return made^
