# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE INTERPOLATION FUNCTIONS RUN (lane w764): `InterpRun[DEVICE]`, the buffers of one call on this library's own
column and the launches over them. DEVICE: one GPU thread a unit, on the structured solves' process context
(decomposition/tridiag_fn_run.mojo TD_CTX_SLOT); else a launch is one split of its units across the host's cores. The
unit is one function, interpolate/cells.mojo `interp_cell`, so both columns make the same words.

THE BANDED SOLVES are linalg.solve_banded's and solveh_banded's own launches (decomposition/structured_run.mojo
`tm_run`), over a band and lines that this run's cells wrote where the solver reads them: nothing goes through host
memory between a fit's equations, its solve and what follows. A full system is the same LU over its own n x n words
(`solve_full`): one copy of the matrix, factored in place.

LIFETIMES. A buffer a queued launch reads is a field, or, once replaced (`system`, `lay_places`), is kept in `old` to the
run's end; a list a queued copy reads is kept with it; every run ends in a wait (`finish`, or the check of a
factorization). No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memcpy

from core.d64_words import dw
from core.device_lent import answer_words, lent_words, publish_words
from core.device_sort64 import device_sort_ids64
from core.member_dtypes import MEMBER_F64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from core.neural_context import process_ctx
from core.spline_cells import SPLINE_WIDE
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.structured_cells import (
    ST_BAND, StPtr, TM_BAND_CHOLESKY, TM_BAND_LU, TM_CHOLESKY_SOLVE, TM_FULL_LU, TM_FULL_SOLVE, TM_LU_SOLVE,
)
from decomposition.structured_run import StWords, _failure, st_wait, tm_run
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from interpolate.cells import interp_cell
from interpolate.words import InterpArgs
from x_decomp.cells import I32Ptr

#: The words of one launch's rows of B-splines of a high degree (`InterpRun.run_lent`): 128 MiB.
comptime _LENT_WORDS = 1 << 24


def ipk_kernel[CELL: Int](w: StPtr, s: StPtr, y: StPtr, mp: I32Ptr, units: Int64, i0: Int64, i1: Int64, i2: Int64,
                          i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64, i9: Int64, i10: Int64,
                          i11: Int64, i12: Int64):
    """Unit t of the launch on thread t."""
    var t = _gid()
    if t < Int(units):
        interp_cell[CELL](t, InterpArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8),
                                        Int(i9), Int(i10), Int(i11), Int(i12)), w, s, y, mp, w)


def ipk_lent_kernel[CELL: Int](w: StPtr, s: StPtr, y: StPtr, mp: I32Ptr, x: StPtr, first: Int64, units: Int64, need: Int64,
                               i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64,
                               i8: Int64, i9: Int64, i10: Int64, i11: Int64, i12: Int64):
    """Unit first + t of the launch on thread t, its rows in the `need` words of x that are thread t's."""
    var t = _gid()
    if t < Int(units):
        interp_cell[CELL, True](Int(first) + t, InterpArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6),
                                                           Int(i7), Int(i8), Int(i9), Int(i10), Int(i11), Int(i12)),
                                w, s, y, mp, x.unsafe_offset(t * Int(need)))


struct InterpRun[DEVICE: Bool](Movable):
    #: the inputs, tables and answers; a system's band and its lines (interpolate/words.mojo); two words no launch reads
    var w: StWords[DType.uint64, Self.DEVICE]
    var s: StWords[DType.uint64, Self.DEVICE]
    var y: StWords[DType.uint64, Self.DEVICE]
    var z1: StWords[DType.uint64, Self.DEVICE]
    var z2: StWords[DType.uint64, Self.DEVICE]
    #: places; a factorization's state and pivots; the system of each line
    var mp: StWords[DType.int32, Self.DEVICE]
    var st: StWords[DType.int32, Self.DEVICE]
    var line_of: StWords[DType.int32, Self.DEVICE]
    #: what queued work may still read (module note)
    var old: List[StWords[DType.uint64, Self.DEVICE]]
    var old_places: List[StWords[DType.int32, Self.DEVICE]]
    #: the rows of B-splines of a high degree (`_rows_of`): the last ones serve, the smaller ones before them are kept
    var rows: List[StWords[DType.uint64, Self.DEVICE]]
    var numbers: List[List[Float64]]
    var places: List[List[Int32]]

    def __init__(out self, words: Int) raises:
        """A run over `words` words, each written before it is read."""
        self.w = StWords[DType.uint64, Self.DEVICE](words, 0, False)
        self.s = StWords[DType.uint64, Self.DEVICE](1)
        self.y = StWords[DType.uint64, Self.DEVICE](1)
        self.z1 = StWords[DType.uint64, Self.DEVICE](1)
        self.z2 = StWords[DType.uint64, Self.DEVICE](1)
        self.mp = StWords[DType.int32, Self.DEVICE](1)
        self.st = StWords[DType.int32, Self.DEVICE](1)
        self.line_of = StWords[DType.int32, Self.DEVICE](1)
        self.old = List[StWords[DType.uint64, Self.DEVICE]]()
        self.old_places = List[StWords[DType.int32, Self.DEVICE]]()
        self.rows = List[StWords[DType.uint64, Self.DEVICE]]()
        self.numbers = List[List[Float64]]()
        self.places = List[List[Int32]]()

    def load(mut self, at: Int, address: Int, count: Int, lent: Bool = False) raises:
        """The caller's `count` float64 numbers at `address` (his for the call) to the words from `at` on; `lent` (lane
        w891): they lie on the device, on whose queue this run is (core/session_queue.mojo), and are copied there."""
        if count <= 0:
            return
        comptime if Self.DEVICE:
            if lent:
                var ctx = process_ctx[TD_CTX_SLOT]()
                var part = self.w.held[0].create_sub_buffer[DType.uint64](at, count)
                ctx.enqueue_copy(dst_buf=part, src_buf=lent_words[DType.uint64](ctx, address, count, True))
                self.w.held.append(part^)
                return
        self.w.load(address, count, at)

    def fill(mut self, at: Int, count: Int, value: Float64) raises:
        """The `count` words from `at` on are `value` (lane w1281: a table of one number is not sent to the device)."""
        if count <= 0:
            return
        comptime if Self.DEVICE:
            var part = self.w.held[0].create_sub_buffer[DType.uint64](at, count)
            process_ctx[TD_CTX_SLOT]().enqueue_memset(part, dw(value))
            self.w.held.append(part^)
        else:
            self.put(at, List[Float64](length=count, fill=value))

    def put(mut self, at: Int, var values: List[Float64]) raises:
        """Numbers to the words from `at` on."""
        if len(values) > 0:
            self.w.load(Int(values.unsafe_ptr()), len(values), at)
            self.numbers.append(values^)

    def lay_places(mut self, var values: List[Int32]) raises:
        """The places mp of the launches that follow."""
        if len(values) == 0:
            return
        var fresh = StWords[DType.int32, Self.DEVICE](len(values), Int(values.unsafe_ptr()))
        swap(self.mp, fresh)
        self.old_places.append(fresh^)
        self.places.append(values^)

    def lay_places_of(mut self, places: StWords[DType.int32, Self.DEVICE], first: Int, count: Int) raises:
        """`lay_places` of `count` of another run's or search's places, from the `first` on, copied on this column; the caller
        names `places` after the run's end."""
        var fresh = StWords[DType.int32, Self.DEVICE](count, 0, False)
        fresh.load_from(Int(places.at().unsafe_offset(first)), count, 0, Self.DEVICE)
        swap(self.mp, fresh)
        self.old_places.append(fresh^)

    def room_for_places(mut self, count: Int) raises:
        """Room for `count` places mp, which the next launch writes."""
        var fresh = StWords[DType.int32, Self.DEVICE](count, 0, False)
        swap(self.mp, fresh)
        self.old_places.append(fresh^)

    def give_places(mut self) raises -> StWords[DType.int32, Self.DEVICE]:
        """The places mp, for another run; after `finish`."""
        var held = StWords[DType.int32, Self.DEVICE](1, 0, False)
        swap(self.mp, held)
        return held^

    def adopt_places(mut self, mut places: StWords[DType.int32, Self.DEVICE]):
        """The places of the launches that follow, from another run's `give_places`; `places` then holds this run's own,
        which the caller names after the run's end."""
        swap(self.mp, places)

    def address(self, at: Int) -> Int:
        """Where the words from `at` on are, in this run's own memory (a GPU's on the GPU): for an entry that reads and
        writes there, once the queued launches are done (`st_wait`) and before the next one."""
        return Int(self.w.at().unsafe_offset(at))

    def sort_places(mut self, at: Int, n: Int) raises:
        """The places mp of the launches that follow: the numbers 0 .. n - 1 of the n words from `at` on (no NaN) in
        ascending order of the words, equal ones in their own order. The GPU's radix sort (core/device_sort64.mojo), or the
        same order across the host's cores (core/host_sort64.mojo)."""
        var fresh = StWords[DType.int32, Self.DEVICE](n, 0, False)
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var keys = self.w.held[0].create_sub_buffer[DType.uint64](at, n)
            var ids = fresh.held[0].create_sub_buffer[DType.uint32](0, n)
            device_sort_ids64(ctx, keys, n, ids)
            _ = keys^  # (read by the sort's launches, which it waits for)
            _ = ids^
        else:
            var order = host_sort_ids64(MutPointer[Float64, MutUntrackedOrigin](
                unsafe_from_address=Int(self.w.host.unsafe_ptr())).unsafe_offset(at), n)
            for i in range(n):  # one cast a place, after the sort of them across the cores
                fresh.host[i] = Int32(order[i])
        swap(self.mp, fresh)
        self.old_places.append(fresh^)

    def system(mut self, band: Int, lines: Int) raises:
        """A new band of zeros and new lines for the launches that follow."""
        var fresh_band = StWords[DType.uint64, Self.DEVICE](band)
        swap(self.s, fresh_band)
        self.old.append(fresh_band^)
        var fresh_lines = StWords[DType.uint64, Self.DEVICE](lines, 0, False)
        swap(self.y, fresh_lines)
        self.old.append(fresh_lines^)

    def run[CELL: Int](self, units: Int, work: Int, a: InterpArgs) raises:
        """The units of the launch CELL, each of about `work` operations (it sizes the host's tasks)."""
        if units <= 0:
            return
        var w = self.w.at()
        var s = self.s.at()
        var y = self.y.at()
        var mp = self.mp.at()
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            ctx.enqueue_function[ipk_kernel[CELL]](
                w, s, y, mp, Int64(units), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5),
                Int64(a.i6), Int64(a.i7), Int64(a.i8), Int64(a.i9), Int64(a.i10), Int64(a.i11), Int64(a.i12),
                grid_dim=_grid(units), block_dim=GE_TPB)
        else:
            var total = units * max(work, 1)
            var tasks = max(host_predict_task_count_work(units, total), 1)
            var chunk = host_predict_chunk(units, tasks)

            def task(t: Int) {imm a, imm w, imm s, imm y, imm mp, imm units, imm chunk}:
                for u in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's units
                    interp_cell[CELL](u, a, w, s, y, mp, w)

            host_parallelize(task, tasks, total)

    def run_spline[CELL: Int](mut self, units: Int, work: Int, a: InterpArgs, k: Int) raises:
        """`run` of a cell that holds the B-splines of degree k at a point: in its frame, or from SPLINE_WIDE on in words of
        the run."""
        if k < SPLINE_WIDE:
            self.run[CELL](units, work, a)
        else:
            self.run_lent[CELL](units, work, a, 2 * (k + 1))  # (two rows: IC_JUMP)

    def run_lent[CELL: Int](mut self, units: Int, work: Int, a: InterpArgs, need: Int) raises:
        """`run` with `need` words a unit for the cell's rows: the GPU's units in launches of at most _LENT_WORDS words of
        them, one after the other on the queue; a host's task has one unit's."""
        if units <= 0:
            return
        var w = self.w.at()
        var s = self.s.at()
        var y = self.y.at()
        var mp = self.mp.at()
        comptime if Self.DEVICE:
            var most = min(units, max(_LENT_WORDS // need, 1))
            var x = self._rows_of(most * need)
            var ctx = process_ctx[TD_CTX_SLOT]()
            for first in range(0, units, most):  # driver-loop: over the launches
                var count = min(most, units - first)
                ctx.enqueue_function[ipk_lent_kernel[CELL]](
                    w, s, y, mp, x, Int64(first), Int64(count), Int64(need), Int64(a.i0), Int64(a.i1), Int64(a.i2),
                    Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), Int64(a.i8), Int64(a.i9),
                    Int64(a.i10), Int64(a.i11), Int64(a.i12), grid_dim=_grid(count), block_dim=GE_TPB)
        else:
            var total = units * max(work, 1)
            var tasks = max(host_predict_task_count_work(units, total), 1)
            var chunk = host_predict_chunk(units, tasks)
            var x = self._rows_of(tasks * need)

            def task(t: Int) {imm a, imm w, imm s, imm y, imm mp, imm x, imm units, imm chunk, imm need}:
                for u in range(t * chunk, min((t + 1) * chunk, units)):  # parallel: this task's units
                    interp_cell[CELL, True](u, a, w, s, y, mp, x.unsafe_offset(t * need))

            host_parallelize(task, tasks, total)

    def _rows_of(mut self, words: Int) raises -> StPtr:
        """At least `words` words for `run_lent`'s rows: the last ones where they are enough (a launch writes a row before it
        reads it, and the launches run in their order), so a search's many launches share one buffer."""
        if len(self.rows) == 0 or self.rows[len(self.rows) - 1].count < words:
            self.rows.append(StWords[DType.uint64, Self.DEVICE](words, 0, False))
        return self.rows[len(self.rows) - 1].at()

    def _factor(mut self, systems: Int, order: Int, lines: Int) raises:
        """The state of `systems` factorizations and the system of each of `lines` lines, as many a system."""
        var state = StWords[DType.int32, Self.DEVICE](systems * (ST_BAND + order))
        swap(self.st, state)
        self.old_places.append(state^)
        var of = List[Int32](length=max(lines, 1), fill=Int32(0))
        if systems > 1:
            var each = lines // systems
            for k in range(lines):  # small-loop(one index a right-hand side)
                of[k] = Int32(k // each)
        var line_of = StWords[DType.int32, Self.DEVICE](len(of), Int(of.unsafe_ptr()))
        swap(self.line_of, line_of)
        self.old_places.append(line_of^)
        self.places.append(of^)

    def solve_general(mut self, systems: Int, order: Int, l: Int, u: Int, lines: Int) raises -> Bool:
        """The lines of y become the solutions of the systems of s (each 2 l + u + 1 rows of `order` words, the first l
        zeros), by LU with partial pivoting; False when one is singular. Waits."""
        var stored = 2 * l + u + 1
        self._factor(systems, order, lines)
        tm_run[TM_BAND_LU, Self.DEVICE](systems, 2 * systems * l * (l + u) * order, self.s.at(), self.y.at(),
                                        self.z1.at(), self.z2.at(), self.st.at(), self.line_of.at(), order, l, u, stored,
                                        0, 0)
        tm_run[TM_LU_SOLVE, Self.DEVICE](lines, 4 * lines * order * (2 * l + u), self.s.at(), self.y.at(), self.z1.at(),
                                         self.z2.at(), self.st.at(), self.line_of.at(), order, l, u, stored, 0, 0)
        return _failure(self.st, systems, ST_BAND + order) == 0

    def solve_full(mut self, systems: Int, order: Int, lines: Int) raises -> Bool:
        """The same for full systems, each its order x order words row by row, factored where they are."""
        self._factor(systems, order, lines)
        var most = order - 1
        tm_run[TM_FULL_LU, Self.DEVICE](systems, 2 * systems * most * most * order, self.s.at(), self.y.at(), self.z1.at(),
                                        self.z2.at(), self.st.at(), self.line_of.at(), order, most, most, order, 0, 0)
        tm_run[TM_FULL_SOLVE, Self.DEVICE](lines, 4 * lines * order * order, self.s.at(), self.y.at(), self.z1.at(),
                                           self.z2.at(), self.st.at(), self.line_of.at(), order, most, most, order, 0, 0)
        return _failure(self.st, systems, ST_BAND + order) == 0

    def solve_definite(mut self, systems: Int, order: Int, u: Int, lines: Int) raises -> Bool:
        """The same for positive definite systems in the lower form (u + 1 rows of `order` words each), by Cholesky."""
        self._factor(systems, order, lines)
        tm_run[TM_BAND_CHOLESKY, Self.DEVICE](systems, systems * u * u * order, self.s.at(), self.y.at(), self.z1.at(),
                                              self.z2.at(), self.st.at(), self.line_of.at(), order, 1, u, u + 1, 0, 0)
        tm_run[TM_CHOLESKY_SOLVE, Self.DEVICE](lines, 4 * lines * order * u, self.s.at(), self.y.at(), self.z1.at(),
                                               self.z2.at(), self.st.at(), self.line_of.at(), order, 1, u, u + 1, 0, 0)
        return _failure(self.st, systems, ST_BAND + order) == 0

    def solve_again(mut self, order: Int, u: Int, lines: Int) raises:
        """The lines of y, written anew, become the solutions of the system that `solve_definite` factored last (one system).
        Does not wait."""
        tm_run[TM_CHOLESKY_SOLVE, Self.DEVICE](lines, 4 * lines * order * u, self.s.at(), self.y.at(), self.z1.at(),
                                               self.z2.at(), self.st.at(), self.line_of.at(), order, 1, u, u + 1, 0, 0)

    def take_rows(mut self, at: Int, n: Int, total: Int, curves: Int, address: Int, stays: Bool, last: Bool = False) raises:
        """The n rows of `curves` words from `at` on to `address` (`take`), and behind them, up to `total` rows, zeros or
        (last) the n-th row again: FITPACK's padding of a spline's coefficients. Waits."""
        self.take(at, n * curves, address, stays)
        var more = (total - n) * curves
        comptime if Self.DEVICE:
            if stays:
                if last:
                    for i in range(n, total):  # small-loop(degree + 1 rows)
                        self.take(at + (n - 1) * curves, curves, address + 8 * i * curves, True)
                elif more > 0:
                    var ctx = process_ctx[TD_CTX_SLOT]()
                    var rest = answer_words[DType.uint64](ctx, address + 8 * n * curves, more, True)
                    ctx.enqueue_memset(rest, UInt64(0))
                    self.w.held.append(rest^)
                self.finish()
                return
        self.finish()
        var c = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
        for i in range(n * curves, n * curves + more):  # small-loop(degree + 1 rows)
            c[unsafe_offset=i] = c[unsafe_offset=i - curves] if last else 0.0

    def take(mut self, at: Int, count: Int, address: Int, stays: Bool = False, whole: Bool = False) raises:
        """`count` words from `at` on to `address`, there after `finish`; `stays` (lane w891): `address` is the answer's
        device memory (core/device_lent.mojo LentAnswers); `whole`: they are int64 words, which the publishing pass of a
        float64 answer must not read."""
        if count <= 0:
            return
        var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)
        comptime if Self.DEVICE:
            var part = self.w.held[0].create_sub_buffer[DType.uint64](at, count)
            if stays:
                var ctx = process_ctx[TD_CTX_SLOT]()
                ctx.enqueue_copy(dst_buf=answer_words[DType.uint64](ctx, address, count, True), src_buf=part)
                if not whole:
                    publish_words(ctx, address, count, MEMBER_F64)
                self.w.held.append(part^)
                return
            process_ctx[TD_CTX_SLOT]().enqueue_copy(dst_ptr=dst, src_buf=part)
            self.w.held.append(part^)
        else:
            unsafe_memcpy(dest=dst, src=MutPointer[UInt64, MutUntrackedOrigin](
                unsafe_from_address=Int(self.w.host.unsafe_ptr())).unsafe_offset(at), count=count)

    def values(mut self, at: Int, count: Int) raises -> List[Float64]:
        """`count` words from `at` on as numbers; waits."""
        var found = List[Float64](length=max(count, 1), fill=0.0)
        self.take(at, count, Int(found.unsafe_ptr()))
        self.finish()
        return found^

    def finish(mut self) raises:
        """The end of the queued launches and copies: every buffer and list above is named after it."""
        st_wait[Self.DEVICE]()
        self.w.keep()
        self.old.clear()
        self.old_places.clear()
        self.numbers.clear()
        self.places.clear()
