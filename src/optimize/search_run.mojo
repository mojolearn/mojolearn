# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN of scipy.optimize's root finding, global optimisation and quadratic assignment (lane w750, 2026-12-23) on the
host column and on this library's GPU, through the one body of each unit (optimize/search_cells.mojo `search_unit`), called
by the host's tasks and by the kernels alike, so every column makes the same words.

A RUN holds four blocks for one public call: `a` (float32) and `q` (int32), what the call was given (programs, bounds,
settings), written once; `s` (float32), what its launches read and write (a population, a grid's values, the answers);
and `ws`, one scratch slice per thread (device) or per task (host), made once. A launch (`run`) computes the units 0 ..
count - 1 of one operation; a call whose scratch would pass optimize/words.mojo OPT_WS_WORDS runs as ranges of units: the
range decides which thread computes a unit, never what it computes. Nothing is read back between two launches unless the
caller asks (`words`, which waits).

THE GPU: one thread per unit. A unit is a member of a population, a point of a grid, an entry of a matrix or one whole
solve (a chain of steps, each reading the last: the independent units of a root finding call are its starts, as minimize's
are its problems). THE HOST: the same units split over the cores.

AN ARRAY LENT ON THE DEVICE (lane w922) goes into `a` by one copy on this queue (`lend`: optimize/lent_parts.mojo), and
the rows of `s` a session keeps are answered where they are made (optimize/row_answers.mojo).

CARE: once per launch, one enqueue (the context is looked up once a run). No state: a second binary compiling this
file holds nothing; the device context is the optimize family's (core/session_queue.mojo OPTIMIZE_CTX_SLOT)."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view
from core.device_zero import enqueue_fill
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.device import OPT_TPB, _gid, _grid, _opt_ctx
from optimize.lent_parts import LentParts
from optimize.linalg_body import PF, PI
from optimize.qap_body import fq_sink_cols_block
from optimize.search_cells import SU_FQ_SINK_COLS, search_unit
from optimize.words import opt_range
from randstreams.qmc import QmcF32P, QmcTable, qmc_fill_device, qmc_fill_host


struct SearchWords[T: DType, DEVICE: Bool](Movable):
    """`count` words on the run's column: a list on the host, a buffer on the GPU (`held[0]`)."""

    var count: Int
    var host: List[Scalar[Self.T]]
    var held: List[DeviceBuffer[Self.T]]

    def __init__(out self, var words: List[Scalar[Self.T]], room: Int = 0) raises:
        """The given words. On the GPU the list stays in `host` until the run ends: the upload reads it. `room`: words
        after them that arrays lent on the device fill (`lend`; the host makes none of them)."""
        self.count = max(len(words) + room, 1)
        self.held = List[DeviceBuffer[Self.T]]()
        if len(words) == 0:
            words.append(Scalar[Self.T](0))
        self.host = words^
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            self.held.append(ctx.enqueue_create_buffer[Self.T](self.count))
            if room == 0:
                ctx.enqueue_copy(dst_buf=self.held[0], src_ptr=self.host.unsafe_ptr())
            else:
                self.held.append(self.held[0].create_sub_buffer[Self.T](0, len(self.host)))
                ctx.enqueue_copy(dst_buf=self.held[1], src_ptr=self.host.unsafe_ptr())

    def __init__(out self, count: Int, zeroed: Bool) raises:
        """`count` words the run's launches write; zeros first when `zeroed`."""
        self.count = max(count, 1)
        self.host = List[Scalar[Self.T]]()
        self.held = List[DeviceBuffer[Self.T]]()
        comptime if Self.DEVICE:
            self.held.append(_opt_ctx().enqueue_create_buffer[Self.T](self.count))
            if zeroed:
                self.held[0].enqueue_fill(Scalar[Self.T](0))
        else:
            self.host = List[Scalar[Self.T]](length=self.count, fill=Scalar[Self.T](0))

    def put(self, at: Int, words: List[Scalar[Self.T]]) raises:
        """The host's `words` into the ones from `at` on, before the launches that read them: what follows an array lent
        on the device in a block the host did not make. Waits."""
        comptime if Self.DEVICE:
            if len(words) < 1:
                return
            var ctx = _opt_ctx()
            var part = self.held[0].create_sub_buffer[Self.T](at, len(words))
            ctx.enqueue_copy(dst_buf=part, src_ptr=words.unsafe_ptr())
            ctx.synchronize()  # the caller's list is read until here
            _ = part^
        else:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")

    def lend(mut self, at: Int, address: Int, count: Int) raises:
        """`count` words lent at device `address` copied to the words from `at` on, device to device, queued before the
        launches that read them. Both views are held as long as the words."""
        comptime if Self.DEVICE:
            if count < 1:
                return
            var ctx = _opt_ctx()
            var source = device_view[Self.T](ctx, address, count)
            var part = self.held[0].create_sub_buffer[Self.T](at, count)
            ctx.enqueue_copy(dst_buf=part, src_buf=source)
            self.held.append(source^)
            self.held.append(part^)
        else:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")

    @always_inline
    def at(self) -> MutPointer[Scalar[Self.T], MutAnyOrigin]:
        comptime if Self.DEVICE:
            return self.held[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        else:
            return MutPointer[Scalar[Self.T], MutAnyOrigin](unsafe_from_address=Int(self.host.unsafe_ptr()))


def run_copied[DEVICE: Bool](source: SearchRun[DEVICE], at: Int, into: SearchRun[DEVICE], to: Int, count: Int) raises:
    """`count` words of one run's `s` from word `at` on into another's from `to` on, where both lie (lane w1432). On the GPU: queued."""
    comptime if DEVICE:
        var some = source.s.held[0].create_sub_buffer[DType.float32](at, count)
        var place = into.s.held[0].create_sub_buffer[DType.float32](to, count)
        into.ctx[0].enqueue_copy(dst_buf=place, src_buf=some)
        _ = place^  # views: both runs' words outlive the queue
        _ = some^
    else:
        unsafe_memcpy(dest=into.s.at().unsafe_offset(to), src=source.s.at().unsafe_offset(at), count=count)


def search_kernel[OP: Int](a: PF, q: PI, s: PF, ws: PF, per: Int64, first: Int64, count: Int64):
    """Unit first + t on thread t, its scratch slice t of `ws`."""
    var t = _gid()
    if t < Int(count):
        search_unit[OP](Int(first) + t, a, q, s, ws.unsafe_offset(t * Int(per)))


struct SearchRun[DEVICE: Bool](Movable):
    """One public call's blocks and its launches (module note)."""

    var a: SearchWords[DType.float32, Self.DEVICE]
    var q: SearchWords[DType.int32, Self.DEVICE]
    var s: SearchWords[DType.float32, Self.DEVICE]
    var ws: SearchWords[DType.float32, Self.DEVICE]
    var ctx: List[DeviceContext]  # the family's one context, looked up once a run (device; empty on the host)
    var per: Int
    var span: Int  # the units one launch takes (device), or the most tasks (host)
    var work: Int  # scalar operations of one unit, about

    def __init__(out self, var a: List[Float32], var q: List[Int32], state: Int, per: Int, units: Int, work: Int,
                 room: Int = 0) raises:
        """`state`: s's words (zeros at first); `per`: one unit's scratch; `units`: the most units of one launch; `room`:
        the words after a's that a lent array fills (LentParts.room)."""
        self.per = max(per, 1)
        self.work = max(work, 1)
        self.ctx = List[DeviceContext]()
        comptime if Self.DEVICE:
            self.ctx.append(_opt_ctx())
            self.span = opt_range(self.per, max(units, 1))
        else:
            self.span = max(host_predict_task_count_work(max(units, 1), max(units, 1) * self.work), 1)
        self.a = SearchWords[DType.float32, Self.DEVICE](a^, room)
        self.q = SearchWords[DType.int32, Self.DEVICE](q^)
        self.s = SearchWords[DType.float32, Self.DEVICE](state, True)
        self.ws = SearchWords[DType.float32, Self.DEVICE](self.span * self.per, False)

    def lend(mut self, parts: LentParts) raises:
        """The call's lent arrays into their places in `a`, before the first launch. Nothing for a call lent none."""
        for k in range(len(parts.at)):  # small-loop(the call's lent arrays: one to three)
            self.a.lend(parts.at[k], parts.address[k], parts.count[k])

    def run[OP: Int](self, units: Int, work: Int = 0, base: Int = 0) raises:
        """Units base .. base + units - 1 of OP (lane w996: `base`, for a body whose unit numbers say which part of its
        work a launch is: optimize/one_cells.mojo; 0 for every other). On the GPU: queued. `work`: one unit's scalar
        operations where they are not the run's (the host's split alone reads it)."""
        if units < 1:
            return
        var a = self.a.at()
        var q = self.q.at()
        var s = self.s.at()
        var ws = self.ws.at()
        var per = self.per
        comptime if Self.DEVICE:
            ref ctx = self.ctx[0]
            var first = 0
            while first < units:  # driver-loop: over the launch ranges (one unless the scratch is huge)
                var count = min(self.span, units - first)
                ctx.enqueue_function[search_kernel[OP]](a, q, s, ws, Int64(per), Int64(base + first), Int64(count),
                                                        grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
                first += count
        else:
            var each = work if work > 0 else self.work
            var tasks = max(min(self.span, host_predict_task_count_work(units, units * each)), 1)
            var chunk = ceildiv(units, tasks)

            def task(u: Int) {imm a, imm q, imm s, imm ws, imm per, imm units, imm chunk, imm base}:
                comptime if OP == SU_FQ_SINK_COLS:  # (a unit walks down a column of a matrix kept by rows: a task's together)
                    fq_sink_cols_block(base + u * chunk, base + min(units, (u + 1) * chunk), q, s)
                else:
                    var own = ws.unsafe_offset(u * per)
                    for t in range(u * chunk, min(units, (u + 1) * chunk)):  # native data loop (one host task's units)
                        search_unit[OP](base + t, a, q, s, own)

            host_parallelize(task, tasks)

    def points(self, table: QmcTable, first: Int, count: Int, at: Int) raises:
        """Points first .. first + count - 1 of a Sobol or Halton sequence at s[at ..], a row a point."""
        comptime if Self.DEVICE:
            qmc_fill_device(self.ctx[0], table, UInt64(first), count, self.s.at().unsafe_offset(at))
        else:
            qmc_fill_host(table, UInt64(first), count, (self.s.at().unsafe_offset(at)).unsafe_origin_cast[MutUntrackedOrigin]())

    def write(self, at: Int, words: List[Float32]) raises:
        """The words into s[at ..], between the launches before and after."""
        if len(words) < 1:
            return
        comptime if Self.DEVICE:
            ref ctx = self.ctx[0]
            var part = self.s.held[0].create_sub_buffer[DType.float32](at, len(words))
            ctx.enqueue_copy(dst_buf=part, src_ptr=words.unsafe_ptr())
            ctx.synchronize()  # the caller's list is read until here
            _ = part^
        else:
            unsafe_memcpy(dest=self.s.at().unsafe_offset(at), src=words.unsafe_ptr(), count=len(words))

    def write_one(self, at: Int, word: Float32) raises:
        """The one word s[at], between the launches before and after. On the GPU a queued fill, which takes the number by
        value: no list is read after the return, so nothing waits (`write` waits for its copy to have read the list)."""
        comptime if Self.DEVICE:
            var part = self.s.held[0].create_sub_buffer[DType.float32](at, 1)
            enqueue_fill(self.ctx[0], part, word)  # (a launch, not a memset: core/device_zero.mojo's note)
            _ = part^  # a view: the run's words outlive the queue
        else:
            self.s.at()[unsafe_offset=at] = word

    def write_each(self, places: List[Int], words: List[Float32], width: Int) raises:
        """`width` of the words into s from each of `places` on, the first place's first: on the GPU one queued copy a
        place, then ONE wait for them all (`write` in a loop waits a place)."""
        if len(places) < 1 or width < 1:
            return
        comptime if Self.DEVICE:
            ref ctx = self.ctx[0]
            var parts = List[DeviceBuffer[DType.float32]](capacity=len(places))
            for e in range(len(places)):  # driver-loop: over the places (a walk's row, a problem's tape: a queued copy each)
                var part = self.s.held[0].create_sub_buffer[DType.float32](places[e], width)
                ctx.enqueue_copy(dst_buf=part, src_ptr=words.unsafe_ptr().unsafe_offset(e * width))
                parts.append(part^)
            ctx.synchronize()  # the caller's list is read until here
            _ = len(parts)
        else:
            for e in range(len(places)):  # driver-loop: over the places
                unsafe_memcpy(dest=self.s.at().unsafe_offset(places[e]), src=words.unsafe_ptr().unsafe_offset(e * width), count=width)

    def words_each(self, places: List[Int], width: Int) raises -> List[Float32]:
        """`width` words of s from each of `places` on, one place's behind another's, after every queued launch: on the GPU
        one queued copy a place, then one wait (`words` in a loop waits a place)."""
        var l = List[Float32](length=max(len(places) * width, 1), fill=Float32(0))
        if len(places) < 1 or width < 1:
            return l^
        comptime if Self.DEVICE:
            ref ctx = self.ctx[0]
            var parts = List[DeviceBuffer[DType.float32]](capacity=len(places))
            for e in range(len(places)):  # driver-loop: over the places (a queued copy each)
                var part = self.s.held[0].create_sub_buffer[DType.float32](places[e], width)
                ctx.enqueue_copy(dst_ptr=l.unsafe_ptr().unsafe_offset(e * width), src_buf=part)
                parts.append(part^)
            ctx.synchronize()
            _ = len(parts)
        else:
            for e in range(len(places)):  # driver-loop: over the places
                unsafe_memcpy(dest=l.unsafe_ptr().unsafe_offset(e * width), src=self.s.at().unsafe_offset(places[e]), count=width)
        return l^

    def words_queue(self, at: Int, count: Int) raises -> List[Float32]:
        """`words` without its wait: on the GPU the copy home is QUEUED, and the list holds the words after the caller's next
        wait on this run (`words`): two stretches of s behind one wait. The caller names the list after that wait."""
        var l = List[Float32](length=max(count, 1), fill=Float32(0))
        if count < 1:
            return l^
        comptime if Self.DEVICE:
            var part = self.s.held[0].create_sub_buffer[DType.float32](at, count)
            self.ctx[0].enqueue_copy(dst_ptr=l.unsafe_ptr(), src_buf=part)
            _ = part^  # a view: the run's words outlive the caller's wait
        else:
            unsafe_memcpy(dest=l.unsafe_ptr(), src=self.s.at().unsafe_offset(at), count=count)
        return l^

    def words(self, at: Int, count: Int) raises -> List[Float32]:
        """s[at .. at + count) as a new list, after every queued launch."""
        var l = List[Float32](length=max(count, 1), fill=Float32(0))
        if count < 1:
            return l^
        comptime if Self.DEVICE:
            ref ctx = self.ctx[0]
            var part = self.s.held[0].create_sub_buffer[DType.float32](at, count)
            ctx.enqueue_copy(dst_ptr=l.unsafe_ptr(), src_buf=part)
            ctx.synchronize()
            _ = part^
        else:
            unsafe_memcpy(dest=l.unsafe_ptr(), src=self.s.at().unsafe_offset(at), count=count)
        return l^
