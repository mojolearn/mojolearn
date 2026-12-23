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
caller asks (`read`, which waits).

THE GPU: one thread per unit. A unit is a member of a population, a point of a grid, an entry of a matrix or one whole
solve (a chain of steps, each reading the last: the independent units of a root finding call are its starts, as minimize's
are its problems). THE HOST: the same units split over the cores.

CARE: once per launch, the context's lookup and one enqueue. No state: a second binary compiling this file holds nothing;
the device context is the optimize family's (optimize/device.mojo OPT_CTX_SLOT)."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.device import OPT_TPB, _gid, _grid, _opt_ctx
from optimize.linalg_body import PF, PI
from optimize.search_cells import search_unit
from optimize.words import opt_range
from randstreams.qmc import QmcF32P, QmcTable, qmc_fill_device, qmc_fill_host


struct SearchWords[T: DType, DEVICE: Bool](Movable):
    """`count` words on the run's column: a list on the host, a buffer on the GPU (`held[0]`)."""

    var count: Int
    var host: List[Scalar[Self.T]]
    var held: List[DeviceBuffer[Self.T]]

    def __init__(out self, var words: List[Scalar[Self.T]]) raises:
        """The given words. On the GPU the list stays in `host` until the run ends: the upload reads it."""
        self.count = max(len(words), 1)
        self.held = List[DeviceBuffer[Self.T]]()
        if len(words) == 0:
            words.append(Scalar[Self.T](0))
        self.host = words^
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            self.held.append(ctx.enqueue_create_buffer[Self.T](self.count))
            ctx.enqueue_copy(dst_buf=self.held[0], src_ptr=MutPointer[Scalar[Self.T], MutUntrackedOrigin](
                unsafe_from_address=Int(self.host.unsafe_ptr())))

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

    @always_inline
    def at(self) -> MutPointer[Scalar[Self.T], MutAnyOrigin]:
        comptime if Self.DEVICE:
            return self.held[0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        else:
            return MutPointer[Scalar[Self.T], MutAnyOrigin](unsafe_from_address=Int(self.host.unsafe_ptr()))


def search_kernel[OP: Int](a: PF, q: PI, s: PF, ws: PF, per: Int64, first: Int64, count: Int64):
    """Unit first + t on thread t, its scratch slice t of `ws`."""
    var t = _gid()
    if t < Int(count):
        search_unit[OP](Int(first) + t, a, q, s, ws + t * Int(per))


struct SearchRun[DEVICE: Bool](Movable):
    """One public call's blocks and its launches (module note)."""

    var a: SearchWords[DType.float32, Self.DEVICE]
    var q: SearchWords[DType.int32, Self.DEVICE]
    var s: SearchWords[DType.float32, Self.DEVICE]
    var ws: SearchWords[DType.float32, Self.DEVICE]
    var per: Int
    var span: Int  # the units one launch takes (device), or the most tasks (host)
    var work: Int  # scalar operations of one unit, about

    def __init__(out self, var a: List[Float32], var q: List[Int32], state: Int, per: Int, units: Int, work: Int) raises:
        """`state`: s's words (zeros at first); `per`: one unit's scratch; `units`: the most units of one launch."""
        self.per = max(per, 1)
        self.work = max(work, 1)
        comptime if Self.DEVICE:
            self.span = opt_range(self.per, max(units, 1))
        else:
            self.span = max(host_predict_task_count_work(max(units, 1), max(units, 1) * self.work), 1)
        self.a = SearchWords[DType.float32, Self.DEVICE](a^)
        self.q = SearchWords[DType.int32, Self.DEVICE](q^)
        self.s = SearchWords[DType.float32, Self.DEVICE](state, True)
        self.ws = SearchWords[DType.float32, Self.DEVICE](self.span * self.per, False)

    def run[OP: Int](self, units: Int, work: Int = 0) raises:
        """Units 0 .. units - 1 of OP. On the GPU: queued. `work`: one unit's scalar operations where they are not the
        run's (the host's split alone reads it)."""
        if units < 1:
            return
        var a = self.a.at()
        var q = self.q.at()
        var s = self.s.at()
        var ws = self.ws.at()
        var per = self.per
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            var first = 0
            while first < units:  # driver-loop: over the launch ranges (one unless the scratch is huge)
                var count = min(self.span, units - first)
                ctx.enqueue_function[search_kernel[OP]](a, q, s, ws, Int64(per), Int64(first), Int64(count),
                                                        grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
                first += count
        else:
            var each = work if work > 0 else self.work
            var tasks = max(min(self.span, host_predict_task_count_work(units, units * each)), 1)
            var chunk = ceildiv(units, tasks)

            def task(u: Int) {imm a, imm q, imm s, imm ws, imm per, imm units, imm chunk}:
                var own = ws + u * per
                for t in range(u * chunk, min(units, (u + 1) * chunk)):  # native data loop (one host task's units)
                    search_unit[OP](t, a, q, s, own)

            host_parallelize(task, tasks)

    def points(self, table: QmcTable, first: Int, count: Int, at: Int) raises:
        """Points first .. first + count - 1 of a Sobol or Halton sequence at s[at ..], a row a point."""
        comptime if Self.DEVICE:
            qmc_fill_device(_opt_ctx(), table, UInt64(first), count, QmcF32P(self.s.at() + at))
        else:
            qmc_fill_host(table, UInt64(first), count, MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=Int(self.s.at()) + 4 * at))

    def read(self, at: Int, count: Int, address: Int) raises:
        """s[at .. at + count) into the host words at `address`, after every queued launch."""
        if count < 1:
            return
        var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            var part = self.s.held[0].create_sub_buffer[DType.float32](at, count)
            ctx.enqueue_copy(dst_ptr=dst, src_buf=part)
            ctx.synchronize()
            _ = part^
        else:
            unsafe_memcpy(dest=dst, src=MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=Int(self.s.at()) + 4 * at), count=count)

    def write(self, at: Int, words: List[Float32]) raises:
        """The words into s[at ..], between the launches before and after."""
        if len(words) < 1:
            return
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            var part = self.s.held[0].create_sub_buffer[DType.float32](at, len(words))
            ctx.enqueue_copy(dst_buf=part, src_ptr=src)
            ctx.synchronize()  # the caller's list is read until here
            _ = part^
        else:
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=Int(self.s.at()) + 4 * at), src=src, count=len(words))

    def words(self, at: Int, count: Int) raises -> List[Float32]:
        """`read` into a new list."""
        var l = List[Float32](length=max(count, 1), fill=Float32(0))
        self.read(at, count, Int(l.unsafe_ptr()))
        return l^
