# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE A CALL of variational inference runs: `ViRun` holds the call's ints, its programs' plans and its one run of float32
words, on the session's device context in a GPU library and in lists in the CPU library, and runs a launch of units over
them, a thread a unit or the units over the host's cores. The unit is one function (vi/cells.mojo `vi_cell`), so every
column makes the same words. A unit writes words that no other unit of its launch reads or writes.

An array a session lends is copied into its place on the device, an answer of such a call out of it: no word of either
crosses the host. Launches are queued in order on one queue; only `take` and `finish` wait.

LIFETIMES: every buffer a queued launch or copy reads is a field, or held in `held` until the next wait; a list that an
upload reads is the caller's and stays until the call ends in `finish`."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from bayes.common import F32P
from core.device_lent import answer_words, lent_words, publish_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.step_run import StepInts
from core.transfer import transfer_upload_list
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.words import opt_range
from usermodel.replay import Lent
from vi.cells import vi_cell
from vi.words import IP

comptime _TPB = 64
comptime _HF = MutPointer[Float32, MutUntrackedOrigin]


def vi_kernel[STAGE: Int](spec: IP, plan: F32P, w: F32P, scr: F32P, count: Int64, first: Int64, slots: Int64, a0: Int64, a1: Int64,
                          a2: Int64, a3: Int64):
    """Unit first + t of the launch STAGE on thread t, its own words slice t of `scr`."""
    var t = launch_tid()
    if t >= Int(count):
        return
    vi_cell[STAGE](Int(first) + t, StepInts(Int(a0), Int(a1), Int(a2), Int(a3)), spec, plan, w, scr.unsafe_offset(t * Int(slots)))


struct ViRun(Movable):
    """The words of one call and the launches over them (module note)."""

    var spec: List[Int32]  # the host's; empty on the device
    var plan: List[Float32]
    var words: List[Float32]
    var scratch: List[Float32]
    var on_spec: List[DeviceBuffer[DType.int32]]  # the device's one buffer each; empty on the host
    var on_plan: List[DeviceBuffer[DType.float32]]
    var on_words: List[DeviceBuffer[DType.float32]]
    var on_scratch: List[DeviceBuffer[DType.float32]]
    var ctx: List[DeviceContext]
    var held: List[DeviceBuffer[DType.float32]]

    def __init__(out self, var spec: List[Int32], var plan: List[Float32], var words: List[Float32], room: Int) raises:
        """`words` the first of `room`; the others are written before they are read. Waits for the uploads."""
        self.on_spec = List[DeviceBuffer[DType.int32]]()
        self.on_plan = List[DeviceBuffer[DType.float32]]()
        self.on_words = List[DeviceBuffer[DType.float32]]()
        self.on_scratch = List[DeviceBuffer[DType.float32]]()
        self.ctx = List[DeviceContext]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.scratch = List[Float32]()
        if len(plan) == 0:
            plan.append(Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.spec = spec^
            self.plan = plan^
            self.words = words^
            self.words.resize(max(room, 1), Float32(0))
        else:
            self.spec = List[Int32]()
            self.plan = List[Float32]()
            self.words = List[Float32]()
            var ctx = sequence_ctx()
            self.on_spec.append(transfer_upload_list[DType.int32](ctx, spec, len(spec), len(spec)))
            self.on_plan.append(transfer_upload_list[DType.float32](ctx, plan, len(plan), len(plan)))
            self.on_words.append(transfer_upload_list[DType.float32](ctx, words, len(words), max(room, 1)))
            self.on_scratch.append(ctx.enqueue_create_buffer[DType.float32](1))
            self.ctx.append(ctx^)

    def at(self, place: Int) -> Lent:
        """Word `place` as a replay reads or writes it."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Lent(Int(self.words.unsafe_ptr()), place)
        else:
            return Lent(Int(self.on_words[0].unsafe_ptr()), place)

    def load(mut self, place: Int, address: Int, count: Int, there: Bool) raises:
        """The caller's float32 array at `address` (`there`: on the device) into the words from `place` on."""
        if count < 1 or address == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            unsafe_memcpy(dest=self.words.unsafe_ptr().unsafe_offset(place), src=_HF(unsafe_from_address=address), count=count)
        else:
            var src = lent_words[DType.float32](self.ctx[0], address, count, there)
            var part = self.on_words[0].create_sub_buffer[DType.float32](place, count)
            self.ctx[0].enqueue_copy(dst_buf=part, src_buf=src)
            self.held.append(src^)
            self.held.append(part^)

    def give(mut self, place: Int, count: Int, address: Int, there: Bool) raises:
        """`count` words from `place` on into the answer at `address`: device memory (`there`), or the host's after `finish`."""
        if count < 1 or address == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            unsafe_memcpy(dest=_HF(unsafe_from_address=address), src=self.words.unsafe_ptr().unsafe_offset(place), count=count)
        else:
            var part = self.on_words[0].create_sub_buffer[DType.float32](place, count)
            if there:
                var dst = answer_words[DType.float32](self.ctx[0], address, count, True)
                self.ctx[0].enqueue_copy(dst_buf=dst, src_buf=part)
                publish_words(self.ctx[0], address, count, MEMBER_F32)
                self.held.append(dst^)
            else:
                self.ctx[0].enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=address), src_buf=part)
            self.held.append(part^)

    def run[STAGE: Int](mut self, units: Int, slots: Int, work: Int, q: StepInts) raises:
        """The units 0 .. units - 1 of the launch STAGE; `slots` the words of one unit's own, `work` its operations (it sizes the
        host's tasks)."""
        if units < 1:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var tasks = max(host_predict_task_count_work(units, units * max(work, 1)), 1)
            var chunk = host_predict_chunk(units, tasks)
            if len(self.scratch) < tasks * slots:
                self.scratch.resize(tasks * slots, Float32(0))
            var spec = Int(self.spec.unsafe_ptr())
            var plan = Int(self.plan.unsafe_ptr())
            var words = Int(self.words.unsafe_ptr())
            var scratch = Int(self.scratch.unsafe_ptr())

            def task(t: Int) {imm q, imm spec, imm plan, imm words, imm scratch, imm units, imm slots, imm chunk}:
                var own = F32P(unsafe_from_address=scratch).unsafe_offset(t * slots)
                for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
                    vi_cell[STAGE](u, q, IP(unsafe_from_address=spec), F32P(unsafe_from_address=plan), F32P(unsafe_from_address=words), own)

            host_parallelize(task, tasks)
        else:
            var span = opt_range(slots, units) if slots > 0 else units
            if len(self.on_scratch[0]) < span * slots:
                self.ctx[0].synchronize()  # (a queued launch may still write the shorter one)
                self.on_scratch[0] = self.ctx[0].enqueue_create_buffer[DType.float32](span * slots)
            var first = 0
            while first < units:  # driver-loop: over the launch ranges (one unless there are very many units)
                var count = min(span, units - first)
                self.ctx[0].enqueue_function[vi_kernel[STAGE]](
                    self.on_spec[0].unsafe_ptr(), self.on_plan[0].unsafe_ptr(), self.on_words[0].unsafe_ptr(),
                    self.on_scratch[0].unsafe_ptr(), Int64(count), Int64(first), Int64(slots), Int64(q.a0), Int64(q.a1), Int64(q.a2),
                    Int64(q.a3), grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
                first += count

    def take(mut self, place: Int, count: Int) raises -> List[Float32]:
        """`count` words from `place` on, on the host. Waits."""
        var made = List[Float32](length=max(count, 1), fill=Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            unsafe_memcpy(dest=made.unsafe_ptr(), src=self.words.unsafe_ptr().unsafe_offset(place), count=count)
        else:
            var part = self.on_words[0].create_sub_buffer[DType.float32](place, max(count, 1))
            self.ctx[0].enqueue_copy(dst_ptr=made.unsafe_ptr(), src_buf=part)
            self.finish()
            _ = part^
        return made^

    def finish(mut self) raises:
        """Waits for everything asked."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.ctx[0].synchronize()
            self.held.clear()
