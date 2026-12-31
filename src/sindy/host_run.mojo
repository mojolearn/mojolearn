# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IDENTIFICATION ON THE HOST COLUMN: `SindyHost`, sindy/column.mojo's interface over the host's cores. A launch is one split of its
units into contiguous runs, one a task, each with its own words. HOST ONLY."""
from std.memory import unsafe_memcpy
from core.d64_words import dfrom_f32, dto_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.quad_words import QuadArgs
from sindy.cells import PW, sindy_cell
from sindy.column import SindyColumn
from sindy.regress import regress_cell
from sindy.words import SC_STLSQ

comptime _F = MutPointer[Float32, MutUntrackedOrigin]


struct SindyHost(SindyColumn):
    var plans: List[UInt64]
    var words: List[UInt64]
    var scratch: List[UInt64]
    var rooms: List[List[Float32]]

    def __init__(out self, var plans: List[UInt64], words: Int) raises:
        self.plans = plans^
        self.words = List[UInt64](length=max(words, 1), fill=UInt64(0))
        self.scratch = List[UInt64]()
        self.rooms = List[List[Float32]]()

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self.words.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr(), count=len(values))

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        if count < 1:
            return
        if wide:
            unsafe_memcpy(dest=self.words.unsafe_ptr().unsafe_offset(at), src=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address),
                          count=count)
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm count, imm chunk}:
            var dst = PW(unsafe_from_address=words).unsafe_offset(at)
            var src = _F(unsafe_from_address=address)
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's numbers)
                dst[unsafe_offset=k] = dfrom_f32(src[unsafe_offset=k])

        host_parallelize(task, tasks)

    def give(mut self, at: Int, count: Int, address: Int, there: Bool) raises:
        if count < 1 or address == 0:
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm count, imm chunk}:
            var src = PW(unsafe_from_address=words).unsafe_offset(at)
            var dst = _F(unsafe_from_address=address)
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's numbers)
                dst[unsafe_offset=k] = dto_f32(src[unsafe_offset=k])

        host_parallelize(task, tasks)

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var tasks = max(host_predict_task_count_work(units, units * max(work, 1)), 1)
        var chunk = host_predict_chunk(units, tasks)
        if len(self.scratch) < tasks * slots:
            self.scratch.resize(tasks * slots, UInt64(0))
        var plan = Int(self.plans.unsafe_ptr())
        var words = Int(self.words.unsafe_ptr())
        var scratch = Int(self.scratch.unsafe_ptr())

        def task(t: Int) {imm a, imm plan, imm words, imm scratch, imm units, imm slots, imm chunk}:
            var w = PW(unsafe_from_address=words)
            var own = PW(unsafe_from_address=scratch).unsafe_offset(t * slots)
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
                comptime if CELL >= SC_STLSQ:
                    regress_cell[CELL](u, a, w, own)
                else:
                    sindy_cell[CELL](u, a, PW(unsafe_from_address=plan), w, own)

        host_parallelize(task, tasks)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](capacity=count)
        for k in range(count):  # small-loop(the numbers the driver decides by)
            values.append(self.words[at + k])
        return values^

    def room(mut self, count: Int) raises -> Int:
        self.rooms.append(List[Float32](length=max(count, 1), fill=Float32(0)))
        return Int(self.rooms[len(self.rooms) - 1].unsafe_ptr())

    def finish(mut self) raises:
        self.rooms.clear()
