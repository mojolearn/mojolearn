# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.bayesopt ON THE HOST COLUMN: `BoHost`, bayesopt/column.mojo's interface over the host's cores. A launch is one split of its units into
contiguous runs, one a task, each with its own words. HOST ONLY."""
from std.memory import unsafe_memcpy
from core.d64_words import dfrom_f32, dto_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.linalg_body import PF, PI
from optimize.quad_words import QuadArgs
from randstreams.qmc import QmcWP
from bayesopt.cells import bo_cell
from bayesopt.column import BoColumn
from bayesopt.kernel import BW


struct BoHost(BoColumn):
    var words: List[UInt64]
    var singles: List[Float32]
    var integers: List[Int32]
    var table: List[UInt32]
    var scratch: List[UInt64]
    var scratch_singles: List[Float32]

    def __init__(out self, words: Int, singles: Int) raises:
        self.words = List[UInt64](length=max(words, 1), fill=UInt64(0))
        self.singles = List[Float32](length=max(singles, 1), fill=Float32(0))
        self.integers = List[Int32](length=1, fill=Int32(0))
        self.table = List[UInt32](length=1, fill=UInt32(0))
        self.scratch = List[UInt64](length=1, fill=UInt64(0))
        self.scratch_singles = List[Float32](length=1, fill=Float32(0))

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self.words.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr(), count=len(values))

    def put_singles(mut self, at: Int, var values: List[Float32]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self.singles.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr(), count=len(values))

    def put_integers(mut self, var values: List[Int32]) raises:
        self.integers = values^

    def put_table(mut self, var values: List[UInt32]) raises:
        self.table = values^

    def load(mut self, at: Int, address: Int, count: Int, wide: Bool, there: Bool) raises:
        self._moved(at, address, count, wide, False)

    def give(mut self, at: Int, count: Int, address: Int, wide: Bool, there: Bool) raises:
        self._moved(at, address, count, wide, True)

    def _moved(mut self, at: Int, address: Int, count: Int, wide: Bool, out_of: Bool) raises:
        """The one body of the two."""
        if count < 1 or address == 0:
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm count, imm chunk, imm wide, imm out_of}:
            var own = BW(unsafe_from_address=words).unsafe_offset(at)
            var doubles = BW(unsafe_from_address=address)
            var floats = PF(unsafe_from_address=address)
            for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's numbers)
                if out_of:
                    if wide:
                        doubles[unsafe_offset=e] = own[unsafe_offset=e]
                    else:
                        floats[unsafe_offset=e] = dto_f32(own[unsafe_offset=e])
                elif wide:
                    own[unsafe_offset=e] = doubles[unsafe_offset=e]
                else:
                    own[unsafe_offset=e] = dfrom_f32(floats[unsafe_offset=e])

        host_parallelize(task, tasks)

    def run[CELL: Int, KIND: Int = 0](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var tasks = max(host_predict_task_count_work(units, units * max(work, 1)), 1)
        var chunk = host_predict_chunk(units, tasks)
        if len(self.scratch) < tasks * slots:
            self.scratch.resize(tasks * slots, UInt64(0))
        if len(self.scratch_singles) < tasks * singles:
            self.scratch_singles.resize(tasks * singles, Float32(0))
        var words = Int(self.words.unsafe_ptr())
        var floats = Int(self.singles.unsafe_ptr())
        var integers = Int(self.integers.unsafe_ptr())
        var table = Int(self.table.unsafe_ptr())
        var scratch = Int(self.scratch.unsafe_ptr())
        var scratch_singles = Int(self.scratch_singles.unsafe_ptr())

        def task(t: Int) {imm a, imm words, imm floats, imm integers, imm table, imm scratch, imm scratch_singles, imm units, imm slots,
                          imm singles, imm chunk}:
            var own = BW(unsafe_from_address=scratch).unsafe_offset(t * slots)
            var own_singles = PF(unsafe_from_address=scratch_singles).unsafe_offset(t * singles)
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
                bo_cell[CELL, KIND](u, a, BW(unsafe_from_address=words), PF(unsafe_from_address=floats), PI(unsafe_from_address=integers),
                                    QmcWP(unsafe_from_address=table), own, own_singles)

        host_parallelize(task, tasks)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](capacity=max(count, 1))
        for k in range(count):  # small-loop(the numbers the driver decides by)
            values.append(self.words[at + k])
        return values^

    def take_singles(mut self, at: Int, count: Int) raises -> List[Float32]:
        var values = List[Float32](capacity=max(count, 1))
        for k in range(count):  # small-loop(the searches' info rows)
            values.append(self.singles[at + k])
        return values^

    def finish(mut self) raises:
        pass
