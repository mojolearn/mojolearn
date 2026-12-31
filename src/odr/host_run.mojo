# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORTHOGONAL DISTANCE REGRESSION ON THE HOST COLUMN: `OdrHost`, odr/column.mojo's interface over the host's cores. A launch is one split of
its units into contiguous runs, one a task, each with its own words. HOST ONLY."""
from std.memory import unsafe_memcpy
from core.d64_words import dfrom_f32, dto_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from odr.adjoint_cells import adjoint_cell
from odr.cells import PW, odr_cell
from odr.column import OdrColumn
from odr.words import OC_ADJOINT
from optimize.quad_words import QuadArgs
from usermodel.arith import UF32P

comptime _F = MutPointer[Float32, MutUntrackedOrigin]


struct OdrHost(OdrColumn):
    var plans: List[UInt64]
    var singles: List[Float32]
    var words: List[UInt64]
    var scratch: List[UInt64]
    var scratch_singles: List[Float32]

    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        self.plans = plans^
        self.singles = singles^
        self.words = List[UInt64](length=words, fill=UInt64(0))
        self.scratch = List[UInt64]()
        self.scratch_singles = List[Float32]()

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self.words.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr(), count=len(values))

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        if lead * n < 1:
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(n, n * lead), 1)
        var chunk = host_predict_chunk(n, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm lead, imm n, imm chunk}:
            var dst = PW(unsafe_from_address=words).unsafe_offset(at)
            var src = _F(unsafe_from_address=address)
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's observations)
                for j in range(lead):  # its numbers
                    dst[unsafe_offset=i * lead + j] = dfrom_f32(src[unsafe_offset=j * n + i])

        host_parallelize(task, tasks)

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        if lead * n < 1:
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(n, n * lead), 1)
        var chunk = host_predict_chunk(n, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm lead, imm n, imm chunk}:
            var src = PW(unsafe_from_address=words).unsafe_offset(at)
            var dst = _F(unsafe_from_address=address)
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's observations)
                for j in range(lead):  # its numbers
                    dst[unsafe_offset=j * n + i] = dto_f32(src[unsafe_offset=i * lead + j])

        host_parallelize(task, tasks)

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self._turned(at, address, lead, n, False)

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self._turned(at, address, lead, n, True)

    def _turned(mut self, at: Int, address: Int, lead: Int, n: Int, back: Bool) raises:
        """The one body of the two: 64-bit words, (lead, n) at `address` and n rows of `lead` in the column."""
        if lead * n < 1:
            return
        var words = Int(self.words.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(n, n * lead), 1)
        var chunk = host_predict_chunk(n, tasks)

        def task(t: Int) {imm words, imm address, imm at, imm lead, imm n, imm chunk, imm back}:
            var own = PW(unsafe_from_address=words).unsafe_offset(at)
            var given = PW(unsafe_from_address=address)
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's observations)
                for j in range(lead):  # its numbers
                    if back:
                        given[unsafe_offset=j * n + i] = own[unsafe_offset=i * lead + j]
                    else:
                        own[unsafe_offset=i * lead + j] = given[unsafe_offset=j * n + i]

        host_parallelize(task, tasks)

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var tasks = max(host_predict_task_count_work(units, units * max(work, 1)), 1)
        var chunk = host_predict_chunk(units, tasks)
        if len(self.scratch) < tasks * slots:
            self.scratch.resize(tasks * slots, UInt64(0))
        if len(self.scratch_singles) < tasks * singles:
            self.scratch_singles.resize(tasks * singles, Float32(0))
        var plan = Int(self.plans.unsafe_ptr())
        var plan_singles = Int(self.singles.unsafe_ptr())
        var words = Int(self.words.unsafe_ptr())
        var scratch = Int(self.scratch.unsafe_ptr())
        var scratch_singles = Int(self.scratch_singles.unsafe_ptr())

        def task(t: Int) {imm a, imm plan, imm plan_singles, imm words, imm scratch, imm scratch_singles, imm units, imm slots, imm singles,
                          imm chunk}:
            var w = PW(unsafe_from_address=words)
            var own = PW(unsafe_from_address=scratch).unsafe_offset(t * slots)
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
                comptime if CELL >= OC_ADJOINT:
                    adjoint_cell[CELL](u, a, UF32P(unsafe_from_address=plan_singles), w, own,
                                       UF32P(unsafe_from_address=scratch_singles).unsafe_offset(t * singles))
                else:
                    odr_cell[CELL](u, a, PW(unsafe_from_address=plan), w, own)

        host_parallelize(task, tasks)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](capacity=count)
        for k in range(count):  # small-loop(the numbers the driver decides by, or the parameters')
            values.append(self.words[at + k])
        return values^

    def finish(mut self) raises:
        pass
