# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE QUADRATURE FUNCTIONS ON THE HOST COLUMN (lane w751): `QuadHost`, optimize/quad_column.mojo's interface over the
host's cores. A launch is one split of its units into contiguous runs, one a task; a task evaluates the program in its
own words, kept from launch to launch. HOST ONLY: no launch on a device."""
from max.gpu.host import DeviceBuffer

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from optimize.density_cells import DN_FIRST, DN_LAST, density_cell
from optimize.program_cells import PG_FIRST, program_cell
from optimize.quad_cells import PW, quad_cell
from optimize.quad_column import QUAD_RAN_HOST, QuadColumn
from optimize.quad_words import QuadArgs
from randstreams.qmc import QmcTable, qmc_fill_host


def _no_device(none: Bool) raises:
    """A CPU library has no device memory: an asker in one never gives any (the interface's device calls end here)."""
    if not none:
        raise Error("RuntimeError: device memory was given to the CPU column")


struct QuadHost(QuadColumn):
    comptime ASKS = False
    var plans: List[UInt64]
    var words: List[UInt64]
    var points: List[UInt64]
    var scratch: List[UInt64]

    def __init__(out self, var plans: List[UInt64], asker: List[DeviceBuffer[DType.uint64]]) raises:
        self = Self(plans^)
        _no_device(len(asker) == 0)

    def __init__(out self, var plans: List[UInt64]) raises:
        self.plans = plans^
        self.words = List[UInt64]()
        self.points = List[UInt64]()
        self.scratch = List[UInt64]()

    def room(mut self, keep: Int, total: Int) raises:
        if total > len(self.words):
            self.words.resize(total, UInt64(0))  # (a list's growth keeps its words)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        for k in range(len(values)):  # small-loop(a rule, or the cells of a round)
            self.words[at + k] = values[k]

    def put_array(mut self, at: Int, address: Int, count: Int) raises:
        var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)
        for k in range(count):  # native data loop (one copy of the caller's numbers, as their words)
            self.words[at + k] = src[unsafe_offset=k]

    def put_device(mut self, at: Int, src: DeviceBuffer[DType.uint64], count: Int) raises:
        _no_device(False)

    def take_device(mut self, at: Int, count: Int, dst: DeviceBuffer[DType.uint64]) raises:
        _no_device(False)

    def sample(mut self, table: QmcTable, first: Int, n: Int, at: Int, total: Int) raises:
        if len(self.points) < total * table.d:
            self.points.resize(total * table.d, UInt64(0))
        qmc_fill_host[DType.uint64](table, UInt64(first), n, rebind[MutPointer[UInt64, MutUntrackedOrigin]](
            self.points.unsafe_ptr().unsafe_offset(at * table.d)))

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        if units <= 0:
            return
        var tasks = max(host_predict_task_count_work(units, units * max(work, 1)), 1)
        var chunk = host_predict_chunk(units, tasks)
        if len(self.scratch) < tasks * slots:
            self.scratch.resize(tasks * slots, UInt64(0))
        var plan = Int(self.plans.unsafe_ptr())
        var words = Int(self.words.unsafe_ptr())
        var points = Int(self.points.unsafe_ptr())
        var scratch = Int(self.scratch.unsafe_ptr())

        def task(t: Int) {imm a, imm plan, imm words, imm points, imm scratch, imm units, imm slots, imm chunk}:
            var w = PW(unsafe_from_address=words)
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
                comptime if CELL >= PG_FIRST:
                    program_cell[CELL](u, a, PW(unsafe_from_address=plan), w, PW(unsafe_from_address=scratch).unsafe_offset(t * slots))
                elif CELL >= DN_FIRST and CELL <= DN_LAST:
                    density_cell[CELL](u, a, PW(unsafe_from_address=plan), w, PW(unsafe_from_address=scratch).unsafe_offset(t * slots))
                else:
                    quad_cell[CELL](u, a, PW(unsafe_from_address=plan), w, PW(unsafe_from_address=points),
                                    PW(unsafe_from_address=scratch).unsafe_offset(t * slots))

        host_parallelize(task, tasks)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](capacity=count)
        for k in range(count):  # small-loop(the answers of a round)
            values.append(self.words[at + k])
        return values^

    def take_array(mut self, at: Int, count: Int, address: Int) raises:
        var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)
        for k in range(count):  # native data loop (one copy into the caller's array)
            dst[unsafe_offset=k] = self.words[at + k]

    def ran(self) -> Int:
        return QUAD_RAN_HOST
