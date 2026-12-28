# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DUMMY ESTIMATORS ON THE HOST COLUMN (audit w743a, 2026-12-23): `DmHost`, x_prep/dummy_cells.mojo's interface over
the host's cores: a launch is one split of its cells into contiguous runs. y and the weights are read, and the answers
written, in place in the caller's words. HOST ONLY: no launch on a device. The sort is the library's parallel stable sort
(core/host_sort64.mojo; a key below 2^32 is exact in float64)."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from x_prep.dummy_cells import DM_RAN_HOST, DmArgs, DmColumn, DmU, DmW, dm_cell


def _tasks(units: Int, work: Int) -> Int:
    # `work` scalar operations a unit (x_prep/dummy_run.mojo states each launch's); a unit writes its own words, and a sum is
    # taken over the leaves of DM_LEAF rows in order, so the split moves no bit
    return max(host_predict_task_count_work(units, units * work), 1)


struct DmHost(DmColumn):
    var y: DmU
    var w: DmU
    var v: DmW
    var o: DmU
    var p: DmW
    var words: List[UInt64]
    #: what an array the call does not have points at; no cell reads it
    var absent: List[UInt64]

    def __init__(out self, y: Int, y_count: Int, weights: Int, weight_count: Int, narrow: Int, narrow_count: Int,
                 wide: Int, wide_count: Int, words: Int) raises:
        self.words = List[UInt64](unsafe_uninit_length=max(words, 1))
        self.absent = List[UInt64](length=1, fill=UInt64(0))
        var none = Int(self.absent.unsafe_ptr())
        self.v = rebind[DmW](self.words.unsafe_ptr())
        self.y = DmU(unsafe_from_address=y if y_count > 0 else none)
        self.w = DmU(unsafe_from_address=weights if weight_count > 0 else none)
        self.o = DmU(unsafe_from_address=narrow if narrow_count > 0 else none)
        self.p = DmW(unsafe_from_address=wide if wide_count > 0 else none)

    def run[CELL: Int](mut self, rows: Int, cols: Int, work: Int, a: DmArgs) raises:
        var cells = rows * cols
        if cells <= 0:
            return
        var y = self.y
        var w = self.w
        var v = self.v
        var o = self.o
        var p = self.p
        var tasks = _tasks(cells, work)
        var chunk = host_predict_chunk(cells, tasks)

        def task(t: Int) {imm a, imm y, imm w, imm v, imm o, imm p, imm cells, imm cols, imm chunk}:
            var first = t * chunk
            var r = first // cols
            var j = first - r * cols
            for _ in range(first, min(first + chunk, cells)):  # native data loop (this task's cells, in order)
                dm_cell[CELL](r, j, a, y, w, v, o, p)
                j += 1
                if j == cols:
                    j = 0
                    r += 1

        host_parallelize(task, tasks)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        for k in range(len(values)):  # small-loop(a table's words)
            self.v[unsafe_offset=at + k] = values[k]

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        var values = List[UInt64](capacity=count)
        for k in range(count):  # small-loop(a table's words)
            values.append(self.v[unsafe_offset=at + k])
        return values^

    def order(mut self, count: Int, to: Int) raises:
        var v = self.v
        var exact = List[Float64](unsafe_uninit_length=max(count, 1))
        var ep = rebind[MutPointer[Float64, MutUntrackedOrigin]](exact.unsafe_ptr())
        var tasks = _tasks(count, 1)
        var chunk = host_predict_chunk(count, tasks)

        def widen(t: Int) {imm ep, imm v, imm count, imm chunk}:
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's keys)
                ep[unsafe_offset=k] = Float64(v[unsafe_offset=k])

        host_parallelize(widen, tasks)
        var places = host_sort_ids64(ep, count)
        _ = len(exact)

        def store(t: Int) {imm places, imm v, imm to, imm count, imm chunk}:
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's places)
                v[unsafe_offset=to + k] = UInt64(places[k])

        host_parallelize(store, tasks)

    def finish(mut self) raises -> Int:
        return DM_RAN_HOST
