# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into every binding that imports a Mamba pass or core/philox.mojo; product, not only a check.
"""The one switch between the Mamba passes' device launches and their host
column (lane mamba-one-body, 2026-12-03).

The Mamba drivers are ONE body on every column: they hold `max.gpu.host`
`DeviceContext` / `DeviceBuffer` everywhere (the host column opens
`DeviceContext(api="cpu")`), and each kernel's body is an `@always_inline`
`<kernel>_cell(gid_, ...)` that the GPU kernel and the host loop both call.
Each launch reads

    comptime if HOST_COLUMN:
        ctx.synchronize()
        <the launch's arguments, evaluated once>
        host_launch(<closure over <kernel>_cell>, launch_count(grid, block), work)
    else:
        ctx.enqueue_function[<kernel>](...)

`ctx.synchronize()` first: the CPU context may run its enqueued copies and
fills asynchronously, and the host loop reads them directly.
This replaced tools/mamba_host_gen.py and its 30 generated copies in
mamba/host/gen/ (deleted; recoverable at the lane's base sha).

HOST_COLUMN is the host build's own define (`-D MOJOLEARN_COLUMN_CPU`,
bindings/build_host_family.sh), the same test `mamba/impl/modules/
afn_defines.mojo` and `ssd_minimal.mojo` already gate their device arms on.
"""
from std.sys.compile import is_defined
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_grain_cap, host_predict_task_count
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

comptime HOST_COLUMN = is_defined["MOJOLEARN_COLUMN_CPU"]()


def launch_count(grid: Tuple[Int, Int, Int], block: Tuple[Int, Int, Int]) raises -> Int:
    """The number of thread indices a one-axis launch covers; a second or
    third grid or block axis refuses by name, because the host loop walks the
    first axis only."""
    if grid[1] != 1 or grid[2] != 1 or block[1] != 1 or block[2] != 1:
        raise Error(
            "mojolearn: internal error in the Mamba CPU path: a launch with a second"
            " or third grid or block axis has no CPU loop; please report it"
        )
    return grid[0] * block[0]


def host_launch[F: def(Int) -> None](ref f: F, n: Int, work_per_index: Int = 0):
    """A one-axis launch of `n` thread indices on the host (lane neural-cpu,
    2026-09-28): contiguous index ranges over `core/host_predict_threads.
    mojo`'s task count (MOJOLEARN_CPU_THREADS, or one per physical core),
    each range walked ascending on one task, every task in the caller's
    floating-point environment (`core/host_parallel.mojo`). A device kernel
    is correct in any schedule of its grid, so the split moves no bit.
    `work_per_index` (lane perf-small-fixes, 2026-11-06) is one index's
    scalar operations, known only for a loop-free kernel (0 when unknown;
    the numbers at the launch sites are the ones tools/mamba_host_gen.py's
    `_index_work` wrote before it was deleted). With it the whole launch's
    work `n * work_per_index` goes through `host_grain_cap`, so a launch too
    small to repay a pool dispatch runs on the calling thread; 0 keeps the
    plain task count. Only the task count changes, never a cell."""
    if n <= 0:
        return
    var tasks = host_predict_task_count(n)
    if work_per_index > 0:
        tasks = host_grain_cap(tasks, n * work_per_index)
    if tasks <= 1:
        for gid in range(n):
            f(gid)
        return
    var chunk = (n + tasks - 1) // tasks

    def _range(t: Int) {imm f, imm chunk, imm n}:
        var hi = min((t + 1) * chunk, n)
        for gid in range(t * chunk, hi):
            f(gid)

    host_parallelize(_range, tasks)


def host_items[F: def(Int) -> None](ref f: F, count: Int, work: Int = 0):
    """Run f(0) .. f(count - 1) across the host cores, items independent, so the split moves no bit. `work` is the
    call's scalar element operations (0 when unknown); a call below the grain floor (core/host_predict_threads.mojo
    HOST_MIN_TASK_WORK) runs its items on the calling thread. Contiguous item ranges, one per task. The one body
    of the `_items` copies geostat/run.mojo and x_neighbors/host_ops.mojo carried byte-identical until lane
    dedup-core (2026-12-10); both import it as `_items`. Generic over `F`, so each caller's items are the same
    direct calls as before."""
    if count <= 0:
        return
    var tasks = host_predict_task_count_work(count, work)
    if tasks <= 1:
        for t in range(count):
            f(t)
        return
    var part = host_predict_chunk(count, tasks)

    def _task(k: Int) {imm f, imm part, imm count}:
        var lo = k * part
        var hi = min(lo + part, count)
        for t in range(lo, hi):
            f(t)

    host_parallelize(_task, tasks)


comptime _HostColF32P = MutPointer[Float32, MutUntrackedOrigin]


def host_transpose_f32(src: Int, dst: Int, rows: Int, cols: Int):
    """`dst` (cols x rows) = the transpose of `src` (rows x cols), float32,
    split over the destination's rows across the host workers. One row
    (or one column) is the same bytes: one copy. The one body of the `_transpose` copies tsa/forecast_member.mojo
    and sequence/forecast_seq_member.mojo carried byte-identical until lane dedup-core (2026-12-10); both import it
    as `_transpose`. Once per call; the element loops are inside it, as before."""
    if rows == 1 or cols == 1:
        unsafe_memcpy(dest=_HostColF32P(unsafe_from_address=dst), src=_HostColF32P(unsafe_from_address=src),
                      count=rows * cols)
        return
    var tasks = host_predict_task_count_work(cols, rows * cols)
    var chunk = host_predict_chunk(cols, tasks)
    var source = _HostColF32P(unsafe_from_address=src)
    var target = _HostColF32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows, imm cols}:
        for j in range(unit * chunk, min((unit + 1) * chunk, cols)):  # native data loop (one host task's rows)
            for i in range(rows):  # native data loop (one destination row)
                target[unsafe_offset=j * rows + i] = source[unsafe_offset=i * cols + j]

    host_parallelize(task, tasks)
