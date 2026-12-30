# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One step of an orthogonal basis on the device (x_decomp/orth_step_cells.mojo), enqueued on the family's context: nothing is
read on the host.

LAUNCHES. Four for a vector of at most OS_RUN^2 = 16,384 elements: the coefficients' partial sums; the vector less the
basis' part and the second pass' partial sums; the vector less that part and its squares' partial sums; the length and the
unit vector. A longer one adds a launch before each of the last three, which folds the partial sums into groups; past
OS_RUN^3 = 2,097,152 elements a second one there adds the groups up, once, which every block did for itself. On an empty
basis the first two fall away. A launch takes a block a run of the vector: its threads fold the coefficients (one each)
into the block's shared page, then each takes its own element through them, then each sums the run for one row of the
basis: at most OS_RUN + rows + OS_RUN steps one after the other, whatever the vector's length."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from checks.numerics import ftz
from x_decomp.cells import F32Ptr, fold_cell, mul
from x_decomp.device import TPB, _blocks, xd_ctx
from x_decomp.orth_step_cells import (
    OS_RUN, OrthStep, os_group, os_inverse, os_kept, os_length, os_less, os_runs, os_scratch_words, os_times, os_top,
)
from x_decomp.resident import _ptr


def os_pass_kernel[LAST: Bool](v: F32Ptr, basis: F32Ptr, scratch: F32Ptr, length: Int64, taken: Int64, given: Int64,
                               parts: Int64, from_at: Int64, to_at: Int64):
    """Block b, run b of the vector: less the first `taken` rows of the basis, each times its coefficient (the sum of the
    `parts` sums from `from_at` on), then the run's partial sums from `to_at` on: with each of the first `given` rows, or,
    LAST, of the squares."""
    var page = stack_allocation[2 * OS_RUN, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var n = Int(length)
    var m = Int(taken)
    var lo = b * OS_RUN
    var live = lo + t < n
    var own = Float32(0)
    if live:
        own = ftz(v.unsafe_load(lo + t))
    for first in range(0, m, OS_RUN):  # the basis' rows, a page of coefficients at a time
        if first + t < m:
            page.unsafe_store(OS_RUN + t, fold_cell(scratch.unsafe_offset(Int(from_at)), first + t, Int(parts), m))
        barrier()
        if live:
            for k in range(min(OS_RUN, m - first)):
                own = os_less(own, page.unsafe_load(OS_RUN + k), basis.unsafe_load((first + k) * n + lo + t))
        barrier()
    if live and m > 0:
        v.unsafe_store(lo + t, own)
    page.unsafe_store(t, own)
    barrier()
    var count = min(OS_RUN, n - lo)
    comptime if LAST:
        if t == 0:
            var held = Float32(0)
            for k in range(count):
                var x = page.unsafe_load(k)
                held = os_times(x, x, held)
            scratch.unsafe_store(Int(to_at) + b, held)
    else:
        for i in range(t, Int(given), OS_RUN):  # this thread's rows of the basis
            var held = Float32(0)
            for k in range(count):
                held = os_times(basis.unsafe_load(i * n + lo + k), page.unsafe_load(k), held)
            scratch.unsafe_store(Int(to_at) + b * Int(given) + i, held)


def os_group_kernel(scratch: F32Ptr, from_at: Int64, to_at: Int64, runs: Int64, width: Int64, total: Int64):
    """A thread a group of a sum."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        var g = t // Int(width)
        scratch.unsafe_store(Int(to_at) + t, os_group(scratch.unsafe_offset(Int(from_at)), Int(runs), Int(width), g,
                                                      t - g * Int(width)))


def os_store_kernel(v: F32Ptr, row: F32Ptr, held: F32Ptr, state: F32Ptr, scratch: F32Ptr, length: Int64, parts: Int64,
                    from_at: Int64, at: Int64, level: Int64, opened: Float32):
    """The length, and v / length as the basis' row and as `held`. A block's first thread works the length out for the block;
    block 0's writes it, and the largest so far into the word after the one that is read."""
    var page = stack_allocation[1, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var b = Int(block_idx.x)
    if t == 0:
        var found = os_length(fold_cell(scratch.unsafe_offset(Int(from_at)), 0, Int(parts), 1))
        var top = os_top(found, opened if opened >= Float32(0) else state.unsafe_load(Int(level)))
        var kept = os_kept(found, top)
        page.unsafe_store(0, os_inverse(kept))
        if b == 0:
            state.unsafe_store(Int(at), kept)
            if level >= 0:
                state.unsafe_store(Int(level) + 1, top)
    barrier()
    var i = b * OS_RUN + t
    if i < Int(length):
        var x = mul(v.unsafe_load(i), page.unsafe_load(0))
        row.unsafe_store(i, x)
        held.unsafe_store(i, x)


def os_total_kernel(scratch: F32Ptr, from_at: Int64, to_at: Int64, groups: Int64, width: Int64):
    """A thread a sum: its groups added up."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(width):
        scratch.unsafe_store(Int(to_at) + t, fold_cell(scratch.unsafe_offset(Int(from_at)), t, Int(groups), Int(width)))


def _summed(ctx: DeviceContext, scratch: F32Ptr, at: Int, over: Int, runs: Int, width: Int,
            most: Int) raises -> Tuple[Int, Int]:
    """Where the next launch reads `width` sums whose partial sums lie at `at`, and how many parts of each it adds up in
    every one of its blocks: there; past one group at `over`, folded by one launch; past `most` groups the totals, added up
    once by a second launch, at `at` again, whose partial sums nothing reads after the first."""
    var groups = os_runs(runs)
    if groups <= 1:
        return (at, runs)
    ctx.enqueue_function[os_group_kernel](scratch, Int64(at), Int64(over), Int64(runs), Int64(width), Int64(groups * width),
                                          grid_dim=_blocks(groups * width), block_dim=TPB)
    if groups <= most:
        return (over, groups)
    ctx.enqueue_function[os_total_kernel](scratch, Int64(over), Int64(at), Int64(groups), Int64(width),
                                          grid_dim=_blocks(width), block_dim=TPB)
    return (at, 1)


def dev_orth_step_run(v: Int, basis: Int, state: Int, held: Int, scratch: Int, state_words: Int, a: OrthStep,
                      most: Int = OS_RUN) raises:
    """The step `a` on pool ids: the vector v (written over), the basis, the state's words, `held` (v itself, or another
    vector that takes the unit one too) and `os_scratch_words` of room. `most`: the groups a block adds up itself, no more
    than a run has elements (the same words whatever it is; the check gives fewer, to reach the totals with a short
    vector)."""
    var n = a.length
    var m = a.taken
    var runs = os_runs(n)
    var pv = _ptr(v, n)
    var pb = _ptr(basis, max(m, a.row + 1) * n)
    var ps = _ptr(scratch, os_scratch_words(n, m))
    var ctx = xd_ctx()
    # two sets of partial sums and the groups
    var near = 0
    var far = runs * m
    var over = 2 * runs * max(m, 1)
    var sums: Tuple[Int, Int] = (near, 0)  # where a pass reads its coefficients, and their parts
    if m > 0:
        ctx.enqueue_function[os_pass_kernel[False]](pv, pb, ps, Int64(n), Int64(0), Int64(m), Int64(0), Int64(0),
                                                    Int64(near), grid_dim=runs, block_dim=OS_RUN)
        sums = _summed(ctx, ps, near, over, runs, m, most)
        ctx.enqueue_function[os_pass_kernel[False]](pv, pb, ps, Int64(n), Int64(m), Int64(m), Int64(sums[1]), Int64(sums[0]),
                                                    Int64(far), grid_dim=runs, block_dim=OS_RUN)
        sums = _summed(ctx, ps, far, over, runs, m, most)
    ctx.enqueue_function[os_pass_kernel[True]](pv, pb, ps, Int64(n), Int64(m), Int64(0), Int64(sums[1]), Int64(sums[0]),
                                               Int64(near), grid_dim=runs, block_dim=OS_RUN)
    sums = _summed(ctx, ps, near, over, runs, 1, most)
    ctx.enqueue_function[os_store_kernel](
        pv, pb.unsafe_offset(a.row * n), _ptr(held, n), _ptr(state, state_words), ps, Int64(n), Int64(sums[1]), Int64(sums[0]),
        Int64(a.at), Int64(a.level), a.opened, grid_dim=runs, block_dim=OS_RUN)
