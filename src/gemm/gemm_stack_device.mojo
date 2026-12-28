# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A STACK OF MATRIX PRODUCTS on a GPU column (lane w705b, 2026-12-22): the linalg table's LIN_OP_GEMM_STACK, the device
twin of gemm/host/gemm_stack_host.mojo.

ONE LAUNCH OVER THE STACK: one thread an output word, `_flat_cell_body` (gemm/checks/gemm_identical.mojo, the pinned
GEMM's own cell: the leaves and the tree by k alone, gemm/IDENTICAL_FP32_CONTRACT.md sections 6.1 and 7) over the
matrices its product reads (`stack_product_at`). A cell's words depend on its row, its column and k, never on the launch,
so a stack answers the words of its products taken one by one, on every plan of the one-product GEMM and on the host.

THE RULE (`stack_one_launch`), from cost at every shape. A GEMM of its own costs, beside its arithmetic, a launch, two
uploads, a download and a wait: W, about 50 to 100 microseconds on every vendor whatever the matrices hold. One launch
over `count` products pays W once, so it saves (count - 1) W; it gives up the tuned kernels' shared page of operands and
their threads over a long k. Two bounds keep what it gives up below what it saves:
  * the work, m n k fused multiply-adds a product: a cell of its own loads both operands at every step, so a device runs
    the flat cells at its memory's rate, a few 10^11 steps a second. STACK_FLAT_FMAS = 2^24 steps are W at that rate: a
    larger product loses more to the flat cells than its wait. m, n and k enter by their product alone, so every shape
    of the same work is treated alike, and at the bound itself the two forms cost about the same: a shape just past it
    loses or gains nothing by the change of form.
  * the chain, k steps one thread walks in order whatever the other extents: STACK_CHAIN_STEPS steps, at 10 to 20
    nanoseconds a dependent step, are one W, and the chains of all the products run side by side, so k may be that long
    for each launch saved.
One product saves nothing (count - 1 = 0) and takes the one-product entry, as does each product past a bound, one after
another: it fills the device by itself. Both constants are estimates from those costs, never from an input's shape; their
measurement is owed (docs/plans/OPEN_WORK_0.9.2.md section G). Neither moves a word.

A launch is bounded in memory (STACK_LAUNCH_FLOATS) and in work (STACK_LAUNCH_FMAS: Apple ends a command buffer that
runs for seconds); a stack past a bound is cut along its first axis. State: none; the buffers are the GEMM surface's
pooled ones (gemm/host_transport.mojo).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from gemm.checks.gemm_fold import contract_partition
from gemm.checks.gemm_identical import FLAT_TPB, _flat_cell_body, gemm_operand_strides
from gemm.host_entry import identical_gemm_host
from gemm.host_transport import F32P, GemmHostLease, ROLE_A, ROLE_B, gemm_down_f32, gemm_operand_f32, gemm_product_f32
from gemm.stack_axes import (
    STACK_AXIS_WORDS, stack_axes_count, stack_axes_matrices, stack_axes_words, stack_product_at,
)

#: Fused multiply-adds of one product whose cells, one thread each, take as long as a launch and its waits (THE RULE).
comptime STACK_FLAT_FMAS = 1 << 24
#: Steps one thread walks in the time of one launch and its waits (THE RULE).
comptime STACK_CHAIN_STEPS = 4096
#: Floats of the two operands and the product one launch holds on the device (2 GB).
comptime STACK_LAUNCH_FLOATS = 1 << 29
#: Fused multiply-adds of one launch: a 4096 x 4096 x 4096 product's, which one launch of the tuned kernels runs too.
comptime STACK_LAUNCH_FMAS = 1 << 36


def stack_one_launch(m: Int, n: Int, k: Int, count: Int) -> Bool:
    """Whether the stack runs as launches over all its cells (the module's THE RULE)."""
    return m * n * k <= STACK_FLAT_FMAS and k <= STACK_CHAIN_STEPS * (count - 1)


def gemm_stack_kernel(
    c: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    axes: MutPointer[Int32, MutAnyOrigin],
    lead_in: Int32,
    count_in: Int32,
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
    leaf_in: Int32,
    p_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
):
    """Output word g of the stack: cell g mod (m n) of product g div (m n)."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var cells = Int(m_in) * Int(n_in)
    var t = g // cells
    if t >= Int(count_in):
        return
    var p = stack_product_at(t, Int(lead_in), axes)
    _flat_cell_body(c.unsafe_offset(t * cells), a.unsafe_offset(p[0] * Int(m_in) * Int(k_in)), b.unsafe_offset(p[1] * Int(n_in) * Int(k_in)), m_in, n_in,
                    k_in, leaf_in, p_in, a_si_in, a_sp_in, b_sp_in, b_sj_in, Int32(g - t * cells))


def _stack_launch(ctx: DeviceContext, c: F32P, a: F32P, b: F32P, m: Int, n: Int, k: Int, op: Int,
                  axes: List[Int], there: Int) raises:
    """One launch over the stack `axes`: the operands uploaded once, the products downloaded together; an operand or the
    products that lie on the device (`there`, gemm/host_entry.mojo `identical_gemm_host`) stay there."""
    var count = stack_axes_count(axes)
    var floats_a = stack_axes_matrices(axes, 1) * m * k
    var floats_b = stack_axes_matrices(axes, 2) * n * k
    var total = count * m * n
    var words = stack_axes_words(axes)
    var lease = GemmHostLease(there & 1 != 0)
    var da = gemm_operand_f32(ctx, lease, ROLE_A, a, floats_a, there & 2 != 0)
    var db = gemm_operand_f32(ctx, lease, ROLE_B, b, floats_b, there & 4 != 0)
    var dc = gemm_product_f32(ctx, lease, c, total)
    var dx = lease.i32(ctx, ROLE_A, len(words))
    ctx.enqueue_copy(dst_buf=dx, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())))
    var part = contract_partition(k)
    var st = gemm_operand_strides(op, m, n, k)
    ctx.enqueue_function[gemm_stack_kernel](
        dc.unsafe_ptr(), da.unsafe_ptr(), db.unsafe_ptr(), dx.unsafe_ptr(),
        Int32(len(axes) // STACK_AXIS_WORDS), Int32(count), Int32(m), Int32(n), Int32(k), Int32(part[0]),
        Int32(part[1]), Int32(st[0]), Int32(st[1]), Int32(st[2]), Int32(st[3]),
        grid_dim=((total + FLAT_TPB - 1) // FLAT_TPB, 1, 1),
        block_dim=(FLAT_TPB, 1, 1),
    )
    gemm_down_f32(ctx, lease, dc, c, total)  # waits: the uploads and the launch are done past here
    lease.release()
    _ = len(words)
    _ = da
    _ = db
    _ = dc
    _ = dx


def gemm_stack_device_run(ctx: DeviceContext, c: F32P, a: F32P, b: F32P, m: Int, n: Int, k: Int, op: Int,
                          axes: List[Int], there: Int = 0) raises:
    """Every product of the stack (`axes`: gemm/stack_axes.mojo) into `c`, contiguous; waits. The extents are positive
    and `op` is one of the contract's (the caller's checks). `there`: which of c, a and b (bits 0, 1, 2) are device
    memory on `ctx`'s queue (`identical_gemm_host`)."""
    var count = stack_axes_count(axes)
    if not stack_one_launch(m, n, k, count):
        var words = stack_axes_words(axes)
        var lead = len(axes) // STACK_AXIS_WORDS
        var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
        for t in range(count):  # driver-loop: over products that each fill the device (THE RULE)
            var p = stack_product_at(t, lead, at)
            identical_gemm_host(ctx, c.unsafe_offset(t * m * n), a.unsafe_offset(p[0] * m * k), b.unsafe_offset(p[1] * n * k), m, n, k, op, there)
        _ = len(words)  # read through `at` above
        return
    # the parts still to run, each [its first product, a's first matrix, b's first matrix, its axes ...]: the whole
    # stack, or, past a launch's bounds, equal parts of the first axis (cut again where one is still past them)
    var parts = List[List[Int]]()
    var whole: List[Int] = [0, 0, 0]
    whole.extend(axes.copy())
    parts.append(whole^)
    while len(parts) > 0:  # driver-loop: over the stack's launches (one, unless a bound cut it)
        var part = parts.pop()
        var first = part[0]
        var first_a = part[1]
        var first_b = part[2]
        var own = List[Int]()
        for j in range(3, len(part)):  # small-loop(the part's axes)
            own.append(part[j])
        var products = stack_axes_count(own)
        var floats = ((stack_axes_matrices(own, 1) * m + stack_axes_matrices(own, 2) * n) * k + products * m * n)
        var work = products * m * n * k
        if len(own) == 0 or (floats <= STACK_LAUNCH_FLOATS and work <= STACK_LAUNCH_FMAS):
            _stack_launch(ctx, c.unsafe_offset(first * m * n), a.unsafe_offset(first_a * m * k), b.unsafe_offset(first_b * n * k), m, n, k, op, own, there)
            continue
        var extent = own[0]
        var pieces = max(2, max((floats + STACK_LAUNCH_FLOATS - 1) // STACK_LAUNCH_FLOATS,
                                (work + STACK_LAUNCH_FMAS - 1) // STACK_LAUNCH_FMAS))
        var each = max(1, extent // pieces)
        var inner = products // extent
        for start in range(0, extent, each):  # small-loop(the cut parts of one axis)
            var held = min(each, extent - start)
            var cut: List[Int] = [first + start * inner, first_a + start * own[1], first_b + start * own[2]]
            for j in range(0 if held > 1 else STACK_AXIS_WORDS, len(own)):  # small-loop(the axes left)
                cut.append(held if j == 0 else own[j])
            parts.append(cut^)
