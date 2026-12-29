# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The leaf walk of a fit with monotone constraints on SYMMETRIC trees, on the
device (lane w1089d, 2026-12-28).

Such a fit estimates every permutation's leaves with
`isotonic_walk_estimate` in place of `device_walker.device_walk_estimate`.
No other fit calls anything here. The walk's sequence is `device_walker`'s
own, written once for every fit (`device_walk_estimate_passes`); this module
supplies its two launches (`IsotonicLeafOrder.enqueue_move` /
`enqueue_eval`, `device_walker.WalkPasses`), which LAUNCH that module's
kernels and add two passes of their own:

  weights   after every evaluation that was taken: each leaf's second
            derivative, the denominator of the step the walk takes from
            that point (`device_walker.walk_leaf_hessian`: Newton the summed
            second derivatives plus l2, Gradient the summed weights plus l2),
            kept as double bits. A rejected line-search evaluation leaves
            them as they were: the next move starts from the same point.
  project   after every move but the walk's start (the zero point, which is
            in line already): the moved point is projected onto the
            constraint, each subtree's leaves in their linear order with
            those weights (`isotonic_body.iso_project_run`, rules 2 and 4),
            and only then does `MoveTo` take it (the shift, the oracle's
            point, the cursor add). So every point the line search evaluates
            is monotone, and so is the estimate.

One thread a subtree: a line is pooled in order (serial by nature,
`isotonic_body`); a tree has at most 65536 leaves, so a line is short work,
and the subtrees of a tree run side by side. The CPU column is
`gbdt/host/gbdt_oracle.mojo` `_estimate_leaves_walk[..., True]`, the same body
over the same double bits.

UNSAFE OPERATIONS. The launches take their buffers through `unsafe_ptr()`,
the form of every launch of the drivers; the tree's order is copied from a
host list that is a field of the fit's workspace, alive past the task's
drain. No address is kept in an `Int`.
"""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from gbdt.methods.greedy_subsets_searcher.isotonic_body import iso_project_run
from gbdt.methods.leaves_estimation.device_walker import (
    WALK_BLOCK,
    WalkBuffers,
    WalkPasses,
    _enqueue_eval_and_decide,
    _enqueue_move,
    _leaf_grid,
    device_walk_estimate_passes,
    walk_leaf_hessian,
    walk_move_shift,
)
from gbdt.methods.leaves_estimation.pointwise_oracle import BinOptimizedOracle
from gbdt.options.catboost_options import LEAF_ESTIMATION_NEWTON


struct IsotonicLeafOrder(Movable, WalkPasses):
    """What one estimation task's walk is projected onto, and the walk's two
    launches under it (`device_walker.WalkPasses`). Handle copies of the
    fit's buffers (`TIsotonicWorkspace.leaf_order`), built per task: the
    tree's linear order (`d_order`, `n_leaves` leaf indices, subtrees of
    `run`), and the walk's scratch, one word a leaf each."""

    var d_order: DeviceBuffer[DType.uint32]
    var run: Int
    #: each leaf's step denominator at the walk's current point (double bits)
    var d_hess: DeviceBuffer[DType.uint64]
    var d_pool_sum: DeviceBuffer[DType.uint64]
    var d_pool_weight: DeviceBuffer[DType.uint64]
    var d_pool_count: DeviceBuffer[DType.uint32]

    def __init__(
        out self,
        var d_order: DeviceBuffer[DType.uint32],
        run: Int,
        var d_hess: DeviceBuffer[DType.uint64],
        var d_pool_sum: DeviceBuffer[DType.uint64],
        var d_pool_weight: DeviceBuffer[DType.uint64],
        var d_pool_count: DeviceBuffer[DType.uint32],
    ):
        self.d_order = d_order^
        self.run = run if run > 0 else 1
        self.d_hess = d_hess^
        self.d_pool_sum = d_pool_sum^
        self.d_pool_weight = d_pool_weight^
        self.d_pool_count = d_pool_count^

    def enqueue_move(
        mut self,
        ctx: DeviceContext,
        mut oracle: BinOptimizedOracle,
        mut w: WalkBuffers,
        step: Float64,
        apply_move: Bool,
        step_from_dev: Bool,
    ) raises:
        """The plain move; from the walk's second move on, without its
        `MoveTo`, then the projection of the moved point, then the `MoveTo`
        (`_isotonic_move`)."""
        if step == Float64(0.0) and not step_from_dev:
            # the walk's start: the zero point, in line as it is, and no
            # evaluation has left a weight yet
            _enqueue_move(ctx, oracle, w, step, apply_move, step_from_dev)
            return
        _isotonic_move(ctx, oracle, w, self, step, apply_move, step_from_dev)

    def enqueue_eval(
        mut self,
        ctx: DeviceContext,
        mut oracle: BinOptimizedOracle,
        mut w: WalkBuffers,
        always_accept: Bool,
        ctl_mode: Int32,
    ) raises:
        """The plain evaluation and decision, then the taken point's step
        denominators (`walker_iso_hessian_kernel`)."""
        _enqueue_eval_and_decide(ctx, oracle, w, always_accept, ctl_mode)
        var n = oracle.bin_count
        ctx.enqueue_function[walker_iso_hessian_kernel](
            w.d_flag.unsafe_ptr(),
            oracle.d_part_stats.unsafe_ptr(),
            w.d_w.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            Int32(1) if oracle.has_weights else Int32(0),
            bitcast[DType.uint64](oracle.lambda_reg),
            Int32(1) if oracle.estimation_method == LEAF_ESTIMATION_NEWTON else Int32(0),
            Int32(n),
            self.d_hess.unsafe_ptr(),
            grid_dim=(_leaf_grid(n), 1, 1),
            block_dim=(WALK_BLOCK, 1, 1),
        )


# ===========================================================================
# KERNELS
# ===========================================================================


def walker_iso_hessian_kernel(
    flag: MutPointer[UInt32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    lambda_bits: UInt64,
    newton: Int32,
    n_leaves_in: Int32,
    hessians: MutPointer[UInt64, MutAnyOrigin],
):
    """After `walker_accept_kernel`, when the evaluation was taken
    (`flag[0]`): each leaf's second derivative from the evaluation's sums
    (`walk_leaf_hessian`, the walker's own), as double bits. One thread a
    leaf."""
    var n_leaves = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n_leaves:
        return
    if flag.unsafe_load(0) == UInt32(0):
        return
    hessians.unsafe_store(
        leaf,
        walk_leaf_hessian(
            part_stats, weight_stats, leaf_sizes, has_weights, lambda_bits,
            newton, leaf,
        ),
    )


def walker_isotonic_kernel(
    points: MutPointer[Float32, MutAnyOrigin],
    order: MutPointer[UInt32, MutAnyOrigin],
    hessians: MutPointer[UInt64, MutAnyOrigin],
    run_in: Int32,
    n_leaves_in: Int32,
    pool_sum: MutPointer[UInt64, MutAnyOrigin],
    pool_weight: MutPointer[UInt64, MutAnyOrigin],
    pool_count: MutPointer[UInt32, MutAnyOrigin],
    oracle_point: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    apply_move: Int32,
):
    """The moved (and regularized) point of one subtree's leaves projected
    onto the constraint, in place (`iso_project_run`), then `MoveTo`'s shift
    for those leaves when `apply_move` (`walker_move_kernel` ran without it).
    One thread a subtree of `run` leaves; the subtrees cover every leaf once.
    A leaf of no row takes its pool's value: a row scored later may land in
    it."""
    var n_leaves = Int(n_leaves_in)
    var run = Int(run_in)
    var first = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * run
    if first >= n_leaves:
        return
    iso_project_run(points, order, hessians, first, run, pool_sum, pool_weight, pool_count)
    if apply_move != Int32(0):
        for k in range(run):  # one subtree's leaves
            var leaf = Int(order.unsafe_load(first + k))
            var p = points.unsafe_load(leaf)
            var o = oracle_point.unsafe_load(leaf)
            shift.unsafe_store(leaf, walk_move_shift(p, o))
            oracle_point.unsafe_store(leaf, p)


# ===========================================================================
# THE WALK
# ===========================================================================


def _isotonic_move(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    mut held: IsotonicLeafOrder,
    step: Float64,
    apply_move: Bool,
    step_from_dev: Bool,
) raises:
    """`_enqueue_move` without its `MoveTo`, the projection of `d_next`, then
    the `MoveTo` (the pass's shift, the oracle's own cursor add)."""
    _enqueue_move(ctx, oracle, w, step, False, step_from_dev)
    var n = oracle.bin_count
    var subtrees = n // held.run
    if subtrees < 1:
        subtrees = 1
    ctx.enqueue_function[walker_isotonic_kernel](
        w.d_next.unsafe_ptr(),
        held.d_order.unsafe_ptr(),
        held.d_hess.unsafe_ptr(),
        Int32(held.run),
        Int32(n),
        held.d_pool_sum.unsafe_ptr(),
        held.d_pool_weight.unsafe_ptr(),
        held.d_pool_count.unsafe_ptr(),
        w.d_opt.unsafe_ptr(),
        oracle.d_shift.unsafe_ptr(),
        Int32(1) if apply_move else Int32(0),
        grid_dim=(_leaf_grid(subtrees), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )
    if apply_move:
        oracle._launch_shift_abmv()


def isotonic_walk_estimate(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
    mut held: IsotonicLeafOrder,
) raises:
    """`device_walk_estimate` under `held` (see the module docstring): the
    walk's one sequence (`device_walker.device_walk_estimate_passes`) over
    `held`'s two launches. The estimate is `w.result()`, enqueued; it does
    not fall along any subtree's line. The caller checked
    `device_walk_supported`."""
    device_walk_estimate_passes(ctx, oracle, w, iterations, held)
