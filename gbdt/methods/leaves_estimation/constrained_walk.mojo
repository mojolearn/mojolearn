# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The leaf walk UNDER SPLIT CONSTRAINTS, on the device (lane
gbdt-constraints-3, 2026-11-29).

A fit that sets monotone_constraints, reg_alpha or max_delta_step (the
non-symmetric learner, one output, Newton or Gradient leaves) estimates
every permutation's leaves with `constrained_walk_estimate` in place of
`device_walker.device_walk_estimate`. No other fit calls anything here, and
`device_walker`'s walk is not changed: this walk LAUNCHES that module's own
kernels (`walker_move_kernel` through `_enqueue_move`, the evaluation, the
value fold and `walker_accept_kernel` through `_enqueue_eval_and_decide`)
and adds two passes of its own after them:

  constrain  after every move (the start point included): the point is
             clamped to `[-max_delta_step, max_delta_step]` and then to the
             leaf's value bounds (`leafwise_score_body.clamp_leaf_value`,
             the searcher's own clamp), and only then does `MoveTo` take it
             (the shift, the oracle's point, the cursor add). So every
             point the line search evaluates is feasible, the start
             included, and the accepted point never leaves the limits:
             each intermediate step is clamped and so is the final value.
  L1         after every accepted evaluation, when reg_alpha > 0: the
             direction becomes the proximal Newton step of the
             L1-penalized model at the current point `c`,
             `T(h * c + g, alpha) / (h + 1e-20f) - c`
             (`T` the soft threshold; `g`, `h` the walker's own sums). At
             `c = 0` that is `T(g, alpha) / h`, XGBoost's `CalcWeight` and
             LightGBM's `CalculateSplittedLeafOutput`. The fit admits
             reg_alpha with ONE leaf iteration only
             (`split_constraints_admission.mojo`), where `c` is the
             clamped start point.

THE SEQUENCE is `device_walk_begin` + `device_walk_estimate`'s, statement
for statement, with the two passes inserted; a change to that sequence in
`device_walker.mojo` is to be made here too. The CPU column is
`gbdt/host/gbdt_oracle_constrained.mojo`, the same statements in hardware
doubles (the kernels here are `checks/soft_f64`, correctly rounded).
"""

from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.soft_f64 import (
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_fma,
    sf64_from_f32,
    sf64_gt,
    sf64_is_nan,
    sf64_lt,
    sf64_neg,
    sf64_sub,
    sf64_to_f32,
)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    clamp_leaf_value,
)
from gbdt.methods.leaves_estimation.device_walker import (
    WALK_BLOCK,
    WALK_CTL_BEGIN,
    WALK_CTL_LINE,
    WalkBuffers,
    _enqueue_eval_and_decide,
    _enqueue_move,
    _leaf_grid,
    device_walk_ctl_step,
    device_walk_ctl_updated,
    device_walk_flag,
    scaled_copy_kernel,
    walk_leaf_hessian,
    walk_move_shift,
)
from gbdt.methods.leaves_estimation.pointwise_oracle import BinOptimizedOracle
from gbdt.methods.score_calcer_body import FLOAT32_MAX
from gbdt.options.catboost_options import LEAF_ESTIMATION_NEWTON


struct LeafValueConstraints(Movable):
    """What one estimation task's walk is held to. Built per task from the
    fit's `TSplitConstraints` scalars and (monotone fits) a handle onto the
    tree's value bounds in the model's bin order
    (`TConstraintWorkspace.d_bin_bounds`, two words per bin)."""

    #: `[2 * bin]` lower, `[2 * bin + 1]` upper; read only with `has_bounds`
    var d_bounds: DeviceBuffer[DType.float32]
    var has_bounds: Bool
    var reg_alpha: Float32
    var max_delta_step: Float32

    def __init__(
        out self,
        var d_bounds: DeviceBuffer[DType.float32],
        has_bounds: Bool,
        reg_alpha: Float32,
        max_delta_step: Float32,
    ):
        self.d_bounds = d_bounds^
        self.has_bounds = has_bounds
        self.reg_alpha = reg_alpha
        self.max_delta_step = max_delta_step


# ===========================================================================
# KERNELS
# ===========================================================================


def walker_constrain_kernel(
    points: MutPointer[Float32, MutAnyOrigin],
    bounds: MutPointer[Float32, MutAnyOrigin],
    has_bounds: Int32,
    max_delta_step: Float32,
    n_leaves_in: Int32,
    oracle_point: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    apply_move: Int32,
):
    """The moved (and regularized) point of each leaf under its limits, in
    place, then `MoveTo`'s shift when `apply_move` (`walker_move_kernel` ran
    without it). One thread per leaf. An empty leaf's regularized 0 is
    clamped like any other value: a row scored later may land in it."""
    var n_leaves = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n_leaves:
        return
    var lower = -FLOAT32_MAX
    var upper = FLOAT32_MAX
    if has_bounds != Int32(0):
        lower = bounds.unsafe_load(2 * leaf)
        upper = bounds.unsafe_load(2 * leaf + 1)
    var p = clamp_leaf_value(
        points.unsafe_load(leaf), max_delta_step, lower, upper
    )
    points.unsafe_store(leaf, p)
    if apply_move != Int32(0):
        var o = oracle_point.unsafe_load(leaf)
        shift.unsafe_store(leaf, walk_move_shift(p, o))
        oracle_point.unsafe_store(leaf, p)


@always_inline
def walk_l1_direction(g: UInt64, h: UInt64, c: UInt64, alpha: UInt64) -> Float32:
    """The proximal Newton direction at point `c` (double bits throughout):
    `T(h * c + g, alpha) / (h + 1e-20f) - c`, with one fused multiply-add,
    then the threshold, the divide and the subtraction, each rounded once.
    The host form is `gbdt_oracle_constrained._l1_direction`."""
    var z = sf64_fma(h, c, g)
    var thresholded = SF64_ZERO
    if sf64_gt(z, alpha):
        thresholded = sf64_sub(z, alpha)
    elif sf64_lt(z, sf64_neg(alpha)):
        thresholded = sf64_add(z, alpha)
    var eps = sf64_from_f32(Float32(1e-20))
    return sf64_to_f32(
        sf64_sub(sf64_div(thresholded, sf64_add(h, eps)), c)
    )


def walker_l1_direction_kernel(
    flag: MutPointer[UInt32, MutAnyOrigin],
    cur: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    lambda_bits: UInt64,
    newton: Int32,
    alpha_bits: UInt64,
    n_leaves_in: Int32,
    direction: MutPointer[Float32, MutAnyOrigin],
):
    """After `walker_accept_kernel`, when the evaluation was taken
    (`flag[0]`): the direction rewritten as the L1 proximal step from the
    accepted point `cur` and the evaluation's sums. A leaf whose second
    derivative is not positive keeps direction 0, as the plain walk's. One
    thread per leaf."""
    var n_leaves = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n_leaves:
        return
    if flag.unsafe_load(0) == UInt32(0):
        return
    var g = sf64_from_f32(part_stats.unsafe_load(2 * leaf))
    var h = walk_leaf_hessian(
        part_stats, weight_stats, leaf_sizes, has_weights, lambda_bits,
        newton, leaf,
    )
    var v = Float32(0.0)
    if (not sf64_is_nan(h)) and sf64_gt(h, SF64_ZERO):
        v = walk_l1_direction(
            g, h, sf64_from_f32(cur.unsafe_load(leaf)), alpha_bits
        )
    direction.unsafe_store(leaf, v)


# ===========================================================================
# THE WALK
# ===========================================================================


def _constrained_move(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    mut cons: LeafValueConstraints,
    step: Float64,
    apply_move: Bool,
    step_from_dev: Bool,
) raises:
    """`_enqueue_move` without its `MoveTo`, the constrain pass on `d_next`,
    then the `MoveTo` (the pass's shift, the oracle's own cursor add)."""
    _enqueue_move(ctx, oracle, w, step, False, step_from_dev)
    var n = oracle.bin_count
    ctx.enqueue_function[walker_constrain_kernel](
        w.d_next.unsafe_ptr(),
        cons.d_bounds.unsafe_ptr(),
        Int32(1) if cons.has_bounds else Int32(0),
        cons.max_delta_step,
        Int32(n),
        w.d_opt.unsafe_ptr(),
        oracle.d_shift.unsafe_ptr(),
        Int32(1) if apply_move else Int32(0),
        grid_dim=(_leaf_grid(n), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )
    if apply_move:
        oracle._launch_shift_abmv()


def _constrained_eval(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    mut cons: LeafValueConstraints,
    always_accept: Bool,
    ctl_mode: Int32,
) raises:
    """`_enqueue_eval_and_decide`, then (reg_alpha > 0) the L1 direction."""
    _enqueue_eval_and_decide(ctx, oracle, w, always_accept, ctl_mode)
    if cons.reg_alpha > Float32(0.0):
        var n = oracle.bin_count
        ctx.enqueue_function[walker_l1_direction_kernel](
            w.d_flag.unsafe_ptr(),
            w.d_cur.unsafe_ptr(),
            oracle.d_part_stats.unsafe_ptr(),
            w.d_w.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            Int32(1) if oracle.has_weights else Int32(0),
            bitcast[DType.uint64](oracle.lambda_reg),
            Int32(1) if oracle.estimation_method == LEAF_ESTIMATION_NEWTON else Int32(0),
            bitcast[DType.uint64](Float64(cons.reg_alpha)),
            Int32(n),
            w.d_dir.unsafe_ptr(),
            grid_dim=(_leaf_grid(n), 1, 1),
            block_dim=(WALK_BLOCK, 1, 1),
        )


def constrained_walk_estimate(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
    mut cons: LeafValueConstraints,
) raises:
    """`device_walk_estimate` under `cons` (see the module docstring). The
    estimate is `w.result()`, enqueued; every leaf of it is inside its
    limits. The caller checked `device_walk_supported`."""
    var n = oracle.bin_count
    # ---- `device_walk_begin` ----
    w.result_next = False
    w.d_cur.enqueue_fill(Float32(0.0))
    w.d_dir.enqueue_fill(Float32(0.0))
    w.d_opt.enqueue_fill(Float32(0.0))
    if oracle.has_weights:
        ctx.enqueue_function[scaled_copy_kernel](
            oracle.d_part_stats.unsafe_ptr(),
            Int32(n),
            Float32(1.0),
            Int32(0),
            w.d_w.unsafe_ptr(),
            Int32(0),
            grid_dim=(_leaf_grid(n), 1, 1),
            block_dim=(WALK_BLOCK, 1, 1),
        )
    # the start point is the zero point under the limits (a leaf whose
    # bounds exclude 0 starts at its nearer bound)
    _constrained_move(ctx, oracle, w, cons, Float64(0.0), True, False)
    _constrained_eval(ctx, oracle, w, cons, True, WALK_CTL_BEGIN)
    if iterations == 1:
        _constrained_move(ctx, oracle, w, cons, Float64(1.0), False, False)
        w.result_next = True
        return
    # ---- `device_walk_estimate`: the first `iterations` evaluations
    # behind one drain, then the never-accepted tail ----
    for _ in range(iterations):  # driver-loop: over the walk's line-search evaluations
        _constrained_move(ctx, oracle, w, cons, Float64(0.0), True, True)
        _constrained_eval(ctx, oracle, w, cons, False, WALK_CTL_LINE)
    ctx.enqueue_copy(dst_ptr=w.h_ctl.unsafe_ptr(), src_buf=w.d_ctl)
    ctx.synchronize()
    if device_walk_ctl_updated(w):
        return
    var tail_step = device_walk_ctl_step(w)
    var tail_it = iterations
    while tail_it < 100:
        _constrained_move(ctx, oracle, w, cons, tail_step, True, False)
        _constrained_eval(ctx, oracle, w, cons, False, WALK_CTL_LINE)
        ctx.enqueue_copy(dst_ptr=w.h_flag.unsafe_ptr(), src_buf=w.d_flag)
        ctx.synchronize()
        tail_it += 1
        if device_walk_flag(w):
            return
        tail_step /= 2
