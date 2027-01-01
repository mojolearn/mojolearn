# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Newton / Gradient leaf walker ON THE DEVICE (lane cpu4-gbdt).

`descent_helpers.newton_like_walker_estimate` walked the leaves on the host:
every evaluation drained, read the per-leaf derivative sums and the value
partials back, folded them in host loops, took the step and the
regularizer on the host and uploaded the next shift. On a GPU route that is
CPU numeric work over the leaves, which the owner's rule forbids. Here the
walk's state (`cur_point`, `next_point`, `direction`, the oracle's
`CurrentPoint`, the current value) lives in device buffers and every
statement of the walk runs in a kernel; the host keeps only the loop
counters (`iteration`, `updated`, `step`) and reads ONE word per
line-search evaluation, the accept flag, which is the walk's control flow.

SCOPE: the single-dimensional arm (`SingleBinDim() == 1`, `cursorDim == 1`:
every pointwise loss, QueryRMSE, PairLogit, YetiRank) under Newton or
Gradient with `AnyImprovement` backtracking, which is the only backtracking
the GPU fit passes (`_estimate_and_apply`, `estimate_advance`). The
multi-dimensional walk (MultiClass, MultiClassOneVsAll, MultiRMSE) is
`device_multi_walk_estimate` at the end of this file (lane
gbdt-host-loops-12); no GPU fit runs `descent_helpers`' host walker.

THE STATEMENTS, each the host walker's (`descent_helpers.mojo`,
`pointwise_oracle.mojo`, `step_estimator.mojo`), with every double a
`core/soft_f64.mojo` bit pattern (correctly rounded, so the bits of a
hardware double unit, on every vendor):

  move       next = float(fma(step, double(dir), double(cur)))   (`_move`)
  regularize next = 0 when double(weight) < MinLeafWeight        (`regularize`)
  MoveTo     shift = next - CurrentPoint (float, computed as the double
             difference narrowed once = the correctly rounded float
             difference); CurrentPoint = next; the cursor add is the
             oracle's own `add_bin_model_value_kernel`
  zero avg   PairLogit / YetiRank: the double sum of the leaves in two
             levels (256-leaf halving trees, the lanes fold of their
             partials; CHANGED from an ascending chain with the host column
             `gbdt_oracle_losses._zero_average_host`), `bias = -sum / n`
  value      the evaluation's per-block value partials folded in
             `deterministic_sum_lanes_kernel`'s fixed order (CHANGED from
             the host's ascending Float32 chain, with every host column:
             `gbdt/host/gbdt_oracle*.mojo` fold with `_deterministic_sum_lanes`)
  accept     `function_value <= next_value` (AnyImprovement; the start
             evaluation is always taken)
  direction  hess = double(der2) + lambda (Newton) or double(weight) +
             lambda (Gradient); dir = hess > 0 ? float(double(der) /
             (hess + double(1e-20f))) : 0                  (`_diagonal_direction`)

The weights are the oracle's `WeightsCpu`: the leaf's row count
(`d_p_sz`) on an unweighted fit, the weight fold's float32 sum on a
weighted one (stashed off `d_part_stats` before the first evaluation
overwrites it).
"""

from std.memory import bitcast, stack_allocation
from std.sys.compile import is_defined
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from cholesky.trsm_cell import trsm_term_sf64, trsm_pivot_sf64  # lane w530-t6: the one substitution cell (dpotrs), its integer-arithmetic form: the instructions these kernels ran before on every vendor (audit w530-t6a)
from core.soft_f64 import (
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_fma,
    sf64_from_f32,
    sf64_from_int,
    sf64_gt,
    sf64_is_nan,
    sf64_lt,
    sf64_mul,
    sf64_neg,
    sf64_sqrt,
    sf64_sub,
    sf64_to_f32,
)
from gbdt.gpu_util.arena import BufferArena
from gbdt.lapack.linear_system import gauge_order
from gbdt.methods.cursor_rescale import rescaled_leaf
from gbdt.methods.leaves_estimation.pointwise_oracle import BinOptimizedOracle
from gbdt.methods.leaves_estimation.step_estimator import (
    BACKTRACKING_ANY_IMPROVEMENT,
)
from gbdt.options.catboost_options import (
    LEAF_ESTIMATION_GRADIENT,
    LEAF_ESTIMATION_NEWTON,
)
from gbdt.targets.kernel.pointwise_targets import (
    OBJECTIVE_MULTICLASS,
    OBJECTIVE_MULTICLASS_OVA,
    OBJECTIVE_MULTIRMSE,
)

#: the per-leaf kernels' block
comptime WALK_BLOCK = 256
#: lane apple-slow-paths (2026-10-17; every vendor, every mode; default ON):
#: the line-search step lives in a device word (`WalkBuffers.d_ctl`), so a
#: walk enqueues its first `iterations` line-search evaluations behind ONE
#: drain instead of draining after each to read its accept flag. The host
#: walker always runs at least `iterations` evaluations (no exit test can
#: pass before `iteration == iterations`), and the step each one takes is
#: 1 after an accepted evaluation and half the last step after a rejected
#: one, so the device forms the same step from the same flags
#: (`walker_accept_kernel`'s control word, the exact double bits: a power of
#: two halved by an exponent decrement, at most 100 halvings from 1.0). The
#: kernels, their order and their inputs are the host-driven walk's: no bit
#: moves. A walk that accepted nothing in those evaluations continues on the
#: host loop as before (one drain per evaluation, up to 100). On Metal a
#: drain is a fixed cost per evaluation of every leaf-estimation task, the
#: per-tree cost of Logloss's 10 Newton iterations on small data.
# TOMBSTONE: MOJOLEARN_GBDT_WALK_DEV_STEP_OFF (DELETE-OLD-PATH, EXP:2147 the default is the recorded bit-neutral kept path, rule e) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at a303565f2a.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_WALK_DEV_STEP_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: the always-True GBDT_WALK_DEV_STEP was folded into its one reader.)
#: the double 1.0's bits, and one exponent step (a power of two halved)
comptime WALK_STEP_ONE = UInt64(0x3FF0000000000000)
comptime WALK_STEP_EXP1 = UInt64(0x0010000000000000)
#: `walker_accept_kernel`'s control-word modes
comptime WALK_CTL_NONE = Int32(0)
comptime WALK_CTL_BEGIN = Int32(1)
comptime WALK_CTL_LINE = Int32(2)

#: the one-block folds; MUST equal `pointwise_targets.REDUCE_LANES_BLOCK`
#: (the value fold is `deterministic_sum_lanes_kernel[1]`'s order) and the
#: host columns' `GBDT_REDUCE_LANES_BLOCK`
comptime WALK_FOLD_BLOCK = 256


# ===========================================================================
# KERNELS
# ===========================================================================


def walker_move_kernel(
    cur: MutPointer[Float32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
    step_bits: UInt64,
    step_dev: MutPointer[UInt64, MutAnyOrigin],
    step_from_dev: Int32,
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    min_leaf_weight_bits: UInt64,
    n_leaves_in: Int32,
    oracle_point: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    apply_move: Int32,
):
    """`_move` + `regularize` (+ `MoveTo`'s shift when `apply_move`), one
    thread per leaf. `dst` is never `cur` (no two arguments alias). The
    step is `step_bits`, or the control word `step_dev[0]` when
    `step_from_dev` (GBDT_WALK_DEV_STEP: the same double)."""
    var n_leaves = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n_leaves:
        return
    var sb = step_bits
    if step_from_dev != Int32(0):
        sb = step_dev.unsafe_load(0)
    var p = sf64_to_f32(
        sf64_fma(
            sb,
            sf64_from_f32(direction.unsafe_load(leaf)),
            sf64_from_f32(cur.unsafe_load(leaf)),
        )
    )
    # `regularize`: the host test `weights_cpu[leaf] < MinLeafWeight`
    # (a NaN weight compares false there: keep)
    var w: UInt64
    if has_weights != Int32(0):
        w = sf64_from_f32(weight_stats.unsafe_load(leaf))
    else:
        w = sf64_from_int(Int(leaf_sizes.unsafe_load(leaf)))
    if (not sf64_is_nan(w)) and sf64_lt(w, min_leaf_weight_bits):
        p = Float32(0.0)
    dst.unsafe_store(leaf, p)
    if apply_move != Int32(0):
        var o = oracle_point.unsafe_load(leaf)
        shift.unsafe_store(leaf, walk_move_shift(p, o))
        oracle_point.unsafe_store(leaf, p)


@always_inline
def walk_move_shift(p: Float32, o: Float32) -> Float32:
    """`MoveTo`'s shift from the oracle's point `o` to `p`: the double
    difference narrowed once. One body for `walker_move_kernel` and the
    constrained walk's `walker_constrain_kernel` (`constrained_walk.mojo`)."""
    return sf64_to_f32(sf64_sub(sf64_from_f32(p), sf64_from_f32(o)))


@always_inline
def walk_leaf_hessian(
    part_stats: MutPointer[Float32, MutAnyOrigin],
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    lambda_bits: UInt64,
    newton: Int32,
    leaf: Int,
) -> UInt64:
    """The walker's second derivative of one leaf, as double bits: Newton
    `double(der2) + lambda`, Gradient `WeightsCpu[bin] + lambda`
    (`write_second_derivatives`). One body for `walker_accept_kernel` and
    the constrained walk's `walker_l1_direction_kernel`."""
    if newton != Int32(0):
        return sf64_add(
            sf64_from_f32(part_stats.unsafe_load(2 * leaf + 1)), lambda_bits
        )
    var w: UInt64
    if has_weights != Int32(0):
        w = sf64_from_f32(weight_stats.unsafe_load(leaf))
    else:
        w = sf64_from_int(Int(leaf_sizes.unsafe_load(leaf)))
    return sf64_add(w, lambda_bits)


def walker_fold_decide_kernel(
    fv: MutPointer[Float32, MutAnyOrigin],
    count_in: Int32,
    values: MutPointer[Float32, MutAnyOrigin],
    flag: MutPointer[UInt32, MutAnyOrigin],
    always_accept: Int32,
):
    """ONE block of `WALK_FOLD_BLOCK`: the evaluation's value (the per-block
    partials in `deterministic_sum_lanes_kernel[1]`'s order: thread `t`
    walks `t, t + 256, ...` ascending, then the halving tree), then
    AnyImprovement's test against the current value. `values[0]` is the
    current value, `values[1]` the evaluated one; `flag[0]` = 1 when the
    point is taken (always at the walk's start)."""
    var tid = Int(thread_idx.x)
    var count = Int(count_in)
    var acc = Float32(0.0)
    var i = tid
    while i < count:
        acc += fv.unsafe_load(i)
        i += WALK_FOLD_BLOCK
    var red = stack_allocation[
        WALK_FOLD_BLOCK,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    red[unsafe_offset=tid] = acc
    barrier()
    var step = WALK_FOLD_BLOCK // 2
    while step > 0:
        if tid < step:
            red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + step]
        barrier()
        step //= 2
    if tid == 0:
        var next_value = red[unsafe_offset=0]
        var take = True
        if always_accept == Int32(0):
            # `function_value <= next_value`: both doubles are widened
            # floats, so the float comparison is the same test
            take = Bool(values.unsafe_load(0) <= next_value)
        values.unsafe_store(1, next_value)
        if take:
            values.unsafe_store(0, next_value)
        flag.unsafe_store(0, UInt32(1) if take else UInt32(0))


def walker_accept_kernel(
    flag: MutPointer[UInt32, MutAnyOrigin],
    next_point: MutPointer[Float32, MutAnyOrigin],
    cur: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    lambda_bits: UInt64,
    newton: Int32,
    n_leaves_in: Int32,
    direction: MutPointer[Float32, MutAnyOrigin],
    ctl: MutPointer[UInt64, MutAnyOrigin],
    ctl_mode: Int32,
):
    """When the evaluation was taken (`flag[0]`): `cur = next` and the new
    direction from the evaluation's per-leaf sums `part_stats[2 * leaf]` =
    sum(der), `part_stats[2 * leaf + 1]` = sum(der2) (`finish_single_dim_
    evaluation`, `write_second_derivatives`, `_diagonal_direction`), one
    thread per leaf.

    Thread 0 also runs the walk's control word `ctl` = [step bits,
    updated] (GBDT_WALK_DEV_STEP): WALK_CTL_BEGIN (the walk's start) sets
    step 1.0 and updated 0; WALK_CTL_LINE (a line-search evaluation) sets
    step 1.0 and updated 1 when the point was taken, else halves the step,
    the host walker's `step = 1` / `step /= 2`. No thread reads `ctl` here
    but thread 0, and the next launch (`walker_move_kernel`) reads the step."""
    var n_leaves = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf == 0 and ctl_mode != WALK_CTL_NONE:
        if ctl_mode == WALK_CTL_BEGIN:
            ctl.unsafe_store(0, WALK_STEP_ONE)
            ctl.unsafe_store(1, UInt64(0))
        elif flag.unsafe_load(0) != UInt32(0):
            ctl.unsafe_store(0, WALK_STEP_ONE)
            ctl.unsafe_store(1, UInt64(1))
        else:
            # step / 2 exactly: a normal power of two (at most 100 halvings
            # from 1.0) loses one from its exponent field
            ctl.unsafe_store(0, ctl.unsafe_load(0) - WALK_STEP_EXP1)
    if leaf >= n_leaves:
        return
    if flag.unsafe_load(0) == UInt32(0):
        return
    cur.unsafe_store(leaf, next_point.unsafe_load(leaf))
    var g = sf64_from_f32(part_stats.unsafe_load(2 * leaf))
    # (the same statements as before, in one body the constrained walk's
    # direction kernel also calls)
    var h = walk_leaf_hessian(
        part_stats, weight_stats, leaf_sizes, has_weights, lambda_bits,
        newton, leaf,
    )
    var v = Float32(0.0)
    if (not sf64_is_nan(h)) and sf64_gt(h, SF64_ZERO):
        var eps = sf64_from_f32(Float32(1e-20))
        v = sf64_to_f32(sf64_div(g, sf64_add(h, eps)))
    direction.unsafe_store(leaf, v)


def zero_average_partials_kernel(
    values: MutPointer[Float32, MutAnyOrigin],
    n_leaves_in: Int32,
    partials: MutPointer[UInt64, MutAnyOrigin],
):
    """`MakeZeroAverage`'s sum, level 1: block `b` folds leaves
    `[256 b, 256 b + 256)` (absent leaves +0.0) as doubles in the halving
    tree into `partials[b]`."""
    var tid = Int(thread_idx.x)
    var n = Int(n_leaves_in)
    var i = Int(block_idx.x) * WALK_FOLD_BLOCK + tid
    var red = stack_allocation[
        WALK_FOLD_BLOCK,
        Scalar[DType.uint64],
        address_space = AddressSpace.SHARED,
    ]()
    var v = SF64_ZERO
    if i < n:
        v = sf64_from_f32(values.unsafe_load(i))
    red[unsafe_offset=tid] = v
    barrier()
    var step = WALK_FOLD_BLOCK // 2
    while step > 0:
        if tid < step:
            red[unsafe_offset=tid] = sf64_add(red[unsafe_offset=tid], red[unsafe_offset=tid + step])
        barrier()
        step //= 2
    if tid == 0:
        partials.unsafe_store(Int(block_idx.x), red[unsafe_offset=0])


def zero_average_bias_kernel(
    partials: MutPointer[UInt64, MutAnyOrigin],
    part_count_in: Int32,
    n_leaves_in: Int32,
    bias_out: MutPointer[UInt64, MutAnyOrigin],
):
    """Level 2, ONE block over the `ceil(n / 256)` level-1 partials (thread
    `t` adds partials `t, t + 256, ...` ascending from +0.0, then the
    halving tree), and `bias = -sum / n` into `bias_out[0]`."""
    var tid = Int(thread_idx.x)
    var parts = Int(part_count_in)
    var acc = SF64_ZERO
    var i = tid
    while i < parts:
        acc = sf64_add(acc, partials.unsafe_load(i))
        i += WALK_FOLD_BLOCK
    var red = stack_allocation[
        WALK_FOLD_BLOCK,
        Scalar[DType.uint64],
        address_space = AddressSpace.SHARED,
    ]()
    red[unsafe_offset=tid] = acc
    barrier()
    var step = WALK_FOLD_BLOCK // 2
    while step > 0:
        if tid < step:
            red[unsafe_offset=tid] = sf64_add(red[unsafe_offset=tid], red[unsafe_offset=tid + step])
        barrier()
        step //= 2
    if tid == 0:
        var leaves = Int(n_leaves_in)
        var bias = SF64_ZERO
        if leaves > 0:
            bias = sf64_div(sf64_neg(red[unsafe_offset=0]), sf64_from_int(leaves))
        bias_out.unsafe_store(0, bias)


def zero_average_apply_kernel(
    values: MutPointer[Float32, MutAnyOrigin],
    n_leaves_in: Int32,
    bias_in: MutPointer[UInt64, MutAnyOrigin],
):
    """`leaf = float(double(leaf) + bias)`, one thread per leaf."""
    var n = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n:
        return
    values.unsafe_store(
        leaf,
        sf64_to_f32(
            sf64_add(sf64_from_f32(values.unsafe_load(leaf)), bias_in.unsafe_load(0))
        ),
    )


def weight_keep_mask_strided_kernel(
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    min_leaf_weight_bits: UInt64,
    n_leaves_in: Int32,
    stride_in: Int32,
    out_mask: MutPointer[Float32, MutAnyOrigin],
):
    """`weight_keep_mask_kernel` with the decision at `out_mask[leaf *
    stride]` (the MultiClass one-step reads it at each leaf's first slot of
    `d_est`). Replaces the host mask fill of `_estimate_and_apply`'s
    MultiClass one-step arm, statement for statement."""
    var n_leaves = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n_leaves:
        return
    var w = sf64_from_f32(weight_stats.unsafe_load(leaf))
    var keep = Float32(1.0)
    if (not sf64_is_nan(w)) and sf64_lt(w, min_leaf_weight_bits):
        keep = Float32(0.0)
    out_mask.unsafe_store(leaf * Int(stride_in), keep)


def count_nonzero_u32_kernel(
    flags: MutPointer[UInt32, MutAnyOrigin],
    n_in: Int32,
    out_count: MutPointer[UInt32, MutAnyOrigin],
):
    """ONE block of `WALK_FOLD_BLOCK`: how many of `flags[0, n)` are nonzero
    (DEVIATION 74's per-leaf Cholesky fallback flags), written to
    `out_count[0]`. Integer, so any order gives the same count."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var acc = UInt32(0)
    var i = tid
    while i < n:
        if flags.unsafe_load(i) != UInt32(0):
            acc += 1
        i += WALK_FOLD_BLOCK
    var red = stack_allocation[
        WALK_FOLD_BLOCK,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()
    red[unsafe_offset=tid] = acc
    barrier()
    var step = WALK_FOLD_BLOCK // 2
    while step > 0:
        if tid < step:
            red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + step]
        barrier()
        step //= 2
    if tid == 0:
        out_count.unsafe_store(0, red[unsafe_offset=0])


def scaled_copy_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    scale: Float32,
    use_scale: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
    dst_offset_in: Int32,
):
    """`dst[dst_offset + i] = src[i]` (or `src[i] * scale`, the model's leaf
    rescale, as the correctly rounded float product `identical_mul` pins)."""
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    var v = src.unsafe_load(i)
    if use_scale != Int32(0):
        # the product of two floats is EXACT in a double (48 significant
        # bits), so narrowing it once is the correctly rounded float product
        # with its IEEE sign, subnormals honored, on every vendor
        v = sf64_to_f32(sf64_mul(sf64_from_f32(v), sf64_from_f32(scale)))
    dst.unsafe_store(Int(dst_offset_in) + i, v)


def scale_in_place_kernel(
    values: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    scale: Float32,
):
    """`values[i] = rescaled_leaf(values[i], scale)`, the model's `leaf *
    learning_rate` rescale (the one body, `gbdt/methods/cursor_rescale.mojo`;
    lane gbdt-leaf-body: this restated its soft-float product), one thread
    per value."""
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    values.unsafe_store(i, rescaled_leaf(values.unsafe_load(i), scale))


# ===========================================================================
# THE WALK'S BUFFERS (owned by the fit's estimation workspace)
# ===========================================================================


struct WalkBuffers(Movable):
    """The device walk's state for up to `cap` leaves. Kept by the fit's
    `TEstimationWorkspace` (pool of one), handed to a task as handle copies
    (`handles`), so no task allocates."""

    var cap: Int
    var d_cur: DeviceBuffer[DType.float32]
    var d_next: DeviceBuffer[DType.float32]
    var d_dir: DeviceBuffer[DType.float32]
    #: the oracle's `CurrentPoint` (cursor gauge = walker gauge, single-dim)
    var d_opt: DeviceBuffer[DType.float32]
    #: the weighted fit's per-leaf weight fold (`WeightsCpu`), stashed
    var d_w: DeviceBuffer[DType.float32]
    #: [current value, last evaluated value]
    var d_vals: DeviceBuffer[DType.float32]
    var d_flag: DeviceBuffer[DType.uint32]
    var h_flag: HostBuffer[DType.uint32]
    #: GBDT_WALK_DEV_STEP's control word [step bits, updated] and its host copy
    var d_ctl: DeviceBuffer[DType.uint64]
    var h_ctl: HostBuffer[DType.uint64]
    #: `MakeZeroAverage`'s level-1 partials (`ceil(cap / 256)`) and bias
    var d_zpart: DeviceBuffer[DType.uint64]
    var d_zbias: DeviceBuffer[DType.uint64]
    #: True when the walk's result is in `d_next` (the one-step walk), else
    #: it is in `d_cur`
    var result_next: Bool

    def __init__(out self, ctx: DeviceContext, cap: Int) raises:
        var n = cap if cap > 0 else 1
        self.cap = n
        self.d_cur = ctx.enqueue_create_buffer[DType.float32](n)
        self.d_next = ctx.enqueue_create_buffer[DType.float32](n)
        self.d_dir = ctx.enqueue_create_buffer[DType.float32](n)
        self.d_opt = ctx.enqueue_create_buffer[DType.float32](n)
        self.d_w = ctx.enqueue_create_buffer[DType.float32](n)
        self.d_vals = ctx.enqueue_create_buffer[DType.float32](2)
        self.d_flag = ctx.enqueue_create_buffer[DType.uint32](1)
        self.h_flag = ctx.enqueue_create_host_buffer[DType.uint32](1)
        self.d_ctl = ctx.enqueue_create_buffer[DType.uint64](2)
        self.h_ctl = ctx.enqueue_create_host_buffer[DType.uint64](2)
        self.d_zpart = ctx.enqueue_create_buffer[DType.uint64](
            (n + WALK_FOLD_BLOCK - 1) // WALK_FOLD_BLOCK
        )
        self.d_zbias = ctx.enqueue_create_buffer[DType.uint64](1)
        self.result_next = False

    def __init__(
        out self, ctx: DeviceContext, mut arena: BufferArena, cap: Int
    ) raises:
        var n = cap if cap > 0 else 1
        self.cap = n
        self.d_cur = arena.device[DType.float32](ctx, n)
        self.d_next = arena.device[DType.float32](ctx, n)
        self.d_dir = arena.device[DType.float32](ctx, n)
        self.d_opt = arena.device[DType.float32](ctx, n)
        self.d_w = arena.device[DType.float32](ctx, n)
        self.d_vals = arena.device[DType.float32](ctx, 2)
        self.d_flag = arena.device[DType.uint32](ctx, 1)
        self.h_flag = arena.host_buffer[DType.uint32](ctx, 1)
        self.d_ctl = arena.device[DType.uint64](ctx, 2)
        self.h_ctl = arena.host_buffer[DType.uint64](ctx, 2)
        self.d_zpart = arena.device[DType.uint64](
            ctx, (n + WALK_FOLD_BLOCK - 1) // WALK_FOLD_BLOCK
        )
        self.d_zbias = arena.device[DType.uint64](ctx, 1)
        self.result_next = False

    def __init__(out self, *, handles_of: WalkBuffers):
        """Handle copies (the same device memory)."""
        self.cap = handles_of.cap
        self.d_cur = handles_of.d_cur.copy()
        self.d_next = handles_of.d_next.copy()
        self.d_dir = handles_of.d_dir.copy()
        self.d_opt = handles_of.d_opt.copy()
        self.d_w = handles_of.d_w.copy()
        self.d_vals = handles_of.d_vals.copy()
        self.d_flag = handles_of.d_flag.copy()
        self.h_flag = handles_of.h_flag.copy()
        self.d_ctl = handles_of.d_ctl.copy()
        self.h_ctl = handles_of.h_ctl.copy()
        self.d_zpart = handles_of.d_zpart.copy()
        self.d_zbias = handles_of.d_zbias.copy()
        self.result_next = handles_of.result_next

    def handles(self) -> WalkBuffers:
        return WalkBuffers(handles_of=self)

    def result(self) -> DeviceBuffer[DType.float32]:
        """The walk's estimate (a handle), once the walk has finished."""
        if self.result_next:
            return self.d_next.copy()
        return self.d_cur.copy()


# ===========================================================================
# THE WALK
# ===========================================================================


def device_walk_supported(
    oracle: BinOptimizedOracle, backtracking_type: Int, n_leaves: Int,
    cap: Int,
) -> Bool:
    """The configurations this walk restates (see the module docstring)."""
    return (
        oracle.single_bin_dim == 1
        and oracle.cursor_dim == 1
        and oracle.hessian_block_size() == 1
        and (
            oracle.estimation_method == LEAF_ESTIMATION_NEWTON
            or oracle.estimation_method == LEAF_ESTIMATION_GRADIENT
        )
        and backtracking_type == BACKTRACKING_ANY_IMPROVEMENT
        and oracle.bin_count == n_leaves
        and n_leaves <= cap
    )


def _leaf_grid(n: Int) -> Int:
    var g = (n + WALK_BLOCK - 1) // WALK_BLOCK
    return g if g > 0 else 1


def _enqueue_move(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    step: Float64,
    apply_move: Bool,
    step_from_dev: Bool = False,
) raises:
    """`_move(cur, dir, step)`, `regularize`, and (when `apply_move`) the
    oracle's `MoveTo`: the shift into `oracle.d_shift`, then the oracle's
    own cursor add. The point lands in `d_next`. `step_from_dev`: the step
    is the control word's (`w.d_ctl[0]`), `step` unread."""
    var n = oracle.bin_count
    ctx.enqueue_function[walker_move_kernel](
        w.d_cur.unsafe_ptr(),
        w.d_dir.unsafe_ptr(),
        bitcast[DType.uint64](step),
        w.d_ctl.unsafe_ptr(),
        Int32(1) if step_from_dev else Int32(0),
        w.d_w.unsafe_ptr(),
        oracle.d_p_sz.unsafe_ptr(),
        Int32(1) if oracle.has_weights else Int32(0),
        bitcast[DType.uint64](oracle.min_leaf_weight),
        Int32(n),
        w.d_opt.unsafe_ptr(),
        oracle.d_shift.unsafe_ptr(),
        w.d_next.unsafe_ptr(),
        Int32(1) if apply_move else Int32(0),
        grid_dim=(_leaf_grid(n), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )
    if apply_move:
        oracle._launch_shift_abmv()


def _enqueue_eval_and_decide(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    always_accept: Bool,
    ctl_mode: Int32 = WALK_CTL_NONE,
) raises:
    """The evaluation at the moved point (no host readback), the value fold
    and AnyImprovement's test, and on acceptance `cur = next` and the new
    direction; `ctl_mode` runs the control word (`walker_accept_kernel`)."""
    oracle.enqueue_single_dim_evaluation(readback=False)
    ctx.enqueue_function[walker_fold_decide_kernel](
        oracle.d_fv.unsafe_ptr(),
        Int32(oracle.fv_blocks),
        w.d_vals.unsafe_ptr(),
        w.d_flag.unsafe_ptr(),
        Int32(1) if always_accept else Int32(0),
        grid_dim=(1, 1, 1),
        block_dim=(WALK_FOLD_BLOCK, 1, 1),
    )
    var n = oracle.bin_count
    ctx.enqueue_function[walker_accept_kernel](
        w.d_flag.unsafe_ptr(),
        w.d_next.unsafe_ptr(),
        w.d_cur.unsafe_ptr(),
        oracle.d_part_stats.unsafe_ptr(),
        w.d_w.unsafe_ptr(),
        oracle.d_p_sz.unsafe_ptr(),
        Int32(1) if oracle.has_weights else Int32(0),
        bitcast[DType.uint64](oracle.lambda_reg),
        Int32(1) if oracle.estimation_method == LEAF_ESTIMATION_NEWTON else Int32(0),
        Int32(n),
        w.d_dir.unsafe_ptr(),
        w.d_ctl.unsafe_ptr(),
        ctl_mode,
        grid_dim=(_leaf_grid(n), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )


# (Sweep 2026-11-15: _one_step_prepare_kernel, launched only under the folded T23, removed.)


trait WalkPasses:
    """The two launches of ONE walk evaluation, as the walk's sequence below
    calls them (lane gbdt-constraints-4, 2026-11-29): the move to
    `cur + step * dir` with its regularizer and (when `apply_move`) the
    oracle's `MoveTo`, then the evaluation with the accept decision and the
    new direction. `PlainWalk` is the walk every fit runs (`_enqueue_move`,
    `_enqueue_eval_and_decide`); a fit with split constraints passes its
    `LeafValueConstraints` (`constrained_walk.mojo`), whose two launches add
    the clamp and the L1 direction. The sequence is written once, generic
    over this trait: static dispatch, so the plain walk compiles to the
    launches it made before."""

    def enqueue_move(
        mut self,
        ctx: DeviceContext,
        mut oracle: BinOptimizedOracle,
        mut w: WalkBuffers,
        step: Float64,
        apply_move: Bool,
        step_from_dev: Bool,
    ) raises:
        ...

    def enqueue_eval(
        mut self,
        ctx: DeviceContext,
        mut oracle: BinOptimizedOracle,
        mut w: WalkBuffers,
        always_accept: Bool,
        ctl_mode: Int32,
    ) raises:
        ...


struct PlainWalk(Movable, WalkPasses):
    """The unconstrained walk's two launches (see `WalkPasses`)."""

    var unused: Int

    def __init__(out self):
        self.unused = 0

    
    def enqueue_move(
        mut self,
        ctx: DeviceContext,
        mut oracle: BinOptimizedOracle,
        mut w: WalkBuffers,
        step: Float64,
        apply_move: Bool,
        step_from_dev: Bool,
    ) raises:
        _enqueue_move(ctx, oracle, w, step, apply_move, step_from_dev)

    
    def enqueue_eval(
        mut self,
        ctx: DeviceContext,
        mut oracle: BinOptimizedOracle,
        mut w: WalkBuffers,
        always_accept: Bool,
        ctl_mode: Int32,
    ) raises:
        _enqueue_eval_and_decide(ctx, oracle, w, always_accept, ctl_mode)


def device_walk_begin(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
) raises -> Bool:
    """The walk's start, ENQUEUED: `MoveTo(0)`, the evaluation, the first
    direction; and for a one-iteration walk the final full step (no
    re-evaluation, `descent_helpers.cpp:151-156`). Returns True when the
    walk is already finished (one iteration: the result is in `d_next`,
    nothing to read back). The weighted fit's weight fold must still be in
    `oracle.d_part_stats` (the oracle was just made)."""
    var plain = PlainWalk()
    return device_walk_begin_passes(ctx, oracle, w, iterations, plain)


def device_walk_begin_passes[P: WalkPasses](
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
    mut passes: P,
) raises -> Bool:
    """`device_walk_begin`'s sequence over the walk's two launches
    (`WalkPasses`)."""
    var n = oracle.bin_count
    w.result_next = False
    w.d_cur.enqueue_fill(Float32(0.0))
    w.d_dir.enqueue_fill(Float32(0.0))
    w.d_opt.enqueue_fill(Float32(0.0))
    if oracle.has_weights:
        # `WeightsCpu`: the constructor's per-leaf weight fold, before the
        # evaluation below overwrites `d_part_stats`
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
    # `MoveTo(startPoint)` at the zero point: `fma(0, 0, +0) = +0`, kept
    # through the regularizer, shift +0.0 - +0.0 = +0.0, and the cursor add
    # runs as the host walker's did
    passes.enqueue_move(ctx, oracle, w, Float64(0.0), True, False)
    passes.enqueue_eval(ctx, oracle, w, True, WALK_CTL_BEGIN)
    if iterations == 1:
        passes.enqueue_move(ctx, oracle, w, Float64(1.0), False, False)
        w.result_next = True
        return True
    return False


def device_walk_enqueue_line_search_passes[P: WalkPasses](
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    step: Float64,
    mut passes: P,
) raises:
    """`device_walk_enqueue_line_search`'s sequence over the walk's two
    launches (`WalkPasses`)."""
    passes.enqueue_move(ctx, oracle, w, step, True, False)
    passes.enqueue_eval(ctx, oracle, w, False, WALK_CTL_LINE)
    ctx.enqueue_copy(dst_ptr=w.h_flag.unsafe_ptr(), src_buf=w.d_flag)


def device_walk_flag(mut w: WalkBuffers) -> Bool:
    """The last line-search evaluation's accept flag (after a drain)."""
    return w.h_flag.unsafe_ptr().unsafe_load(0) != UInt32(0)


def device_walk_enqueue_speculative(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    evaluations: Int,
    copy_home: Bool = True,
) raises:
    """GBDT_WALK_DEV_STEP: `evaluations` line-search evaluations, each at the
    control word's step (`walker_accept_kernel` formed it from the last
    flag), then the control word's copy home; no flag readback, no drain.
    The caller drains, then reads `device_walk_ctl_updated` /
    `device_walk_ctl_step`. `copy_home=False` (tree op TREE_OP_LEAF_ESTIMATE)
    leaves the control word on the device: `walk_tail_status_kernel` reads
    it there."""
    var plain = PlainWalk()
    device_walk_enqueue_speculative_passes(ctx, oracle, w, evaluations, copy_home, plain)


def device_walk_enqueue_speculative_passes[P: WalkPasses](
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    evaluations: Int,
    copy_home: Bool,
    mut passes: P,
) raises:
    """`device_walk_enqueue_speculative`'s sequence over the walk's two
    launches (`WalkPasses`)."""
    for _ in range(evaluations):  # driver-loop: over the walk's line-search evaluations
        passes.enqueue_move(ctx, oracle, w, Float64(0.0), True, True)
        passes.enqueue_eval(ctx, oracle, w, False, WALK_CTL_LINE)
    if copy_home:
        ctx.enqueue_copy(dst_ptr=w.h_ctl.unsafe_ptr(), src_buf=w.d_ctl)


#: Tree op TREE_OP_LEAF_ESTIMATE's status code (lane t1b-tree-leaf-and-node-ops,
#: plan EXECUTOR_T1_TREE_OPS (git history) section 5): the walk's first
#: `iterations` line-search evaluations accepted nothing, so the walker's
#: never-accepted tail (`iteration < 100`, `descent_helpers.cpp:179`, one
#: drain per evaluation) owns this round. A code of its own range, so it is
#: never mistaken for the structure word's level codes or the partition's
#: 1 / 2 in STEP_FAIL.
comptime LEAF_STATUS_HOST_TAIL = Int32(1 << 20)


def walk_tail_status_kernel(
    gate: MutPointer[Int32, MutAnyOrigin],
    ctl: MutPointer[UInt64, MutAnyOrigin],
    line_search: Int32,
    status: MutPointer[Int32, MutAnyOrigin],
):
    """One thread, while the gate is open: `status[0]` =
    LEAF_STATUS_HOST_TAIL when the walk ran a line search (`line_search`,
    more than one iteration) and its control word says no evaluation was
    taken (`ctl[1] == 0`, `walker_accept_kernel`), else 0. Integer only."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if gate.unsafe_load(0) != Int32(0):
        return
    var code = Int32(0)
    if line_search != Int32(0) and ctl.unsafe_load(1) == UInt64(0):
        code = LEAF_STATUS_HOST_TAIL
    status.unsafe_store(0, code)


def device_walk_enqueue_bounded(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
    mut gate: DeviceBuffer[DType.int32],
    mut status: DeviceBuffer[DType.int32],
) raises:
    """The walk of tree op TREE_OP_LEAF_ESTIMATE, ENQUEUED, nothing read
    back: `device_walk_begin`, then (more than one iteration) the first
    `iterations` line-search evaluations at the control word's steps (the
    GBDT_WALK_DEV_STEP form: the host walker
    always runs them, so their steps and their accept/stop decisions are
    the device's), then `walk_tail_status_kernel`. When an evaluation was
    taken the walk is over (`iteration == iterations` and updated, the
    host walker's exit) and the estimate is `w.result()`; when none was,
    `status[0]` is LEAF_STATUS_HOST_TAIL and the round belongs to the
    host tail (`device_walk_estimate`), see the op's docstring. The one
    data-dependent loop length left is that tail's: a device-side loop
    whose trip count is a device word needs a conditional launch the
    toolchain does not offer (recorded as an ask for Modular in
    plan EXECUTOR_T1_TREE_OPS (git history)), so it is not emulated here with
    up to 100 gated evaluations per round."""
    var finished = device_walk_begin(ctx, oracle, w, iterations)
    if not finished:
        device_walk_enqueue_speculative(ctx, oracle, w, iterations, copy_home=False)
    ctx.enqueue_function[walk_tail_status_kernel](  # small-launch(one word): the walk's stop status
        gate.unsafe_ptr(), w.d_ctl.unsafe_ptr(),
        Int32(0) if finished else Int32(1), status.unsafe_ptr(),
        grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )


def device_walk_ctl_updated(mut w: WalkBuffers) -> Bool:
    """Whether any line-search evaluation was taken (after a drain)."""
    return w.h_ctl.unsafe_ptr().unsafe_load(1) != UInt64(0)


def device_walk_ctl_step(mut w: WalkBuffers) -> Float64:
    """The step the next evaluation takes (after a drain)."""
    return bitcast[DType.float64](w.h_ctl.unsafe_ptr().unsafe_load(0))


def device_walk_estimate(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
) raises:
    """`TNewtonLikeWalker::Estimate` (`descent_helpers.cpp:128-204`) with
    AnyImprovement, the walk on the device. The host runs only the loop
    counters and reads one word (the accept flag) per line-search
    evaluation. The estimate is `w.result()` (the single-dimensional
    `MakeEstimationResult` is the identity), enqueued."""
    var plain = PlainWalk()
    device_walk_estimate_passes(ctx, oracle, w, iterations, plain)


def device_walk_estimate_passes[P: WalkPasses](
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: WalkBuffers,
    iterations: Int,
    mut passes: P,
) raises:
    """`device_walk_estimate`'s sequence over the walk's two launches
    (`WalkPasses`): THE walk, for the plain fit (`PlainWalk`) and for a fit
    with split constraints (`constrained_walk.constrained_walk_estimate`)."""
    if device_walk_begin_passes(ctx, oracle, w, iterations, passes):
        return
    # the first `iterations` evaluations behind one drain (see
    # GBDT_WALK_DEV_STEP); the host loop below takes over only when
    # none of them was taken: then `iteration == iterations`, not
    # updated, and the step is 2^-iterations
    device_walk_enqueue_speculative_passes(ctx, oracle, w, iterations, True, passes)
    ctx.synchronize()
    if device_walk_ctl_updated(w):
        return
    var tail_step = device_walk_ctl_step(w)
    var tail_it = iterations
    while tail_it < 100:
        device_walk_enqueue_line_search_passes(ctx, oracle, w, tail_step, passes)
        ctx.synchronize()
        tail_it += 1
        if device_walk_flag(w):
            return
        tail_step /= 2


def enqueue_zero_average(
    ctx: DeviceContext,
    mut w: WalkBuffers,
    mut values: DeviceBuffer[DType.float32],
    leaf_count: Int,
) raises:
    """`MakeZeroAverage` over `values[0, leaf_count)` in place: the double
    sum in two levels (256-leaf halving trees, then the lanes fold of their
    partials), the bias, the shift; `leaf_count <= w.cap`. The host column
    is `gbdt_oracle_losses._zero_average_host`, the same order."""
    var parts = (leaf_count + WALK_FOLD_BLOCK - 1) // WALK_FOLD_BLOCK
    if parts < 1:
        return
    ctx.enqueue_function[zero_average_partials_kernel](
        values.unsafe_ptr(),
        Int32(leaf_count),
        w.d_zpart.unsafe_ptr(),
        grid_dim=(parts, 1, 1),
        block_dim=(WALK_FOLD_BLOCK, 1, 1),
    )
    ctx.enqueue_function[zero_average_bias_kernel](
        w.d_zpart.unsafe_ptr(),
        Int32(parts),
        Int32(leaf_count),
        w.d_zbias.unsafe_ptr(),
        grid_dim=(1, 1, 1),
        block_dim=(WALK_FOLD_BLOCK, 1, 1),
    )
    ctx.enqueue_function[zero_average_apply_kernel](
        values.unsafe_ptr(),
        Int32(leaf_count),
        w.d_zbias.unsafe_ptr(),
        grid_dim=(_leaf_grid(leaf_count), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )


def enqueue_copy_values(
    ctx: DeviceContext,
    mut src: DeviceBuffer[DType.float32],
    n: Int,
    mut dst: DeviceBuffer[DType.float32],
    dst_offset: Int = 0,
) raises:
    """`dst[dst_offset, dst_offset + n) = src[0, n)` on the device."""
    ctx.enqueue_function[scaled_copy_kernel](
        src.unsafe_ptr(),
        Int32(n),
        Float32(1.0),
        Int32(0),
        dst.unsafe_ptr(),
        Int32(dst_offset),
        grid_dim=(_leaf_grid(n), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )


def enqueue_scale_in_place(
    ctx: DeviceContext,
    mut values: DeviceBuffer[DType.float32],
    count: Int,
    scale: Float32,
) raises:
    """The model's leaf rescale on the device, in place, over `[0, count)`."""
    ctx.enqueue_function[scale_in_place_kernel](
        values.unsafe_ptr(),
        Int32(count),
        scale,
        grid_dim=(_leaf_grid(count), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )


# ===========================================================================
# THE MULTI-DIMENSIONAL WALK (lane gbdt-host-loops-12)
#
# `descent_helpers.newton_like_walker_estimate` over the multiclass family
# (MultiClass, MultiClassOneVsAll, MultiRMSE; Newton or Gradient; any
# iteration count; weighted or not, deferred weights included) ON THE DEVICE,
# the single-dimensional walk's shape: the walk's state lives in
# `MultiWalkBuffers`, every statement runs in a kernel, and the host keeps
# only the loop counters and reads ONE word per line-search evaluation (the
# accept flag). It replaces the host walker on every GPU route; the host
# column (`gbdt/host/gbdt_oracle_multiclass.mojo::_estimate_multi`, one
# Newton iteration) restates the same statements.
#
# THE STATEMENTS, each the host walker's (doubles are `core/soft_f64.mojo`
# bit patterns, correctly rounded, so a hardware double unit's bits):
#
#   move       next[i] = float(fma(step, double(dir[i]), double(cur[i])))
#              for the leaf's `SingleBinDim()` components; every component
#              of a leaf whose weight is under MinLeafWeight is +0.0
#   MoveTo     np = MakeEstimationResult(next) (MultiClass: next[d] -
#              next[pinned] as a float difference); shift = np - CurrentPoint
#              (float); CurrentPoint = np; the oracle's cursor add
#   gradient   double(der[d]) per cursor plane; MultiClass's pinned component
#              -(0 + der[0] + der[1] + ...) in dim order
#   value      the evaluation's value partials folded in
#              `deterministic_sum_lanes_kernel[1]`'s order (CHANGED from the
#              host walker's ascending float32 chain, the single-dim walk's
#              change; it decides acceptance only, at more than one iteration)
#   accept     AnyImprovement (`walker_fold_decide_kernel`)
#   direction  BLOCKED (MultiClass, MultiRMSE under Newton): sigma = the
#              reduced lower-triangular Hessian, + lambda on the diagonal;
#              `solve_linear_system_cholesky`'s dpotrf + dpotrs, every
#              `x -= a * b` one fma, a non-positive pivot leaving the
#              GRADIENT as the solution (DEVIATION 74, counted per leaf);
#              MultiClass without a regularizer solves the first k - 1
#              equations (gbdt/lapack/linear_system.mojo `gauge_order`);
#              dir = float(solution). DIAGONAL (OneVsAll under Newton:
#              double(der2) + lambda; every loss under Gradient: double(weight)
#              + lambda): dir = hess > 0 ? float(g / (hess + double(1e-20f))) : 0
#   result     MakeEstimationResult of the final point
# ===========================================================================

#: OWED A/B (lane w1437; docs/apple-fast/EXPERIMENTS.md), off: -D MOJOLEARN_IDN_MULTI_WALK_QUEUED=1 queues the line search's
#: `iterations` evaluations behind ONE wait. The accept is launches whatever the flag says (the second derivatives' pass over
#: the rows among them, which the host skips for a rejected point), and `multi_walker_commit_kernel` takes or drops what they
#: made. The same words in the same order; a wait saved an evaluation, a pass spent a rejection.
comptime MULTI_WALK_QUEUED = is_defined["MOJOLEARN_IDN_MULTI_WALK_QUEUED"]()

#: the block-per-leaf solve's threads
comptime WALK_SOLVE_BLOCK = 64
#: the block-per-leaf solve keeps the leaf's system (`k * k` Hessian words
#: plus `k` solution words, soft-float64) in threadgroup memory. 32 KiB is
#: the smallest per-block budget of the three vendors (Apple's threadgroup
#: limit; NVIDIA's static 48 KiB and AMD's 64 KiB LDS hold it too), so the
#: system takes at most 4000 words (32,000 bytes) beside the 4-byte flag. A
#: wider system runs the same statements in the per-thread kernel over a
#: global scratch slice (same chains, same bits, slower). The cap is the
#: hardware's memory size, not a class count.
comptime WALK_SOLVE_SHARED_WORDS = 4000


def _solve_shared_fits(k: Int) -> Bool:
    return k * k + k <= WALK_SOLVE_SHARED_WORDS


def multi_walker_move_kernel(
    cur: MutPointer[Float32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
    step_bits: UInt64,
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    min_leaf_weight_bits: UInt64,
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    oracle_point: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    apply_move: Int32,
):
    """`_multi_walker_move_leaf` at the host's step, one thread per leaf."""
    _multi_walker_move_leaf(cur, direction, step_bits, weight_stats, leaf_sizes, has_weights, min_leaf_weight_bits, n_leaves_in,
                            cursor_dim_in, k_in, pinned, oracle_point, shift, dst, apply_move)


def multi_walker_queued_move_kernel(
    cur: MutPointer[Float32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
    ctl: MutPointer[UInt64, MutAnyOrigin],
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    min_leaf_weight_bits: UInt64,
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    oracle_point: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`_multi_walker_move_leaf` and `MoveTo` at the step the queued line search keeps in `ctl[0]` (MULTI_WALK_QUEUED)."""
    _multi_walker_move_leaf(cur, direction, ctl.unsafe_load(0), weight_stats, leaf_sizes, has_weights, min_leaf_weight_bits,
                            n_leaves_in, cursor_dim_in, k_in, pinned, oracle_point, shift, dst, Int32(1))


def multi_walker_commit_kernel(
    flag: MutPointer[UInt32, MutAnyOrigin],
    next_point: MutPointer[Float32, MutAnyOrigin],
    tried: MutPointer[Float32, MutAnyOrigin],
    tried_not_pd: MutPointer[UInt32, MutAnyOrigin],
    n_leaves_in: Int32,
    k_in: Int32,
    cur: MutPointer[Float32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
    not_pd: MutPointer[UInt32, MutAnyOrigin],
    ctl: MutPointer[UInt64, MutAnyOrigin],
):
    """What the host does after it read `flag`, one thread per leaf: an accepted evaluation's point, direction and fallback counts
    become the walk's, and the step 1; a rejected one's are dropped, and the step is halved. `ctl[1]` = an evaluation was accepted."""
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= Int(n_leaves_in):
        return
    var taken = flag.unsafe_load(0) != UInt32(0)
    if taken:
        var k = Int(k_in)
        for i in range(k):
            cur.unsafe_store(leaf * k + i, next_point.unsafe_load(leaf * k + i))
            direction.unsafe_store(leaf * k + i, tried.unsafe_load(leaf * k + i))
        not_pd.unsafe_store(leaf, not_pd.unsafe_load(leaf) + tried_not_pd.unsafe_load(leaf))
    tried_not_pd.unsafe_store(leaf, UInt32(0))
    if leaf == 0:
        if taken:
            ctl.unsafe_store(0, WALK_STEP_ONE)
            ctl.unsafe_store(1, UInt64(1))
        else:
            # (at most 100 halvings of 1: the exponent alone moves)
            ctl.unsafe_store(0, ctl.unsafe_load(0) - WALK_STEP_EXP1)


@always_inline
def _multi_walker_move_leaf(
    cur: MutPointer[Float32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
    step_bits: UInt64,
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    min_leaf_weight_bits: UInt64,
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    oracle_point: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    apply_move: Int32,
):
    """`_move` + `regularize` over the leaf's `k` components (+ `MoveTo`'s
    projection and shift when `apply_move`), one thread per leaf. `dst` is
    never `cur`."""
    var n = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n:
        return
    var cd = Int(cursor_dim_in)
    var k = Int(k_in)
    var w: UInt64
    if has_weights != Int32(0):
        w = sf64_from_f32(weight_stats.unsafe_load(leaf))
    else:
        w = sf64_from_int(Int(leaf_sizes.unsafe_load(leaf)))
    var keep = not ((not sf64_is_nan(w)) and sf64_lt(w, min_leaf_weight_bits))
    for i in range(k):
        var p = sf64_to_f32(
            sf64_fma(
                step_bits,
                sf64_from_f32(direction.unsafe_load(leaf * k + i)),
                sf64_from_f32(cur.unsafe_load(leaf * k + i)),
            )
        )
        if not keep:
            p = Float32(0.0)
        dst.unsafe_store(leaf * k + i, p)
    if apply_move == Int32(0):
        return
    for d in range(cd):
        var np = dst.unsafe_load(leaf * k + d)
        if pinned != Int32(0):
            # `make_estimation_result`: the float difference, computed as the
            # double difference narrowed once (correctly rounded)
            np = sf64_to_f32(
                sf64_sub(
                    sf64_from_f32(np),
                    sf64_from_f32(dst.unsafe_load(leaf * k + cd)),
                )
            )
        var o = oracle_point.unsafe_load(leaf * cd + d)
        shift.unsafe_store(
            leaf * cd + d,
            sf64_to_f32(sf64_sub(sf64_from_f32(np), sf64_from_f32(o))),
        )
        oracle_point.unsafe_store(leaf * cd + d, np)


def multi_walker_project_kernel(
    point: MutPointer[Float32, MutAnyOrigin],
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`make_estimation_result`: the walker's `k`-wide point to the cursor's
    `cursor_dim` gauge (MultiClass subtracts the pinned component; every
    other loss copies), one thread per leaf."""
    var n = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n:
        return
    var cd = Int(cursor_dim_in)
    var k = Int(k_in)
    for d in range(cd):
        var v = point.unsafe_load(leaf * k + d)
        if pinned != Int32(0):
            v = sf64_to_f32(
                sf64_sub(
                    sf64_from_f32(v),
                    sf64_from_f32(point.unsafe_load(leaf * k + cd)),
                )
            )
        dst.unsafe_store(leaf * cd + d, v)


def multi_walker_diag_direction_kernel(
    der_stash: MutPointer[Float32, MutAnyOrigin],
    hess_stash: MutPointer[Float32, MutAnyOrigin],
    weight_stats: MutPointer[Float32, MutAnyOrigin],
    leaf_sizes: MutPointer[UInt32, MutAnyOrigin],
    has_weights: Int32,
    lambda_bits: UInt64,
    newton: Int32,
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    direction: MutPointer[Float32, MutAnyOrigin],
):
    """`_diagonal_direction` over the leaf's `k` components, one thread per
    leaf. NEWTON (OneVsAll): `hess = double(der2[d]) + lambda` from the
    stashed reduce (`hess_stash[leaf * cursor_dim + d]`); GRADIENT:
    `hess = double(WeightsCpu[leaf]) + lambda` for every component
    (`write_second_derivatives`' inner loop over `rowSize`)."""
    var n = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n:
        return
    var cd = Int(cursor_dim_in)
    var k = Int(k_in)
    var w: UInt64
    if has_weights != Int32(0):
        w = sf64_from_f32(weight_stats.unsafe_load(leaf))
    else:
        w = sf64_from_int(Int(leaf_sizes.unsafe_load(leaf)))
    var eps = sf64_from_f32(Float32(1e-20))
    var total = SF64_ZERO
    for i in range(k):
        var g: UInt64
        if i < cd:
            g = sf64_from_f32(der_stash.unsafe_load(leaf * cd + i))
            total = sf64_add(total, g)
        else:
            # MultiClass's pinned component (`sum of der is equal to zero`)
            g = sf64_neg(total)
        var h: UInt64
        if newton != Int32(0) and i < cd:
            h = sf64_add(
                sf64_from_f32(hess_stash.unsafe_load(leaf * cd + i)), lambda_bits
            )
        else:
            h = sf64_add(w, lambda_bits)
        var v = Float32(0.0)
        if (not sf64_is_nan(h)) and sf64_gt(h, SF64_ZERO):
            v = sf64_to_f32(sf64_div(g, sf64_add(h, eps)))
        direction.unsafe_store(leaf * k + i, v)
    _ = pinned


def _hess_cell(
    hess: MutPointer[Float32, MutAnyOrigin],
    layout: Int,
    n: Int,
    tri: Int,
    leaf: Int,
    r: Int,
    c: Int,
) -> Float32:
    """Lower-triangle cell `(r, c)`, `c <= r`, of leaf `leaf`'s reduced
    Hessian in `enqueue_multi_dim_hessian`'s layout 0 (row by row) or 1
    (every row in one reduce)."""
    if layout == 0:
        return hess.unsafe_load(n * ((r * (r + 1)) // 2) + leaf * (r + 1) + c)
    return hess.unsafe_load(leaf * tri + (r * (r + 1)) // 2 + c)


def multi_walker_block_solve_kernel(
    der_stash: MutPointer[Float32, MutAnyOrigin],
    hess_stash: MutPointer[Float32, MutAnyOrigin],
    hess_layout_in: Int32,
    tri_in: Int32,
    lambda_bits: UInt64,
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    not_pd_acc: MutPointer[UInt32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
):
    """The BLOCKED direction, one block of `WALK_SOLVE_BLOCK` threads per
    leaf, the system in threadgroup memory (`_solve_shared_fits(k)`).

    `solve_linear_system_cholesky`, chain for chain. Column `j`: thread 0
    runs the pivot chain `s = fma(-L[j][kk], L[j][kk], s)` over `kk`
    ascending and the sqrt (or records `info = j + 1` on `s <= 0`); after a
    barrier the threads take rows `i > j` (strided) and each runs ITS row's
    chain `t = fma(-L[i][kk], L[j][kk], t)` over `kk` ascending, then
    `t / L[j][j]`. Every element's chain is the host's sequence of the same
    correctly rounded operations; only the thread that runs it changes, so
    the bits are the host's. The two triangular solves are thread 0's (each
    a chain over the class count). A failed factorization leaves the
    gradient as the solution (DEVIATION 74) and counts one fallback."""
    var n = Int(n_leaves_in)
    var leaf = Int(block_idx.x)
    if leaf >= n:
        return
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var cd = Int(cursor_dim_in)
    var k = Int(k_in)
    var layout = Int(hess_layout_in)
    var tri = Int(tri_in)
    var sg = stack_allocation[
        WALK_SOLVE_SHARED_WORDS,
        Scalar[DType.uint64],
        address_space = AddressSpace.SHARED,
    ]()
    var info = stack_allocation[
        1,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    # the solution vector sits after the matrix
    var sl = k * k
    if tid == 0:
        info[unsafe_offset=0] = Int32(0)
        var total = SF64_ZERO
        for d in range(cd):
            var v = sf64_from_f32(der_stash.unsafe_load(leaf * cd + d))
            sg[unsafe_offset=sl + d] = v
            total = sf64_add(total, v)
        if pinned != Int32(0):
            sg[unsafe_offset=sl + cd] = sf64_neg(total)
    var e = tid
    while e < k * k:
        var r = e // k
        var c = e % k
        if c <= r:
            var h = sf64_from_f32(
                _hess_cell(hess_stash, layout, n, tri, leaf, r, c)
            )
            if c == r:
                h = sf64_add(h, lambda_bits)
            sg[unsafe_offset=e] = h
        e += nt
    barrier()
    var m = gauge_order(k, pinned != Int32(0), lambda_bits)
    if k == 1:
        # `if (target->size() == 1) { (*target)[0] /= (*matrix)[0]; }`
        if tid == 0:
            sg[unsafe_offset=sl] = sf64_div(sg[unsafe_offset=sl], sg[unsafe_offset=0])
    else:
        for j in range(m):
            if tid == 0:
                var s = sg[unsafe_offset=j * k + j]
                for kk in range(j):
                    var ljk = sg[unsafe_offset=j * k + kk]
                    s = sf64_fma(sf64_neg(ljk), ljk, s)
                # the host's test (cholesky/chol_cell.mojo): not above 0, a NaN included (LAPACK's dpotrf; lane w886: a NaN
                # pivot went on and made the leaf's values NaN)
                if sf64_is_nan(s) or (not sf64_gt(s, SF64_ZERO)):
                    info[unsafe_offset=0] = Int32(j + 1)
                else:
                    sg[unsafe_offset=j * k + j] = sf64_sqrt(s)
            barrier()
            if info[unsafe_offset=0] != Int32(0):
                break
            var ljj = sg[unsafe_offset=j * k + j]
            var i = j + 1 + tid
            while i < m:
                var t = sg[unsafe_offset=i * k + j]
                for kk in range(j):
                    t = sf64_fma(sf64_neg(sg[unsafe_offset=i * k + kk]), sg[unsafe_offset=j * k + kk], t)
                sg[unsafe_offset=i * k + j] = sf64_div(t, ljj)
                i += nt
            barrier()
        if tid == 0 and info[unsafe_offset=0] == Int32(0):
            # dpotrs: L y = b, then L^T x = y, each step and pivot the one substitution cell over the double words
            # (cholesky/trsm_cell.mojo `trsm_term_sf64` / `trsm_pivot_sf64`, sf64_fma / sf64_div on every vendor, the
            # instructions this kernel always ran beside its sf64 factor; the same words as the host cell)
            for i in range(m):
                var t = sg[unsafe_offset=sl + i]
                for kk in range(i):
                    t = trsm_term_sf64(sg[unsafe_offset=i * k + kk], sg[unsafe_offset=sl + kk], t)
                sg[unsafe_offset=sl + i] = trsm_pivot_sf64(t, sg[unsafe_offset=i * k + i])
            for ii in range(m):
                var i = m - 1 - ii
                var t = sg[unsafe_offset=sl + i]
                for kk in range(i + 1, m):
                    t = trsm_term_sf64(sg[unsafe_offset=kk * k + i], sg[unsafe_offset=sl + kk], t)
                sg[unsafe_offset=sl + i] = trsm_pivot_sf64(t, sg[unsafe_offset=i * k + i])
            if m < k:
                sg[unsafe_offset=sl + m] = SF64_ZERO
    if tid == 0:
        if info[unsafe_offset=0] != Int32(0):
            not_pd_acc.unsafe_store(leaf, not_pd_acc.unsafe_load(leaf) + 1)
        for i in range(k):
            direction.unsafe_store(leaf * k + i, sf64_to_f32(sg[unsafe_offset=sl + i]))


def multi_walker_thread_solve_kernel(
    der_stash: MutPointer[Float32, MutAnyOrigin],
    hess_stash: MutPointer[Float32, MutAnyOrigin],
    hess_layout_in: Int32,
    tri_in: Int32,
    lambda_bits: UInt64,
    n_leaves_in: Int32,
    cursor_dim_in: Int32,
    k_in: Int32,
    pinned: Int32,
    sigma: MutPointer[UInt64, MutAnyOrigin],
    sol: MutPointer[UInt64, MutAnyOrigin],
    not_pd_acc: MutPointer[UInt32, MutAnyOrigin],
    direction: MutPointer[Float32, MutAnyOrigin],
):
    """`multi_walker_block_solve_kernel`'s statements for a system wider
    than threadgroup memory holds: one thread per leaf over its own slice
    of a global scratch (`sigma[leaf * k * k ...]`, `sol[leaf * k ...]`).
    Same chains in the same order, so the same bits."""
    var n = Int(n_leaves_in)
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if leaf >= n:
        return
    var cd = Int(cursor_dim_in)
    var k = Int(k_in)
    var layout = Int(hess_layout_in)
    var tri = Int(tri_in)
    var sg = sigma.unsafe_offset(leaf * k * k)
    var sv = sol.unsafe_offset(leaf * k)
    var total = SF64_ZERO
    for d in range(cd):
        var v = sf64_from_f32(der_stash.unsafe_load(leaf * cd + d))
        sv[unsafe_offset=d] = v
        total = sf64_add(total, v)
    if pinned != Int32(0):
        sv[unsafe_offset=cd] = sf64_neg(total)
    for r in range(k):
        for c in range(r + 1):
            var h = sf64_from_f32(
                _hess_cell(hess_stash, layout, n, tri, leaf, r, c)
            )
            if c == r:
                h = sf64_add(h, lambda_bits)
            sg[unsafe_offset=r * k + c] = h
    var info = 0
    var m = gauge_order(k, pinned != Int32(0), lambda_bits)
    if k == 1:
        sv[unsafe_offset=0] = sf64_div(sv[unsafe_offset=0], sg[unsafe_offset=0])
    else:
        for j in range(m):
            var s = sg[unsafe_offset=j * k + j]
            for kk in range(j):
                var ljk = sg[unsafe_offset=j * k + kk]
                s = sf64_fma(sf64_neg(ljk), ljk, s)
            if sf64_is_nan(s) or (not sf64_gt(s, SF64_ZERO)):
                info = j + 1
                break
            var ljj = sf64_sqrt(s)
            sg[unsafe_offset=j * k + j] = ljj
            for i in range(j + 1, m):
                var t = sg[unsafe_offset=i * k + j]
                for kk in range(j):
                    t = sf64_fma(sf64_neg(sg[unsafe_offset=i * k + kk]), sg[unsafe_offset=j * k + kk], t)
                sg[unsafe_offset=i * k + j] = sf64_div(t, ljj)
        if info == 0:
            # dpotrs on the one substitution cell, its integer-arithmetic form (lane w530-t6, audit w530-t6a: the instructions this kernel ran before)
            for i in range(m):
                var t = sv[unsafe_offset=i]
                for kk in range(i):
                    t = trsm_term_sf64(sg[unsafe_offset=i * k + kk], sv[unsafe_offset=kk], t)
                sv[unsafe_offset=i] = trsm_pivot_sf64(t, sg[unsafe_offset=i * k + i])
            for ii in range(m):
                var i = m - 1 - ii
                var t = sv[unsafe_offset=i]
                for kk in range(i + 1, m):
                    t = trsm_term_sf64(sg[unsafe_offset=kk * k + i], sv[unsafe_offset=kk], t)
                sv[unsafe_offset=i] = trsm_pivot_sf64(t, sg[unsafe_offset=i * k + i])
            if m < k:
                sv[unsafe_offset=m] = SF64_ZERO
    if info != 0:
        not_pd_acc.unsafe_store(leaf, not_pd_acc.unsafe_load(leaf) + 1)
    for i in range(k):
        direction.unsafe_store(leaf * k + i, sf64_to_f32(sv[unsafe_offset=i]))


def sum_u32_kernel(
    vals: MutPointer[UInt32, MutAnyOrigin],
    n_in: Int32,
    out_sum: MutPointer[UInt32, MutAnyOrigin],
):
    """ONE block of `WALK_FOLD_BLOCK`: the sum of `vals[0, n)` (DEVIATION
    74's per-leaf fallback counts over the walk) into `out_sum[0]`. Integer,
    so any order gives the same sum."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var acc = UInt32(0)
    var i = tid
    while i < n:
        acc += vals.unsafe_load(i)
        i += WALK_FOLD_BLOCK
    var red = stack_allocation[
        WALK_FOLD_BLOCK,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()
    red[unsafe_offset=tid] = acc
    barrier()
    var step = WALK_FOLD_BLOCK // 2
    while step > 0:
        if tid < step:
            red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + step]
        barrier()
        step //= 2
    if tid == 0:
        out_sum.unsafe_store(0, red[unsafe_offset=0])


struct MultiWalkBuffers(Movable):
    """The multi-dimensional device walk's state for up to `cap` leaves of
    up to `k_cap` components (`SingleBinDim()`), kept by the fit's
    estimation workspace like `WalkBuffers`."""

    var cap: Int
    var k_cap: Int
    var d_cur: DeviceBuffer[DType.float32]
    var d_next: DeviceBuffer[DType.float32]
    var d_dir: DeviceBuffer[DType.float32]
    #: the oracle's `CurrentPoint` (the cursor's gauge)
    var d_opt: DeviceBuffer[DType.float32]
    #: the weighted fit's per-leaf weight fold (`WeightsCpu`), stashed
    var d_w: DeviceBuffer[DType.float32]
    var d_vals: DeviceBuffer[DType.float32]
    var d_flag: DeviceBuffer[DType.uint32]
    var h_flag: HostBuffer[DType.uint32]
    #: the evaluation's reduced der planes (`leaf * cursor_dim + d`)
    var d_der: DeviceBuffer[DType.float32]
    #: the reduced Hessian (`enqueue_multi_dim_hessian`'s layouts)
    var d_hess: DeviceBuffer[DType.float32]
    #: the per-thread solve's global scratch (systems wider than
    #: threadgroup memory)
    var d_sigma: DeviceBuffer[DType.uint64]
    var d_sol: DeviceBuffer[DType.uint64]
    #: DEVIATION 74's per-leaf fallback counts over the walk, and their sum
    var d_not_pd: DeviceBuffer[DType.uint32]
    var d_count: DeviceBuffer[DType.uint32]
    var h_count: HostBuffer[DType.uint32]
    #: the walk's estimate in the cursor's gauge (`leaf * cursor_dim + d`)
    var d_res: DeviceBuffer[DType.float32]
    #: the queued line search's one (MULTI_WALK_QUEUED), else empty
    var queue: List[MultiWalkQueue]

    def __init__(out self, ctx: DeviceContext, cap: Int, k_cap: Int) raises:
        self.queue = List[MultiWalkQueue]()
        var n = cap if cap > 0 else 1
        var k = k_cap if k_cap > 0 else 1
        comptime if MULTI_WALK_QUEUED:
            self.queue.append(MultiWalkQueue(ctx, n, k))
        self.cap = n
        self.k_cap = k
        self.d_cur = ctx.enqueue_create_buffer[DType.float32](n * k)
        self.d_next = ctx.enqueue_create_buffer[DType.float32](n * k)
        self.d_dir = ctx.enqueue_create_buffer[DType.float32](n * k)
        self.d_opt = ctx.enqueue_create_buffer[DType.float32](n * k)
        self.d_w = ctx.enqueue_create_buffer[DType.float32](n)
        self.d_vals = ctx.enqueue_create_buffer[DType.float32](2)
        self.d_flag = ctx.enqueue_create_buffer[DType.uint32](1)
        self.h_flag = ctx.enqueue_create_host_buffer[DType.uint32](1)
        self.d_der = ctx.enqueue_create_buffer[DType.float32](n * k)
        self.d_hess = ctx.enqueue_create_buffer[DType.float32](
            n * ((k * (k + 1)) // 2)
        )
        # the per-thread solve's scratch only where the block solve cannot
        # hold the system
        var wide = not _solve_shared_fits(k)
        self.d_sigma = ctx.enqueue_create_buffer[DType.uint64](
            n * k * k if wide else 1
        )
        self.d_sol = ctx.enqueue_create_buffer[DType.uint64](
            n * k if wide else 1
        )
        self.d_not_pd = ctx.enqueue_create_buffer[DType.uint32](n)
        self.d_count = ctx.enqueue_create_buffer[DType.uint32](1)
        self.h_count = ctx.enqueue_create_host_buffer[DType.uint32](1)
        self.d_res = ctx.enqueue_create_buffer[DType.float32](n * k)

    def __init__(out self, *, handles_of: MultiWalkBuffers):
        """Handle copies (the same device memory)."""
        self.queue = handles_of.queue.copy()
        self.cap = handles_of.cap
        self.k_cap = handles_of.k_cap
        self.d_cur = handles_of.d_cur.copy()
        self.d_next = handles_of.d_next.copy()
        self.d_dir = handles_of.d_dir.copy()
        self.d_opt = handles_of.d_opt.copy()
        self.d_w = handles_of.d_w.copy()
        self.d_vals = handles_of.d_vals.copy()
        self.d_flag = handles_of.d_flag.copy()
        self.h_flag = handles_of.h_flag.copy()
        self.d_der = handles_of.d_der.copy()
        self.d_hess = handles_of.d_hess.copy()
        self.d_sigma = handles_of.d_sigma.copy()
        self.d_sol = handles_of.d_sol.copy()
        self.d_not_pd = handles_of.d_not_pd.copy()
        self.d_count = handles_of.d_count.copy()
        self.h_count = handles_of.h_count.copy()
        self.d_res = handles_of.d_res.copy()

    def handles(self) -> MultiWalkBuffers:
        return MultiWalkBuffers(handles_of=self)


def device_multi_walk_supported(
    oracle: BinOptimizedOracle, n_leaves: Int, w: MultiWalkBuffers
) -> Bool:
    """The configurations the multi-dimensional walk restates: the
    multiclass family under Newton or Gradient (AnyImprovement, the only
    backtracking the GPU fit passes), a Newton Hessian that is blocked at
    `SingleBinDim()` or OneVsAll's diagonal."""
    var obj = oracle.objective
    if (
        obj != OBJECTIVE_MULTICLASS
        and obj != OBJECTIVE_MULTICLASS_OVA
        and obj != OBJECTIVE_MULTIRMSE
    ):
        return False
    if (
        oracle.estimation_method != LEAF_ESTIMATION_NEWTON
        and oracle.estimation_method != LEAF_ESTIMATION_GRADIENT
    ):
        return False
    var k = oracle.single_bin_dim
    var cd = oracle.cursor_dim
    if oracle.estimation_method == LEAF_ESTIMATION_NEWTON:
        var hbs = oracle.hessian_block_size()
        if obj == OBJECTIVE_MULTICLASS_OVA:
            if hbs != 1 or k != cd:
                return False
        elif hbs != k:
            return False
    var pinned_ok = (k == cd + 1) if obj == OBJECTIVE_MULTICLASS else (k == cd)
    return (
        pinned_ok
        and cd >= 1
        and oracle.bin_count == n_leaves
        and n_leaves <= w.cap
        and k <= w.k_cap
    )


def _multi_move(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: MultiWalkBuffers,
    step: Float64,
    apply_move: Bool,
) raises:
    """`_move(cur, dir, step)`, `regularize`, and (when `apply_move`)
    `MoveTo`: the shift into `oracle.d_shift`, then the oracle's own cursor
    add. The point lands in `d_next`."""
    var n = oracle.bin_count
    ctx.enqueue_function[multi_walker_move_kernel](
        w.d_cur.unsafe_ptr(),
        w.d_dir.unsafe_ptr(),
        bitcast[DType.uint64](step),
        w.d_w.unsafe_ptr(),
        oracle.d_p_sz.unsafe_ptr(),
        Int32(1) if oracle.has_weights else Int32(0),
        bitcast[DType.uint64](oracle.min_leaf_weight),
        Int32(n),
        Int32(oracle.cursor_dim),
        Int32(oracle.single_bin_dim),
        Int32(1) if oracle.objective == OBJECTIVE_MULTICLASS else Int32(0),
        w.d_opt.unsafe_ptr(),
        oracle.d_shift.unsafe_ptr(),
        w.d_next.unsafe_ptr(),
        Int32(1) if apply_move else Int32(0),
        grid_dim=(_leaf_grid(n), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )
    if apply_move:
        oracle._launch_shift_abmv()


def _multi_eval_decide(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: MultiWalkBuffers,
    always_accept: Bool,
) raises:
    """The evaluation at the moved point (no host readback; the der planes
    stashed in `d_der`), the value fold and AnyImprovement's test."""
    oracle.enqueue_multi_dim_evaluation(w.d_der)
    ctx.enqueue_function[walker_fold_decide_kernel](
        oracle.d_fv.unsafe_ptr(),
        Int32(oracle.multi_value_blocks()),
        w.d_vals.unsafe_ptr(),
        w.d_flag.unsafe_ptr(),
        Int32(1) if always_accept else Int32(0),
        grid_dim=(1, 1, 1),
        block_dim=(WALK_FOLD_BLOCK, 1, 1),
    )


def _multi_accept(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: MultiWalkBuffers,
) raises:
    """An accepted evaluation (`descent_helpers.cpp:189-201`): `cur = next`,
    the second derivatives at it (the cursor sits there), the new
    direction."""
    enqueue_copy_values(ctx, w.d_next, oracle.bin_count * oracle.single_bin_dim, w.d_cur)
    _multi_direction(ctx, oracle, w)


def _multi_direction(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: MultiWalkBuffers,
) raises:
    """The second derivatives at the cursor's point and the direction from
    them and the evaluation's sums, into `w.d_dir`; the fallbacks are added
    to `w.d_not_pd`."""
    var n = oracle.bin_count
    var k = oracle.single_bin_dim
    var cd = oracle.cursor_dim
    var pinned = Int32(1) if oracle.objective == OBJECTIVE_MULTICLASS else Int32(0)
    var newton = oracle.estimation_method == LEAF_ESTIMATION_NEWTON
    var blocked = newton and oracle.hessian_block_size() > 1
    var layout = 0
    if newton:
        layout = oracle.enqueue_multi_dim_hessian(w.d_hess)
    if not blocked:
        ctx.enqueue_function[multi_walker_diag_direction_kernel](
            w.d_der.unsafe_ptr(),
            w.d_hess.unsafe_ptr(),
            w.d_w.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            Int32(1) if oracle.has_weights else Int32(0),
            bitcast[DType.uint64](oracle.lambda_reg),
            Int32(1) if newton else Int32(0),
            Int32(n),
            Int32(cd),
            Int32(k),
            pinned,
            w.d_dir.unsafe_ptr(),
            grid_dim=(_leaf_grid(n), 1, 1),
            block_dim=(WALK_BLOCK, 1, 1),
        )
        return
    var tri = (k * (k + 1)) // 2
    if _solve_shared_fits(k):
        ctx.enqueue_function[multi_walker_block_solve_kernel](
            w.d_der.unsafe_ptr(),
            w.d_hess.unsafe_ptr(),
            Int32(layout),
            Int32(tri),
            bitcast[DType.uint64](oracle.lambda_reg),
            Int32(n),
            Int32(cd),
            Int32(k),
            pinned,
            w.d_not_pd.unsafe_ptr(),
            w.d_dir.unsafe_ptr(),
            grid_dim=(n if n > 0 else 1, 1, 1),
            block_dim=(WALK_SOLVE_BLOCK, 1, 1),
        )
    else:
        ctx.enqueue_function[multi_walker_thread_solve_kernel](
            w.d_der.unsafe_ptr(),
            w.d_hess.unsafe_ptr(),
            Int32(layout),
            Int32(tri),
            bitcast[DType.uint64](oracle.lambda_reg),
            Int32(n),
            Int32(cd),
            Int32(k),
            pinned,
            w.d_sigma.unsafe_ptr(),
            w.d_sol.unsafe_ptr(),
            w.d_not_pd.unsafe_ptr(),
            w.d_dir.unsafe_ptr(),
            grid_dim=((n + 63) // 64 if n > 0 else 1, 1, 1),
            block_dim=(64, 1, 1),
        )


def _multi_project(
    ctx: DeviceContext,
    oracle: BinOptimizedOracle,
    mut w: MultiWalkBuffers,
    from_next: Bool,
) raises:
    var n = oracle.bin_count
    var src = w.d_next.unsafe_ptr() if from_next else w.d_cur.unsafe_ptr()
    ctx.enqueue_function[multi_walker_project_kernel](
        src,
        Int32(n),
        Int32(oracle.cursor_dim),
        Int32(oracle.single_bin_dim),
        Int32(1) if oracle.objective == OBJECTIVE_MULTICLASS else Int32(0),
        w.d_res.unsafe_ptr(),
        grid_dim=(_leaf_grid(n), 1, 1),
        block_dim=(WALK_BLOCK, 1, 1),
    )


struct MultiWalkQueue(Copyable, Movable):
    """What the queued line search holds beside `MultiWalkBuffers` (MULTI_WALK_QUEUED)."""
    #: an evaluation's direction and fallback counts until the commit
    var d_dir: DeviceBuffer[DType.float32]
    var d_not_pd: DeviceBuffer[DType.uint32]
    #: the step's bits, and whether an evaluation was accepted
    var d_ctl: DeviceBuffer[DType.uint64]
    var h_ctl: HostBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, n: Int, k: Int) raises:
        self.d_dir = ctx.enqueue_create_buffer[DType.float32](n * k)
        self.d_not_pd = ctx.enqueue_create_buffer[DType.uint32](n)
        self.d_ctl = ctx.enqueue_create_buffer[DType.uint64](2)
        self.h_ctl = ctx.enqueue_create_host_buffer[DType.uint64](2)


def _multi_walk_queued(
    ctx: DeviceContext, mut oracle: BinOptimizedOracle, mut w: MultiWalkBuffers, iterations: Int,
) raises:
    """`device_multi_walk_estimate`'s line search with its first `iterations` evaluations behind one wait: that many run whatever
    they decide, unless none of them is accepted, and then the host goes on one by one up to the 100th, as it does without this."""
    var n = oracle.bin_count
    var k = oracle.single_bin_dim
    var q = w.queue[0].copy()  # (handles)
    q.d_not_pd.enqueue_fill(UInt32(0))
    q.h_ctl.unsafe_ptr().unsafe_store(0, WALK_STEP_ONE)
    q.h_ctl.unsafe_ptr().unsafe_store(1, UInt64(0))
    ctx.enqueue_copy(dst_buf=q.d_ctl, src_buf=q.h_ctl)
    for _ in range(iterations):  # driver-loop: over the line search's evaluations (each a pass over the rows)
        ctx.enqueue_function[multi_walker_queued_move_kernel](
            w.d_cur.unsafe_ptr(),
            w.d_dir.unsafe_ptr(),
            q.d_ctl.unsafe_ptr(),
            w.d_w.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            Int32(1) if oracle.has_weights else Int32(0),
            bitcast[DType.uint64](oracle.min_leaf_weight),
            Int32(n),
            Int32(oracle.cursor_dim),
            Int32(k),
            Int32(1) if oracle.objective == OBJECTIVE_MULTICLASS else Int32(0),
            w.d_opt.unsafe_ptr(),
            oracle.d_shift.unsafe_ptr(),
            w.d_next.unsafe_ptr(),
            grid_dim=(_leaf_grid(n), 1, 1),
            block_dim=(WALK_BLOCK, 1, 1),
        )
        oracle._launch_shift_abmv()
        _multi_eval_decide(ctx, oracle, w, False)
        # the direction's launches write this evaluation's own buffers, and the commit takes them or not
        swap(w.d_dir, q.d_dir)
        swap(w.d_not_pd, q.d_not_pd)
        _multi_direction(ctx, oracle, w)
        swap(w.d_dir, q.d_dir)
        swap(w.d_not_pd, q.d_not_pd)
        ctx.enqueue_function[multi_walker_commit_kernel](
            w.d_flag.unsafe_ptr(),
            w.d_next.unsafe_ptr(),
            q.d_dir.unsafe_ptr(),
            q.d_not_pd.unsafe_ptr(),
            Int32(n),
            Int32(k),
            w.d_cur.unsafe_ptr(),
            w.d_dir.unsafe_ptr(),
            w.d_not_pd.unsafe_ptr(),
            q.d_ctl.unsafe_ptr(),
            grid_dim=(_leaf_grid(n), 1, 1),
            block_dim=(WALK_BLOCK, 1, 1),
        )
    ctx.enqueue_copy(dst_buf=q.h_ctl, src_buf=q.d_ctl)
    ctx.synchronize()
    if q.h_ctl.unsafe_ptr().unsafe_load(1) != UInt64(0):
        return
    var step = bitcast[DType.float64](q.h_ctl.unsafe_ptr().unsafe_load(0))
    for _ in range(iterations, 100):  # driver-loop: over the evaluations after `iterations` rejected ones
        _multi_move(ctx, oracle, w, step, True)
        _multi_eval_decide(ctx, oracle, w, False)
        ctx.enqueue_copy(dst_ptr=w.h_flag.unsafe_ptr(), src_buf=w.d_flag)
        ctx.synchronize()
        if w.h_flag.unsafe_ptr().unsafe_load(0) != UInt32(0):
            _multi_accept(ctx, oracle, w)
            return
        step /= 2


def device_multi_walk_estimate(
    ctx: DeviceContext,
    mut oracle: BinOptimizedOracle,
    mut w: MultiWalkBuffers,
    iterations: Int,
) raises:
    """`TNewtonLikeWalker::Estimate` (`descent_helpers.cpp:128-204`) with
    AnyImprovement over the multiclass family, on the device. The host runs
    only the loop counters and reads one word (the accept flag) per
    line-search evaluation. ENQUEUED at the end: the estimate is
    `w.d_res[leaf * cursor_dim + d]` (`MakeEstimationResult`, the cursor's
    gauge) and DEVIATION 74's fallback count lands in `w.h_count[0]`
    (`device_multi_walk_not_pd`) after the caller's drain. The weighted
    fit's weight fold must still be in `oracle.d_part_stats` (the oracle
    was just made; the deferred-weights oracle included)."""
    var n = oracle.bin_count
    w.d_cur.enqueue_fill(Float32(0.0))
    w.d_dir.enqueue_fill(Float32(0.0))
    w.d_opt.enqueue_fill(Float32(0.0))
    w.d_not_pd.enqueue_fill(UInt32(0))
    if oracle.has_weights:
        # `WeightsCpu`: the constructor's per-leaf weight fold, before the
        # evaluation below overwrites `d_part_stats`
        enqueue_copy_values(ctx, oracle.d_part_stats, n, w.d_w)
    # `MoveTo(startPoint)` at the zero point, the evaluation (always
    # taken), the second derivatives and the first direction (`:135-147`)
    _multi_move(ctx, oracle, w, Float64(0.0), True)
    _multi_eval_decide(ctx, oracle, w, True)
    _multi_accept(ctx, oracle, w)
    if iterations == 1:
        # `:151-156`: one full step, regularize, no re-evaluation
        _multi_move(ctx, oracle, w, Float64(1.0), False)
        _multi_project(ctx, oracle, w, True)
    elif MULTI_WALK_QUEUED:
        comptime if MULTI_WALK_QUEUED:
            _multi_walk_queued(ctx, oracle, w, iterations)
        _multi_project(ctx, oracle, w, False)
    else:
        var updated = False
        var iteration = 0
        while iteration < iterations:
            var step = Float64(1.0)
            var accepted = False
            while iteration < iterations or ((not updated) and iteration < 100):
                _multi_move(ctx, oracle, w, step, True)
                _multi_eval_decide(ctx, oracle, w, False)
                ctx.enqueue_copy(dst_ptr=w.h_flag.unsafe_ptr(), src_buf=w.d_flag)
                # the walk's control flow: one word
                ctx.synchronize()
                if w.h_flag.unsafe_ptr().unsafe_load(0) != UInt32(0):
                    _multi_accept(ctx, oracle, w)
                    iteration += 1
                    updated = True
                    accepted = True
                    break
                iteration += 1
                step /= 2
            if not accepted:
                break
        _multi_project(ctx, oracle, w, False)
    ctx.enqueue_function[sum_u32_kernel](  # small-launch(n: tree leaves): one 256-thread block strides the leaf counts and halves them, never rows
        w.d_not_pd.unsafe_ptr(),
        Int32(n),
        w.d_count.unsafe_ptr(),
        grid_dim=(1, 1, 1),
        block_dim=(WALK_FOLD_BLOCK, 1, 1),
    )
    ctx.enqueue_copy(dst_ptr=w.h_count.unsafe_ptr(), src_buf=w.d_count)


def device_multi_walk_not_pd(w: MultiWalkBuffers) -> Int:
    """DEVIATION 74's fallback count of the last walk (after a drain)."""
    return Int(w.h_count.unsafe_ptr().unsafe_load(0))
