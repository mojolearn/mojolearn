# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The four kernels behind `ELeavesEstimation::Exact` on their GPU.

Reference: `catboost/cuda/methods/kernel/exact_estimation.cu` (CatBoost
`54a8143a`).

WHAT EXACT IS. For MAE, MAPE and Quantile the second derivative is
identically zero, so a Newton step is meaningless and even the Gradient
step is only a weight-normalized average. Their answer is to solve the leaf
EXACTLY: the value that minimises a weighted absolute deviation over a leaf
is the weighted alpha-quantile of that leaf's residuals, and these four
kernels compute it.

The pipeline, from `ComputeWeightedQuantile`
(`leaves_estimation_helper.h:64-146`), which
`gbdt/methods/leaves_estimation/leaves_estimation_helper.mojo` drives:

    residual[i] = target[i] - cursor[i]     ComputeExactValue
                                            (`permutation_der_calcer.h:98`)
    sort residuals within each leaf         SegmentedRadixSort (:110)
    flags[segment start] = 1                MakeEndOfBinsFlags (:117)
    prefix sum of weights within leaf       SegmentedScanVector (:121)
    needWeights[leaf] = alpha * sum w       ComputeNeedWeights (:129)
    binary search for the crossing point    CalculateQuantileWithBinarySearch
                                            (:139)

MAPE differs in ONE step: its weights are divided by `max(1, |target|)`
first (`ComputeWeightsWithTargets`, `leaves_estimation_helper.h:169-170`),
which is exactly the `1 / max(1, |target|)` factor in `TMAPETarget::Der`.

## Two places their own file is approximate, both kept

Their binary search runs a FIXED SIXTEEN iterations
(`leaves_estimation_helper.h:69`, used at `:143`) rather than to
convergence, and their sort keeps only bits [10, 32) of the key. Neither is
an error to fix: the estimator is called "Exact" against Newton and
Gradient, not against infinite precision.

================= DEVIATION BLOCK =================
DEVIATION 66: `ComputeNeedWeightsImpl`'s EARLY RETURN IS MOVED BELOW ITS
BARRIER. Theirs is (`exact_estimation.cu:51-73`):

    const ui32 begin = beginOffsets[blockIdx.x] + threadIdx.x;
    const ui32 end   = endOffsets[blockIdx.x];
    __shared__ float localBuffer[BLOCK_SIZE];
    localBuffer[threadIdx.x] = 0;
    if (begin >= end) { return; }            // <-- BEFORE the barrier
    ...
    __syncthreads();
    float blocksSum = FastInBlockReduce<float>(...);

A leaf with fewer rows than the block width makes `begin >= end` true for
some threads and false for others, so the threads that stay reach
`__syncthreads()` with part of the block already retired. CUDA calls that
undefined and NVIDIA's hardware happens to survive it; Metal does not
promise to, and a barrier some threads never reach is the one Metal
failure mode that hangs rather than returning a wrong number.

Ours keeps every thread alive to the barrier and lets the out-of-range
ones contribute a zero, which is the shape `pointwise_target_kernel`
already uses for its own tail (`pointwise_targets.cu:255-257`, their own
idiom in their own file). THE SUM IS UNCHANGED: the threads that returned
early in theirs had nothing to add.

DEVIATION 67: `ComputeWeightedQuantileWithBinarySearchImpl` IS BOUNDED BY
THE BIN COUNT, not by the object count. Theirs guards with

    const ui32 i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= objectsCount) { return; }

and then indexes `beginOffsets[i]`, `endOffsets[i]`, `point[i]` -- all of
which are per-BIN. It is launched at `CeilDivide(binCount, 256)` blocks
(`:148`) and passed `Targets.Size()` as `objectsCount` (`exact_estimation.h
:113`), so with `binCount` far below `objectsCount` the guard never fires
and threads in the last block read `beginOffsets` past `binCount + 1` and
write `point` past `binCount`. On a 64-leaf tree that is 192 slots of
overrun into whatever follows. It cannot be copied: `point` here is the
leaf-value buffer and the overrun would be into live data.
===================================================
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives.block import sum as block_sum

from gbdt.metrics.percentile_body import (
    PERCENTILE_NEED_HAIR, percentile_between, percentile_linear_rank, percentile_lower_rank,
)
from gbdt.targets.kernel.pointwise_targets import pinned_block_sum

# ============================ DEVIATION 256 ============================
# IDENTITY_PATHS row 9's open list names the ESTIMATOR DERIVATIONS, and
# this file computes the Exact estimator's -- the residual, the MAPE
# weight quotient and the need-weight sum. AUDITED FOR DEVICE exp/log
# (row 12) as well; there are NONE in this file, so the closure here is
# row 10's flush on the derived seams plus the row 8 fold the
# need-weights reduce already routes through `pinned_block_sum`. The
# binary search and the flag kernel are selection and integer work and
# carry justified-unpinned notes at their sites. Every `ftz` below is a
# comptime no-op under FAST.
# =======================================================================
from checks.numerics import ftz
from max.gpu import block_dim, block_idx, thread_idx

#: `const ui32 blockSize = 1024` (`exact_estimation.cu:107`): the LOGICAL
#: lane count of the need-weights sum -- the row stride and the width of the
#: halving tree. The host oracle (`gbdt_oracle_losses.GBDT_NEED_WEIGHTS_BLOCK`)
#: restates it.
comptime NEED_WEIGHTS_BLOCK = 1024

#: DEVIATION 6140 (2026-09-28): the PHYSICAL block of
#: `compute_need_weights_kernel` is half the logical one; each thread runs
#: logical lanes `tid` and `tid + 512`. At 1024 physical threads the kernel
#: wrote nothing on the M2 Pro (every MAE / Quantile / MAPE lane DISAGREED
#: there and only there, steward 1790571659830; M3, M4 and the MI300X
#: AGREE): the IDENTICAL fold holds 64 + 16 floats per thread in registers,
#: and a Metal pipeline's `maxTotalThreadsPerThreadgroup` falls with
#: register use on a part without Dynamic Caching, so a 1024-thread
#: dispatch is dropped with no error (the same fault as the hist_2 block,
#: `kernel_matrix.APPLE_HIST2_SHARED_I32_BLOCK_CAP`). NO BIT MOVES under
#: IDENTICAL: the 1024-wide halving tree's first step is exactly
#: `red[t] + red[t + 512]`, which each thread now adds in a register, and
#: the rest of the tree is the 512-wide halving tree. Under FAST the library
#: `block.sum` runs at 512 over the same pairs (a different fold, FAST is
#: not identity-bound).
comptime NEED_WEIGHTS_THREADS = NEED_WEIGHTS_BLOCK // 2

#: `const ui32 blockSize = 512` (`:127`)
comptime WEIGHTS_WITH_TARGETS_BLOCK = 512

#: `const ui32 blockSize = 256` (`:146`)
comptime QUANTILE_SEARCH_BLOCK = 256

#: `binarySearchIterations = 16` (`leaves_estimation_helper.h:69`)
comptime BINARY_SEARCH_ITERATIONS = 16


def compute_exact_value_kernel(
    targets: MutPointer[Float32, MutAnyOrigin],
    approx: MutPointer[Float32, MutAnyOrigin],
    weights: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
    has_weights: Int32,
    out_values: MutPointer[Float32, MutAnyOrigin],
    out_weights: MutPointer[Float32, MutAnyOrigin],
):
    """`TPermutationDerCalcer::ComputeExactValue`
    (`targets/permutation_der_calcer.h:98-113`).

    Theirs is five vector ops -- fill, add, fill, subtract, add, fill,
    add -- on whole buffers, which is `value = target - approx` and
    `weights = weights` written the long way because their `TCudaBuffer`
    has no fused form. One kernel here, same two results.

    THE RESIDUAL IS WHAT GETS QUANTILED, not the target: the walker's
    `MoveTo` then SHIFTS the cursor by the value this produces, so the
    leaf value is the quantile of what is left to explain.
    """
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(size_in):
        return
    # DEVIATION 256 / row 10: `target - approx` IS the Exact estimator's
    # derivation, a cancelling subtraction whose result seeds the
    # segmented sort's ORDER -- a denormal residual that Metal flushes
    # and CUDA keeps would sort to a different rank and move the
    # quantile. Flushed at the seam store.
    out_values.unsafe_store(
        i, ftz(targets.unsafe_load(i) - approx.unsafe_load(i))
    )
    # justified unpinned -- a load or the literal 1.0, copied exactly.
    var w = Float32(1.0)
    if has_weights != Int32(0):
        w = weights.unsafe_load(i)
    out_weights.unsafe_store(i, w)


def compute_weights_with_targets_kernel(
    targets: MutPointer[Float32, MutAnyOrigin],
    weights: MutPointer[Float32, MutAnyOrigin],
    weights_with_targets: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
):
    """`ComputeWeightsWithTargetsImpl` (`exact_estimation.cu:76-87`).

        const float delta = max(1.0f, abs(targets[i]));
        weightsWithTargets[i] = weights[i] / delta;

    The MAPE arm only (`leaves_estimation_helper.h:167-179`). `delta` is
    the same `max(1, |target|)` denominator `TMAPETarget::Der` divides by
    (`pointwise_targets.cu:151-154`), so the quantile it solves is the one
    that minimises MAPE rather than MAE.
    """
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(size_in):
        return
    var delta = max(Float32(1.0), abs(targets.unsafe_load(i)))
    # DEVIATION 256 / row 10: the quotient of a small weight by a large
    # |target| can land denormal, and this store feeds the segmented
    # prefix sum the quantile search reads. Flushed at the seam store;
    # `delta` itself is a max over exact values and needs no flush.
    weights_with_targets.unsafe_store(
        i, ftz(weights.unsafe_load(i) / delta)
    )


def make_end_of_bins_flags_kernel(
    seg_offsets: MutPointer[UInt32, MutAnyOrigin],
    seg_sizes: MutPointer[UInt32, MutAnyOrigin],
    flags: MutPointer[UInt32, MutAnyOrigin],
    flag_bit_in: UInt32,
):
    """`MakeEndOfBinsFlagsImpl` (`exact_estimation.cu:89-99`).

        const ui32 begin = beginOffsets[blockIdx.x];
        if (begin == end) return;
        flags[begin] = 1;

    One flag per segment START, which is what the segmented scan below
    resets its carry on. Theirs launches 128 threads per block and lets
    all of them write the same word; the race is benign because the value
    is a constant, and it is left alone here for the same reason -- except
    that this implementation's segmented scan reads a BIT rather than a whole word
    (`segmented_scan.mojo`'s `flag_mask`), so the constant is
    `flag_bit_in` and not a literal 1.

    Their `beginOffsets`/`endOffsets` pair is a single offsets array read
    at `i` and `i + 1`; ours is the offset/size pair the searcher already
    exports, because the final partitions sit in memory in BIT-REVERSED
    leaf order and a prefix sum of the sizes is the wrong segmentation
    (`doc_parallel_boosting.mojo` records that trap at its export).
    """
    # DEVIATION 256, justified UNPINNED: integer flag writes only, no
    # float arithmetic anywhere in this kernel.
    var seg = Int(block_idx.x)
    if Int(seg_sizes.unsafe_load(seg)) == 0:
        return
    if thread_idx.x != 0:
        return
    var begin = Int(seg_offsets.unsafe_load(seg))
    flags.unsafe_store(
        begin, flags.unsafe_load(begin) | flag_bit_in
    )


def compute_need_weights_kernel(
    weights: MutPointer[Float32, MutAnyOrigin],
    seg_offsets: MutPointer[UInt32, MutAnyOrigin],
    seg_sizes: MutPointer[UInt32, MutAnyOrigin],
    need_weights: MutPointer[Float32, MutAnyOrigin],
    alpha: Float32,
):
    """`ComputeNeedWeightsImpl<BLOCK_SIZE>` (`exact_estimation.cu:44-73`).

    One block per leaf; the block strides its leaf's rows, sums the
    weights, reduces, and thread 0 writes `alpha * total`. That number is
    the weight mass the quantile has to reach.

    An EMPTY leaf writes nothing, exactly as theirs does not -- the caller
    zero-fills `need_weights` first (`leaves_estimation_helper.h:125-127`),
    so an empty leaf keeps a zero and the binary search's own
    `left > right` arm gives it a leaf value of zero.

    See DEVIATION 66 in the module docstring for the one restructuring:
    every thread reaches the reduce.
    """
    var seg = Int(block_idx.x)
    var base = Int(seg_offsets.unsafe_load(seg))
    var size = Int(seg_sizes.unsafe_load(seg))
    var tid = Int(thread_idx.x)

    # `for (idx = begin; idx < end; idx += BLOCK_SIZE) totalSum += w[idx]`
    # DEVIATION 256 / row 10 on the accumulation: weights carry no sign
    # guarantee at this type, so the chain is flushed per step like
    # `compute_target_variance_kernel`'s. Comptime no-ops under FAST.
    # DEVIATION 6140: logical lanes `tid` and `tid + NEED_WEIGHTS_THREADS`.
    var lo_sum = Float32(0.0)
    var idx = tid
    while idx < size:
        lo_sum = ftz(lo_sum + weights.unsafe_load(base + idx))
        idx += NEED_WEIGHTS_BLOCK
    var hi_sum = Float32(0.0)
    idx = tid + NEED_WEIGHTS_THREADS
    while idx < size:
        hi_sum = ftz(hi_sum + weights.unsafe_load(base + idx))
        idx += NEED_WEIGHTS_BLOCK

    # IDENTITY_PATHS row 8's last site (E1 2026-08-22: gbdt_logloss's
    # first divergent stage is leaves.estimated, this path). The 1024-wide
    # tree's first step, `red[t] + red[t + 512]`, then the 512-wide tree.
    var blocks_sum = pinned_block_sum[NEED_WEIGHTS_THREADS](lo_sum + hi_sum)
    if tid == 0 and size > 0:
        # DEVIATION 256 / row 10: kernel-to-kernel seam (the quantile
        # search compares against it), flushed at the store.
        need_weights.unsafe_store(seg, ftz(blocks_sum * alpha))


def compute_weighted_quantile_kernel(
    targets: MutPointer[Float32, MutAnyOrigin],
    weights_prefix_sum: MutPointer[Float32, MutAnyOrigin],
    need_weights: MutPointer[Float32, MutAnyOrigin],
    seg_offsets: MutPointer[UInt32, MutAnyOrigin],
    seg_sizes: MutPointer[UInt32, MutAnyOrigin],
    bin_count_in: Int32,
    point: MutPointer[Float32, MutAnyOrigin],
    binary_search_iterations_in: Int32,
):
    """`ComputeWeightedQuantileWithBinarySearchImpl<BLOCK_SIZE>`
    (`exact_estimation.cu:10-42`), one thread per LEAF.

    Their loop, term for term (`:31-39`):

        left  = beginOffsets[i]
        right = endOffsets[i] == 0 ? 0 : endOffsets[i] - 1
        if (left > right) { point[i] = 0; return; }
        for (index = 0; index < binarySearchIterations; ++index) {
            middle = left + (right - left) / 2;
            if (weightsPrefixSum[middle] < needWeights[i] - eps) left = middle;
            else right = middle;
        }
        point[i] = targets[right];

    Note what the loop does NOT do: it never terminates early, and `left`
    is set to `middle` rather than `middle + 1`, so the interval can stop
    shrinking before the sixteen iterations are up. Both are theirs and
    both are copied -- the second is why sixteen iterations resolve a leaf
    of up to 65,536 rows exactly and a wider one only approximately.

    `eps` is `std::numeric_limits<float>::epsilon()` (`:33`).

    See DEVIATION 67 in the module docstring for the bound: `bin_count`,
    not their object count.
    """
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(bin_count_in):
        return

    var base = Int(seg_offsets.unsafe_load(i))
    var size = Int(seg_sizes.unsafe_load(i))
    if size <= 0:
        point.unsafe_store(i, Float32(0.0))
        return

    var left = base
    var right = base + size - 1

    # DEVIATION 256, justified UNPINNED: the loop below is SELECTION --
    # integer interval halving plus one compare whose float side,
    # `need - eps`, is a single correctly-rounded subtraction of values
    # both produced through flushed seams, so its bits are already one
    # answer on every backend.
    var eps = Float32(1.1920929e-07)  # FLT_EPSILON
    var need = need_weights.unsafe_load(i)
    for _ in range(Int(binary_search_iterations_in)):
        var middle = left + (right - left) // 2
        if weights_prefix_sum.unsafe_load(middle) < need - eps:
            left = middle
        else:
            right = middle

    point.unsafe_store(i, targets.unsafe_load(right))


def percentile_point_kernel[linear: Bool](
    ordered: MutPointer[Float32, MutAnyOrigin],
    seg_offsets: MutPointer[UInt32, MutAnyOrigin],
    seg_sizes: MutPointer[UInt32, MutAnyOrigin],
    bin_count_in: Int32,
    point: MutPointer[Float32, MutAnyOrigin],
    level: Float32,
):
    """(audit w1049a) A scikit-learn class's leaf of unit weights (gbdt/metrics/percentile_body.mojo): the linear or the
    lower percentile of the leaf's residuals, `ordered` holding each leaf's in increasing order. One thread a leaf, one
    or two loads. An empty leaf is 0."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(bin_count_in):
        return
    var base = Int(seg_offsets.unsafe_load(i))
    var size = Int(seg_sizes.unsafe_load(i))
    if size <= 0:
        point.unsafe_store(i, Float32(0.0))
        return
    comptime if linear:
        var part = UInt64(0)
        var rank = percentile_linear_rank(level, size, part)
        point.unsafe_store(i, percentile_between(
            ordered.unsafe_load(base + rank), ordered.unsafe_load(base + min(rank + 1, size - 1)), part,
        ))
    else:
        point.unsafe_store(i, ordered.unsafe_load(base + percentile_lower_rank(level, size)))


def percentile_weighted_point_kernel(
    ordered: MutPointer[Float32, MutAnyOrigin],
    weights_prefix_sum: MutPointer[Float32, MutAnyOrigin],
    need_weights: MutPointer[Float32, MutAnyOrigin],
    seg_offsets: MutPointer[UInt32, MutAnyOrigin],
    seg_sizes: MutPointer[UInt32, MutAnyOrigin],
    bin_count_in: Int32,
    point: MutPointer[Float32, MutAnyOrigin],
):
    """(audit w1049a) A scikit-learn class's weighted leaf: the first of its ordered residuals whose running weight
    reaches the leaf's need, less the hair (gbdt/metrics/percentile_body.mojo). The search ends when its interval does,
    whatever the leaf's size (`compute_weighted_quantile_kernel` stops after sixteen halvings). One thread a leaf."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(bin_count_in):
        return
    var base = Int(seg_offsets.unsafe_load(i))
    var size = Int(seg_sizes.unsafe_load(i))
    if size <= 0:
        point.unsafe_store(i, Float32(0.0))
        return
    var need = need_weights.unsafe_load(i) * PERCENTILE_NEED_HAIR
    var left = base
    var right = base + size - 1
    while left < right:
        var middle = left + (right - left) // 2
        if weights_prefix_sum.unsafe_load(middle) < need:
            left = middle + 1
        else:
            right = middle
    point.unsafe_store(i, ordered.unsafe_load(right))
