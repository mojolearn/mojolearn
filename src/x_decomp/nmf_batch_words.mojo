# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The mini-batch NMF solver's words (lane w736, 2026-12-23; scikit-learn 1.9.1 sklearn/decomposition/_nmf.py
MiniBatchNMF): what a request asks for, its options, and the stopping rule as float32 cells that the host loop
(x_decomp/nmf_batch.mojo) and the device criterion kernels (x_decomp/nmf_batch_dev.mojo) both call, so every column
stops at the same mini-batch. A leaf: no solver import."""
from x_decomp.cells import add, div0, mul, sqrt0, sub

#: what a request asks for
comptime NMF_BATCH_FIT = 0  # W and H from their start, the passes over the mini-batches
comptime NMF_BATCH_FIRST = 1  # partial_fit's first call: H from its start, one step
comptime NMF_BATCH_NEXT = 2  # a later partial_fit: H and its two accumulators given, one step
comptime NMF_BATCH_SOLVE = 3  # transform: W for a fixed H

#: `W[W < eps] = 0` and `H[H < eps] = 0` with NumPy's float64 eps = 2^-52: a word is kept when it is above the float32
#: just below 2^-52 (OP_SELECT keeps x > s)
comptime NMF_BATCH_SMALL: Float64 = 2.220445916901415e-16


@fieldwise_init
struct NmfBatchArgs(Copyable, Movable):
    """The solver's scalars. `batch` is at most the rows of the fit; `rho` the weight the accumulators keep at each
    step (forget_factor ** (batch / rows)); `max_no_improvement` 0 for None; `fresh`: solve W anew at each step, by at
    most `fresh_iter` updates; `solve_iter` the bound of a solve over the whole of X (transform_max_iter)."""
    var beta: Float64
    var tol: Float64
    var alpha_w: Float64
    var alpha_h: Float64
    var l1_ratio: Float64
    var rho: Float64
    var max_iter: Int
    var batch: Int
    var max_no_improvement: Int
    var fresh: Bool
    var fresh_iter: Int
    var solve_iter: Int


@fieldwise_init
struct NmfBatchTrack(ImplicitlyCopyable, Movable):
    """The stopping rule's state after a step: the exponentially weighted mean cost, the lowest it has been, the
    steps since it last fell, whether there is one yet (0 / 1), and whether to stop here (0 / 1)."""
    var mean_cost: Float32
    var lowest: Float32
    var stale: Float32
    var seen: Float32
    var stop: Float32


@always_inline
def nmf_batch_moved_f32(moved: Float32, size: Float32, tol: Float32) -> Bool:
    """`norm(new - old) / norm(new) <= tol` (tol > 0) from the two sums of squares; a zero new factor (NumPy's 0 / 0)
    never holds."""
    if not (tol > Float32(0)) or not (size > Float32(0)):
        return False
    return div0(sqrt0(moved), sqrt0(size)) <= tol


@always_inline
def nmf_batch_track_f32(
    t: NmfBatchTrack, cost: Float32, moved: Float32, size: Float32, share: Float32, tol: Float32, limit: Int32
) -> NmfBatchTrack:
    """`_minibatch_convergence` from the second step on: `cost` the mini-batch's mean cost, `share` its weight
    min(rows / (n_samples + 1), 1), `moved` / `size` the sums of squares of H's change and of H, `limit`
    max_no_improvement (0: None)."""
    var mean_cost = cost
    if t.seen != Float32(0):
        mean_cost = add(mul(t.mean_cost, sub(Float32(1), share)), mul(cost, share))
    if nmf_batch_moved_f32(moved, size, tol):
        return NmfBatchTrack(mean_cost, t.lowest, t.stale, Float32(1), Float32(1))
    var lowest = t.lowest
    var stale = add(t.stale, Float32(1))
    if t.seen == Float32(0) or mean_cost < t.lowest:
        lowest = mean_cost
        stale = Float32(0)
    var stop = Float32(0)
    if limit > Int32(0) and stale >= Float32(limit):
        stop = Float32(1)
    return NmfBatchTrack(mean_cost, lowest, stale, Float32(1), stop)
