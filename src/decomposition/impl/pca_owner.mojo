# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`PCA.fit` for the exact solvers as ONE native operation on the GPU binding
(lane activate-pca-owner, 2026-10-21): the fit, the MLE rank and the rank
selection that `decomposition.PCA.fit` used to sequence from Python as three
native calls (`pca_fit` / `pca_fit_full`, `x_decomp_dev_pca_mle_rank` and
`pca_rank_finish`) run here, in the same order, on the same kernels.

SAME BITS AS THE SEQUENCE IT REPLACES. The fit is `pca_fit_host` /
`pca_fit_full_host` unchanged. The MLE rank runs the six launches of
`x_decomp/select_dev.mojo::dev_pca_mle_rank_run` on this binding's context
with the same grid shapes; its input is the exact binary64 widening of the
float32 spectrum (`sf64_from_f32`, the words `array('d')` held), done on the
device instead of in Python. The rank and the dropped tail's noise variance
are `pca_rank_finish`, which the Python form called.

`pca_randomized_owned` is `svd_solver='randomized'`: the decomp lane's
randomized driver (x_decomp/pca_randomized.mojo) on its resident matrices.

With an output address, the same call projects X onto the kept components
(`fit_transform`): `pca_transform_host`, or `pca_whiten_transform_host` with
its device refusals, exactly what `transform` runs, on the fitted arrays.

The caller allocates the five outputs (and the projection) at the fitted
component count; the kept components are their prefix (C order), so the
Python layer only trims.
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast
from max.gpu.host import DeviceContext, DeviceBuffer

from core.fold_x_device import fold_x_emit
from core.soft_f64 import sf64_from_f32
from decomposition.estimator import (
    pca_fit_full_host,
    pca_fit_host,
    pca_transform_host,
    pca_whiten_transform_host,
    pca_whiten_transform_x,
)
from x_decomp.pca import pca_transform
# split-stack-linalg (2026-12-08): the pool's reader is the leaf x_decomp/pool_slot.mojo (one locked lookup per
# projection), the randomized fit the linalg stack's coarse entry (a whole fit, once per fit)
from x_decomp.pool_slot import pool_buffer
from x_decomp.svd_full import pca_full_validate
from decomposition.impl.pca_rank import pca_rank_finish
from x_decomp.cells import F32Ptr
from x_decomp.seam_linalg import seam_pca_randomized_fit_device
from x_decomp.pca_mle import (
    MLE_P,
    mle_base_kernel,
    mle_cand_kernel,
    mle_ll_kernel,
    mle_part_kernel,
    mle_pick_kernel,
    mle_prep_kernel,
    mle_scratch_words,
)

#: how `n_components` picks the kept count after the fit
comptime PCA_KEEP_COUNT = 0  # an int (or None): every fitted component
comptime PCA_KEEP_FRACTION = 1  # a float in (0, 1): the explained-variance fraction
comptime PCA_KEEP_MLE = 2  # "mle": Minka's MLE of the rank

#: x_decomp/device.mojo TPB and `_blocks`: the MLE launches keep their grids
comptime _MLE_TPB = 128


def _mle_blocks(count: Int) -> Int:
    return (count + _MLE_TPB - 1) // _MLE_TPB if count > 0 else 1


def _f32_at(addr: Int) -> F32Ptr:
    return F32Ptr(unsafe_from_address=addr)


def pca_mle_widen_kernel(ev: F32Ptr, d: Int32, sp: F32Ptr):
    """sp[2k], sp[2k + 1] = the binary64 words (low first) of ev[k] widened
    exactly: the bytes `array('d', spectrum)` held."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k < Int(d):
        var v = sf64_from_f32(ev.unsafe_load(k))
        sp.unsafe_store(2 * k, bitcast[DType.float32](UInt32(v & UInt64(0xFFFFFFFF))))
        sp.unsafe_store(2 * k + 1, bitcast[DType.float32](UInt32(v >> UInt64(32))))


def pca_mle_rank_device(
    ctx: DeviceContext, ev: MutPointer[Float32, MutUntrackedOrigin], d: Int, n: Int
) raises -> Int:
    """Minka's MLE rank of the d-value spectrum at host `ev` (n samples):
    `dev_pca_mle_rank_run`'s phases on `ctx`; 0 below two values."""
    if d < 2:
        return 0
    var spec = ctx.enqueue_create_buffer[DType.float32](d)
    var wide = ctx.enqueue_create_buffer[DType.float32](2 * d)
    var scratch = ctx.enqueue_create_buffer[DType.float32](mle_scratch_words(d))
    var rank = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_buf=spec, src_ptr=ev)
    var pe = _f32_at(Int(spec.unsafe_ptr()))
    var psp = _f32_at(Int(wide.unsafe_ptr()))
    var ps = _f32_at(Int(scratch.unsafe_ptr()))
    var pd = _f32_at(Int(rank.unsafe_ptr()))
    var d32 = Int32(d)
    var n32 = Int32(n)
    ctx.enqueue_function[pca_mle_widen_kernel](pe, d32, psp, grid_dim=_mle_blocks(d), block_dim=_MLE_TPB)
    ctx.enqueue_function[mle_prep_kernel](psp, d32, ps, grid_dim=_mle_blocks(d), block_dim=_MLE_TPB)
    ctx.enqueue_function[mle_base_kernel](psp, d32, n32, ps, grid_dim=_mle_blocks(d - 1), block_dim=_MLE_TPB)
    ctx.enqueue_function[mle_part_kernel](
        psp, d32, n32, ps, grid_dim=_mle_blocks((d - 1) * MLE_P), block_dim=_MLE_TPB
    )
    ctx.enqueue_function[mle_ll_kernel](psp, d32, n32, ps, grid_dim=_mle_blocks(d), block_dim=_MLE_TPB)
    ctx.enqueue_function[mle_cand_kernel](d32, ps, grid_dim=_mle_blocks(MLE_P), block_dim=_MLE_TPB)
    ctx.enqueue_function[mle_pick_kernel](d32, ps, pd, grid_dim=1, block_dim=1)
    var host = ctx.enqueue_create_host_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=rank)
    ctx.synchronize()
    var picked = Int(host.unsafe_ptr().unsafe_load(0))
    _ = spec^
    _ = wide^
    _ = scratch^
    _ = rank^
    return picked


def pca_project_owned(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    whiten: Bool,
) raises:
    """`transform(X)` of the model just fitted on X: the unwhitened
    projection, or the whitened one scaled by the fit's own row count with
    the whitened binding's dimension and device refusals. Nothing to write
    when no component is kept."""
    if whiten:
        # `_pca_whiten_apply`'s dimension refusals, in its words
        if n_rows < 1 or n_features < 1 or n_components < 1 or n_components > n_features or n_rows < 2:
            raise Error("PCA whitening requires positive rows/features/components and fit_rows>=2")
        if n_rows > 2147483647 or n_features > 2147483647 or n_components > 2147483647:
            raise Error("PCA whitening dimensions exceed Int32")
        if n_rows > 2147483647 // n_features or n_components > 2147483647 // n_features:
            raise Error("PCA whitening matrix cell count exceeds Int32")
        pca_whiten_transform_host(
            ctx, x_ptr, mean_ptr, components_ptr, singular_ptr, out_ptr,
            n_rows, n_features, n_components, n_rows, device_checks=True,
        )
    elif n_components > 0:
        # fit_transform: X was admitted (and tested finite) by the fit.
        _ = pca_transform_host(ctx, x_ptr, mean_ptr, components_ptr, out_ptr, n_rows, n_features, n_components)
    ctx.synchronize()


def pca_project_x(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    whiten: Bool,
) raises:
    """`pca_project_owned` over X already on the device (`x` on `ctx`, n_rows x n_features words; lane
    vdf-scope-neural4 wrote it in decomposition/pca_fold.mojo for the exact fold fit, lane vdf-scope-neural6
    moved it here for the randomized fit over a resident pool id as well): the whitened projection (scaled by
    the fit's own row count, with its dimension refusals in its words) or the unwhitened one; nothing to write
    when no component is kept. The fit tested X finite. The same kernels on the same words as the host-address
    projection: no bit change."""
    if whiten:
        if n_rows < 1 or n_features < 1 or n_components < 1 or n_components > n_features or n_rows < 2:
            raise Error("PCA whitening requires positive rows/features/components and fit_rows>=2")
        if n_rows > 2147483647 or n_features > 2147483647 or n_components > 2147483647:
            raise Error("PCA whitening dimensions exceed Int32")
        if n_rows > 2147483647 // n_features or n_components > 2147483647 // n_features:
            raise Error("PCA whitening matrix cell count exceeds Int32")
        pca_whiten_transform_x(ctx, x, mean_ptr, components_ptr, singular_ptr, out_ptr,
            n_rows, n_features, n_components, n_rows, device_checks=True)
    elif n_components > 0:
        var mu = ctx.enqueue_create_buffer[DType.float32](n_features)
        var components = ctx.enqueue_create_buffer[DType.float32](n_components * n_features)
        var out = ctx.enqueue_create_buffer[DType.float32](n_rows * n_components)
        ctx.enqueue_copy(dst_buf=mu, src_ptr=mean_ptr)
        ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
        pca_transform(ctx, x, mu, components, out, n_rows, n_features, n_components)
        fold_x_emit(ctx, out, Int(out_ptr), n_rows * n_components)  # (lane w1042: to the host, or into a slot; waits)
        _ = mu^
        _ = components^
        _ = out^


def pca_project_pool(
    ctx: DeviceContext,
    x_dev: Int,
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    whiten: Bool,
) raises:
    """THE CONTEXT DIFFERENCE (lane vdf-scope-neural6): the randomized driver read X from x_decomp pool id
    `x_dev` on the pool's context (x_decomp/device.mojo `xd_ctx`); the projection runs on this binding's `ctx`.
    One device-to-device copy of the pool's n_rows x n_features words into a `ctx` buffer (enqueued on `ctx`, as
    core/fold_x_device.mojo `fold_x_fill` copies a store slot across contexts; the store's take synchronized the
    pool's context before the member got the id, and the driver only read it), then `pca_project_x` on it. The
    rows never visit the host; the same words in the same order as the host upload: no bit change."""
    var words = n_rows * n_features
    var src = pool_buffer(x_dev, words)
    var x = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_copy(dst_buf=x, src_buf=src.create_sub_buffer[DType.float32](0, words))
    pca_project_x(ctx, x, mean_ptr, components_ptr, singular_ptr, out_ptr, n_rows, n_features, n_components, whiten)
    # No component kept writes nothing: the copy above still completes before the pool id is freed.
    ctx.synchronize()
    _ = x^
    _ = src^  # the pool buffer stays referenced past the queued copy


def pca_keep_finish(
    ctx: DeviceContext,
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_components: Int,
    keep_mode: Int,
    frac: Float64,
    mut noise: Float64,
) raises -> Int:
    """The kept count after an exact fit wrote its five arrays (for a float
    or "mle" `n_components`, with `noise` the dropped tail's variance); the
    fitted count otherwise. Shared by `pca_fit_owned` and the device fold
    fit (decomposition/pca_fold.mojo, lane a8d)."""
    if keep_mode != PCA_KEEP_COUNT and keep_mode != PCA_KEEP_FRACTION and keep_mode != PCA_KEEP_MLE:
        raise Error("pca_fit_owned: unknown n_components mode")
    var keep = n_components
    if keep_mode != PCA_KEEP_COUNT:
        var keep_in = -1
        if keep_mode == PCA_KEEP_MLE:
            keep_in = pca_mle_rank_device(ctx, explained_ptr, n_components, n_rows)
        noise = 0.0
        keep = 0
        if n_components > 0:
            keep = pca_rank_finish(ratio_ptr, explained_ptr, n_components, keep_in, frac, noise)
    return keep


def pca_fit_owned(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    dense: Bool,
    keep_mode: Int,
    frac: Float64,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    project: Bool,
    whiten: Bool,
    finite_word: Int = 0,
) raises -> Tuple[Int, Float64]:
    """The whole exact fit: the five arrays written at `n_components`, then
    (for a float or "mle" `n_components`) the kept count and the dropped
    tail's noise variance, then with `project` X's projection onto the kept
    components. Returns (kept count, noise variance). `finite_word` (lane
    a7d): when nonzero, the host address of one Int32 that receives X's
    finite status word, tested on the device after the fit's upload; a
    flagged X stops the fit (nothing written, (0, 0.0) returned)."""
    if keep_mode != PCA_KEEP_COUNT and keep_mode != PCA_KEEP_FRACTION and keep_mode != PCA_KEEP_MLE:
        raise Error("pca_fit_owned: unknown n_components mode")
    var noise: Float64
    if dense:
        pca_full_validate(n_rows, n_features, n_components)
        noise = pca_fit_full_host(
            ctx, x_ptr, components_ptr, mean_ptr, explained_ptr, ratio_ptr, singular_ptr,
            n_rows, n_features, n_components, finite_word,
        )
    else:
        noise = pca_fit_host(
            ctx, x_ptr, components_ptr, mean_ptr, explained_ptr, ratio_ptr, singular_ptr,
            n_rows, n_features, n_components, finite_word,
        )
    ctx.synchronize()
    if finite_word != 0 and MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] != 0:
        return (0, 0.0)
    var keep = pca_keep_finish(ctx, explained_ptr, ratio_ptr, n_rows, n_components, keep_mode, frac, noise)
    if project:
        pca_project_owned(
            ctx, x_ptr, mean_ptr, components_ptr, singular_ptr, out_ptr, n_rows, n_features, keep, whiten
        )
    return (keep, noise)


def pca_randomized_owned(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    oversamples: Int,
    iterations: Int,
    auto_iterations: Bool,
    seed: Int,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    project: Bool,
    whiten: Bool,
    finite_word: Int,
    x_dev: Int,
    normalizer: Int,
) raises -> Float64:
    """`svd_solver='randomized'`: the five arrays written at `n_components`
    by the decomp lane's resident driver, then with `project` X's
    projection. Returns the noise variance. `finite_word` (lane a8d): as
    `pca_randomized_fit_run`'s; a flagged X is neither fit nor projected.
    `x_dev` (lane vdf-scope-neural6): X as a resident x_decomp pool id (a
    model-selection fold taken on the device; `x_ptr` unused), read in place
    by the driver and projected through `pca_project_pool`; -1: host X."""
    var noise = seam_pca_randomized_fit_device(
        Int(x_ptr), Int(components_ptr), Int(mean_ptr), Int(explained_ptr), Int(ratio_ptr), Int(singular_ptr),
        n_rows, n_features, n_components, oversamples, iterations, auto_iterations, seed, finite_word, x_dev,
        normalizer,
    )
    if finite_word != 0 and MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] != 0:
        return 0.0
    if project and x_dev >= 0:
        pca_project_pool(
            ctx, x_dev, mean_ptr, components_ptr, singular_ptr, out_ptr, n_rows, n_features, n_components, whiten
        )
    elif project:
        pca_project_owned(
            ctx, x_ptr, mean_ptr, components_ptr, singular_ptr, out_ptr, n_rows, n_features, n_components, whiten
        )
    return noise
