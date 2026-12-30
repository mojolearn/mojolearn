# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-pointer surfaces for PCA and truncated SVD.

THE IDENTITY CARD (DEVIATION 518, 2026-08-23 -- the same deviation also
repairs the k-means++ card, see `cluster/impl/detail/kmeans.mojo`
`init_scalable_kmeans_plus_plus`). `pca_fit_host` and `tsvd_fit_host` are
the paths `mojolearn.PCA` / `mojolearn.TruncatedSVD` take, and neither left
a stage card: `decomposition/` has no `IdentityTrace` anywhere below this
file, so `tools/e2u_matrix_fit.py` could hash the outputs and nothing else.
The records below are taken AT THIS SURFACE, from the buffers the implemented
fit hands back:

    pca.mean              the column means (`mu`, device)
    pca.jacobi.a          the covariance AFTER the device Jacobi, in place;
                          its diagonal is the eigenvalues. A divergence
                          here with `pca.mean` agreeing is the Gram/covariance
                          or the eigensolver (DEVIATION 511's two block.sum
                          folds live there and are NOT pinned)
    pca.components        what the caller gets, after the host ordering,
                          truncation and sign convention
    pca.explained_var
    pca.singular_vals
    pca.noise_var

and `tsvd.jacobi.a` / `tsvd.components` / `tsvd.singular_vals` for the
uncentered twin. WHAT IS MISSING, named rather than glossed: a record of
the covariance BEFORE the Jacobi (`compute_covariance`'s output). It would
separate the Gram from the eigensolver and it needs one line inside
`decomposition/impl/linalg/detail/pca.mojo::pca_fit`, which is the
decomposition lane's file; left for that lane.
"""

from core.classical_fast_nvamd import CF_TSVD_ONE_UPLOAD
from max.gpu.host import DeviceContext

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer

from checks.numerics import ftz, identical_mul, GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.sys.compile import is_defined
from x_decomp.tsvd_finish import TSVD_FIN_TPB, tsvd_slot_sum, tsvd_ratio
from x_decomp.ff import FF, ff_add, ff_f32
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from core.column_stats import (
    STATS_TPB,
    TRANSPOSE_TILE,
    shift_columns_kernel,
    transpose_kernel,
)
from core.identity_trace import IdentityTrace
from core.device_scan import device_first_negative, device_first_nonfinite
from core.xtdz_coalesced import column_mean_launch
from core.admitted_finite_status import enqueue_finite_word
from core.fold_x_device import fold_x_emit, fold_x_fill  # THE FOLD X WORD: a host address, or a lent array's slot
from gemm.gemm import gemm_nt
# TOMBSTONE: MOJOLEARN_DECOMP_FAST_MATRIX_UNITS (NOISE, A/B abf2 NVIDIA L40S: pca, tsvd, svd 8 cells 0.93-1.00, median 1.00)
# deleted 2026-11-20 by lane/fx-verdicts6; code recoverable at 06d1e8ff34.
# Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_MATRIX_UNITS.patch
from x_decomp.pca import (
    PCA_FAST_GRAM_MMA,
    PCA_LEAN_SCRATCH,
    compute_covariance,
    pca_cov_scratch_floats,
    eig_and_truncate,
    pca_transform,
    pca_validate,
    whiten_components,
)
from gemm.gemm import gemm_tn
from x_decomp.svd_full import (
    pca_fit_full,
    pca_full_scratch_cells,
)
from core.device_pool import pool_give, pool_take
from core.xtdz_coalesced import column_mean_launch
from gemm.gram_splitk import gram_splitk_applies
from std.sys.compile import is_defined

#: FAST Apple default proposal, measured source 34b4f6c72 (2026-10-04).
#: M3 w2-w4d-pca-istella-r1: 471.2 -> 217.8 ms; quality PASS (16 checks).
#: (FAST + Apple, on top of PCA_FAST_GRAM_MMA): when the fit takes the MMA
#: Gram arm (d past the split-K Gram, Istella's 220), the fit's n x d device
#: copy of X comes from core/device_pool (kept between calls, up to
#: POOL_KEEP_BYTES: 1.8 GB idle at the board's 2,043,304 x 220) instead of a
#: fresh allocation each call (fresh-page cost; x_prep's POOL_ARENA measured
#: ~50 ms per GB), and the two n x d alias buffers that arm never reads are
#: 1 float. Copies and allocations only: no bit moves.
# TOMBSTONE: MOJOLEARN_PCA_FAST_POOL_OFF (old path of the FAST+Apple default, no A/B row) deleted 2026-11-15 by lane/expdel2-05-base; code recoverable at b261ccae4f.
# Restore: git apply experiments/removed/MOJOLEARN_PCA_FAST_POOL_OFF.patch; record in docs/TOMBSTONES.md.
comptime PCA_FAST_POOL = PCA_FAST_GRAM_MMA
comptime _PCA_POOL = "MojolearnEstimatorsPcaFastXV3"
#: lane/apple-fast-s-linalg (2026-10-04), FAST + Apple only; both the
#: default since verdicts batch 6 (2026-10-05). TruncatedSVD.fit's `tsvd_explained_host` (every fit, both component
#: routes) reads the whole X again. Board: tsvd istella 864 ms (TSVD_QFIX),
#: 363 ms on the old Gram route, of which this step is a fixed share.
#: TSVD_FAST_POOL (its `_OFF` rollback deleted 2026-11-15): its n x d device copy of X
#: (880 MB at istella 1M x 220) comes from PCA's pool (`_PCA_POOL`) instead
#: of a fresh allocation every fit, the fresh-page cost PCA_FAST_POOL removed
#: from PCA (471.2 -> 217.8 ms); `tsvd_transform_host` too. Copies and
#: allocations only: no bit moves.
#: TSVD_FAST_POOL OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab15-tsvdpool): tsvd istella 995.9 -> 921.0 ms, taxi
#: 40.4 -> 32.3 ms, quality equal. KEEP: the FAST + Apple default.
# TOMBSTONE: MOJOLEARN_TSVD_FAST_POOL_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 8d1352d8a6.
# Restore: git apply experiments/removed/MOJOLEARN_TSVD_FAST_POOL_OFF.patch; record in docs/TOMBSTONES.md.
comptime TSVD_FAST_POOL = PCA_FAST_GRAM_MMA
# TOMBSTONE: MOJOLEARN_TSVD_FAST_COLVAR_OFF (rollback of a FAST + Apple
# winner, rab15-tsvdcolvar: tsvd taxi 40.9 -> 27.8 ms) retired 2026-10-21 by
# lane debt-block-per-n: the switch chose the row-coalesced STATS_TPB-chain
# column mean over `column_mean_kernel` (one block per column walking all n
# rows); `column_mean_launch` now has one order, the row tiles, in every
# mode, so FAST + Apple takes the fused variance below like every other
# column. Code recoverable at 28b8ed11b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XTY_TILED_OFF.patch; record in docs/TOMBSTONES.md.


def _pca_finite_flagged(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], n_words: Int, finite_word: Int,
) raises -> Bool:
    """The fit's synchronisation after its upload of X, with X's deferred
    finite test enqueued before it when `finite_word` is a host address
    (lane a7d): the status word is stored there; True when X is flagged."""
    if finite_word == 0:
        ctx.synchronize()
        return False
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_finite_word(ctx, x.unsafe_ptr(), n_words, status, 0)
    var word = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=word.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    var flagged = word.unsafe_ptr()[unsafe_offset=0]
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] = flagged
    _ = word^
    _ = status^
    return flagged != 0


def pca_fit_host(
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
    finite_word: Int = 0,
) raises -> Float64:
    """`finite_word` (lane a7d-device-x-decomp-cluster): when nonzero, the
    host address of one Int32 that receives X's finite status word
    (core/admitted_finite_status.mojo: 0 = every word finite), tested on the
    device after the upload and read at the upload's own synchronisation. A
    flagged X stops the fit there (no output is written; the door refuses).
    The door then admits a borrowed X with `defer_finite=True`."""
    var big = n_rows * n_features
    var pooled = False
    comptime if PCA_FAST_POOL:
        # the MMA arm of compute_covariance reads neither alias buffer
        pooled = not gram_splitk_applies(n_features, n_features, n_rows)
    var x = pool_take[_PCA_POOL](ctx, big) if pooled else ctx.enqueue_create_buffer[DType.float32](big)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
    if _pca_finite_flagged(ctx, x, big, finite_word):
        if pooled:
            pool_give[_PCA_POOL](x^)
        else:
            _ = x^
        return 0.0
    var noise = pca_fit_cov_device_x(
        ctx, x, components_ptr, mean_ptr, explained_ptr, ratio_ptr, singular_ptr,
        n_rows, n_features, n_components, pooled,
    )
    if pooled:
        pool_give[_PCA_POOL](x^)
    else:
        _ = x^
    return noise


def pca_fit_cov_device_x(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    pooled: Bool,
) raises -> Float64:
    """The covariance arm of `pca_fit_host` over X already on the device in
    `x` (n_rows x n_features, C order; the fit's own copy, overwritten).
    Lane a8d-device-x-decomp-manifold: split out of `pca_fit_host` so a
    model-selection fold gathered on the device (decomposition/pca_fold.mojo
    `pca_fit_fold`) runs the same body; the host-address entry uploads and
    calls it. `pooled`: `x` came from the PCA pool, so the MMA arm reads no
    alias buffer (the sizes `pca_fit_host` always chose). The same kernels
    on the same words in the same order: no bit change. The caller keeps
    `x` (and returns a pooled one to the pool)."""
    var big = n_rows * n_features
    var alias_n = 1 if pooled else big
    var alias2_n = alias_n
    comptime if PCA_LEAN_SCRATCH:
        # P2 (MOJOLEARN_IDN_PCA_LEAN_SCRATCH_OFF restores n*d each): each
        # alias buffer sized to what the IDENTICAL route reads, 1 if unread
        var lean = pca_cov_scratch_floats(n_rows, n_features)
        alias_n = lean[0]
        alias2_n = lean[1]
    var xa = ctx.enqueue_create_buffer[DType.float32](alias_n)
    var xa2 = ctx.enqueue_create_buffer[DType.float32](alias2_n)
    var mu = ctx.enqueue_create_buffer[DType.float32](n_features)
    var cov = ctx.enqueue_create_buffer[DType.float32](n_features * n_features)
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("pca n=") + String(n_rows) + " d=" + String(n_features)
            + " n_components=" + String(n_components)
        )
    # The two halves of `pca_fit`, called here by name so the covariance
    # can be recorded BETWEEN them (IDENTITY_PATHS row 38, 2026-08-23): the
    # Jacobi kernel diagonalizes `cov` IN PLACE, so a card that records it
    # only after the fit holds the eigensolver's output and cannot say
    # whether a divergence began in the Gram (rows 27/29) or in the solve
    # (row 31). `pca.cov` is the product as the solver receives it;
    # `pca.jacobi.a` keeps its name and is the matrix the solver left.
    pca_validate(n_rows, n_features, n_components)
    # PCA_FAST_GRAM_MMA and P2 (PCA_LEAN_SCRATCH): `x` is this fit's own
    # device copy, never read again, so its restore pass is skipped
    compute_covariance(
        ctx, x, xa, xa2, mu, cov, n_rows, n_features,
        not (PCA_FAST_GRAM_MMA or PCA_LEAN_SCRATCH),
    )
    if trace.enabled:
        trace.record_device(ctx, "pca.mean", mu, n_features)
        trace.record_device(ctx, "pca.cov", cov, n_features * n_features)
    var result = eig_and_truncate(
        ctx, cov, n_features, n_components, n_rows - 1
    )
    if trace.enabled:
        trace.record_device(ctx, "pca.jacobi.a", cov, n_features * n_features)
    var comp32 = List[Float32]()
    var expl32 = List[Float32]()
    var sing32 = List[Float32]()
    for i in range(n_components * n_features):
        comp32.append(Float32(result.components[i]))
        components_ptr.unsafe_store(i, Float32(result.components[i]))
    for i in range(n_components):
        expl32.append(Float32(result.explained_var[i]))
        sing32.append(Float32(result.singular_vals[i]))
        explained_ptr.unsafe_store(i, Float32(result.explained_var[i]))
        ratio_ptr.unsafe_store(i, Float32(result.explained_var_ratio[i]))
        singular_ptr.unsafe_store(i, Float32(result.singular_vals[i]))
    if trace.enabled:
        trace.record_list_f32("pca.components", comp32)
        trace.record_list_f32("pca.explained_var", expl32)
        trace.record_list_f32("pca.singular_vals", sing32)
        trace.record_scalar_f32("pca.noise_var", Float32(result.noise_var))
    var hmu = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hmu.unsafe_ptr(), src_buf=mu)
    ctx.synchronize()
    _ = mu^  # past the drain: the queued download reads it (lane w697c)
    for i in range(n_features):
        mean_ptr.unsafe_store(i, hmu.unsafe_ptr().unsafe_load(i))
    return result.noise_var


def pca_fit_full_host(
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
    finite_word: Int = 0,
) raises -> Float64:
    """`PCA(svd_solver='full')`: the R-SVD arm, same five outputs.
    `finite_word`: as `pca_fit_host`'s.

    The twin of `pca_fit_host` and deliberately the same shape, so a caller
    switching solvers changes ONE name. What differs is inside: no
    covariance is formed, so the identity card records `pca.full.r` (the QR's
    factor, `n_features^2`) where the covariance arm records `pca.cov`, and
    `pca.full.singular` where it records `pca.jacobi.a`.

    THE CARD'S STAGES ARE THE DIAGNOSTIC. A divergence in `pca.mean` with
    `pca.full.r` agreeing is impossible; `pca.mean` agreeing and
    `pca.full.r` diverging is the QR (DEVIATIONS 586-589); both agreeing and
    `pca.full.singular` diverging is the one-sided Jacobi (DEVIATION 590);
    everything agreeing and `pca.full.components` diverging is the sign flip
    or the host ordering, which are SHARED with the covariance arm and would
    therefore diverge there too.
    """
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
    if _pca_finite_flagged(ctx, x, n_rows * n_features, finite_word):
        return 0.0
    var noise = pca_fit_full_device_x(
        ctx, x, components_ptr, mean_ptr, explained_ptr, ratio_ptr, singular_ptr,
        n_rows, n_features, n_components,
    )
    _ = x^
    return noise


def pca_fit_full_device_x(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
) raises -> Float64:
    """The R-SVD arm of `pca_fit_full_host` over X already on the device in
    `x` (lane a8d: split out so a fold gathered on the device runs the same
    body; no bit change)."""
    var scratch = ctx.enqueue_create_buffer[DType.float32](
        pca_full_scratch_cells(n_rows, n_features)
    )
    var count = min(n_rows, n_features)
    var r = ctx.enqueue_create_buffer[DType.float32](count * count)
    var v = ctx.enqueue_create_buffer[DType.float32](n_features * count)
    var s = ctx.enqueue_create_buffer[DType.float32](count)
    var mu = ctx.enqueue_create_buffer[DType.float32](n_features)
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("pca-full n=") + String(n_rows) + " d=" + String(n_features)
            + " n_components=" + String(n_components)
        )
    var result = pca_fit_full(
        ctx, x, scratch, r, v, s, mu, n_rows, n_features, n_components
    )
    if trace.enabled:
        trace.record_device(ctx, "pca.mean", mu, n_features)
        trace.record_device(ctx, "pca.full.r", r, count * count)
        trace.record_device(ctx, "pca.full.singular", s, count)
    var comp32 = List[Float32]()
    var expl32 = List[Float32]()
    var sing32 = List[Float32]()
    for i in range(n_components * n_features):
        comp32.append(Float32(result.components[i]))
        components_ptr.unsafe_store(i, Float32(result.components[i]))
    for i in range(n_components):
        expl32.append(Float32(result.explained_var[i]))
        sing32.append(Float32(result.singular_vals[i]))
        explained_ptr.unsafe_store(i, Float32(result.explained_var[i]))
        ratio_ptr.unsafe_store(i, Float32(result.explained_var_ratio[i]))
        singular_ptr.unsafe_store(i, Float32(result.singular_vals[i]))
    if trace.enabled:
        trace.record_list_f32("pca.full.components", comp32)
        trace.record_list_f32("pca.full.explained_var", expl32)
        trace.record_list_f32("pca.full.singular_vals", sing32)
        trace.record_scalar_f32("pca.full.noise_var", Float32(result.noise_var))
    var hmu = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hmu.unsafe_ptr(), src_buf=mu)
    ctx.synchronize()
    _ = mu^  # past the drain: the queued download reads it (lane w697c)
    for i in range(n_features):
        mean_ptr.unsafe_store(i, hmu.unsafe_ptr().unsafe_load(i))
    return result.noise_var


def pca_transform_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
) raises -> Int32:
    """Returns the finite status word of X (core/admitted_finite_status.mojo:
    0 when every word is finite), tested on the device after the upload this
    entry makes anyway and read back with the projection (lane a6: the door
    admits a borrowed X with `defer_finite=True`, no host scan). A non-zero
    word means the door refuses and discards `out_ptr`."""
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var mu = ctx.enqueue_create_buffer[DType.float32](n_features)
    var components = ctx.enqueue_create_buffer[DType.float32](n_components * n_features)
    var out = ctx.enqueue_create_buffer[DType.float32](n_rows * n_components)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
    ctx.enqueue_copy(dst_buf=mu, src_ptr=mean_ptr)
    ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
    # The host words stay valid until the one synchronisation below; the
    # stream orders the copies before the kernels (no sync in between).
    enqueue_finite_word(ctx, x.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), n_rows * n_features, status, 0)
    pca_transform(ctx, x, mu, components, out, n_rows, n_features, n_components)
    # fix-classical-infer-xq: the status word lands in plain host memory, as
    # the projection does just below (no pinned host buffer allocated and
    # freed per call; 0.8.66 had none). Both copies sit right before the one
    # synchronisation, so the pageable copy waits for nothing extra.
    var word = List[Int32](length=1, fill=Int32(0))
    var word_ptr = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(word.unsafe_ptr()))
    ctx.enqueue_copy(dst_ptr=word_ptr, src_buf=status)
    fold_x_emit(ctx, out, Int(out_ptr), n_rows * n_components)  # (lane w1042: to the host, or into a slot; waits)
    _ = out^  # past the drain: the queued download reads it (lane w697c)
    var result = word[0]
    _ = word^  # alive past the synchronisation the copy above writes it by
    _ = status^
    return result


def tsvd_fit_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    finite_word: Int = 0,
) raises:
    """`finite_word` (lane a7d): as `pca_fit_host`'s."""
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    _ = tsvd_fit_device(
        ctx, x, x_ptr, components_ptr, singular_ptr, n_rows, n_features, n_components, finite_word
    )
    _ = x^


def tsvd_fit_device(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    finite_word: Int = 0,
    resident: Bool = False,
) raises -> Bool:
    """`tsvd_fit_host`'s body on a caller-owned device buffer `x` of
    n_rows * n_features floats: uploads X into it, and leaves it holding X
    unchanged (the Gram only reads it), so T1 can run the explained tail on
    the same buffer. `finite_word` (lane a7d): as `pca_fit_host`'s; returns
    True when X was flagged (nothing fit, nothing written). `resident`
    (lane a8d): `x` already holds X (a model-selection fold gathered and
    tested on the device, decomposition/pca_fold.mojo `tsvd_fit_fold`):
    no upload, no test, `x_ptr` unread; the same body after it."""
    var gram = ctx.enqueue_create_buffer[DType.float32](n_features * n_features)
    var xa = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var xa2 = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    if not resident:
        fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
        if _pca_finite_flagged(ctx, x, n_rows * n_features, finite_word):
            return True
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("tsvd n=") + String(n_rows) + " d=" + String(n_features)
            + " n_components=" + String(n_components)
        )
    # The two halves of `tsvd_fit` by name, the Gram recorded between them
    # (row 38; see the PCA surface above for why).
    pca_validate(n_rows, n_features, n_components)
    gemm_tn(ctx, gram, x, xa, xa2, n_features, n_features, n_rows)
    ctx.synchronize()
    _ = xa^  # past the drain: gemm_tn only queues, its launches read both scratches (lane w697b)
    _ = xa2^
    if trace.enabled:
        trace.record_device(ctx, "tsvd.gram", gram, n_features * n_features)
    var result = eig_and_truncate(ctx, gram, n_features, n_components, 1)
    if trace.enabled:
        trace.record_device(
            ctx, "tsvd.jacobi.a", gram, n_features * n_features
        )
    var comp32 = List[Float32]()
    var sing32 = List[Float32]()
    for i in range(n_components * n_features):
        comp32.append(Float32(result.components[i]))
        components_ptr.unsafe_store(i, Float32(result.components[i]))
    for i in range(n_components):
        sing32.append(Float32(result.singular_vals[i]))
        singular_ptr.unsafe_store(i, Float32(result.singular_vals[i]))
    if trace.enabled:
        trace.record_list_f32("tsvd.components", comp32)
        trace.record_list_f32("tsvd.singular_vals", sing32)
    return False


# lane fam2-decomp (2026-10-04), IDENTICAL: the column mean is launched
# through core/xtdz_coalesced.mojo `column_mean_launch` (the launch
# decomposition/impl/linalg/detail/pca.mojo already uses): the same chains,
# fold and quotient as `column_mean_kernel` in the coalesced fallback; the
# tiled arm changes the fold and must also be selected by the host column.
# Since lane debt-block-per-n (2026-10-21) it is the only arm in every mode;
# -D MOJOLEARN_IDN_DECOMP_MEAN_LAUNCH_OFF (the direct one-block-per-column
# launch) is retired and refused.
# TOMBSTONE: MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS (slower) deleted 2026-10-10 by lane/grid-act-6; code recoverable at 328b0ae58.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS.patch; record in docs/TOMBSTONES.md.


from core.host_tile_fold import XTY_TILE_ROWS, xty_tiles
from core.xtdz_coalesced import XTY_TILE_TPB, xty_tile_fold_kernel
from checks.numerics import identical_mul_add

#: T2, lane fg-pca (2026-10-09), MOJOLEARN_IDN_COLVAR_FUSED: the IDENTICAL
#: DEFAULT since 2026-10-10 (lane/postmerge-act-6), now the only form in every
#: mode (the shift + square passes and their `-D MOJOLEARN_IDN_COLVAR_FUSED_OFF`
#: rollback are deleted; the old on-define is refused in
#: core/six_lane_experiment_guards.mojo). fg2 A/B on
#: main 0a7b206f1, one run per arm (nv2 L40S v1021-v1050, MI325X a1161-a1190;
#: ratio = arm / fg2 default): tsvd taxi NV 0.76x / AMD 0.97x, tsvd istella NV
#: 0.97x / AMD 0.97x, pca istella 1.00x / 1.00x, pca taxi NV 1.03x / AMD 1.00x;
#: hashes unchanged (tsvd 8e8dc2a1 / 3747911d, pca 187a68d3 / 3cc2b456).
#: `_column_variance` (TruncatedSVD's explained variance, on X and on X V^T)
#: ran the mean pass, the centering pass (n*c read + write), the square pass
#: (read + write) and the mean of the squares (read): 5 n*c words. Here the
#: second mean pass folds `ftz(identical_mul(c, c))` with
#: `c = ftz(identical_mul_add(-1, ftz(mu), ftz(x)))` formed in registers:
#: the words `shift_columns_kernel` then `square_in_place_kernel` stored, in
#: the SAME tile order and chain as `xty_tiled` (`xty_tile_partial_kernel`'s
#: `ftz(acc + v)` over the tile's rows ascending from 0.0, then the unchanged
#: `xty_tile_fold_kernel` with its quotient), and `m` is left untouched. Cost:
#: -2 read/write passes over the matrix (-4 n*c words) at any shape. Bits:
#: none (the same words into the same fold); the host column is unchanged.
#: Taken only where the mean pass is `xty_tiled` (every mode since lane
#: debt-block-per-n, 2026-10-21).
# TOMBSTONE: MOJOLEARN_CLASSICAL_C01_MEAN (DROPPED-slower, EXP C01_MEAN row) deleted 2026-11-15 by lane/expdel2-05-base; code recoverable at eeba85eb55.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C01_MEAN.expdel2-05-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_COLVAR_FUSED_OFF (old path of the PROMOTED default) deleted 2026-11-15 by lane/expdel2-05-base; code recoverable at 7fdb249ce5.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_COLVAR_FUSED_OFF.patch; record in docs/TOMBSTONES.md.


def colvar_tile_partial_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
):
    """`xty_tile_partial_kernel`'s mean arm over the centered squares: thread
    (k, j), j fastest, column j's chain `acc = ftz(acc + sq)` over tile k's
    rows ascending from 0.0, sq the word the shift and square passes stored;
    `part[j * tiles + k]`."""
    var n = Int(n_in)
    var D = Int(d_in)
    var tiles = Int(tiles_in)
    var gid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var k = gid // D
    var j = gid - k * D
    if k >= tiles:
        return
    var r0 = k * XTY_TILE_ROWS
    var r1 = min(n, r0 + XTY_TILE_ROWS)
    var mv = ftz(mu.unsafe_load(j))
    var acc = Float32(0.0)
    for r in range(r0, r1):
        var xv = ftz(x.unsafe_load(r * D + j))
        var c = ftz(identical_mul_add(Float32(-1.0), mv, xv))
        acc = ftz(acc + ftz(identical_mul(c, c)))
    part.unsafe_store(j * tiles + k, acc)


def _column_variance(
    ctx: DeviceContext,
    mut m: DeviceBuffer[DType.float32],
    mut mu: DeviceBuffer[DType.float32],
    mut var_out: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
) raises:
    """numpy's `var(axis=0)` (ddof 0) of `m`, `m` read-only: the column mean
    (`column_mean_launch`), then the column mean of the pinned centered
    squares formed in registers in the same tile order (T2)."""
    comptime assert not (is_defined["MOJOLEARN_IDN_DECOMP_MEAN_LAUNCH_OFF"]() or is_defined["MOJOLEARN_TSVD_FAST_COLVAR_OFF"]()), "removed (lane debt-block-per-n, 2026-10-21): IDN_DECOMP_MEAN_LAUNCH_OFF / TSVD_FAST_COLVAR_OFF chose a column mean with one block per column walking all n rows (or its STATS_TPB-chain twin); the row-tile order is the only one"
    # T2: the mean (xty_tiled), then the centered squares' mean in the
    # same tile order, `m` read-only
    column_mean_launch(ctx, mu, m, n_rows, n_cols)
    var tiles = xty_tiles(n_rows)
    var tcells = tiles * n_cols
    var ws = ctx.enqueue_create_buffer[DType.float32](max(tcells, 1))
    ctx.enqueue_function[colvar_tile_partial_kernel](
        ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        m.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        mu.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        Int32(n_rows), Int32(n_cols), Int32(tiles),
        grid_dim=((tcells + XTY_TILE_TPB - 1) // XTY_TILE_TPB, 1, 1),
        block_dim=(XTY_TILE_TPB, 1, 1),
    )
    ctx.enqueue_function[xty_tile_fold_kernel](  # small-launch(n_rows: the mean divisor only): folds the xty_tiles(n_rows) tile partials of one column, never walks rows
        var_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        Int32(tiles), Int32(n_rows), Int32(1),
        grid_dim=(n_cols, 1, 1),
        block_dim=(STATS_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = ws^


@always_inline
def _mp(buf: DeviceBuffer[DType.float32]) -> MutPointer[Float32, MutAnyOrigin]:
    return MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


def tsvd_finish_kernel(
    var_t: MutPointer[Float32, MutAnyOrigin], nc: Int32, var_x: MutPointer[Float32, MutAnyOrigin], nf: Int32,
    explained: MutPointer[Float32, MutAnyOrigin], ratio: MutPointer[Float32, MutAnyOrigin],
):
    """`tsvd_finish_host` (decomposition/tsvd_finish.mojo) in one block of
    TSVD_FIN_TPB threads: thread t's slot, the same halving tree, then the
    divisions strided over the threads."""
    var t = Int(thread_idx.x)
    var sh = stack_allocation[TSVD_FIN_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sl = stack_allocation[TSVD_FIN_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s = tsvd_slot_sum(var_x, Int(nf), t)
    sh[unsafe_offset=t] = s.hi
    sl[unsafe_offset=t] = s.lo
    barrier()
    var half = TSVD_FIN_TPB // 2
    while half > 0:
        if t < half:
            var u = ff_add(FF(sh[unsafe_offset=t], sl[unsafe_offset=t]), FF(sh[unsafe_offset=t + half], sl[unsafe_offset=t + half]))
            sh[unsafe_offset=t] = u.hi
            sl[unsafe_offset=t] = u.lo
        barrier()
        half //= 2
    var full = ff_f32(FF(sh[unsafe_offset=0], sl[unsafe_offset=0]))
    var i = t
    while i < Int(nc):
        explained.unsafe_store(i, var_t.unsafe_load(i))
        ratio.unsafe_store(i, tsvd_ratio(var_t, i, full))
        i += TSVD_FIN_TPB


def tsvd_explained_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
) raises:
    """scikit-learn TruncatedSVD's `explained_variance_` (np.var of X V^T
    per column, ddof 0) and `explained_variance_ratio_` (against the summed
    column variances of X), cuML `tsvdFitTransform`'s definition, in this
    binding (lane/algos-decomp, 2026-09-27; it had run through the x_decomp
    expansion binding). X V^T is `tsvd_transform_host`'s `gemm_nt`."""
    pca_validate(n_rows, n_features, n_components)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS (slower) deleted 2026-10-10 by lane/grid-act-6; code recoverable at 328b0ae58.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS.patch; record in docs/TOMBSTONES.md.
    var x: DeviceBuffer[DType.float32]
    comptime if TSVD_FAST_POOL:
        x = pool_take[_PCA_POOL](ctx, n_rows * n_features)
    else:
        x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
    _tsvd_explained_tail(
        ctx, x, components_ptr, explained_ptr, ratio_ptr,
        n_rows, n_features, n_components,
    )
    comptime if TSVD_FAST_POOL:
        # after the final wait: no launch still reads x
        pool_give[_PCA_POOL](x^)
    else:
        _ = x^


def _tsvd_explained_tail(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
) raises:
    """`tsvd_explained_host` from the device copy of X on: uploads the
    components, X V^T, both column variances (`x` is left centered and
    squared: the caller must not read it again), the device tail, the two
    downloads and the final wait. Shared by `tsvd_explained_host` and
    `tsvd_fit_explained_host` (T1) so the two cannot drift."""
    var components = ctx.enqueue_create_buffer[DType.float32](n_components * n_features)
    var xt = ctx.enqueue_create_buffer[DType.float32](n_rows * n_components)
    var mu_t = ctx.enqueue_create_buffer[DType.float32](n_components)
    var var_t = ctx.enqueue_create_buffer[DType.float32](n_components)
    var mu_x = ctx.enqueue_create_buffer[DType.float32](n_features)
    var var_x = ctx.enqueue_create_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
    ctx.synchronize()
    gemm_nt(ctx, xt, x, components, n_rows, n_components, n_features)
    _column_variance(ctx, xt, mu_t, var_t, n_rows, n_components)
    _column_variance(ctx, x, mu_x, var_x, n_rows, n_features)
    # the tail on the device (decomposition/tsvd_finish.mojo, the host
    # column's statements; cpu-gpu-cleanup c-decomp)
    var d_exp = ctx.enqueue_create_buffer[DType.float32](max(n_components, 1))
    var d_rat = ctx.enqueue_create_buffer[DType.float32](max(n_components, 1))
    ctx.enqueue_function[tsvd_finish_kernel](
        _mp(var_t), Int32(n_components), _mp(var_x), Int32(n_features), _mp(d_exp), _mp(d_rat),
        grid_dim=1, block_dim=TSVD_FIN_TPB,
    )
    if n_components > 0:
        ctx.enqueue_copy(dst_ptr=explained_ptr, src_buf=d_exp)
        ctx.enqueue_copy(dst_ptr=ratio_ptr, src_buf=d_rat)
    ctx.synchronize()
    _ = var_t^  # past the drain: the queued tail reads both variances (lane w697b)
    _ = var_x^
    _ = d_exp^
    _ = d_rat^
    _ = components^
    _ = xt^


#: T1, lane fg-pca (2026-10-09), IDENTICAL default (the
#: `-D MOJOLEARN_IDN_TSVD_ONE_UPLOAD_OFF` rollback is deleted). `TruncatedSVD.fit` called
#: `tsvd_fit` and then `tsvd_explained`, and each copied X host -> device
#: (n*d*4 bytes each: 880 MB at 1M x 220, about 46 ms per copy at a
#: pageable ~19 GB/s) and allocated its own n*d buffer. `tsvd_fit_explained`
#: is one binding call that uploads X once: the Gram (`gemm_tn` reads X and
#: never writes it), the eigensolver, then the explained-variance tail on the
#: SAME device buffer. Cost: -1 H2D copy of X and -1 n*d allocation per fit at
#: any shape. Bits: none (the same kernels on the same words in the same
#: order; the components reach the tail through the same Float32 output
#: array). FAST, which keeps its pooled pair, runs the two calls in order.
# TOMBSTONE: MOJOLEARN_IDN_TSVD_ONE_UPLOAD_OFF (old path of the CONFIRMED default) deleted 2026-11-15 by lane/expdel2-05-base; code recoverable at 34a0226192.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TSVD_ONE_UPLOAD_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_TSVD_ONE_UPLOAD` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime TSVD_ONE_UPLOAD = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_TSVD_ONE_UPLOAD


def tsvd_fit_explained_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    explained_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ratio_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    finite_word: Int = 0,
) raises:
    """`tsvd_fit_host` then `tsvd_explained_host`, with one upload of X
    under TSVD_ONE_UPLOAD (T1). `finite_word` (lane a7d): as
    `pca_fit_host`'s; a flagged X skips the explained tail too."""
    comptime if not TSVD_ONE_UPLOAD:
        tsvd_fit_host(ctx, x_ptr, components_ptr, singular_ptr, n_rows, n_features, n_components, finite_word)
        if finite_word != 0 and MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=finite_word)[] != 0:
            return
        tsvd_explained_host(
            ctx, x_ptr, components_ptr, explained_ptr, ratio_ptr,
            n_rows, n_features, n_components,
        )
    else:
        var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
        if tsvd_fit_device(
            ctx, x, x_ptr, components_ptr, singular_ptr, n_rows, n_features, n_components, finite_word
        ):
            _ = x^
            return
        pca_validate(n_rows, n_features, n_components)
        _tsvd_explained_tail(
            ctx, x, components_ptr, explained_ptr, ratio_ptr,
            n_rows, n_features, n_components,
        )
        _ = x^


def tsvd_transform_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    finite_word: Int = 0,
) raises:
    """`finite_word` (lane a7d): as `tsvd_transform_dev`'s."""
    var components = ctx.enqueue_create_buffer[DType.float32](n_components * n_features)
    ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
    tsvd_transform_dev(ctx, x_ptr, components, out_ptr, n_rows, n_features, n_components, finite_word)
    _ = components^


def tsvd_transform_dev(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut components: DeviceBuffer[DType.float32],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    finite_word: Int = 0,
) raises:
    """`tsvd_transform_host` on components already on the device (the
    per-call upload above, or a resident copy of the same words:
    decomposition/tsvd_resident_state.mojo, lane ne1-a-decomp-resident):
    X goes up, `out = X . components^T` by the same gemm_nt, out comes down.
    `finite_word` (lane a7d): when nonzero, the host address of one Int32
    that receives X's finite status word, tested on the device at the
    upload's own synchronisation; a flagged X is not projected (the door
    refuses)."""
    var x: DeviceBuffer[DType.float32]
    comptime if TSVD_FAST_POOL:
        x = pool_take[_PCA_POOL](ctx, n_rows * n_features)
    else:
        x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var out = ctx.enqueue_create_buffer[DType.float32](n_rows * n_components)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
    if not _pca_finite_flagged(ctx, x, n_rows * n_features, finite_word):
        gemm_nt(ctx, out, x, components, n_rows, n_components, n_features)
        fold_x_emit(ctx, out, Int(out_ptr), n_rows * n_components)  # (lane w1042: to the host, or into a slot; waits)
    _ = out^  # past the drain: gemm_nt and the copy only queue (lane w697b)
    comptime if TSVD_FAST_POOL:
        pool_give[_PCA_POOL](x^)
    else:
        _ = x^


def inverse_transform_host(
    ctx: DeviceContext,
    scores_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    add_mean: Bool,
) raises:
    var components = ctx.enqueue_create_buffer[DType.float32](n_components * n_features)
    ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
    inverse_transform_dev(ctx, scores_ptr, components, mean_ptr, out_ptr, n_rows, n_features, n_components, add_mean)
    _ = components^


def inverse_transform_dev(
    ctx: DeviceContext,
    scores_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut components: DeviceBuffer[DType.float32],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    add_mean: Bool,
) raises:
    """`inverse_transform_host` on components already on the device (the
    per-call upload above, or a resident copy of the same words; lane
    ne1-a-decomp-resident): the same transpose, gemm_nt and mean shift."""
    var scores = ctx.enqueue_create_buffer[DType.float32](n_rows * n_components)
    fold_x_fill(ctx, scores, Int(scores_ptr), n_rows * n_components)
    inverse_transform_scores_dev(ctx, scores, components, mean_ptr, out_ptr, n_rows, n_features, n_components,
                                 add_mean)
    _ = scores^


def inverse_transform_scores_dev(
    ctx: DeviceContext,
    mut scores: DeviceBuffer[DType.float32],
    mut components: DeviceBuffer[DType.float32],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    add_mean: Bool,
) raises:
    """`inverse_transform_dev`'s body over scores already on the device (its upload, or a model-selection fold
    gathered there, decomposition/pca_fold.mojo `inverse_transform_fold`, lane vdf-scope-neural5): the same
    transpose, gemm_nt and mean shift on the same words."""
    var components_t = ctx.enqueue_create_buffer[DType.float32](n_features * n_components)
    var mean = ctx.enqueue_create_buffer[DType.float32](n_features)
    var out = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    if add_mean:
        ctx.enqueue_copy(dst_buf=mean, src_ptr=mean_ptr)
    ctx.enqueue_function[transpose_kernel](
        components_t.unsafe_ptr(), components.unsafe_ptr(),
        Int32(n_components), Int32(n_features),
        grid_dim=((n_features + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                  (n_components + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, 1),
        block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
    )
    ctx.synchronize()
    gemm_nt(ctx, out, scores, components_t, n_rows, n_features, n_components)
    if add_mean:
        ctx.enqueue_function[shift_columns_kernel](
            out.unsafe_ptr(), mean.unsafe_ptr(), Int32(n_rows), Int32(n_features),
            Float32(1.0), grid_dim=((n_rows * n_features + 255) // 256, 1, 1),
            block_dim=(256, 1, 1),
        )
    fold_x_emit(ctx, out, Int(out_ptr), n_rows * n_features)  # (lane w1132c: to the host, or into a slot; waits)
    _ = components_t^  # past the drain: gemm_nt only queues (lane w697b)
    _ = mean^
    _ = out^


# --------------------------------------------------------------------------
# THE WHITENED PAIR (DEVIATIONS 580-584; the arithmetic lives in
# `decomposition/impl/linalg/detail/pca.mojo`).
#
# TWO NEW SURFACES RATHER THAN TWO CHANGED ONES, DELIBERATELY. Whitening
# needs two things the unwhitened surfaces do not take -- the fit's singular
# values and the fit's row count -- and widening `pca_transform_host` /
# `inverse_transform_host` would change the arity of two functions that
# `bindings/_mojolearn_estimators.mojo` already exports. Adding beside them
# keeps every existing call site and every shipped binding byte for byte
# where it was, and makes the Python layer's capability test a plain
# `hasattr` on the new name.
# --------------------------------------------------------------------------


def _pca_whiten_refuse_nonfinite(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int
) raises:
    """cpu2-l6-bindings: the whitening surfaces' finiteness refusal as a
    device scan of the resident buffer (`core/device_scan`), one Int32
    per block read back and never the data. Same sentence as the host
    walk it replaces in `bindings/_mojolearn_estimators.mojo`."""
    if device_first_nonfinite(ctx, buf, n) >= 0:
        raise Error("PCA whitening requires finite inputs and outputs")


def _pca_whiten_refuse_inputs(
    ctx: DeviceContext,
    mut first: DeviceBuffer[DType.float32], first_n: Int,
    mut mean: DeviceBuffer[DType.float32], n_features: Int,
    mut components: DeviceBuffer[DType.float32], n_components: Int,
    mut singular: DeviceBuffer[DType.float32],
) raises:
    """The binding's input refusals in its order: every input finite, then
    the singular values nonnegative (`device_first_negative` by bits:
    `-0.0` passes, as `x < 0` says)."""
    _pca_whiten_refuse_nonfinite(ctx, first, first_n)
    _pca_whiten_refuse_nonfinite(ctx, mean, n_features)
    _pca_whiten_refuse_nonfinite(ctx, components, n_components * n_features)
    _pca_whiten_refuse_nonfinite(ctx, singular, n_components)
    if device_first_negative(ctx, singular, n_components) >= 0:
        raise Error("PCA whitening singular values must be nonnegative")


def pca_whiten_transform_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    n_fit_rows: Int,
    device_checks: Bool = False,
) raises:
    """`pcaTransform` with `prms.whiten = true`.

    `device_checks` (cpu2-l6-bindings): refuse non-finite inputs, negative
    singular values and a non-finite output by device scans of the
    resident buffers, before anything is downloaded.

    `n_fit_rows` is the row count of the matrix the model was FITTED on, not
    of `x`. That is DEVIATION 580 and it is the one place this surface
    disagrees with cuML's dense path on purpose; the deviation note in
    `pca.mojo` carries the three-way evidence.
    """
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)
    pca_whiten_transform_x(ctx, x, mean_ptr, components_ptr, singular_ptr, out_ptr,
        n_rows, n_features, n_components, n_fit_rows, device_checks)
    _ = x^


def pca_whiten_transform_x(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    n_fit_rows: Int,
    device_checks: Bool = False,
) raises:
    """`pca_whiten_transform_host` over X already on the device (`x`, n_rows x n_features words, enqueued on
    `ctx` before this call; lane vdf-scope-neural4: the host entry's upload, or a model-selection fold gathered
    on the device, decomposition/pca_fold.mojo). The same buffers, checks and kernels in the same order, so the
    same words."""
    var mu = ctx.enqueue_create_buffer[DType.float32](n_features)
    var components = ctx.enqueue_create_buffer[DType.float32](
        n_components * n_features
    )
    var components_w = ctx.enqueue_create_buffer[DType.float32](
        n_components * n_features
    )
    var singular = ctx.enqueue_create_buffer[DType.float32](n_components)
    var out = ctx.enqueue_create_buffer[DType.float32](n_rows * n_components)
    ctx.enqueue_copy(dst_buf=mu, src_ptr=mean_ptr)
    ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
    ctx.enqueue_copy(dst_buf=singular, src_ptr=singular_ptr)
    if device_checks:
        _pca_whiten_refuse_inputs(
            ctx, x, n_rows * n_features, mu, n_features,
            components, n_components, singular,
        )
    ctx.synchronize()
    var trace = IdentityTrace()
    whiten_components(
        ctx, components, components_w, singular,
        n_components, n_features, n_fit_rows, False,
    )
    if trace.enabled:
        trace.header(
            String("pca.whiten n=") + String(n_rows) + " d="
            + String(n_features) + " n_components=" + String(n_components)
            + " n_fit_rows=" + String(n_fit_rows)
        )
        trace.record_device(
            ctx, "pca.whiten.components", components_w,
            n_components * n_features,
        )
    pca_transform(
        ctx, x, mu, components_w, out, n_rows, n_features, n_components
    )
    if trace.enabled:
        trace.record_device(
            ctx, "pca.whiten.scores", out, n_rows * n_components
        )
    if device_checks:
        _pca_whiten_refuse_nonfinite(ctx, out, n_rows * n_components)
    fold_x_emit(ctx, out, Int(out_ptr), n_rows * n_components)  # (lane w1042: to the host, or into a slot; waits)
    _ = out^  # past the drain: the queued download reads it (lane w697c)


def pca_whiten_inverse_transform_host(
    ctx: DeviceContext,
    scores_ptr: MutPointer[Float32, MutUntrackedOrigin],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    n_fit_rows: Int,
    device_checks: Bool = False,
) raises:
    """`pcaInverseTransform` with `prms.whiten = true`.

    `device_checks`: as `pca_whiten_transform_host`'s.

    The mean is ALWAYS added back here, because there is no whitened
    truncated SVD: `TruncatedSVD` does not center and does not take a
    `whiten` argument in cuML or in scikit-learn, so the `add_mean` flag the
    unwhitened surface carries has nothing to select between on this one.
    """
    var scores = ctx.enqueue_create_buffer[DType.float32](
        n_rows * n_components
    )
    fold_x_fill(ctx, scores, Int(scores_ptr), n_rows * n_components)
    pca_whiten_inverse_transform_scores(
        ctx, scores, components_ptr, singular_ptr, mean_ptr, out_ptr,
        n_rows, n_features, n_components, n_fit_rows, device_checks,
    )
    _ = scores^


def pca_whiten_inverse_transform_scores(
    ctx: DeviceContext,
    mut scores: DeviceBuffer[DType.float32],
    components_ptr: MutPointer[Float32, MutUntrackedOrigin],
    singular_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mean_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_components: Int,
    n_fit_rows: Int,
    device_checks: Bool = False,
) raises:
    """`pca_whiten_inverse_transform_host` over scores already on the device (`scores`, n_rows x n_components
    words, enqueued on `ctx` before this call; lane vdf-scope-neural6: the host entry's upload, or a
    model-selection fold of scores gathered on the device, decomposition/pca_fold.mojo
    `pca_whiten_inverse_transform_fold`). The same buffers, checks and kernels in the same order: the same
    words."""
    var components = ctx.enqueue_create_buffer[DType.float32](
        n_components * n_features
    )
    var components_w = ctx.enqueue_create_buffer[DType.float32](
        n_components * n_features
    )
    var components_t = ctx.enqueue_create_buffer[DType.float32](
        n_features * n_components
    )
    var singular = ctx.enqueue_create_buffer[DType.float32](n_components)
    var mean = ctx.enqueue_create_buffer[DType.float32](n_features)
    var out = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    ctx.enqueue_copy(dst_buf=components, src_ptr=components_ptr)
    ctx.enqueue_copy(dst_buf=singular, src_ptr=singular_ptr)
    ctx.enqueue_copy(dst_buf=mean, src_ptr=mean_ptr)
    if device_checks:
        _pca_whiten_refuse_inputs(
            ctx, scores, n_rows * n_components, mean, n_features,
            components, n_components, singular,
        )
    ctx.synchronize()
    whiten_components(
        ctx, components, components_w, singular,
        n_components, n_features, n_fit_rows, True,
    )
    ctx.enqueue_function[transpose_kernel](
        components_t.unsafe_ptr(), components_w.unsafe_ptr(),
        Int32(n_components), Int32(n_features),
        grid_dim=((n_features + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                  (n_components + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, 1),
        block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
    )
    ctx.synchronize()
    _ = components_w^  # past the drain: the transpose launch reads it (lane w697c)
    gemm_nt(ctx, out, scores, components_t, n_rows, n_features, n_components)
    ctx.enqueue_function[shift_columns_kernel](
        out.unsafe_ptr(), mean.unsafe_ptr(), Int32(n_rows), Int32(n_features),
        Float32(1.0), grid_dim=((n_rows * n_features + 255) // 256, 1, 1),
        block_dim=(256, 1, 1),
    )
    if device_checks:
        _pca_whiten_refuse_nonfinite(ctx, out, n_rows * n_features)
    fold_x_emit(ctx, out, Int(out_ptr), n_rows * n_features)  # (lane w1132c: to the host, or into a slot; waits)
    _ = components_t^  # past the drain: gemm_nt only queues (lane w697b)
    _ = mean^
    _ = out^
