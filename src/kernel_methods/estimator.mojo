# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The three host-visible surfaces: KernelRidge, Nystroem, RBFSampler.

The members reach them through kernel_methods/native_descriptor_dispatch.mojo.

THE SHAPE IS AN ARGUMENT, NOT A CONVENIENCE, IN FOUR PLACES:

1. **EVERY MODEL CARRIES THE PARAMETERS THAT PRODUCED IT.** `KernelRidgeModel`
   holds its `KernelParams` and its `alpha`; `NystroemModel` holds its
   `KernelParams`, its `seed` and its basis row ids; `RBFSamplerModel` holds
   its `gamma`, its `seed` and the two derived constants. A model that does
   not carry them cannot be compared with another model, and `predict` /
   `transform` cannot be reproduced from it. This is `CholeskyFactor`'s
   argument about `nb` and `jitter`, applied to three more estimators.
2. **`KernelRidgeModel` CARRIES `info`.** `info` is DATA-DEPENDENT
   (`cholesky/`'s DEVIATION 1634): not 0, the matrix did not factor and the
   dual coefficients are its least-squares solution, with a warning, as
   scikit-learn's and cuML's are (DEVIATION 1662, `_krr_least_squares`).
3. **`NystroemModel` CARRIES ITS EIGENVALUES AND EIGENVECTORS, NOT ONLY THE
   NORMALIZATION.** scikit-learn keeps only `normalization_`. A single
   normalization matrix cannot distinguish an eigenvalue error from an
   ordering error from a sign error, and the whole identity story of this
   estimator is which of those three moved. The card records all three for
   the same reason.
4. **NOTHING HERE TAKES A BLOCK SIZE OR A JITTER.** The Cholesky profile's
   `nb` and its ridge are not this surface's to express: `alpha` IS the ridge
   (DEVIATION 1660) and the block size is pinned one layer down. What IS
   exposed is `elem_tpb` / `solve_tpb`, which are SCHEDULING and which the
   checks vary precisely to show that nothing moves with them.

A CALLER THAT KEEPS ITS DATA ON THE DEVICE across a hyperparameter sweep --
which a kernel-ridge cross-validation will -- should call
`kernel_methods/checks/kernel_matrix.mojo::km_kernel_matrix` and
`kernel_methods/impl/kernel_ridge/kernel_ridge.mojo::kernel_ridge_solve`
directly and keep its own `DeviceBuffer`s, exactly as cuML's `fit` keeps `X`
on the device. These entries are the one-shot form, which is what the gates
and the card use.
"""

# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.classical_fast_nvamd import CF_KM_FAST_PTR_IN
from core.fold_x_device import fold_x_emit, fold_x_fill
from std.sys.compile import is_defined
from core.transfer import transfer_download_f32_list, transfer_upload_list
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from kernel_methods.epilogue_cells import krr_inverse_value, krr_penalty_groups, krr_target_singular, krr_weight_cell
from checks.numerics import GLOBAL_NUMERIC_MODE as _CTX_MODE, NUMERIC_IDENTICAL as _CTX_IDENTICAL
from core.neural_context import neural_ctx
from std.time import perf_counter_ns
from std.memory import bitcast
# ONE PROCESS-LIFETIME DeviceContext per binding and tier (CURRENT DIRECTIVES;
# lane/neighbors-apple 2026-09-28): a new context per entry is a new Metal
# queue and a pipeline load per call. Same kernels, same launches, same order
# on one stream, and every entry still synchronizes before it returns, so no
# bit moves. This module is compiled into ONE GPU binding, so the slot name
# (per module and tier) is that binding's own.
comptime _FAMILY_CTX = "MojolearnKernelMethodsContextIdenticalV3" if _CTX_MODE == _CTX_IDENTICAL else "MojolearnKernelMethodsContextOtherV3"


# TOMBSTONE: MOJOLEARN_FAMILY_CTX_PER_CALL (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 26b4b3147a.
# Restore: git apply experiments/removed/MOJOLEARN_FAMILY_CTX_PER_CALL.patch; record in docs/TOMBSTONES.md.
def _family_ctx() raises -> DeviceContext:
    """The binding's process-lifetime context."""
    return neural_ctx[_FAMILY_CTX]()

from cholesky.checks.potrf import (
    CHOL_ELEM_TPB,
    CHOL_PANEL_TPB,
)
from cholesky.checks.trsm import CHOL_SOLVE_TPB
from core.device_plan import device_plan_current
from core.identity_trace import IdentityTrace
from model_selection.device_query_x import DeviceQueryX
from x_decomp.jacobi_eigh_device import (
    JACOBI_SWEEPS,
    JACOBI_TOL,
    JACOBI_ROT_TPB,
    jacobi_eigh_kernel,
)
from x_decomp.pca import (
    SIGNFLIP_TPB,
    sign_flip_kernel,
)
from gemm.checks.gemm_identical import (
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.fast_matrix_units import GEMM_FAST_MAX_MATMUL
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_NVIDIA
from kernel_methods.checks.kernel_matrix import (
    KM_KERNEL_LINEAR,
    KM_KERNEL_PRECOMPUTED,
    KM_KERNEL_CHI2,
    KM_KERNEL_ADDITIVE_CHI2,
    KM_TPB,
    km_kernel_matrix,
    km_kernel_name,
    km_kernel_workspace_floats,
    km_validate_kernel_params,
    km_validate_matrix,
)
from kernel_methods.checks.random_features import (
    KM_RF_TPB,
    km_basis_indices,
    km_basis_indices_device,
    km_gather_rows_kernel,
    km_feature_map_epilogue,
    km_feature_scale,
    km_random_offsets,
    km_random_weights,
    km_weight_sigma,
)
from kernel_methods.impl.distance.kernel_matrices import KM_EPILOGUE_TPB
from kernel_methods.impl.kernel_ridge.kernel_ridge import (
    KRR_RIDGE_TPB,
    add_ridge_diag,
    kernel_ridge_solve,
    kernel_ridge_workspace_floats,
)
from checks.numerics import ftz, identical_div, identical_sqrt
from core.soft_f64 import sf64_from_f32, sf64_sqrt, sf64_to_f32
from checks.numerics import NUMERIC_FAST as _NUMERIC_FAST
from core.device_scan import device_classify_nonfinite, device_first_nonfinite
from core.input_device import device_buffer_any_negative
from kernel_methods.km_chi2_refusal import km_chi2_refuse
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from svm.impl.svm_parameter import KernelParams
from x_decomp.cells import F32Ptr
from x_decomp.eigh_scale import enqueue_es_scale, enqueue_es_unscale, enqueue_es_unscale_diag
from x_decomp.rr import RR_EIGH_SWEEPS, RR_OFF_TPB, rr_converged, rr_fro_kept
from x_decomp.rr import rr_block, rr_cs, rr_vrow
from core.classical_identical_controls.linear_controls import C25_PROJECTION_REUSE
from kernel_methods.rbf_fused import (
    classical_projection_kernel,
    RBF_FUSED_MAX_D,
    RBF_FUSED_TPB,
    rbf_fused_project_kernel,
    rbf_fused_transform_kernel,
)
from core.device_zero import enqueue_fill
from x_decomp.jacobi_par import (
    PJ_TPB,
    eigh_par_cs_kernel,
    eigh_par_off_fold_kernel,
    eigh_par_off_part_kernel,
    eigh_par_update_kernel,
    pj_identity_kernel,
)

#: Stage timers: `-D MOJOLEARN_STAGE_TIMES` builds print stage walls; default
#: builds compile them out. Before (lane envgate-classical-deviceplan,
#: plan ENV_GATES_2026-11-15 (git history)): a getenv per fit / call.
comptime STAGE_TIMES_ON = is_defined["MOJOLEARN_STAGE_TIMES"]()

#: The opt-in host Jacobi for Nystroem's eigenproblem (`-D MOJOLEARN_NYS_HOST_EIGH`)
#: was removed (hr-optin-flags): the eigendecomposition runs on the device.

# TOMBSTONE: MOJOLEARN_RBF_FUSED (unmeasured Apple FAST opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at eb41bfa927.
# Restore: git apply experiments/removed/MOJOLEARN_RBF_FUSED.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_RBF_FUSED: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


#: fam-kernel-gp (2026-10-04), IDENTICAL, ON by default (FAST keeps the GEMM;
#: the host column, `km_host_oracle.mojo::KMH_RBF_FUSED`, follows the same
#: gate): RBFSampler.transform at n_features <= RBF_FUSED_MAX_D computes
#: the projection as ONE chain per cell over the features ascending
#: (`identical_mul_add`, rounded each step) and, when no trace
#: needs the projection as its own stage, the offset, cosine
#: and scale in the same kernel: one launch and one write of the
#: n x n_components matrix where the GEMM route made a workspace, the GEMM's
#: launches, and a second pass for the epilogue. BITS CHANGE at
#: n_features <= 64 (the projection's fold is the ascending chain, not the
#: GEMM profile's): NVIDIA, AMD and Apple run the same kernel and the host
#: column runs the same chain. A chain of at most 64 fused multiply-adds is
#: as accurate as the GEMM's fold at that length.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, no A/B recorded beside the defaults) deleted 2026-11-15 by lane/expdel2-19-kernel (non-owner; owner expdel2-37-series) in this file; code recoverable at d55d80a7d4.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-19-kernel.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_RBF_FUSED_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at f2f200fc1b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RBF_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
comptime RBF_IDN_FUSED = _CTX_MODE == _CTX_IDENTICAL


def _rbf_idn_fused_launch(
    ctx: DeviceContext,
    mut dp: DeviceBuffer[DType.float32],
    mut dx: DeviceBuffer[DType.float32],
    mut dw: DeviceBuffer[DType.float32],
    mut db: DeviceBuffer[DType.float32],
    n_rows: Int,
    d: Int,
    dd: Int,
    scale: Float32,
    whole: Bool,
) raises:
    """RBF_IDN_FUSED's launch: the whole transform (`whole`) or the
    projection alone, one thread per cell. ASYNCHRONOUS."""
    # C25_PROJECTION_REUSE (IDENTICAL default; restored 2026-10-10 from the tombstone patch
    # after grid pass 2, vendor geo-mean 0.903x, worst 0.983x; _OFF restores the per-cell
    # kernels below): four rows per thread reuse each projection weight.
    var grid = (n_rows * dd + RBF_FUSED_TPB - 1) // RBF_FUSED_TPB
    comptime if C25_PROJECTION_REUSE:
        var groups = ((n_rows + 3) // 4) * dd
        if whole:
            ctx.enqueue_function[classical_projection_kernel[True]](
                dp.unsafe_ptr(), dx.unsafe_ptr(), dw.unsafe_ptr(), db.unsafe_ptr(), Int32(n_rows), Int32(d), Int32(dd), scale,
                grid_dim=(groups + RBF_FUSED_TPB - 1) // RBF_FUSED_TPB, block_dim=RBF_FUSED_TPB,
            )
        else:
            ctx.enqueue_function[classical_projection_kernel[False]](
                dp.unsafe_ptr(), dx.unsafe_ptr(), dw.unsafe_ptr(), db.unsafe_ptr(), Int32(n_rows), Int32(d), Int32(dd), scale,
                grid_dim=(groups + RBF_FUSED_TPB - 1) // RBF_FUSED_TPB, block_dim=RBF_FUSED_TPB,
            )
        return
    if whole:
        ctx.enqueue_function[rbf_fused_transform_kernel](
            dp.unsafe_ptr(), dx.unsafe_ptr(), dw.unsafe_ptr(), db.unsafe_ptr(),
            Int32(n_rows), Int32(d), Int32(dd), scale,
            grid_dim=(grid, 1, 1),
            block_dim=(RBF_FUSED_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[rbf_fused_project_kernel](
            dp.unsafe_ptr(), dx.unsafe_ptr(), dw.unsafe_ptr(),
            Int32(n_rows), Int32(d), Int32(dd),
            grid_dim=(grid, 1, 1),
            block_dim=(RBF_FUSED_TPB, 1, 1),
        )


# ===========================================================================
# Buffer plumbing. `_upload` is core/transfer.mojo's in-place upload (lane
# fx-transfer-helpers, 2026-11-18) and, under `KM_IDN_BULK_DOWNLOAD`,
# `_download` is its download (lane fx-dup-next, 2026-11-19). The other tier
# keeps its own form, including the `_ = h^` that keeps the host buffer alive
# past its `.unsafe_ptr()` (`[[mojo-buffer-freed-at-last-use]]`).
# ===========================================================================


@always_inline
def _upload(
    ctx: DeviceContext, values: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): read in place
    # from the caller's list; the pinned staging buffer and its host copy per
    # call are gone. One wait, as before.
    return transfer_upload_list[DType.float32](ctx, values, len(values), len(values))


#: lane apple-fast-gap-kapprox2 (2026-10-03), the FAST + Apple default since
#: its M3 A/B kap2-km-ptrin-rbf-istella (rbf-sampler istella 121 -> 94 ms,
#: kernel_rel_error identical):
#: the transforms' X goes to the
#: device straight from the caller's memory (one raw host-pointer copy,
#: 1.6-2.4 ms per 64 MB on Apple) and its finiteness is scanned there
#: (`device_first_nonfinite`), instead of an owned host copy of X
#: (`read_f32`, fresh pages), a serial host finiteness walk and a second
#: copy into a fresh pinned stage (`_upload`). The same X words reach the
#: same kernels: bit-inert; the same refusal text.
#:
#: fam-kernel-gp (2026-10-04): IDENTICAL takes the same route on every
#: vendor, ON by default (`KM_IDN_PTR_IN`). The
#: transforms' X is the one large operand (n_rows x n_features), and it
#: crossed host memory three times on one thread before the first launch.
# TOMBSTONE: MOJOLEARN_IDN_KM_PTR_IN_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at d6e7cef9f2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KM_PTR_IN_OFF.patch; record in docs/TOMBSTONES.md.
comptime KM_IDN_PTR_IN = _CTX_MODE == _CTX_IDENTICAL
# TOMBSTONE: MOJOLEARN_KM_FAST_PTR_IN_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 484c3ee4ab.
# Restore: git apply experiments/removed/MOJOLEARN_KM_FAST_PTR_IN_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_KM_FAST_PTR_IN` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime KM_FAST_PTR_IN = (KM_IDN_PTR_IN or (_CTX_MODE == _NUMERIC_FAST and TARGET_HAS_APPLE_GPU)) or CF_KM_FAST_PTR_IN

#: fam-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (FAST keeps the appends): `_download` fills a list of the final length 8 floats a step instead of n
#: appends into a growing one. The same words: no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_KM_BULK_DOWNLOAD_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 1a2458c687.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KM_BULK_DOWNLOAD_OFF.patch; record in docs/TOMBSTONES.md.
comptime KM_IDN_BULK_DOWNLOAD = _CTX_MODE == _CTX_IDENTICAL
#: The pinned download stages of this module and tier (core/transfer.mojo).
comptime _KM_XFER_POOL = "MojolearnKernelMethodsTransferStagesIdenticalV1" if _CTX_MODE == _CTX_IDENTICAL else "MojolearnKernelMethodsTransferStagesOtherV1"


def krr_chi2_fold_check(ctx: DeviceContext, x: DeviceBuffer[DType.float32], xaddr: Int, n: Int,
                        kp: KernelParams) raises:
    """THE FOLD X WORD (core/fold_x_device.mojo, lane vdf-scope-linear3): the
    KernelRidge member tests x >= 0 for the chi2 kernels on host words
    (core/kernel_ridge_member.mojo `_tested`); a fold slot (`xaddr < 0`) is
    tested here, on the device copy X already has, after its finite words,
    in the member's wording. Host words: nothing (the member tested them)."""
    if xaddr >= 0 or not (kp.kernel == KM_KERNEL_CHI2 or kp.kernel == KM_KERNEL_ADDITIVE_CHI2):
        return
    if device_buffer_any_negative(ctx, x, n):
        km_chi2_refuse("KernelRidge")


def nys_chi2_fold_check(ctx: DeviceContext, x: DeviceBuffer[DType.float32], xaddr: Int, n: Int,
                        kernel: Int) raises:
    """`krr_chi2_fold_check` for Nystroem (lane vdf-scope-linear3): a fold
    slot's x >= 0 test of the chi2 kernels on the device copy `_upload_checked`
    made (finite already), in the member's wording (core/kernel_approx_member.mojo
    `_x` tests host words)."""
    if xaddr >= 0 or not (kernel == KM_KERNEL_CHI2 or kernel == KM_KERNEL_ADDITIVE_CHI2):
        return
    if device_buffer_any_negative(ctx, x, n):
        km_chi2_refuse("Nystroem")


def _upload_checked(ctx: DeviceContext, xaddr: Int, n_rows: Int, n_cols: Int, what: String) raises -> DeviceBuffer[
    DType.float32
]:
    """`km_validate_matrix` + `_upload` for X at a caller's host address
    (KM_FAST_PTR_IN): shape refused on the host, NaN / infinity on the
    device, with `km_validate_matrix`'s messages."""
    if n_rows <= 0 or n_cols <= 0:
        raise Error(what + ": need positive dimensions, got " + String(n_rows) + " x " + String(n_cols))
    var n = n_rows * n_cols
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    # THE FOLD X WORD (core/fold_x_device.mojo, lane vdf-scope-linear2): a
    # negative address names a member fold's rows in a device store slot.
    fold_x_fill(ctx, buf, xaddr, n)
    var bad = device_first_nonfinite(ctx, buf, n)
    if bad >= 0:
        if device_classify_nonfinite(ctx, buf, bad):
            raise Error(what + ": NaN at flat index " + String(bad) + "; remove or impute it first")
        raise Error(what + ": infinity at flat index " + String(bad) + "; remove or impute it first")
    return buf^


def _download_into[out_origin: MutOrigin, //](
    ctx: DeviceContext,
    mut src: DeviceBuffer[DType.float32],
    output: MutPointer[Float32, out_origin],
    n: Int,
) raises:
    """A device result into the caller's memory: one device-to-host copy
    (cpu-gpu-cleanup c-gp-kernel: the staged copy over host threads and
    the opt-in mapped copy are gone)."""
    if n <= 0:
        return
    var sub = src.create_sub_buffer[DType.float32](0, n)
    ctx.enqueue_copy(dst_ptr=output, src_buf=sub)
    ctx.synchronize()
    _ = sub^


def _download(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    comptime if KM_IDN_BULK_DOWNLOAD:
        # core/transfer.mojo (lane fx-dup-next, 2026-11-19): the copy engine
        # writes the list's own words; from DOWNLOAD_STAGE_MIN floats (an
        # n x n kernel matrix or factor from n = 1024) through the two pooled
        # pinned stages. Gone: a pinned host buffer of the whole result per
        # call and a second pass over it on one host thread.
        return transfer_download_f32_list[_KM_XFER_POOL](ctx, buf, n)
    var h = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=buf)
    ctx.synchronize()
    var out = List[Float32]()
    for i in range(n):
        out.append(h.unsafe_ptr().unsafe_load(i))
    _ = h^
    return out^


# ===========================================================================
# KernelRidge
# ===========================================================================


@fieldwise_init
struct KernelRidgeModel(Movable):
    """`sklearn.kernel_ridge.KernelRidge` and `cuml.kernel_ridge.KernelRidge`
    after `fit`, plus everything a caller must not have to recompute."""

    var dual_coef: List[Float32]
    """`dual_coef_`, `n_samples x n_targets` row-major."""

    var x_fit: List[Float32]
    """`X_fit_`, `n_samples x n_features` row-major. **PREDICT NEEDS IT**, and
    theirs keeps it for the same reason: a kernel method has no finite
    parameter vector, so the training data IS part of the model."""

    var n_samples: Int
    var n_features: Int
    var n_targets: Int

    var kernel: Int
    var degree: Int
    var gamma: Float64
    var coef0: Float64
    """The `KernelParams` fields, unpacked. Unpacked rather than held as a
    `KernelParams` so the struct stays `Movable` without depending on another
    lane's conformances, and so a caller reading `model.gamma` does not have
    to know which struct it came from."""

    var alpha: Float32
    """The ridge that was added, by value. DEVIATION 1660: this IS the ridge,
    and the Cholesky profile's jitter was `+0.0`."""

    var info: Int
    """LAPACK's `info` from the factorization: 0, or the order of the leading
    minor that failed, and `dual_coef` is then the least-squares solution."""


def kernel_ridge_params(model: KernelRidgeModel) -> KernelParams:
    """The model's kernel parameters, re-packed. One place that knows the
    field order, so `predict` and the checks cannot disagree with `fit`."""
    return KernelParams(
        model.kernel, model.degree, model.gamma, model.coef0
    )


#: SCHEDULING: one thread per kernel-matrix cell.
comptime KRR_WEIGHT_TPB = 256


def krr_weight_kernel(
    k_io: MutPointer[Float32, MutAnyOrigin],
    s: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`K *= outer(sw, sw)` (scikit-learn `_solve_cholesky_kernel`'s
    weighted arm), one thread per cell, in float32: `ftz(ftz(K_ij) *
    ftz(ftz(s_i) * ftz(s_j)))`, the pair product rounded first. DEVIATION
    1688: theirs forms the outer product and the scaled cell in float64 and
    rounds once; this rounds twice, on every vendor the same way
    (`krr_weight_cell`, the one body the host column calls)."""
    var n = Int(n_in)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= n * n:
        return
    var i = idx // n
    var j = idx - i * n
    k_io.unsafe_store(idx, krr_weight_cell(k_io.unsafe_load(idx), s.unsafe_load(i), s.unsafe_load(j)))


#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (the host loops are gone): the
#: weighted fit's `y * sw[:, None]` and `dual_coef *= sw[:, None]` run as one
#: launch each on the resident buffers (`krr_scale_rows_kernel`, one thread
#: per cell, `krr_scale_rows`'s line) instead of two host loops over n x t
#: cells around the device solve. One multiplication per cell rounded once
#: either way: no bit moves, and `kmh_scale_rows` stays the host column.
#: cpu2-l6-bindings: ON on EVERY tier (FAST included); the host loops were
#: CPU work on a GPU route.
# TOMBSTONE: MOJOLEARN_IDN_KRR_DEV_SCALE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0765c7997d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KRR_DEV_SCALE_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime KRR_IDN_DEV_SCALE removed; always True, nothing read it.)

#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default: KernelRidge fit and
#: predict read X, y, X_fit and the dual from the caller's memory straight
#: to the device, X and y are scanned for NaN / infinity there
#: (`_upload_checked`) and the result is copied into the caller's output,
#: instead of an owned host copy of every operand (`read_f32`), a serial
#: host finiteness walk, a staged second copy (`_upload`), a host list of
#: the result and a model copy of X. The same words reach the same
#: kernels: no bit moves; the same refusal texts.
#:
#: cpu2-l6-bindings (2026-10-04): the pointer route is the default on EVERY
#: tier and vendor (FAST included), so no fast build stages X, y or the
#: sample-weight factors through host lists. Same kernels at the same
#: default scheduling as the list route: FAST bits do not move either.
# TOMBSTONE: MOJOLEARN_IDN_KRR_PTR_IN_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 25dea25b3b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_KRR_PTR_IN_OFF.patch; record in docs/TOMBSTONES.md.
# KRR_IDN_PTR_IN stays as a constant: kernel_methods/native_descriptor_dispatch.mojo reads it.
comptime KRR_IDN_PTR_IN = True

#: SCHEDULING: one thread per target cell.
comptime KRR_SCALE_TPB = 256


def krr_scale_rows_kernel(
    v_io: MutPointer[Float32, MutAnyOrigin],
    s: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    t_in: Int32,
):
    """`krr_scale_rows` in place, one thread per cell (i, c):
    `ftz(ftz(v) * ftz(s_i))`."""
    var t = Int(t_in)
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if idx >= Int(n_in) * t:
        return
    var i = idx // t
    v_io.unsafe_store(idx, ftz(ftz(v_io.unsafe_load(idx)) * ftz(s.unsafe_load(i))))


#: SCHEDULING: one thread per row.
comptime KRR_SQRT_W_TPB = 256


def krr_sqrt_weights_kernel(
    w: MutPointer[UInt64, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """cpu2-l6-bindings: the per-row factor `sqrt(sample_weight)`, the
    binary64 square root of each weight rounded once to float32, on the
    device (`core/soft_f64.mojo`: `sf64_sqrt` is correctly rounded and
    `sf64_to_f32` is round-to-nearest-even, the host loop's
    `Float32(sqrt(w))` word for word; the Apple GPU has no float64). A
    negative weight gives NaN and the caller's device scan refuses it."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i, sf64_to_f32(sf64_sqrt(w.unsafe_load(i))))


def krr_sqrt_weights_f32_kernel(
    w: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`krr_sqrt_weights_kernel` of float32 weights (lane w1090f): each
    widened exactly to binary64 first, the cast the host makes of them, so
    the factor is the same word."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i, sf64_to_f32(sf64_sqrt(sf64_from_f32(w.unsafe_load(i)))))


def _krr_sqrt_weights_dev(
    ctx: DeviceContext, waddr: Int, n: Int
) raises -> DeviceBuffer[DType.float32]:
    """The factors from the caller's float64 weights at `waddr`: one
    upload, one launch, and `krr_validate_weights`' refusal (finite and
    >= 0) as a device scan; one Int32 per block is read back, never the
    data. A negative `waddr` (lane w1090f): the slot of n float32 weights
    that word names, copied on the device."""
    if n <= 0 or n > 2147483647:
        raise Error("kernel_ridge_fit_host: sample weight count out of range")
    var dsw = ctx.enqueue_create_buffer[DType.float32](n)
    var bad = 0
    if waddr < 0:
        var dw32 = ctx.enqueue_create_buffer[DType.float32](n)
        fold_x_fill(ctx, dw32, waddr, n)
        ctx.enqueue_function[krr_sqrt_weights_f32_kernel](
            dw32.unsafe_ptr(), dsw.unsafe_ptr(), Int32(n),
            grid_dim=((n + KRR_SQRT_W_TPB - 1) // KRR_SQRT_W_TPB, 1, 1),
            block_dim=(KRR_SQRT_W_TPB, 1, 1),
        )
        bad = device_first_nonfinite(ctx, dsw, n)  # (waits)
        _ = dw32^
    else:
        var dw = ctx.enqueue_create_buffer[DType.uint64](n)
        ctx.enqueue_copy(
            dst_buf=dw, src_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=waddr)
        )
        ctx.enqueue_function[krr_sqrt_weights_kernel](
            dw.unsafe_ptr(), dsw.unsafe_ptr(), Int32(n),
            grid_dim=((n + KRR_SQRT_W_TPB - 1) // KRR_SQRT_W_TPB, 1, 1),
            block_dim=(KRR_SQRT_W_TPB, 1, 1),
        )
        bad = device_first_nonfinite(ctx, dsw, n)  # (waits)
        _ = dw^
    if bad >= 0:
        raise Error(
            "kernel_ridge_fit_host: sample weight factor " + String(bad)
            + " is negative or not finite; refused by name"
        )
    return dsw^


def _krr_scale_rows_dev(
    ctx: DeviceContext,
    mut v: DeviceBuffer[DType.float32],
    mut s: DeviceBuffer[DType.float32],
    n: Int,
    t: Int,
) raises:
    """Launch `krr_scale_rows_kernel` over the n x t cells of `v`. ASYNCHRONOUS."""
    if n <= 0 or t <= 0:
        return
    ctx.enqueue_function[krr_scale_rows_kernel](
        v.unsafe_ptr(), s.unsafe_ptr(), Int32(n), Int32(t),
        grid_dim=((n * t + KRR_SCALE_TPB - 1) // KRR_SCALE_TPB, 1, 1),
        block_dim=(KRR_SCALE_TPB, 1, 1),
    )


def krr_inverse_values_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    values: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    stride_in: Int32,
):
    """One thread per eigenvalue c (values[c * stride]): dst[c] = 1 / it, or 0 where it is 0 beside the largest
    (`krr_inverse_value`, the host column's line)."""
    var n = Int(n_in)
    var stride = Int(stride_in)
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= n:
        return
    var top = Float32(0.0)
    for j in range(n):
        var mj = _nys_abs_bits(values.unsafe_load(j * stride))
        if mj > top:
            top = mj
    dst.unsafe_store(c, krr_inverse_value(values.unsafe_load(c * stride), top, n))


def _krr_inverse_values(
    ctx: DeviceContext,
    mut dst: DeviceBuffer[DType.float32],
    mut values: DeviceBuffer[DType.float32],
    n: Int,
    stride: Int,
) raises:
    """`krr_inverse_values_kernel`'s launch. ASYNCHRONOUS."""
    ctx.enqueue_function[krr_inverse_values_kernel](
        dst.unsafe_ptr(), values.unsafe_ptr(), Int32(n), Int32(stride),
        grid_dim=((n + NYS_ORDER_TPB - 1) // NYS_ORDER_TPB, 1, 1),
        block_dim=(NYS_ORDER_TPB, 1, 1),
    )


def _krr_least_squares(
    ctx: DeviceContext,
    mut dk: DeviceBuffer[DType.float32],
    mut dy: DeviceBuffer[DType.float32],
    n: Int,
    t: Int,
    alpha: Float32,
    mut trace: IdentityTrace,
) raises:
    """scikit-learn's answer where K + alpha I does not factor (`_solve_cholesky_kernel`, sklearn/linear_model/_ridge.py:
    `linalg.lstsq(K, y)[0]`): the least-squares solution of smallest norm. The matrix is symmetric, so it is
    Q diag(1 / lambda) Q^T y over the eigenvalues that are not zero to working precision. `dk`: K without the ridge,
    n x n, consumed; `dy`: y, replaced by the solution. Only a fit whose factorization failed pays it."""
    add_ridge_diag(ctx, dk, n, alpha)
    var dvec = ctx.enqueue_create_buffer[DType.float32](n * n)
    var dinfo = ctx.enqueue_create_buffer[DType.float32](3)
    var values = List[Float32]()
    var vectors = List[Float32]()
    try:
        _ = _nystroem_device_eigh(ctx, dk, dvec, dinfo, n, trace, values, vectors, not NYS_IDN_DEV_ORDER)
    except error:
        raise Error("KernelRidge: the least-squares solution of a singular kernel matrix: " + String(error))
    # the eigenvalues lie on dk's diagonal, or came home (a `fast` solver that leaves dk as it was)
    var home = len(values) == n
    var dval = _upload(ctx, values) if home else ctx.enqueue_create_buffer[DType.float32](1)
    var dinv = ctx.enqueue_create_buffer[DType.float32](n)
    if home:
        _krr_inverse_values(ctx, dinv, dval, n, 1)
    else:
        _krr_inverse_values(ctx, dinv, dk, n, n + 1)
    var dw = ctx.enqueue_create_buffer[DType.float32](n * t)
    var gws = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(n, t, n))
    ctx.synchronize()
    _nys_gemm_into(ctx, dw, dvec, dy, gws, n, t, n, OP_TN)
    ctx.synchronize()
    _krr_scale_rows_dev(ctx, dw, dinv, n, t)
    _nys_gemm_into(ctx, dy, dvec, dw, gws, n, t, n, OP_NN)
    ctx.synchronize()
    trace.record_device(ctx, "krr.least_squares", dy, n * t)
    _ = dvec^
    _ = dinfo^
    _ = dval^
    _ = dinv^
    _ = dw^
    _ = gws^


def _krr_form_again(
    ctx: DeviceContext,
    kp: KernelParams,
    mut dk: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    n: Int,
    d: Int,
    mut na: DeviceBuffer[DType.float32],
    mut nb: DeviceBuffer[DType.float32],
    mut kws: DeviceBuffer[DType.float32],
    mut dsw: DeviceBuffer[DType.float32],
    weighted: Bool,
    elem_tpb: Int,
) raises:
    """The kernel matrix the factorization overwrote, by the fit's own launches (the given matrix or
    `km_kernel_matrix`, then the weights). Only a fit whose factorization failed pays it."""
    if kp.kernel == KM_KERNEL_PRECOMPUTED:
        ctx.enqueue_copy(dst_buf=dk, src_buf=x)
    else:
        var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
        km_kernel_matrix(ctx, kp, dk, x, x, n, n, d, na, nb, kws, elem_tpb, True, plan=km_plan)
    if weighted:
        ctx.enqueue_function[krr_weight_kernel](
            dk.unsafe_ptr(), dsw.unsafe_ptr(), Int32(n),
            grid_dim=((n * n + KRR_WEIGHT_TPB - 1) // KRR_WEIGHT_TPB, 1, 1),
            block_dim=(KRR_WEIGHT_TPB, 1, 1),
        )
    ctx.synchronize()


def krr_target_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    dst_stride_in: Int32,
    dst_at_in: Int32,
    src_stride_in: Int32,
    src_at_in: Int32,
):
    """One target's column between the n x t targets and a buffer of its own, one thread per row:
    dst[i * dst_stride + dst_at] = src[i * src_stride + src_at]."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i * Int(dst_stride_in) + Int(dst_at_in), src.unsafe_load(i * Int(src_stride_in) + Int(src_at_in)))


def _krr_target(
    ctx: DeviceContext,
    mut dst: DeviceBuffer[DType.float32],
    mut src: DeviceBuffer[DType.float32],
    n: Int,
    dst_stride: Int,
    dst_at: Int,
    src_stride: Int,
    src_at: Int,
) raises:
    """`krr_target_kernel`'s launch. ASYNCHRONOUS."""
    ctx.enqueue_function[krr_target_kernel](
        dst.unsafe_ptr(), src.unsafe_ptr(), Int32(n), Int32(dst_stride), Int32(dst_at), Int32(src_stride), Int32(src_at),
        grid_dim=((n + KRR_SCALE_TPB - 1) // KRR_SCALE_TPB, 1, 1),
        block_dim=(KRR_SCALE_TPB, 1, 1),
    )


def _krr_solve_each(
    ctx: DeviceContext,
    mut dk: DeviceBuffer[DType.float32],
    mut dy: DeviceBuffer[DType.float32],
    mut cws: DeviceBuffer[DType.float32],
    n: Int,
    t: Int,
    alphas: List[Float32],
    mut trace: IdentityTrace,
) raises:
    """One penalty a target (scikit-learn's `_solve_cholesky_kernel`, its last arm): K + alpha_c I factored and solved
    for column c of `dy`, in place. The targets of one penalty share its factorization (`krr_penalty_groups`): a
    right-hand side is solved in its own thread, so its words are the ones it has alone. K is formed once: `dk` is
    given back from a copy before each later penalty. The copy and the columns' buffer are made only for a fit whose
    alpha is an array of different values."""
    var groups = krr_penalty_groups(alphas)
    var widest = 1
    for g in range(len(groups)):  # small-loop(the different penalties)
        widest = max(widest, len(groups[g]))
    var kept = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_copy(dst_buf=kept, src_buf=dk)
    var dcol = ctx.enqueue_create_buffer[DType.float32](n * widest)
    var singular = False
    for g in range(len(groups)):  # driver-loop: over the different penalties, one factorization each
        if g > 0:
            ctx.enqueue_copy(dst_buf=dk, src_buf=kept)
        var held = len(groups[g])
        for j in range(held):  # driver-loop: over the penalty's targets
            _krr_target(ctx, dcol, dy, n, held, j, t, groups[g][j])
        if kernel_ridge_solve(
            ctx, dk, dcol, cws, n, held, alphas[groups[g][0]], trace,
            CHOL_PANEL_TPB, CHOL_ELEM_TPB, CHOL_SOLVE_TPB, KRR_RIDGE_TPB,
        ) != 0:
            singular = True
            break
        for j in range(held):  # driver-loop: over the penalty's targets
            _krr_target(ctx, dy, dcol, n, t, groups[g][j], held, j)
    ctx.synchronize()
    _ = kept^
    _ = dcol^
    if singular:
        raise krr_target_singular()


def _krr_validate_alpha(alpha: Float32) raises:
    """`kernel_ridge_fit_host`'s alpha refusals (NaN, negative)."""
    if alpha != alpha:
        raise Error("kernel_ridge_fit_host: alpha is NaN; refused by name")
    if alpha < Float32(0.0):
        raise Error(
            "kernel_ridge_fit_host: alpha must be non-negative, got a"
            " negative value. scikit-learn's own parameter constraint is"
            " Interval(Real, 0, None, closed='left') and a negative ridge"
            " SUBTRACTS from the diagonal, which can turn a positive"
            " definite kernel matrix indefinite and make the Cholesky fail"
            " on data that is perfectly well conditioned. Pass alpha >= 0."
        )


def _upload_ptr(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """`n` floats at a caller's host address onto the device, unchecked (a
    fitted array the list route did not validate either). The copy is
    waited on here: the caller's memory is read before this returns. A
    negative `addr` is a slot's word (core/fold_x_device.mojo), copied on
    the device and waited on too (lane w1090f)."""
    var buf = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    if addr < 0:
        fold_x_fill(ctx, buf, addr, n)
        ctx.synchronize()
    elif n > 0:
        var sub = buf.create_sub_buffer[DType.float32](0, n)
        ctx.enqueue_copy(dst_buf=sub, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=addr))
        ctx.synchronize()
        _ = sub^
    return buf^


def krr_validate_weights(sw: List[Float32], n: Int) raises:
    """The per-row sqrt(sample_weight) factors: n of them, finite, >= 0."""
    if len(sw) != n:
        raise Error(
            "kernel_ridge_fit_host: sample weight factors hold "
            + String(len(sw)) + " values, X has " + String(n) + " rows"
        )
    for i in range(n):
        var v = sw[i]
        if not (v >= Float32(0.0)) or v > Float32(3.4028234663852886e38):
            raise Error(
                "kernel_ridge_fit_host: sample weight factor " + String(i)
                + " is negative or not finite; refused by name"
            )


def kernel_ridge_fit_host(
    x: List[Float32],
    y: List[Float32],
    n_samples: Int,
    n_features: Int,
    n_targets: Int,
    kp: KernelParams,
    alpha: Float32,
    mut trace: IdentityTrace,
    elem_tpb: Int = KM_EPILOGUE_TPB,
    panel_tpb: Int = CHOL_PANEL_TPB,
    chol_elem_tpb: Int = CHOL_ELEM_TPB,
    solve_tpb: Int = CHOL_SOLVE_TPB,
    ridge_tpb: Int = KRR_RIDGE_TPB,
    sw: List[Float32] = List[Float32](),
) raises -> KernelRidgeModel:
    """`KernelRidge.fit(X, y)`: form `K`, ridge it, factor it, solve it.

    Their four lines (`kernel_ridge.py:305-313`), in their order:

        K = self._get_kernel(X)
        dual_coef = _solve_cholesky_kernel(K, y, alpha, sample_weight)
                        .astype(X.dtype, copy=False)
        self.X_fit_ = X
        self.dual_coef_ = dual_coef

    Refuses on the HOST, by name, before any upload (DEVIATION 1686):
    non-finite `X` or `y`, a bad shape, an unsupported kernel, a
    non-positive `gamma` where the kernel needs one, an out-of-range
    `degree`, and a NEGATIVE `alpha`.

    **A NEGATIVE `alpha` IS REFUSED AND scikit-learn's SCHEMA REFUSES IT
    TOO** (`Interval(Real, 0, None, closed="left")`), so this is a
    transcription of their constraint rather than a policy of ours. A ZERO
    `alpha` is ACCEPTED, because it is inside their interval and because the
    exact fixture this lane gates on needs it; at `alpha = 0` on a singular
    kernel the answer is DEVIATION 1662's least-squares solution.
    """
    km_validate_matrix(x, n_samples, n_features, "kernel_ridge X")
    km_validate_matrix(y, n_samples, n_targets, "kernel_ridge y")
    # kernel='precomputed': X IS the n x n kernel matrix (scikit-learn's
    # `pairwise_kernels(X, metric='precomputed')` returns it as given).
    var precomputed = kp.kernel == KM_KERNEL_PRECOMPUTED
    if precomputed:
        if n_features != n_samples:
            raise Error(
                "kernel_ridge_fit_host: kernel='precomputed' needs a square"
                " kernel matrix, got " + String(n_samples) + " x "
                + String(n_features)
            )
    else:
        km_validate_kernel_params(kp, "kernel_ridge")
    var weighted = len(sw) > 0
    if weighted:
        krr_validate_weights(sw, n_samples)
    if alpha != alpha:
        raise Error("kernel_ridge_fit_host: alpha is NaN; refused by name")
    if alpha < Float32(0.0):
        raise Error(
            "kernel_ridge_fit_host: alpha must be non-negative, got a"
            " negative value. scikit-learn's own parameter constraint is"
            " Interval(Real, 0, None, closed='left') and a negative ridge"
            " SUBTRACTS from the diagonal, which can turn a positive"
            " definite kernel matrix indefinite and make the Cholesky fail"
            " on data that is perfectly well conditioned. Pass alpha >= 0."
        )

    var ctx = _family_ctx()

    # DEVIATION 2487: self-kernel operands share one uploaded allocation.
    var xa = _upload(ctx, x)
    # KRR_IDN_DEV_SCALE: the weighted targets are scaled where they lie.
    var dev_scale = weighted
    var dy = _upload(ctx, y)
    var dsw = _upload(ctx, sw) if dev_scale else ctx.enqueue_create_buffer[DType.float32](1)
    if dev_scale:
        _krr_scale_rows_dev(ctx, dy, dsw, n_samples, n_targets)
    trace.record_device(ctx, "krr.input", xa, n_samples * n_features)

    var dk = ctx.enqueue_create_buffer[DType.float32](n_samples * n_samples)
    var na = ctx.enqueue_create_buffer[DType.float32](n_samples)
    var nb = ctx.enqueue_create_buffer[DType.float32](n_samples)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(n_samples, n_samples, n_features)
    )
    ctx.synchronize()

    if precomputed:
        ctx.enqueue_copy(dst_buf=dk, src_buf=xa)
    else:
        # The kernel-method entry reads the calling thread's device plan once; the
        # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
        var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
        km_kernel_matrix(
            ctx, kp, dk, xa, xa, n_samples, n_samples, n_features,
            na, nb, kws, elem_tpb, True,
            plan=km_plan,
        )
    ctx.synchronize()
    trace.record_device(ctx, "krr.kernel", dk, n_samples * n_samples)
    if weighted:
        var ds = _upload(ctx, sw)
        var cells = n_samples * n_samples
        ctx.enqueue_function[krr_weight_kernel](
            dk.unsafe_ptr(), ds.unsafe_ptr(), Int32(n_samples),
            grid_dim=((cells + KRR_WEIGHT_TPB - 1) // KRR_WEIGHT_TPB, 1, 1),
            block_dim=(KRR_WEIGHT_TPB, 1, 1),
        )
        ctx.synchronize()
        trace.record_device(ctx, "krr.weighted", dk, cells)
        _ = ds^

    var cws = ctx.enqueue_create_buffer[DType.float32](
        kernel_ridge_workspace_floats(n_samples)
    )
    ctx.synchronize()
    var info = kernel_ridge_solve(
        ctx, dk, dy, cws, n_samples, n_targets, alpha, trace,
        panel_tpb, chol_elem_tpb, solve_tpb, ridge_tpb,
    )
    ctx.synchronize()

    if info != 0:
        # DEVIATION 1662: the least-squares solution; the caller warns (`info`)
        _krr_form_again(ctx, kp, dk, xa, n_samples, n_features, na, nb, kws, dsw, weighted, elem_tpb)
        _krr_least_squares(ctx, dk, dy, n_samples, n_targets, alpha, trace)

    if dev_scale:
        _krr_scale_rows_dev(ctx, dy, dsw, n_samples, n_targets)
    var dual = _download(ctx, dy, n_samples * n_targets)
    _ = dsw^
    _ = xa^
    _ = dy^
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = cws^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return KernelRidgeModel(
        dual^, x.copy(), n_samples, n_features, n_targets,
        kp.kernel, kp.degree, kp.gamma, kp.coef0, alpha, info,
    )


def kernel_ridge_predict_host(
    model: KernelRidgeModel,
    x_new: List[Float32],
    n_query: Int,
    mut trace: IdentityTrace,
    elem_tpb: Int = KM_EPILOGUE_TPB,
) raises -> List[Float32]:
    """`KernelRidge.predict(X)` (`kernel_ridge.py:337-349`):

        K = self._get_kernel(X, self.X_fit_)
        return cp.dot(K, self.dual_coef_)

    `n_query x n_targets` row-major.

    DEVIATION 1680: `cp.dot` becomes `identical_gemm_into` at `OP_NN` under
    `mojolearn.identical.gemm.fp32.v1`. `linalg.matmul` is REFUSED -- a
    device-wide vendor GEMM's k-split is a per-vendor summation order that
    nothing in this repository can pin, read or check, and here the `k` axis
    is `n_samples`, which is the longest reduction in the whole estimator.
    """
    km_validate_matrix(x_new, n_query, model.n_features, "predict X")
    var kp = kernel_ridge_params(model)
    var n = model.n_samples
    var d = model.n_features
    var t = model.n_targets

    var ctx = _family_ctx()
    var dq = _upload(ctx, x_new)
    var dfit = _upload(ctx, model.x_fit)
    var ddual = _upload(ctx, model.dual_coef)
    var dk = ctx.enqueue_create_buffer[DType.float32](n_query * n)
    var na = ctx.enqueue_create_buffer[DType.float32](n_query)
    var nb = ctx.enqueue_create_buffer[DType.float32](n)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(n_query, n, d)
    )
    var dpred = ctx.enqueue_create_buffer[DType.float32](n_query * t)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(n_query, t, n)
    )
    ctx.synchronize()

    if model.kernel == KM_KERNEL_PRECOMPUTED:
        # X IS the n_query x n_samples cross-kernel matrix.
        ctx.enqueue_copy(dst_buf=dk, src_buf=dq)
    else:
        # The kernel-method entry reads the calling thread's device plan once; the
        # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
        var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
        km_kernel_matrix(
            ctx, kp, dk, dq, dfit, n_query, n, d, na, nb, kws, elem_tpb,
            plan=km_plan,
        )
    ctx.synchronize()
    trace.record_device(ctx, "krr.cross_kernel", dk, n_query * n)

    identical_gemm_into(ctx, dpred, dk, ddual, gws, n_query, t, n, OP_NN)
    ctx.synchronize()
    trace.record_device(ctx, "krr.predictions", dpred, n_query * t)

    var out = _download(ctx, dpred, n_query * t)
    _ = dq^
    _ = dfit^
    _ = ddual^
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = dpred^
    _ = gws^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return out^


def kernel_ridge_fit_ptr_into[out_origin: MutOrigin, //](
    xaddr: Int,
    yaddr: Int,
    n_samples: Int,
    n_features: Int,
    n_targets: Int,
    kp: KernelParams,
    alpha: Float32,
    sw: List[Float32],
    dual_out: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
    waddr: Int,
    alphas: List[Float32],
    members: Int = 1,
) raises -> Tuple[Int, Int32, Int32]:
    """`members` (lane w1431; core/abi/abi_members.mojo): 1, a fit. More: the targets are `members` fits' targets
    side by side (n_targets / members columns each, member after member), each column with its own penalty in
    `alphas` (`_krr_solve_each`: K formed once, one factorization a different penalty, a right-hand side solved in
    its own thread, so a member's words are the ones its lone fit has), and `dual_out` receives the duals MEMBER BY
    MEMBER: member m's n_samples x (n_targets / members) words, row-major, at float 4 m n_samples n_targets / members
    (one gather launch a column on the device, then the one download: no host word is moved twice). A lone fit: one
    compare.
    KRR_IDN_PTR_IN: `kernel_ridge_fit_host` with X and y read from the
    caller's addresses on the device and `dual_coef_` copied into
    `dual_out` (n_samples x n_targets). The same launches in the same order
    as the list route at its default scheduling; the
    weighted arm scales on the device (`krr_scale_rows_kernel`, the host
    loop's line). Returns (info, X's finite word, X's range word): info not 0
    is a fit by least squares (DEVIATION 1662: the caller warns); a flagged X
    returns before any kernel launch and the door refuses it in admit_x's
    wording.

    X (lane a8a) is a `DeviceQueryX` (core/device_query_x.mojo): the host
    words at `xaddr`, or the slot's a negative one names. The status words
    ride back on the stream with the setup drain below: no synchronising
    scan. y is the door's admitted float32 target, tested finite there, one
    copy.

    `waddr` (cpu2-l6-bindings): nonzero is the caller's n float64 sample
    weights, or the word of a slot of n float32 ones; the sqrt factors are
    formed and refused on the device (`_krr_sqrt_weights_dev`) and `sw`
    must then be empty. `yaddr` may be a slot's word too.

    `alphas`: empty, or one penalty a target (`_krr_solve_each`; `alpha` is
    then not read), wherever X, y and the weights lie: the factorizations
    and the columns read this fit's own device copies."""
    if xaddr == 0 or yaddr == 0:
        raise Error("kernel_ridge_fit: null X or y address")
    if n_samples <= 0 or n_features <= 0 or n_targets <= 0:
        raise Error("kernel_ridge X: need positive dimensions, got " + String(n_samples) + " x "
                    + String(n_features) + " with " + String(n_targets) + " targets")
    var ctx = _family_ctx()
    # TOMBSTONE: _upload_checked on the fit X and y (synchronising first-non-finite scans, DEVIATION 1686 text) removed 2026-11-09 by lane a8a-device-x-fit-svm-gp-krr; recoverable at 0ce88411d3 (docs/TOMBSTONES.md).
    var qx = DeviceQueryX(ctx, xaddr, n_samples, n_features)
    var dy = ctx.enqueue_create_buffer[DType.float32](n_samples * n_targets)
    # (lane w1431) the fits of several members: `yaddr` names ONE member's targets, which every member reads; they are
    # laid side by side on the device, a gather launch a column (no host word is written for it)
    if members < 1 or (members > 1 and (len(alphas) != n_targets or n_targets % members != 0)):
        raise Error("kernel_ridge_fit: the fits of several members need one penalty a target and a whole count "
                    + "of targets a member")
    var dper = List[DeviceBuffer[DType.float32]]()  # (one member's targets; none, and no buffer, for a lone fit)
    if members > 1:
        dper.append(ctx.enqueue_create_buffer[DType.float32](n_samples * (n_targets // members)))
        fold_x_fill(ctx, dper[0], yaddr, n_samples * (n_targets // members))
    else:
        fold_x_fill(ctx, dy, yaddr, n_samples * n_targets)  # (a KernelPCA's pre-image targets may lie in a hand-off slot)
    var precomputed = kp.kernel == KM_KERNEL_PRECOMPUTED
    if precomputed:
        if n_features != n_samples:
            raise Error(
                "kernel_ridge_fit_host: kernel='precomputed' needs a square"
                " kernel matrix, got " + String(n_samples) + " x "
                + String(n_features)
            )
    else:
        km_validate_kernel_params(kp, "kernel_ridge")
    if waddr != 0 and len(sw) > 0:
        raise Error("kernel_ridge_fit: weights given twice")
    var weighted = len(sw) > 0 or waddr != 0
    if len(sw) > 0:
        krr_validate_weights(sw, n_samples)
    var dsw: DeviceBuffer[DType.float32]
    if waddr != 0:
        dsw = _krr_sqrt_weights_dev(ctx, waddr, n_samples)
    elif weighted:
        dsw = _upload(ctx, sw)
    else:
        dsw = ctx.enqueue_create_buffer[DType.float32](1)
    var each = len(alphas) > 0
    if not each:
        _krr_validate_alpha(alpha)
    # (lane w1443: made before the first launch over `dper` and `dy`, so that a device without room for them refuses with
    # nothing queued over buffers this frame releases; the same buffers)
    var dk = ctx.enqueue_create_buffer[DType.float32](n_samples * n_samples)
    var na = ctx.enqueue_create_buffer[DType.float32](n_samples)
    var nb = ctx.enqueue_create_buffer[DType.float32](n_samples)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(n_samples, n_samples, n_features)
    )
    var cws = ctx.enqueue_create_buffer[DType.float32](
        kernel_ridge_workspace_floats(n_samples)
    )
    if members > 1:
        # (after the refusals above: nothing is queued over `dper` that a refusal would leave behind)
        var per = n_targets // members
        for m in range(members):  # driver-loop: over the members (their copies of the targets)
            for c in range(per):  # driver-loop: over a member's targets (a gather launch each)
                _krr_target(ctx, dy, dper[0], n_samples, n_targets, m * per + c, per, c)

    if weighted:
        _krr_scale_rows_dev(ctx, dy, dsw, n_samples, n_targets)
    trace.record_device(ctx, "krr.input", qx.x, n_samples * n_features)
    ctx.synchronize()
    _ = len(dper)  # (past the drain: the members' gather launches read it)
    # The setup drain above made X's status words valid: a flagged X is
    # refused by the door before any kernel launch reads it.
    var finite_word = qx.finite_word()
    var range_word = qx.range_word()
    if finite_word != 0 or range_word != 0:
        _ = dsw^
        _ = qx^
        _ = dy^
        _ = dk^
        _ = na^
        _ = nb^
        _ = kws^
        _ = cws^
        # DEVIATION 1946: the context dies LAST, after every value built on it.
        _ = ctx^
        return (0, finite_word, range_word)
    krr_chi2_fold_check(ctx, qx.x, xaddr, n_samples * n_features, kp)

    if precomputed:
        ctx.enqueue_copy(dst_buf=dk, src_buf=qx.x)
    else:
        # The kernel-method entry reads the calling thread's device plan once; the
        # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
        var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
        km_kernel_matrix(
            ctx, kp, dk, qx.x, qx.x, n_samples, n_samples, n_features,
            na, nb, kws, KM_EPILOGUE_TPB, True,
            plan=km_plan,
        )
    trace.record_device(ctx, "krr.kernel", dk, n_samples * n_samples)
    if weighted:
        var cells = n_samples * n_samples
        ctx.enqueue_function[krr_weight_kernel](
            dk.unsafe_ptr(), dsw.unsafe_ptr(), Int32(n_samples),
            grid_dim=((cells + KRR_WEIGHT_TPB - 1) // KRR_WEIGHT_TPB, 1, 1),
            block_dim=(KRR_WEIGHT_TPB, 1, 1),
        )
        trace.record_device(ctx, "krr.weighted", dk, cells)

    # `kernel_ridge_solve`'s `potrf_lower` (one drain inside the factor for
    # `info`, then the download's): the measured 0.8.66 route (lane
    # fable-perf-classical-0855).
    # TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (decided B arm, the executor Cholesky ops; L40S ba08dac006 14 cells B 0.91-1.10x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
    # (with it went the info word, its fill, its copy home and the check
    # after the drain that the B arm's read-free factor needed on every fit)
    var info0 = 0
    if each:
        try:
            _krr_solve_each(ctx, dk, dy, cws, n_samples, n_targets, alphas, trace)
        except error:
            # (lane w1443) the copy of K refused for want of room: the kernel matrix's launches end before the buffers
            # they read are released
            ctx.synchronize()
            raise error^
    else:
        info0 = kernel_ridge_solve(
            ctx, dk, dy, cws, n_samples, n_targets, alpha, trace,
            CHOL_PANEL_TPB, CHOL_ELEM_TPB, CHOL_SOLVE_TPB, KRR_RIDGE_TPB,
        )
    if info0 != 0:
        ctx.synchronize()
        _krr_form_again(ctx, kp, dk, qx.x, n_samples, n_features, na, nb, kws, dsw, weighted, KM_EPILOGUE_TPB)
        _krr_least_squares(ctx, dk, dy, n_samples, n_targets, alpha, trace)
    if weighted:
        _krr_scale_rows_dev(ctx, dy, dsw, n_samples, n_targets)
    if members > 1:
        # (lane w1431) the duals member by member: each column to its member's block, on the device (the column
        # gather `_krr_solve_each` uses, enqueued with no wait), then the one download
        var per = n_targets // members
        var dm = ctx.enqueue_create_buffer[DType.float32](n_samples * n_targets)
        for m in range(members):  # driver-loop: over the members (their blocks of the download)
            for c in range(per):  # driver-loop: over a member's targets (a gather launch each)
                _krr_target(ctx, dm, dy, n_samples, per, m * n_samples * per + c, n_targets, m * per + c)
        _download_into(ctx, dm, dual_out, n_samples * n_targets)
        ctx.synchronize()
        _ = dm^
    else:
        _download_into(ctx, dy, dual_out, n_samples * n_targets)
        ctx.synchronize()
    _ = dsw^
    _ = qx^
    _ = dy^
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = cws^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return (info0, Int32(0), Int32(0))


# REMOVED (audit w1090fa, 2026-12-28): `kernel_ridge_predict_ptr_into`, the per-call upload of the fitted words around
# `kernel_ridge_predict_dev` (provider operation 3): its one caller was the KernelRidge member's MEMBER_ENTRY_TESTS and
# MEMBER_NO_RESIDENT arms, which nothing set. A state's predict is kernel_methods/krr_resident.mojo's. Code at 5480ae27c5.
# TOMBSTONE: _upload_checked on the predict query (synchronising scan, DEVIATION 1686 text) removed 2026-11-09 by lane a7a-device-x-svm-gp-krr; recoverable at 5b5490960d (docs/TOMBSTONES.md).


@always_inline
def _krr_cross_kernel(
    ctx: DeviceContext, kp: KernelParams, mut dk: DeviceBuffer[DType.float32], mut dq: DeviceBuffer[DType.float32],
    mut dfit: DeviceBuffer[DType.float32], n_query: Int, n: Int, d: Int, mut na: DeviceBuffer[DType.float32],
    mut nb: DeviceBuffer[DType.float32], mut kws: DeviceBuffer[DType.float32],
) raises:
    """A predict's K(query, X_fit_) into `dk`, enqueued: the one body of a lone predict and of several members'."""
    if kp.kernel == KM_KERNEL_PRECOMPUTED:
        # X IS the n_query x n_samples cross-kernel matrix.
        ctx.enqueue_copy(dst_buf=dk, src_buf=dq)
        return
    # The kernel-method entry reads the calling thread's device plan once; the
    # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
    var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
    km_kernel_matrix(
        ctx, kp, dk, dq, dfit, n_query, n, d, na, nb, kws, KM_EPILOGUE_TPB,
        plan=km_plan,
    )


def kernel_ridge_predict_members_dev(
    ctx: DeviceContext,
    mut dq: DeviceBuffer[DType.float32],
    mut dfit: DeviceBuffer[DType.float32],
    n: Int,
    d: Int,
    t: Int,
    kp: KernelParams,
    n_query: Int,
    duals: List[Int],
    outs: List[Int],
) raises:
    """`kernel_ridge_predict_dev` for several fits over the same X_fit_ and kernel (lane w1448; core/abi/abi_members.mojo THE
    PREDICTIONS): K(query, X_fit_) is formed ONCE, and each fit's n x t host duals, at `duals`, are multiplied by it in the
    lone predict's own product, of its own shape, so each answer's words are its lone predict's. `outs`: each answer's host
    address or slot's word. The products share one workspace, in the context's order; they and the host answers wait once."""
    var count = len(duals)
    var words = n_query * t
    var dk = ctx.enqueue_create_buffer[DType.float32](n_query * n)
    var na = ctx.enqueue_create_buffer[DType.float32](n_query)
    var nb = ctx.enqueue_create_buffer[DType.float32](n)
    var kws = ctx.enqueue_create_buffer[DType.float32](km_kernel_workspace_floats(n_query, n, d))
    var gws = ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(n_query, t, n))
    var each_dual = List[DeviceBuffer[DType.float32]](capacity=count)
    var each_pred = List[DeviceBuffer[DType.float32]](capacity=count)
    try:
        for m in range(count):  # driver-loop: over the members (their duals there, and room for their answers)
            var dual = ctx.enqueue_create_buffer[DType.float32](n * t)
            ctx.enqueue_copy(dst_buf=dual, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=duals[m]))
            each_dual.append(dual^)
            each_pred.append(ctx.enqueue_create_buffer[DType.float32](words))
        _krr_cross_kernel(ctx, kp, dk, dq, dfit, n_query, n, d, na, nb, kws)
        for m in range(count):  # driver-loop: over the members (one product each)
            identical_gemm_into(ctx, each_pred[m], dk, each_dual[m], gws, n_query, t, n, OP_NN)
            if outs[m] >= 0:
                ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=outs[m]),
                                 src_buf=each_pred[m])
            else:
                fold_x_emit(ctx, each_pred[m], outs[m], words)  # (into the slot; waits)
    finally:
        ctx.synchronize()  # (the queued launches and copies read the buffers below, returned or raised)
    _ = len(each_dual)
    _ = len(each_pred)
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = gws^


def kernel_ridge_predict_dev[out_origin: MutOrigin, //](
    ctx: DeviceContext,
    mut dq: DeviceBuffer[DType.float32],
    mut dfit: DeviceBuffer[DType.float32],
    mut ddual: DeviceBuffer[DType.float32],
    n: Int,
    d: Int,
    t: Int,
    kp: KernelParams,
    n_query: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
) raises:
    """KernelRidge's predict from the query, the fit's X and the
    dual already on the device (lane migrate-classical-b2): the cross
    kernel, the GEMM and the read-back, the same launches in the same
    order. `kernel_methods/krr_resident.mojo` passes the resident fitted
    arrays."""
    var dk = ctx.enqueue_create_buffer[DType.float32](n_query * n)
    var na = ctx.enqueue_create_buffer[DType.float32](n_query)
    var nb = ctx.enqueue_create_buffer[DType.float32](n)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(n_query, n, d)
    )
    var dpred = ctx.enqueue_create_buffer[DType.float32](n_query * t)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(n_query, t, n)
    )
    ctx.synchronize()

    _krr_cross_kernel(ctx, kp, dk, dq, dfit, n_query, n, d, na, nb, kws)
    trace.record_device(ctx, "krr.cross_kernel", dk, n_query * n)
    identical_gemm_into(ctx, dpred, dk, ddual, gws, n_query, t, n, OP_NN)
    trace.record_device(ctx, "krr.predictions", dpred, n_query * t)
    fold_x_emit(ctx, dpred, Int(output), n_query * t)  # (lane w1041: to the host, or into a hand-off slot; waits)
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = dpred^
    _ = gws^


def kernel_ridge_primal_weights(
    model: KernelRidgeModel, target: Int
) raises -> List[Float32]:
    """`w = X^T dual[:, target]`, the PRIMAL weight vector a LINEAR kernel's
    dual solution corresponds to. `n_features` of them.

    NOT AN ESTIMATOR METHOD -- scikit-learn does not expose it and neither
    does cuML -- and it is here because it is what
    `check_kernel_ridge_planted_linear` compares against a plant. HOST,
    float32, ascending, `identical_mul_add` at every seam, which makes it a
    small pinned reduction rather than a convenience.

    MEANINGLESS FOR A NON-LINEAR KERNEL and refused for one by name, because
    the correspondence is a property of the linear kernel and returning a
    number for an RBF fit would invite someone to interpret it.
    """
    if model.kernel != KM_KERNEL_LINEAR:
        raise Error(
            "kernel_ridge_primal_weights: only a LINEAR kernel has primal"
            " weights in the input space; this model's kernel is "
            + km_kernel_name(model.kernel)
            + ". A kernel method's parameter vector lives in the feature"
            " space, which for every other kernel here is not the input"
            " space and for the RBF kernel is infinite dimensional"
        )
    if target < 0 or target >= model.n_targets:
        raise Error(
            "kernel_ridge_primal_weights: target "
            + String(target)
            + " is outside [0, "
            + String(model.n_targets)
            + ")"
        )
    from checks.numerics import identical_mul_add

    var out = List[Float32]()
    for c in range(model.n_features):
        var acc = Float32(0.0)
        for i in range(model.n_samples):
            acc = ftz(
                identical_mul_add(
                    ftz(model.x_fit[i * model.n_features + c]),
                    ftz(model.dual_coef[i * model.n_targets + target]),
                    acc,
                )
            )
        out.append(ftz(acc))
    return out^


# ===========================================================================
# Nystroem
# ===========================================================================


def scale_columns_kernel(
    z_out: MutPointer[Float32, MutAnyOrigin],
    q_in: MutPointer[Float32, MutAnyOrigin],
    sqrt_s: MutPointer[Float32, MutAnyOrigin],
    q_dim_in: Int32,
):
    """`U / xp.sqrt(S)` (`kernel_approximation.py:1070`), one thread per cell.

    **DEVIATION 1689: A DIVIDE, NEVER A RECIPROCAL TIMES.** The obvious
    optimization is to precompute `1 / sqrt(s_k)` once per column and
    multiply, which is one divide instead of `q` per column. It is refused
    for the reason `cholesky/`'s DEVIATION 1643 refuses the same shape:
    a reciprocal-then-multiply is TWO roundings where a divide is ONE, so it
    is a different answer, and RAFT's own `getDiagonalInverseMatrix`
    (`matrix/detail/matrix.cuh:283-295`) is the exact construction that
    lane declined to put on an identity path. It is also what sklearn
    literally writes: `U / xp.sqrt(S)`, a division.

    `sqrt_s` is the CLIPPED square root, computed once on the host through
    `identical_sqrt` and uploaded, so no thread recomputes a square root.

    Eigenvector `k` is COLUMN `k` of a row-major `q x q` matrix, so cell
    `(i, k)` is at `i * q + k` and the divisor depends on `k` alone.
    """
    var q = Int(q_dim_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= q * q:
        return
    var k = t % q
    z_out.unsafe_store(
        t, ftz(identical_div(ftz(q_in.unsafe_load(t)), ftz(sqrt_s.unsafe_load(k))))
    )


@fieldwise_init
struct NystroemModel(Movable):
    """`sklearn.kernel_approximation.Nystroem` after `fit`, plus the two
    intermediate stages theirs discards."""

    var components: List[Float32]
    """`components_`, `n_components x n_features` row-major: the sampled
    training rows themselves."""

    var component_indices: List[Int32]
    """`component_indices_`, the row ids, IN RANK ORDER. Theirs keeps this
    too (`kernel_approximation.py:1073`) and it is what makes a fit
    reproducible from its own record."""

    var normalization: List[Float32]
    """`normalization_`, `n_components x n_components` row-major,
    `Q diag(s^{-1/2}) V` with `V = diag(sign(lambda)) Q^T`, which is
    `Q diag(s^{-1/2}) Q^T` when no eigenvalue is negative. **NOT bitwise
    symmetric** -- see DEVIATION 1674 and `nystroem_transform_host`."""

    var eigenvalues: List[Float32]
    """The SINGULAR VALUES `|lambda|`, DESCENDING, clipped at 1e-12
    (`_singular_value_f32`). Theirs discards these; see this file's header,
    point 3."""

    var eigenvectors: List[Float32]
    """`q x q` row-major, eigenvector `c` in COLUMN `c`, sign-flipped and
    permuted into the eigenvalue order. Theirs discards these too."""

    var n_components: Int
    var n_features: Int
    var kernel: Int
    var degree: Int
    var gamma: Float64
    var coef0: Float64
    var seed: UInt64
    var sweeps: Int
    """How many Jacobi sweeps the device solver executed. NOT a diagnostic:
    `decomposition/checks/jacobi_eigh_device.mojo`'s DEVIATION BLOCK 3
    measured that a one-ulp difference in the convergence quantity changes
    the SWEEP COUNT, and a different sweep count is a different matrix in
    the fifth decimal. Two runs that disagree here are not comparable below
    this stage at all, exactly as two Cholesky runs with different `nb` are
    not."""


def nystroem_params(model: NystroemModel) -> KernelParams:
    return KernelParams(model.kernel, model.degree, model.gamma, model.coef0)


#: lane/apple-fast-kernel (2026-10-02), FAST on Apple only, the default since
#: the M3 A/B kap2-km-nysrr-taxi (lane apple-fast-gap-kapprox2: nystroem taxi
#: 533 -> 190 ms, kernel_rel_error .04561 -> .04503): it solves the q x q basis kernel's
#: eigenproblem with x_decomp/jacobi_par.mojo's round-robin Jacobi (every
#: round's q / 2 disjoint rotations across the grid, two launches a round,
#: the cyclic kernel's convergence test folded on the grid once a sweep,
#: three words read back, no host loop) in place
#: of `jacobi_eigh_kernel`: ONE block of 256 threads running the q (q - 1) / 2
#: rotations of a sweep one after the other behind two barriers each (at the
#: board's q = 256: 32,640 serial rotations a sweep, up to 15 sweeps) while
#: the rest of the GPU idles. A solve that does not converge in
#: NYS_RR_SWEEPS sweeps leaves `dk` untouched and the cyclic kernel runs.
# TOMBSTONE: MOJOLEARN_KERNEL_FAST_NYS_RR_EIGH_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 31c2734614.
# Restore: git apply experiments/removed/MOJOLEARN_KERNEL_FAST_NYS_RR_EIGH_OFF.patch; record in docs/TOMBSTONES.md.
comptime NYS_RR_EIGH = _CTX_MODE != _CTX_IDENTICAL and TARGET_HAS_APPLE_GPU
comptime NYS_RR_SWEEPS = 30


def _pj_blocks(count: Int) -> Int:
    return (count + PJ_TPB - 1) // PJ_TPB if count > 0 else 1


def _nystroem_rr_eigh(
    ctx: DeviceContext,
    mut dk: DeviceBuffer[DType.float32],
    mut dvec: DeviceBuffer[DType.float32],
    q: Int,
    mut eig_diag: List[Float32],
    mut vecs: List[Float32],
) raises -> Int:
    """The round-robin eigh of the q x q matrix in `dk` (`DevExec._eigh_par`
    of x_decomp/device.mojo, on a copy). Converged: `dvec` holds the sign
    flipped eigenvectors (vector c in COLUMN c), `eig_diag` and `vecs` are
    filled, and the sweep count is returned; otherwise -1 and nothing is
    written but `dvec`."""
    var n = q
    var even_q = n + (n % 2)
    var h = even_q // 2
    var da = ctx.enqueue_create_buffer[DType.float32](n * n)
    var dcs = ctx.enqueue_create_buffer[DType.float32](2 * h)
    var doff = ctx.enqueue_create_buffer[DType.float32](3 * n)
    var hoff = ctx.enqueue_create_host_buffer[DType.float32](3 * n)
    # main's convergence test (x_decomp/device.mojo `_eigh_par_test`): the
    # block trees of the rows' off-diagonal squares and a_kk^2, then the tree
    # past the blocks; a_kk lands in doff[2 n, 3 n)
    var nb_off = max((n + RR_OFF_TPB - 1) // RR_OFF_TPB, 1)
    var dpart = ctx.enqueue_create_buffer[DType.float32](3 * nb_off)
    var dres = ctx.enqueue_create_buffer[DType.float32](3)
    var hres = ctx.enqueue_create_host_buffer[DType.float32](3)
    ctx.enqueue_copy(dst_buf=da, src_buf=dk)
    ctx.enqueue_function[pj_identity_kernel[DType.float32]](
        dvec.unsafe_ptr(), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB
    )
    var tol2 = Float64(JACOBI_TOL) * Float64(JACOBI_TOL)
    var converged = False
    var executed = 0
    var fro_in = Float64(-1.0)
    var fro_now = Float64(0.0)
    for sweep in range(NYS_RR_SWEEPS + 1):
        # a sum of squares is never negative: -1 left in the readback is a
        # dispatch that did not run
        # a sum of squares is never negative: a -1 mark left in the fold is
        # a dispatch that did not run
        dpart.enqueue_fill(Float32(-1.0))
        dres.enqueue_fill(Float32(-1.0))
        ctx.enqueue_function[eigh_par_off_part_kernel](
            da.unsafe_ptr(), doff.unsafe_ptr(), dpart.unsafe_ptr(), Int32(n), grid_dim=nb_off, block_dim=RR_OFF_TPB
        )
        ctx.enqueue_function[eigh_par_off_fold_kernel](
            dpart.unsafe_ptr(), dres.unsafe_ptr(), Int32(nb_off), grid_dim=1, block_dim=RR_OFF_TPB
        )
        ctx.enqueue_copy(dst_ptr=hres.unsafe_ptr(), src_buf=dres)
        ctx.synchronize()
        var off = Float64(hres.unsafe_ptr().unsafe_load(0))
        var dg = Float64(hres.unsafe_ptr().unsafe_load(1))
        if hres.unsafe_ptr().unsafe_load(2) < Float32(0):
            break
        fro_now = off + dg
        if fro_in < 0.0:
            fro_in = fro_now
        if off <= tol2 * fro_now:
            converged = True
            break
        if sweep == NYS_RR_SWEEPS:
            break
        executed += 1
        for rd in range(even_q - 1):
            ctx.enqueue_function[eigh_par_cs_kernel](
                da.unsafe_ptr(), dcs.unsafe_ptr(), Int32(n), Int32(even_q), Int32(rd),
                grid_dim=_pj_blocks(h), block_dim=PJ_TPB,
            )
            ctx.enqueue_function[eigh_par_update_kernel](
                da.unsafe_ptr(), dvec.unsafe_ptr(), dcs.unsafe_ptr(), Int32(n), Int32(even_q), Int32(rd),
                grid_dim=_pj_blocks(h * h + n * h), block_dim=PJ_TPB,
            )
    # J^T A J keeps ||A||_F: a solve that moved it is not an answer
    if converged and not (abs(fro_now - fro_in) <= 1.0e-3 * fro_in):
        converged = False
    var sweeps = -1
    if converged:
        ctx.enqueue_function[sign_flip_kernel](
            dvec.unsafe_ptr(),
            Int32(n),
            grid_dim=(n, 1, 1),
            block_dim=(SIGNFLIP_TPB, 1, 1),
        )
        # the last test's words hold the diagonal of the converged A
        ctx.enqueue_copy(dst_ptr=hoff.unsafe_ptr(), src_buf=doff)
        ctx.synchronize()
        var got = _download(ctx, dvec, n * n)
        for c in range(n):
            eig_diag.append(hoff.unsafe_ptr().unsafe_load(2 * n + c))
        for i in range(n * n):
            vecs.append(got[i])
        sweeps = executed
    ctx.synchronize()
    _ = da^
    _ = dcs^
    _ = doff^
    _ = hoff^
    _ = dpart^
    _ = dres^
    _ = hres^
    return sweeps


#: fam-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (FAST keeps the cyclic one-block solver; the host column,
#: `km_host_oracle.mojo::KMH_NYS_RR`, follows the same gate): Nystroem's q x q eigendecomposition is the
#: two-sided Jacobi in the round-robin ordering (x_decomp's `eigh` order:
#: `eigh_par_cs_kernel` + `eigh_par_update_kernel` per round, the q / 2
#: disjoint rotations of a round across the grid, the convergence test
#: folded on the device before every sweep, three words read) in place of
#: `jacobi_eigh_kernel`, ONE block of 256 threads running the q (q - 1) / 2
#: rotations of a sweep one after the other (32,640 serial rotations a sweep
#: at q = 256). BITS CHANGE (another rotation order): NVIDIA, AMD and Apple
#: run these same kernels and the host column runs `x_decomp/rr.mojo::
#: host_eigh_rr`, the same rounds, test and sweep budget (RR_EIGH_SWEEPS).
#: Not converged in the budget raises on every column, as the cyclic one does.
# TOMBSTONE: MOJOLEARN_IDN_NYS_RR_EIGH_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0e594fa5e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_RR_EIGH_OFF.patch; record in docs/TOMBSTONES.md.
comptime NYS_IDN_RR_EIGH = _CTX_MODE == _CTX_IDENTICAL
#: Rounds between waits on Apple (x_decomp/device.mojo `PJ_SYNC_ROUNDS`).
comptime NYS_IDN_RR_SYNC_ROUNDS = 512


def _nystroem_rr_eigh_idn(
    ctx: DeviceContext,
    mut dk: DeviceBuffer[DType.float32],
    mut dvec: DeviceBuffer[DType.float32],
    q: Int,
    mut eig_diag: List[Float32],
    mut vecs: List[Float32],
    want_host: Bool = True,
) raises -> Int:
    """NYS_IDN_RR_EIGH: the round-robin eigh of the q x q matrix in `dk`,
    consumed in place (x_decomp/device.mojo `_eigh_par_on`'s rounds, test and
    budget; `host_eigh_rr` is the host column's). `dvec` gets the sign
    flipped eigenvectors (vector c in COLUMN c); eigenvalue c is appended to
    `eig_diag` and the q x q vectors to `vecs`. Returns the sweeps run;
    raises when the budget does not converge."""
    var n = q
    var even_q = n + (n % 2)
    var h = even_q // 2
    var dcs = ctx.enqueue_create_buffer[DType.float32](2 * h)
    var doff = ctx.enqueue_create_buffer[DType.float32](3 * n)
    var hoff = ctx.enqueue_create_host_buffer[DType.float32](3 * n)
    var nb_off = max((n + RR_OFF_TPB - 1) // RR_OFF_TPB, 1)
    var dpart = ctx.enqueue_create_buffer[DType.float32](3 * nb_off)
    var dres = ctx.enqueue_create_buffer[DType.float32](3)
    var hres = ctx.enqueue_create_host_buffer[DType.float32](3)
    ctx.enqueue_function[pj_identity_kernel[DType.float32]](
        dvec.unsafe_ptr(), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB
    )
    # lane idn-cov-overflow: the power-of-two range scale of
    # x_decomp/eigh_scale.mojo (no write while max |k| is in [2^-33, 2^32);
    # a linear or polynomial kernel can leave it) so the test's folded
    # squares stay finite; the eigenvalues unscaled after the solve, in
    # doff and on dk's diagonal. `kmh_nystroem_fit` takes the same.
    var dfac = enqueue_es_scale(ctx, F32Ptr(unsafe_from_address=Int(dk.unsafe_ptr())), 1, n)
    var tol = Float32(JACOBI_TOL)
    var converged = False
    var executed = 0
    var fro_in = Float32(-1.0)
    var fro_now = Float32(0.0)
    var off_last = Float32(0.0)
    for sweep in range(RR_EIGH_SWEEPS + 1):
        # a sum of squares is never negative: a -1 mark left in the fold is
        # a dispatch that did not run
        enqueue_fill(ctx, dpart, Float32(-1.0))
        enqueue_fill(ctx, dres, Float32(-1.0))
        ctx.enqueue_function[eigh_par_off_part_kernel](
            dk.unsafe_ptr(), doff.unsafe_ptr(), dpart.unsafe_ptr(), Int32(n), grid_dim=nb_off, block_dim=RR_OFF_TPB
        )
        ctx.enqueue_function[eigh_par_off_fold_kernel](
            dpart.unsafe_ptr(), dres.unsafe_ptr(), Int32(nb_off), grid_dim=1, block_dim=RR_OFF_TPB
        )
        ctx.enqueue_copy(dst_ptr=hres.unsafe_ptr(), src_buf=dres)
        ctx.synchronize()
        var off = hres.unsafe_ptr().unsafe_load(0)
        var dg = hres.unsafe_ptr().unsafe_load(1)
        if not (hres.unsafe_ptr().unsafe_load(2) >= Float32(0.0)):
            raise Error(
                "nystroem_fit_host: a block of the round-robin Jacobi's convergence test did not"
                " run (its mark is still -1): a launch failure, not a convergence failure"
            )
        off_last = off
        fro_now = ftz(off + dg)
        if fro_in < Float32(0.0):
            fro_in = fro_now
        if rr_converged(off, dg, tol):
            converged = True
            break
        if sweep == RR_EIGH_SWEEPS:
            break
        executed += 1
        for rd in range(even_q - 1):
            ctx.enqueue_function[eigh_par_cs_kernel](
                dk.unsafe_ptr(), dcs.unsafe_ptr(), Int32(n), Int32(even_q), Int32(rd),
                grid_dim=_pj_blocks(h), block_dim=PJ_TPB,
            )
            ctx.enqueue_function[eigh_par_update_kernel](
                dk.unsafe_ptr(), dvec.unsafe_ptr(), dcs.unsafe_ptr(), Int32(n), Int32(even_q), Int32(rd),
                grid_dim=_pj_blocks(h * h + n * h), block_dim=PJ_TPB,
            )
            comptime if TARGET_HAS_APPLE_GPU:
                if rd % NYS_IDN_RR_SYNC_ROUNDS == NYS_IDN_RR_SYNC_ROUNDS - 1:
                    ctx.synchronize()
    # J^T A J keeps ||A||_F: a solve that moved it is not an answer
    if converged and not rr_fro_kept(fro_in, fro_now):
        converged = False
    if not converged:
        raise Error(
            "nystroem_fit_host: the device Jacobi did not converge in "
            + String(RR_EIGH_SWEEPS)
            + " sweeps at n_components = "
            + String(q)
            + "; the off-diagonal mass is still "
            + String(off_last)
            + " of "
            + String(fro_now)
            + " against a tolerance of "
            + String(JACOBI_TOL)
            + ". An unconverged eigendecomposition returned as if it were"
            " one is a wrong answer with no error"
        )
    ctx.enqueue_function[sign_flip_kernel](
        dvec.unsafe_ptr(),
        Int32(n),
        grid_dim=(n, 1, 1),
        block_dim=(SIGNFLIP_TPB, 1, 1),
    )
    enqueue_es_unscale(ctx, F32Ptr(unsafe_from_address=Int(doff.unsafe_ptr())).unsafe_offset(2 * n), dfac, 1, n)
    enqueue_es_unscale_diag(ctx, F32Ptr(unsafe_from_address=Int(dk.unsafe_ptr())), dfac, n)
    # the last test's kernel left the diagonal of the converged A in
    # doff[2 n, 3 n)
    if want_host:
        ctx.enqueue_copy(dst_ptr=hoff.unsafe_ptr(), src_buf=doff)
        ctx.synchronize()
        var got = _download(ctx, dvec, n * n)
        for c in range(n):
            eig_diag.append(hoff.unsafe_ptr().unsafe_load(2 * n + c))
        for i in range(n * n):
            vecs.append(got[i])
    else:
        # NYS_IDN_DEV_ORDER: the caller orders the pairs where they lie
        # (`dk`'s diagonal, `dvec`); nothing is read back here.
        ctx.synchronize()
    _ = dfac^
    _ = dcs^
    _ = doff^
    _ = hoff^
    _ = dpart^
    _ = dres^
    _ = hres^
    return executed


# TOMBSTONE: MOJOLEARN_IDN_NYS_RR_DEV_STOP_B4 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at c8712ad631.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_RR_DEV_STOP_B4.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_NYS_RR_DEV_STOP (unmeasured opt-in arm; with it nys_rr_gate_kernel, the two gated kernels, _nystroem_rr_eigh_idn_devstop and NYS_RR_STOP_BATCH) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 27b1a08df9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_RR_DEV_STOP.patch; record in docs/TOMBSTONES.md.


def _nystroem_device_eigh(
    ctx: DeviceContext,
    mut dk: DeviceBuffer[DType.float32],
    mut dvec: DeviceBuffer[DType.float32],
    mut dinfo: DeviceBuffer[DType.float32],
    q: Int,
    mut trace: IdentityTrace,
    mut eig_diag: List[Float32],
    mut vecs: List[Float32],
    want_host: Bool = True,
) raises -> Int:
    """The eigendecomposition on the device, through decomposition/: `dk` is
    consumed (its diagonal becomes the eigenvalues), `dvec` gets the sign
    flipped eigenvectors. Appends eigenvalue c to `eig_diag` and the q x q
    eigenvectors (vector c in COLUMN c) to `vecs`; returns the sweeps."""
    comptime if NYS_RR_EIGH:
        var got = _nystroem_rr_eigh(ctx, dk, dvec, q, eig_diag, vecs)
        if got >= 0:
            trace.record_device(ctx, "nys.eigenvectors_flipped", dvec, q * q)
            return got
    comptime if NYS_IDN_RR_EIGH:
        var ran = _nystroem_rr_eigh_idn(ctx, dk, dvec, q, eig_diag, vecs, want_host)
        trace.record_device(ctx, "nys.eigenvectors_flipped", dvec, q * q)
        return ran
    # the power-of-two range scale (x_decomp/eigh_scale.mojo), as above
    var dk_p = F32Ptr(unsafe_from_address=Int(dk.unsafe_ptr()))
    var dfac = enqueue_es_scale(ctx, dk_p, 1, q)
    ctx.enqueue_function[jacobi_eigh_kernel[JACOBI_ROT_TPB]](
        dk.unsafe_ptr(),
        dvec.unsafe_ptr(),
        dinfo.unsafe_ptr(),
        Int32(q),
        Int32(JACOBI_SWEEPS),
        Float32(JACOBI_TOL),
        grid_dim=(1, 1, 1),
        block_dim=(JACOBI_ROT_TPB, 1, 1),
    )
    enqueue_es_unscale_diag(ctx, dk_p, dfac, q)
    ctx.enqueue_function[sign_flip_kernel](
        dvec.unsafe_ptr(),
        Int32(q),
        grid_dim=(q, 1, 1),
        block_dim=(SIGNFLIP_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = dfac^
    trace.record_device(ctx, "nys.eigenvectors_flipped", dvec, q * q)

    var info_h = _download(ctx, dinfo, 3)
    if info_h[0] == Float32(0.0):
        # `eig_and_truncate`'s refusal, for the same reason it gives: their
        # DEFAULT eigen arm (`eigDC` -> cuSOLVER `syevd`) aborts on a
        # non-zero `dev_info`, and their JACOBI arm silently does not
        # (`raft/linalg/detail/eig.cuh:310`, `executed_sweeps` fetched and
        # never read). We follow the default arm.
        raise Error(
            "nystroem_fit_host: the device Jacobi did not converge in "
            + String(JACOBI_SWEEPS)
            + " sweeps at n_components = "
            + String(q)
            + "; ||offdiag(A)||_F / ||A||_F is still "
            + String(info_h[1])
            + " against a tolerance of "
            + String(JACOBI_TOL)
            + ". An unconverged eigendecomposition returned as if it were"
            " one is a wrong answer with no error. Use fewer n_components,"
            " or check the input for NaN, infinity or columns of very"
            " different size"
        )
    if want_host:
        var raw = _download(ctx, dk, q * q)
        var got = _download(ctx, dvec, q * q)
        for c in range(q):
            eig_diag.append(raw[c * q + c])
        for i in range(q * q):
            vecs.append(got[i])
    return Int(info_h[2])


#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (FAST keeps the host epilogue): after
#: the eigendecomposition the fit ordered the q eigenpairs with a host
#: selection sort (q^2 compares on one thread), clipped and square-rooted
#: them on the host, permuted the q x q eigenvectors on the host and
#: uploaded them again (plus a signed copy when an eigenvalue is negative).
#: Now `nys_order_kernel` ranks every eigenvalue by counting (one thread per
#: eigenvalue; the selection sort's total order: |lambda| descending, index
#: ascending on a tie) and writes the clipped value, its `identical_sqrt`
#: and its sign at its rank, and `nys_permute_kernel` writes the ordered and
#: the column-signed eigenvectors, all from the resident `dk` / `dvec`. The
#: eigenvectors are read back once, ordered, for the model. The same compare,
#: clip, square root and negation per value: no bit moves, and the host
#: column (`km_host_oracle.mojo`) is unchanged.
# TOMBSTONE: MOJOLEARN_IDN_NYS_DEV_ORDER_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at a1459da190.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_DEV_ORDER_OFF.patch; record in docs/TOMBSTONES.md.
comptime NYS_IDN_DEV_ORDER = _CTX_MODE == _CTX_IDENTICAL
comptime NYS_ORDER_TPB = 256


@always_inline
def _nys_abs_bits(lam: Float32) -> Float32:
    """`_singular_value_f32`'s line, inlined for the kernels."""
    return bitcast[DType.float32](bitcast[DType.uint32](lam) & UInt32(0x7FFFFFFF))


def nys_order_kernel(
    a: MutPointer[Float32, MutAnyOrigin],
    rank: MutPointer[Int32, MutAnyOrigin],
    values: MutPointer[Float32, MutAnyOrigin],
    sqrt_s: MutPointer[Float32, MutAnyOrigin],
    signs: MutPointer[Float32, MutAnyOrigin],
    q_in: Int32,
    clip: Float32,
):
    """One thread per eigenvalue c (the diagonal of the q x q `a`): its rank
    r under `_eigen_order_f32`'s order (the count of eigenvalues whose
    magnitude is larger, or equal at a lower index), then values[r] = the
    clipped magnitude, sqrt_s[r] = ftz(identical_sqrt(values[r])) and
    signs[r] = -1 where the eigenvalue is negative, else 1. The ranks are a
    bijection (the order includes the index), so every slot has one writer."""
    var q = Int(q_in)
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= q:
        return
    var lam = a.unsafe_load(c * q + c)
    var mc = _nys_abs_bits(lam)
    var r = 0
    for j in range(q):
        var mj = _nys_abs_bits(a.unsafe_load(j * q + j))
        if mj > mc or (mj == mc and j < c):
            r += 1
    rank.unsafe_store(c, Int32(r))
    var sv = mc
    if sv < clip:
        sv = clip
    values.unsafe_store(r, sv)
    sqrt_s.unsafe_store(r, ftz(identical_sqrt(sv)))
    signs.unsafe_store(r, Float32(-1.0) if lam < Float32(0.0) else Float32(1.0))


def nys_permute_kernel(
    a: MutPointer[Float32, MutAnyOrigin],
    vec: MutPointer[Float32, MutAnyOrigin],
    rank: MutPointer[Int32, MutAnyOrigin],
    q_out: MutPointer[Float32, MutAnyOrigin],
    vt_out: MutPointer[Float32, MutAnyOrigin],
    q_in: Int32,
):
    """One thread per cell (f, src) of the eigenvectors (vector src in
    COLUMN src): q_out[f, rank[src]] = the cell, vt_out[f, rank[src]] = the
    cell negated where eigenvalue src is negative (the host loop's lines)."""
    var q = Int(q_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= q * q:
        return
    var f = t // q
    var src = t - f * q
    var r = Int(rank.unsafe_load(src))
    var e = vec.unsafe_load(t)
    q_out.unsafe_store(f * q + r, e)
    vt_out.unsafe_store(f * q + r, -e if a.unsafe_load(src * q + src) < Float32(0.0) else e)


def nys_columns_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    q_in: Int32,
    back: Int32,
):
    """The columns of a q x q matrix in the basis rows' order (`back` 0: dst[i, j] = src[i, cols[j]]) or out of it
    (dst[i, cols[j]] = src[i, j]; `cols` holds every column once). One thread a cell, no arithmetic."""
    var q = Int(q_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= q * q:
        return
    var i = t // q
    var at = i * q + Int(cols.unsafe_load(t - i * q))
    if back == Int32(0):
        dst.unsafe_store(t, src.unsafe_load(at))
    else:
        dst.unsafe_store(at, src.unsafe_load(t))


def _nys_columns(
    ctx: DeviceContext,
    mut dst: DeviceBuffer[DType.float32],
    mut src: DeviceBuffer[DType.float32],
    mut cols: DeviceBuffer[DType.int32],
    q: Int,
    back: Bool,
) raises:
    """`nys_columns_kernel`'s launch; waits."""
    ctx.enqueue_function[nys_columns_kernel](
        dst.unsafe_ptr(), src.unsafe_ptr(), cols.unsafe_ptr(), Int32(q), Int32(1) if back else Int32(0),
        grid_dim=((q * q + KM_TPB - 1) // KM_TPB, 1, 1),
        block_dim=(KM_TPB, 1, 1),
    )
    ctx.synchronize()


def nys_validate_kernel(kp: KernelParams, n: Int, d: Int, q: Int) raises:
    """`km_validate_kernel_params`, and for kernel='precomputed' scikit-learn's shape rule instead: the rows drawn of
    the given matrix are its kernel only when all of them are drawn (sklearn/metrics/pairwise.py `check_pairwise_arrays`)."""
    if kp.kernel != KM_KERNEL_PRECOMPUTED:
        km_validate_kernel_params(kp, "nystroem")
        return
    if d != n or q != n:
        raise Error(
            "ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(q) + ", " + String(d)
            + ") for " + String(q) + " indexed."
        )


def nystroem_fit_host(
    x: List[Float32],
    n_samples: Int,
    n_features: Int,
    kp: KernelParams,
    n_components: Int,
    seed: UInt64,
    mut trace: IdentityTrace,
    elem_tpb: Int = KM_EPILOGUE_TPB,
    scale_tpb: Int = KM_TPB,
) raises -> NystroemModel:
    """`Nystroem.fit(X)` (`kernel_approximation.py:1032-1074`), step for step.

        inds = rnd.permutation(n_samples)              -> km_basis_indices
        basis = X[inds[:n_components]]
        basis_kernel = pairwise_kernels(basis, ...)    -> km_kernel_matrix
        U, S, V = xp.linalg.svd(basis_kernel)          -> jacobi_eigh_kernel
        S = xp.clip(S, 1e-12, None)                    -> DEVIATION 1670
        self.normalization_ = U / xp.sqrt(S) @ V       -> divide, then OP_NT
        self.components_ = basis
        self.component_indices_ = basis_inds

    DEVIATION 1667 records the SVD-to-eigendecomposition substitution and its
    argument: `decomposition/`'s Jacobi is the only symmetric eigensolver in
    this tree, and cuSOLVER's `gesvd` is closed. For a SYMMETRIC basis kernel
    the SVD is `U = Q`, `S = |lambda|`, `V = diag(sign(lambda)) Q^T`, which
    is `U = Q` and `V = Q^T` only when no eigenvalue is negative; a float32
    Jacobi on a rank deficient kernel returns negative ones, so the magnitude
    and the sign are both carried (`_singular_value_f32`, corrected
    2026-09-14).

    DEVIATION 1668: the eigenvector SIGN convention is
    `decomposition/impl/linalg/detail/pca.mojo::sign_flip_kernel`, RAFT's
    `signFlipKernel`, CALLED. It is NOT reinvented here, and the README's
    reuse table says why at length.
    """
    km_validate_matrix(x, n_samples, n_features, "nystroem X")
    nys_validate_kernel(kp, n_samples, n_features, n_components)

    var q = n_components
    var basis = km_basis_indices(seed, n_samples, q)
    trace.record_list_i32("nys.basis_indices", basis)

    var comp = List[Float32]()
    for c in range(q):
        var srow = Int(basis[c])
        for f in range(n_features):
            comp.append(x[srow * n_features + f])

    var ctx = _family_ctx()
    var ca = _upload(ctx, comp)
    var model = _nystroem_fit_core(
        ctx, ca, comp^, basis^, n_features, kp, q, seed, trace, elem_tpb, scale_tpb
    )
    _ = ca^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return model^


#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (FAST keeps the list route): Nystroem fit reads X
#: from the caller's memory straight to the device, scans it for NaN /
#: infinity there (`_upload_checked`) and gathers the basis rows there
#: (`km_gather_rows_kernel`), instead of an owned host copy of X
#: (`read_f32`), a serial host finiteness walk over n x d and a host gather.
#: The same component words reach the same kernels: no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_NYS_FIT_PTR_IN_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 1c49bdcfcc.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_FIT_PTR_IN_OFF.patch; record in docs/TOMBSTONES.md.
comptime NYS_IDN_FIT_PTR_IN = _CTX_MODE == _CTX_IDENTICAL

#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default
#: (FAST keeps the host draw and radix sort): the pointer fit draws the basis rows on the device
#: (`km_basis_indices_device`: every row's key drawn there, the rows under a
#: threshold compacted and ranked there) instead of n_samples host draws and
#: a host radix sort inside the device fit. Integer only, the same total
#: order: the same rows in the same order, no bit moves. Applies on the
#: pointer route (NYS_IDN_FIT_PTR_IN), where X is resident.
# TOMBSTONE: MOJOLEARN_IDN_NYS_DEV_BASIS_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 91606051a7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NYS_DEV_BASIS_OFF.patch; record in docs/TOMBSTONES.md.
comptime NYS_IDN_DEV_BASIS = _CTX_MODE == _CTX_IDENTICAL


def nystroem_fit_ptr(
    xaddr: Int,
    n_samples: Int,
    n_features: Int,
    kp: KernelParams,
    n_components: Int,
    seed: UInt64,
    mut trace: IdentityTrace,
) raises -> NystroemModel:
    """NYS_IDN_FIT_PTR_IN: `nystroem_fit_host` with X read from the caller's
    address on the device (`_upload_checked`), the basis rows gathered
    there, and (NYS_IDN_DEV_BASIS) drawn and ranked there. The fit proper is
    `_nystroem_fit_core`, the list route's."""
    if xaddr == 0:
        raise Error("nystroem_fit: null X address")
    var ctx = _family_ctx()
    var dx = _upload_checked(ctx, xaddr, n_samples, n_features, "nystroem X")
    nys_chi2_fold_check(ctx, dx, xaddr, n_samples * n_features, kp.kernel)  # lane vdf-scope-linear3
    var model = _nystroem_fit_dev(ctx, dx, n_samples, n_features, kp, n_components, seed, trace)
    _ = dx^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return model^


def nystroem_fit_transform_ptr[out_origin: MutOrigin, //](
    xaddr: Int,
    n_samples: Int,
    n_features: Int,
    kp: KernelParams,
    n_components: Int,
    seed: UInt64,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
) raises -> NystroemModel:
    """`Nystroem.fit_transform(X)` with X uploaded ONCE (lane
    migrate-classical-b2): `nystroem_fit_ptr`'s fit on the checked device
    copy of X, then `_nystroem_transform_dev` of that same device copy
    against the fitted model, the body `nystroem_transform_ptr_into` runs
    after its own upload of the same bytes. The same launches in the same
    order: no bit moves. `output` is n_samples x n_components."""
    if xaddr == 0:
        raise Error("nystroem_fit: null X address")
    var ctx = _family_ctx()
    var dx = _upload_checked(ctx, xaddr, n_samples, n_features, "nystroem X")
    nys_chi2_fold_check(ctx, dx, xaddr, n_samples * n_features, kp.kernel)  # lane vdf-scope-linear3
    var model = _nystroem_fit_dev(ctx, dx, n_samples, n_features, kp, n_components, seed, trace)
    var t0 = Int(perf_counter_ns())
    _nystroem_transform_dev(ctx, dx, model, n_samples, output, trace, KM_EPILOGUE_TPB, t0)
    _ = dx^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return model^


def _nystroem_fit_dev(
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DType.float32],
    n_samples: Int,
    n_features: Int,
    kp: KernelParams,
    n_components: Int,
    seed: UInt64,
    mut trace: IdentityTrace,
) raises -> NystroemModel:
    """`nystroem_fit_ptr` from the checked device copy of X on."""
    nys_validate_kernel(kp, n_samples, n_features, n_components)
    var q = n_components
    var dbasis = ctx.enqueue_create_buffer[DType.int32](max(q, 1))
    var basis = List[Int32]()
    if NYS_IDN_DEV_BASIS:
        basis = km_basis_indices_device(ctx, seed, n_samples, q, dbasis)
    else:
        basis = km_basis_indices(seed, n_samples, q)
        var hb = ctx.enqueue_create_host_buffer[DType.int32](q)
        for c in range(q):
            hb.unsafe_ptr().unsafe_store(c, basis[c])
        ctx.enqueue_copy(dst_buf=dbasis, src_ptr=hb.unsafe_ptr())
        ctx.synchronize()
        _ = hb^
    trace.record_list_i32("nys.basis_indices", basis)
    var ca = ctx.enqueue_create_buffer[DType.float32](q * n_features)
    ctx.enqueue_function[km_gather_rows_kernel](
        ca.unsafe_ptr(), dx.unsafe_ptr(), dbasis.unsafe_ptr(), Int32(q), Int32(n_features),
        grid_dim=((q * n_features + KM_RF_TPB - 1) // KM_RF_TPB, 1, 1),
        block_dim=(KM_RF_TPB, 1, 1),
    )
    var comp = _download(ctx, ca, q * n_features)
    _ = dbasis^
    var model = _nystroem_fit_core(
        ctx, ca, comp^, basis^, n_features, kp, q, seed, trace, KM_EPILOGUE_TPB, KM_TPB
    )
    _ = ca^
    return model^


#: lane w491 (2026-12-18): Nystroem's normalization and embedding products keep fp32 operands in a `fast`
#: build where the vendor fp32 product is TF32 (NVIDIA). They cancel `1 / sqrt(s)` factors of up to 1e6 on a
#: rank-deficient basis, and a TF32 operand left a wrong embedding (kernel_methods_cells device row 19, all 144
#: cells beyond 5e-3; the argument is in kernel_methods/nystroem_fp32_fast.mojo, fast-only). AMD's fp32 MFMA and
#: Apple keep their route; an identical build compiles the `else` line, the call it made before.
comptime NYS_FAST_FP32_PRODUCTS = GEMM_FAST_MAX_MATMUL and TARGET_COLUMN == COLUMN_NVIDIA


@always_inline
def _nys_gemm_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """The Nystroem normalization / embedding product (`identical_gemm_into`'s contract)."""
    comptime if NYS_FAST_FP32_PRODUCTS:
        from kernel_methods.nystroem_fp32_fast import nystroem_fp32_gemm_into
        nystroem_fp32_gemm_into(ctx, c, a, b, ws, m, n, k, op)
    else:
        identical_gemm_into(ctx, c, a, b, ws, m, n, k, op)


def _nystroem_fit_core(
    ctx: DeviceContext,
    mut ca: DeviceBuffer[DType.float32],
    var comp: List[Float32],
    var basis: List[Int32],
    n_features: Int,
    kp: KernelParams,
    q: Int,
    seed: UInt64,
    mut trace: IdentityTrace,
    elem_tpb: Int,
    scale_tpb: Int,
) raises -> NystroemModel:
    """`nystroem_fit_host` from the uploaded components `ca` (q x n_features)
    on: the basis kernel, its eigendecomposition, the order and the
    normalization. `comp` and `basis` are the model's host copies.

    kernel='precomputed' (`nys_validate_kernel`: every row is drawn): the components are the rows of the given K in the
    order drawn, P K. scikit-learn's normalization of them is U S^(-1/2) V of the SVD of P K, which for a symmetric K is
    P |K|^(-1/2) with K's signs, or N P with N the normalization of the symmetric P K P^T: so the basis kernel is the
    components with their columns in the drawn order, and N's columns are put back out of it at the end."""
    var given = kp.kernel == KM_KERNEL_PRECOMPUTED
    var dcols = transfer_upload_list[DType.int32](ctx, basis, q, q) if given else (
        ctx.enqueue_create_buffer[DType.int32](1))
    var dk = ctx.enqueue_create_buffer[DType.float32](q * q)
    var na = ctx.enqueue_create_buffer[DType.float32](q)
    var nb = ctx.enqueue_create_buffer[DType.float32](q)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(q, q, n_features)
    )
    ctx.synchronize()
    # The kernel-method entry reads the calling thread's device plan once; the
    # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
    if given:
        _nys_columns(ctx, dk, ca, dcols, q, False)
    else:
        var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
        km_kernel_matrix(
            ctx, kp, dk, ca, ca, q, q, n_features, na, nb, kws, elem_tpb, True,
            plan=km_plan,
        )
        ctx.synchronize()
    trace.record_device(ctx, "nys.basis_kernel", dk, q * q)

    # --- the eigendecomposition, on the device, through decomposition/ ---
    var dvec = ctx.enqueue_create_buffer[DType.float32](q * q)
    var dinfo = ctx.enqueue_create_buffer[DType.float32](3)
    ctx.synchronize()
    # ONE BLOCK OF EXACTLY `JACOBI_ROT_TPB` THREADS, THE WIDTH THE KERNEL WAS
    # INSTANTIATED AT. That file's header calls the block dim a CONTRACT
    # rather than a suggestion, and it still is -- what changed with
    # DEVIATION 2680 is WHICH constant it names. The fold slab is
    # `JACOBI_TPB` wide and only the first `JACOBI_TPB` lanes write it, so
    # the launch width is free; but the kernel indexes its rotation loop by
    # exactly `rot_tpb`, so a block of any other size would leave rows
    # unrotated (too few) or run lanes off the end (too many). Passing the
    # same constant in the parameter and in `block_dim` is what makes the
    # two impossible to drift apart. All of its other call sites do the same.
    var sweeps = 0
    var eig_diag = List[Float32]()
    var vecs = List[Float32]()
    # NYS_IDN_DEV_ORDER: the order, clip, square root and permutation run on
    # the device.
    var dev_order = NYS_IDN_DEV_ORDER
    sweeps = _nystroem_device_eigh(ctx, dk, dvec, dinfo, q, trace, eig_diag, vecs, not dev_order)

    # --- the order and the clip, on the host (DEVIATIONS 1669, 1670, 1688) ---
    # THE SVD'S S, NOT THE EIGENVALUE. See `_singular_value_f32`: sklearn's
    # `S` is `|lambda|` with the sign carried by `V`, so the order, the clip
    # and the square root all read the MAGNITUDE, and a numerically negative
    # eigenvalue negates its column of the right operand below.
    var clip = _eigen_clip_f32()
    var values = List[Float32]()
    var sqrt_s = List[Float32]()
    var v_signs = List[Int32]()
    var any_negative = False
    var vecs_ord = List[Float32]()
    var vt_ord = List[Float32]()
    if not dev_order:
        var values_raw = List[Float32]()
        var mags = List[Float32]()
        for c in range(q):
            values_raw.append(eig_diag[c])
            mags.append(_singular_value_f32(eig_diag[c]))
        var order = _eigen_order_f32(mags, q)
        for _ in range(q * q):
            vecs_ord.append(Float32(0.0))
            vt_ord.append(Float32(0.0))
        for c in range(q):
            var src = order[c]
            var s = mags[src]
            if s < clip:
                s = clip
            values.append(s)
            sqrt_s.append(ftz(identical_sqrt(s)))
            var negative = values_raw[src] < Float32(0.0)
            if negative:
                any_negative = True
                v_signs.append(Int32(-1))
            else:
                v_signs.append(Int32(1))
            for f in range(q):
                var e = vecs[f * q + src]
                vecs_ord[f * q + c] = e
                vt_ord[f * q + c] = -e if negative else e
    # the ordered eigenvectors and the clipped square roots, on the device:
    # uploaded from the host epilogue, or written there (NYS_IDN_DEV_ORDER)
    var dq0 = ctx.enqueue_create_buffer[DType.float32](q * q) if dev_order else _upload(ctx, vecs_ord)
    var dsq = ctx.enqueue_create_buffer[DType.float32](q) if dev_order else _upload(ctx, sqrt_s)
    var dvt_dev = ctx.enqueue_create_buffer[DType.float32](q * q if dev_order else 1)
    if dev_order:
        var drank = ctx.enqueue_create_buffer[DType.int32](q)
        var dvals = ctx.enqueue_create_buffer[DType.float32](q)
        var dsg = ctx.enqueue_create_buffer[DType.float32](q)
        ctx.enqueue_function[nys_order_kernel](
            dk.unsafe_ptr(), drank.unsafe_ptr(), dvals.unsafe_ptr(), dsq.unsafe_ptr(), dsg.unsafe_ptr(),
            Int32(q), clip,
            grid_dim=((q + NYS_ORDER_TPB - 1) // NYS_ORDER_TPB, 1, 1),
            block_dim=(NYS_ORDER_TPB, 1, 1),
        )
        ctx.enqueue_function[nys_permute_kernel](
            dk.unsafe_ptr(), dvec.unsafe_ptr(), drank.unsafe_ptr(), dq0.unsafe_ptr(), dvt_dev.unsafe_ptr(),
            Int32(q),
            grid_dim=((q * q + NYS_ORDER_TPB - 1) // NYS_ORDER_TPB, 1, 1),
            block_dim=(NYS_ORDER_TPB, 1, 1),
        )
        # the model's copies (and the card's): copies, no arithmetic
        values = _download(ctx, dvals, q)
        vecs_ord = _download(ctx, dq0, q * q)
        if trace.enabled:
            sqrt_s = _download(ctx, dsq, q)
            var sg = _download(ctx, dsg, q)
            for c in range(q):
                v_signs.append(Int32(-1) if sg[c] < Float32(0.0) else Int32(1))
        _ = drank^
        _ = dvals^
        _ = dsg^
    trace.record_list_f32("nys.eigenvalues", values)
    trace.record_list_f32("nys.sqrt_eigenvalues", sqrt_s)
    trace.record_list_i32("nys.v_signs", v_signs)
    trace.record_list_f32("nys.eigenvectors", vecs_ord)

    # --- `U / sqrt(S) @ V`, on the device ---
    var dz = ctx.enqueue_create_buffer[DType.float32](q * q)
    var dnorm = ctx.enqueue_create_buffer[DType.float32](q * q)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(q, q, q)
    )
    ctx.synchronize()
    ctx.enqueue_function[scale_columns_kernel](
        dz.unsafe_ptr(),
        dq0.unsafe_ptr(),
        dsq.unsafe_ptr(),
        Int32(q),
        grid_dim=((q * q + scale_tpb - 1) // scale_tpb, 1, 1),
        block_dim=(scale_tpb, 1, 1),
    )
    ctx.synchronize()
    trace.record_device(ctx, "nys.scaled", dz, q * q)
    # `Z . V`: cell `(i, j)` is `sum_k Z[i][k] V[k][j]`, and `V` is `Q^T`
    # with row `k` negated where `lambda_k < 0` (`_singular_value_f32`).
    # `Q` is stored with eigenvector `k` in COLUMN `k`, so this is `OP_NT`
    # with the column-signed `Q` as the right operand. When no eigenvalue is
    # negative that operand IS `Q`, so the same uploaded Q read by the
    # scaling kernel is reused and its output Z is a separate buffer
    # (DEVIATION 2487); only a basis kernel with a negative eigenvalue
    # stages the signed copy. Negation is exact, so each product term is
    # the unsigned term with its sign flipped and the fold order is the
    # same.
    if dev_order:
        # the column-signed Q written on the device; where no eigenvalue is
        # negative it is Q's own words, so the product is the one below
        _nys_gemm_into(ctx, dnorm, dz, dvt_dev, gws, q, q, q, OP_NT)
        ctx.synchronize()
    elif any_negative:
        var dvt = _upload(ctx, vt_ord)
        _nys_gemm_into(ctx, dnorm, dz, dvt, gws, q, q, q, OP_NT)
        ctx.synchronize()
        _ = dvt^
    else:
        _nys_gemm_into(ctx, dnorm, dz, dq0, gws, q, q, q, OP_NT)
        ctx.synchronize()
    if given:
        _nys_columns(ctx, dz, dnorm, dcols, q, True)  # (dz has been read: its words are free)
        swap(dz, dnorm)
    trace.record_device(ctx, "nys.normalization", dnorm, q * q)

    var norm = _download(ctx, dnorm, q * q)
    _ = dcols^
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = dvec^
    _ = dinfo^
    _ = dq0^
    _ = dsq^
    _ = dvt_dev^
    _ = dz^
    _ = dnorm^
    _ = gws^

    return NystroemModel(
        comp^, basis^, norm^, values^, vecs_ord^,
        q, n_features, kp.kernel, kp.degree, kp.gamma, kp.coef0,
        seed, sweeps,
    )


def _eigen_clip_f32() -> Float32:
    """sklearn's `S = xp.clip(S, 1e-12, None)`
    (`kernel_approximation.py:1069`), narrowed to float32.

    DEVIATION 1670. Copied BY VALUE from their line rather than chosen: a
    clip is a numerical policy, and a policy nobody wrote down is the thing
    `cholesky/`'s DEVIATION 1637 exists to forbid. The clip reads the
    SINGULAR VALUE `|lambda|` (`_singular_value_f32`), never the signed
    eigenvalue: their `S` comes out of an SVD and is never negative.
    """
    return Float32(1e-12)


def _singular_value_f32(lam: Float32) -> Float32:
    """`|lambda|` by bits: the singular value sklearn's `svd` returns for the
    eigenvalue `lambda` of a SYMMETRIC basis kernel.

    CORRECTED 2026-09-14, found by the first MI300X run of
    `test_kernel_methods_surface` ("NYS with every row a component, phi
    phi^T reproduces the linear kernel at 1e-2 -- 2.851021765361576"). The
    SVD of a symmetric `A = Q diag(lambda) Q^T` is `U = Q`,
    `S = |lambda|`, `V = diag(sign(lambda)) Q^T`. DEVIATION 1667's
    substitution was written for a positive semi-definite kernel, where the
    two are the same matrices, but a float32 Jacobi on a RANK DEFICIENT
    basis kernel (the surface test's linear kernel of 32 rows in 3
    features has 29 zero eigenvalues) returns numerically negative
    eigenvalues of order `eps32 * ||K||`. The earlier spelling clipped each
    of those to `1e-12` and so divided by `sqrt(1e-12)`: the embedding's
    Gram gains `lambda^2 / 1e-12` per such component, order one for a
    `lambda` near `-1e-6`, which is the 2.85 the run read. sklearn instead
    divides by `sqrt(|lambda|)` and carries the sign in `V`, so the same
    component adds `|lambda|` to the Gram. Ours now does what theirs does:
    the order, the clip and the square root read this magnitude, and the
    right operand of the normalization product carries the sign.

    ON EVERY KERNEL WITH NO NEGATIVE EIGENVALUE NO BIT MOVES: `|lambda|` is
    `lambda` (a `-0.0` compares equal to `+0.0` in the order and is clipped
    either way), the order is the same permutation and the right operand is
    `Q` itself. The sign test is `lambda < 0`, so `-0.0` keeps `V = Q^T`.
    """
    from std.memory import bitcast

    return bitcast[DType.float32](
        bitcast[DType.uint32](lam) & UInt32(0x7FFFFFFF)
    )


def _eigen_order_f32(values: List[Float32], q: Int) -> List[Int]:
    """The PINNED order: singular value `|lambda|` DESCENDING, index
    ASCENDING on a tie (the caller passes `_singular_value_f32` of each
    eigenvalue; on a kernel with no negative eigenvalue that is the
    eigenvalue itself).

    DEVIATION 1669, and `km_oracle.mojo::km_eigen_order` is the float64
    mirror of exactly this loop. It is a SUMMATION ORDER, not a presentation
    choice: `scale_columns_kernel` and the `OP_NT` product below it sum over
    `k` in this order.

    A SELECTION SORT, not a comparison sort with an unspecified tie policy,
    so the result is a function of the values and the indices and of nothing
    else. `values[c] == values[best]` KEEPS `best`, which is the lower index
    because `c` walks ascending -- matching `sign_flip_kernel`'s tie rule,
    `cub::ArgMax`'s, `np.argmax`'s and cuML's thrust loop's, all four of
    which take the first occurrence.

    THE COMPARISON IS `>` ON FLOATS AND A NaN EIGENVALUE WOULD MAKE IT
    NON-TOTAL. It cannot arrive: `km_validate_matrix` refuses a non-finite
    input on the host, the kernel matrix of a finite input is finite for
    every kernel here, and the Jacobi's rotations are finite arithmetic on a
    finite matrix. Named rather than guarded, because a guard here would be a
    branch no fixture can reach and rule 8 says an unreachable branch is an
    unchecked one.
    """
    var used = List[Bool]()
    for _ in range(q):
        used.append(False)
    var order = List[Int]()
    for _ in range(q):
        var best = -1
        for c in range(q):
            if used[c]:
                continue
            if best < 0:
                best = c
                continue
            if values[c] > values[best]:
                best = c
        used[best] = True
        order.append(best)
    return order^


def nystroem_transform_host(
    model: NystroemModel,
    x: List[Float32],
    n_rows: Int,
    mut trace: IdentityTrace,
    elem_tpb: Int = KM_EPILOGUE_TPB,
) raises -> List[Float32]:
    """`Nystroem.transform(X)` (`kernel_approximation.py:1094-1110`):

        embedded = pairwise_kernels(X, self.components_, ...)
        return embedded @ self.normalization_.T

    `n_rows x n_components` row-major.

    **DEVIATION 1674: THE TRANSPOSE IS NOT A FREE CHOICE.** `normalization_`
    is mathematically symmetric and is NOT bitwise symmetric -- cell `(i, j)`
    is `sum_k (Q[i][k] / sqrt(s_k)) Q[j][k]` and cell `(j, i)` is
    `sum_k (Q[j][k] / sqrt(s_k)) Q[i][k]`, and `fl(fl(a / w) b)` is not
    `fl(fl(b / w) a)`. So `@ normalization.T` and `@ normalization` are two
    different float32 answers, and theirs is the transposed one
    (sabotage/w1084_km_embed_untransposed.patch).
    """
    km_validate_matrix(x, n_rows, model.n_features, "nystroem transform X")
    var kp = nystroem_params(model)
    var q = model.n_components
    var d = model.n_features

    var ctx = _family_ctx()
    var dx = _upload(ctx, x)
    var dc = _upload(ctx, model.components)
    var dnorm = _upload(ctx, model.normalization)
    var dk = ctx.enqueue_create_buffer[DType.float32](n_rows * q)
    var na = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var nb = ctx.enqueue_create_buffer[DType.float32](q)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(n_rows, q, d)
    )
    var demb = ctx.enqueue_create_buffer[DType.float32](n_rows * q)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(n_rows, q, q)
    )
    ctx.synchronize()

    # The kernel-method entry reads the calling thread's device plan once; the
    # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
    var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
    km_kernel_matrix(
        ctx, kp, dk, dx, dc, n_rows, q, d, na, nb, kws, elem_tpb,
        plan=km_plan,
    )
    ctx.synchronize()
    trace.record_device(ctx, "nys.cross_kernel", dk, n_rows * q)

    _nys_gemm_into(ctx, demb, dk, dnorm, gws, n_rows, q, q, OP_NT)
    ctx.synchronize()
    trace.record_device(ctx, "nys.embedding", demb, n_rows * q)

    var out = _download(ctx, demb, n_rows * q)
    _ = dx^
    _ = dc^
    _ = dnorm^
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = demb^
    _ = gws^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return out^


def nystroem_transform_host_into[out_origin: MutOrigin, //](
    model: NystroemModel,
    x: List[Float32],
    n_rows: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
    elem_tpb: Int = KM_EPILOGUE_TPB,
) raises:
    """The public transform written directly to caller-owned host storage."""
    km_validate_matrix(x, n_rows, model.n_features, "nystroem transform X")
    var t0 = Int(perf_counter_ns())
    var ctx = _family_ctx()
    var dx = _upload(ctx, x)
    _nystroem_transform_dev(ctx, dx, model, n_rows, output, trace, elem_tpb, t0)
    _ = dx^
    _ = ctx^


def nystroem_transform_ptr_into[out_origin: MutOrigin, //](
    model: NystroemModel,
    xaddr: Int,
    n_rows: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
) raises:
    """KM_FAST_PTR_IN: `nystroem_transform_host_into` with X read from the
    caller's address on the device (`_upload_checked`)."""
    var t0 = Int(perf_counter_ns())
    var ctx = _family_ctx()
    var dx = _upload_checked(ctx, xaddr, n_rows, model.n_features, "nystroem transform X")
    nys_chi2_fold_check(ctx, dx, xaddr, n_rows * model.n_features, model.kernel)  # lane vdf-scope-linear3
    _nystroem_transform_dev(ctx, dx, model, n_rows, output, trace, KM_EPILOGUE_TPB, t0)
    _ = dx^
    _ = ctx^


def _nystroem_transform_dev[out_origin: MutOrigin, //](
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DType.float32],
    model: NystroemModel,
    n_rows: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
    elem_tpb: Int,
    t0: Int,
) raises:
    """The transform from X on the device (`dx`, n_rows x n_features)."""
    var kp = nystroem_params(model)
    var q = model.n_components
    var d = model.n_features
    # MOJOLEARN_STAGE_TIMES=1: wall per phase (each phase already drains).
    var st_on = STAGE_TIMES_ON
    var dc = _upload(ctx, model.components)
    var dnorm = _upload(ctx, model.normalization)
    var dk = ctx.enqueue_create_buffer[DType.float32](n_rows * q)
    var na = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var nb = ctx.enqueue_create_buffer[DType.float32](q)
    var kws = ctx.enqueue_create_buffer[DType.float32](
        km_kernel_workspace_floats(n_rows, q, d)
    )
    var demb = ctx.enqueue_create_buffer[DType.float32](n_rows * q)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(n_rows, q, q)
    )
    ctx.synchronize()
    var t1 = Int(perf_counter_ns())
    # The kernel-method entry reads the calling thread's device plan once; the
    # svm kernel rows shard over it (svm/multi_gpu.mojo::kernel_matrix_dispatch).
    if kp.kernel == KM_KERNEL_PRECOMPUTED:
        ctx.enqueue_copy(dst_buf=dk, src_buf=dx)  # X is the kernel with the fitted rows (d == q)
    else:
        var km_plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
        km_kernel_matrix(
            ctx, kp, dk, dx, dc, n_rows, q, d, na, nb, kws, elem_tpb,
            plan=km_plan,
        )
    ctx.synchronize()
    var t2 = Int(perf_counter_ns())
    trace.record_device(ctx, "nys.cross_kernel", dk, n_rows * q)
    _nys_gemm_into(ctx, demb, dk, dnorm, gws, n_rows, q, q, OP_NT)
    ctx.synchronize()
    var t3 = Int(perf_counter_ns())
    trace.record_device(ctx, "nys.embedding", demb, n_rows * q)
    fold_x_emit(ctx, demb, Int(output), n_rows * q)  # (lane w1042: to the host, or into a hand-off slot; waits)
    if st_on:
        print("NYS_TRANSFORM_STAGES rows=" + String(n_rows) + " alloc_upload_ms=" + String((t1 - t0) // 1000000)
              + " kernel_ms=" + String((t2 - t1) // 1000000) + " gemm_ms=" + String((t3 - t2) // 1000000)
              + " copy_out_ms=" + String((Int(perf_counter_ns()) - t3) // 1000000))
    _ = dc^
    _ = dnorm^
    _ = dk^
    _ = na^
    _ = nb^
    _ = kws^
    _ = demb^
    _ = gws^


# ===========================================================================
# RBFSampler
# ===========================================================================


@fieldwise_init
struct RBFSamplerModel(Movable):
    """`sklearn.kernel_approximation.RBFSampler` after `fit`."""

    var random_weights: List[Float32]
    """`random_weights_`, `n_features x n_components` row-major."""

    var random_offset: List[Float32]
    """`random_offset_`, `n_components`."""

    var n_features: Int
    var n_components: Int
    var gamma: Float32
    var seed: UInt64

    var sigma: Float32
    """`sqrt(2 gamma)`, computed ONCE on the host. Carried rather than
    recomputed so `transform` and any reproduction of the fit use the same
    bits. DEVIATION 1678."""

    var scale: Float32
    """`sqrt(2 / n_components)`, same argument."""


def rbf_sampler_fit_host(
    n_features: Int,
    n_components: Int,
    gamma: Float32,
    seed: UInt64,
    mut trace: IdentityTrace,
    tpb: Int = KM_RF_TPB,
) raises -> RBFSamplerModel:
    """`RBFSampler.fit(X)` (`kernel_approximation.py:351-393`).

    **IT DOES NOT LOOK AT `X`, AND NEITHER DOES THEIRS.** Their `fit` reads
    `X.shape[1]` and, when `gamma == "scale"`, `X.var()`; the draws themselves
    depend on nothing but `n_features`, `n_components` and the random state.
    So this signature takes `n_features` rather than `X`, which makes the
    fact visible instead of implied.

    **`gamma="scale"` is resolved by the Python door, not here**: the EXACT
    variance of the float32 cells, the reciprocal rounded once
    (`python/mojolearn/_scale_gamma.py`), so no fold order
    sits in front of the draws and this entry still takes a gamma, not X.

    `n_components` is refused non-positive by name (DEVIATION 1686);
    scikit-learn's own constraint is `Interval(Integral, 1, None,
    closed="left")`.
    """
    if n_features <= 0:
        raise Error(
            "rbf_sampler_fit_host: n_features must be positive, got "
            + String(n_features)
        )
    if n_components <= 0:
        raise Error(
            "rbf_sampler_fit_host: n_components must be positive, got "
            + String(n_components)
            + ". scikit-learn's constraint is Interval(Integral, 1, None,"
            " closed='left')."
        )
    if gamma != gamma or not (gamma > Float32(0.0)):
        raise Error(
            "rbf_sampler_fit_host: gamma must be POSITIVE; got a value that"
            " is not greater than zero (spelled `not (gamma > 0)` so a NaN"
            " is refused by the same test). At gamma = 0 every weight is"
            " zero and the feature map is a constant; at gamma < 0 the"
            " square root in sqrt(2 gamma) is NaN. Pass gamma > 0."
        )

    var sigma = km_weight_sigma(gamma)
    var scale = km_feature_scale(n_components)

    var ctx = _family_ctx()
    var dw = ctx.enqueue_create_buffer[DType.float32](
        n_features * n_components
    )
    var db = ctx.enqueue_create_buffer[DType.float32](n_components)
    ctx.synchronize()
    km_random_weights(
        ctx, dw, seed, n_features, n_components, sigma, tpb
    )
    km_random_offsets(ctx, db, seed, n_components, tpb)
    ctx.synchronize()
    trace.record_device(ctx, "rf.weights", dw, n_features * n_components)
    trace.record_device(ctx, "rf.offsets", db, n_components)
    trace.record_scalar_f32("rf.sigma", sigma)
    trace.record_scalar_f32("rf.scale", scale)

    var w = _download(ctx, dw, n_features * n_components)
    var b = _download(ctx, db, n_components)
    _ = dw^
    _ = db^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return RBFSamplerModel(
        w^, b^, n_features, n_components, gamma, seed, sigma, scale
    )


def rbf_sampler_transform_host(
    model: RBFSamplerModel,
    x: List[Float32],
    n_rows: Int,
    mut trace: IdentityTrace,
    tpb: Int = KM_RF_TPB,
) raises -> List[Float32]:
    """`RBFSampler.transform(X)` (`kernel_approximation.py:395-417`):

        projection = safe_sparse_dot(X, self.random_weights_)
        projection += self.random_offset_
        np.cos(projection, projection)
        projection *= (2.0 / self.n_components) ** 0.5

    `n_rows x n_components` row-major.

    The dot is `identical_gemm_into` at `OP_NN` (`X` is `n x d`,
    `random_weights_` is `d x D`), profile
    `mojolearn.identical.gemm.fp32.v1`; `linalg.matmul` is refused. The
    remaining three lines are `feature_map_epilogue_kernel`, in their order.

    **THIS IS THE ONE ARM OF THE LANE WHOSE ARITHMETIC INTENSITY MIGHT
    SURVIVE IDENTICAL.** See the README's WHAT THIS WILL COST, and note that
    the sentence there is a HYPOTHESIS: nothing in this lane has been timed.
    """
    km_validate_matrix(x, n_rows, model.n_features, "rbf_sampler transform X")
    var d = model.n_features
    var dd = model.n_components

    var ctx = _family_ctx()
    var dx = _upload(ctx, x)
    var dw = _upload(ctx, model.random_weights)
    var db = _upload(ctx, model.random_offset)
    var dp = ctx.enqueue_create_buffer[DType.float32](n_rows * dd)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(n_rows, dd, d)
    )
    ctx.synchronize()

    # RBF_IDN_FUSED: the projection as the per-cell chain (and the whole
    # transform in that launch when no stage needs the projection alone)
    var chain = False
    var whole = False
    # C25_PROJECTION_REUSE (the IDENTICAL default): the
    # projection for every d through classical_projection_kernel. Restored 2026-10-10
    # from the tombstone patch after grid pass 2 (vendor geo-mean 0.903x, worst 0.983x).
    comptime if RBF_IDN_FUSED or C25_PROJECTION_REUSE:
        chain = (C25_PROJECTION_REUSE or d <= RBF_FUSED_MAX_D) and n_rows * dd > 0
        whole = chain and not trace.enabled
        if chain:
            _rbf_idn_fused_launch(ctx, dp, dx, dw, db, n_rows, d, dd, model.scale, whole)
    if not chain:
        identical_gemm_into(ctx, dp, dx, dw, gws, n_rows, dd, d, OP_NN)
    ctx.synchronize()
    trace.record_device(ctx, "rf.projection", dp, n_rows * dd)

    if not whole:
        km_feature_map_epilogue(
            ctx, dp, db, n_rows, dd, model.scale, tpb
        )
    ctx.synchronize()
    trace.record_device(ctx, "rf.feature_map", dp, n_rows * dd)

    var out = _download(ctx, dp, n_rows * dd)
    _ = dx^
    _ = dw^
    _ = db^
    _ = dp^
    _ = gws^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return out^


def rbf_sampler_transform_host_into[out_origin: MutOrigin, //](
    model: RBFSamplerModel,
    x: List[Float32],
    n_rows: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
    tpb: Int = KM_RF_TPB,
) raises:
    """The public transform written directly to caller-owned host storage."""
    km_validate_matrix(x, n_rows, model.n_features, "rbf_sampler transform X")
    var t0 = Int(perf_counter_ns())
    var ctx = _family_ctx()
    var dx = _upload(ctx, x)
    _rbf_transform_dev(ctx, dx, model, n_rows, output, trace, tpb, t0)
    _ = dx^
    _ = ctx^


def rbf_sampler_transform_ptr_into[out_origin: MutOrigin, //](
    model: RBFSamplerModel,
    xaddr: Int,
    n_rows: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
) raises:
    """KM_FAST_PTR_IN: `rbf_sampler_transform_host_into` with X read from
    the caller's address on the device (`_upload_checked`)."""
    var t0 = Int(perf_counter_ns())
    var ctx = _family_ctx()
    var dx = _upload_checked(ctx, xaddr, n_rows, model.n_features, "rbf_sampler transform X")
    _rbf_transform_dev(ctx, dx, model, n_rows, output, trace, KM_RF_TPB, t0)
    _ = dx^
    _ = ctx^


def _rbf_transform_dev[out_origin: MutOrigin, //](
    ctx: DeviceContext,
    mut dx: DeviceBuffer[DType.float32],
    model: RBFSamplerModel,
    n_rows: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
    tpb: Int,
    t0: Int,
) raises:
    """The transform from X on the device (`dx`, n_rows x n_features)."""
    var d = model.n_features
    var dd = model.n_components
    var st_on = STAGE_TIMES_ON
    var dw = _upload(ctx, model.random_weights)
    var db = _upload(ctx, model.random_offset)
    var dp = ctx.enqueue_create_buffer[DType.float32](n_rows * dd)
    var gws = ctx.enqueue_create_buffer[DType.float32](
        identical_gemm_workspace_max_floats(n_rows, dd, d)
    )
    ctx.synchronize()
    var t1 = Int(perf_counter_ns())
    var fused = False
    # RBF_IDN_FUSED: the projection as the per-cell chain (and the whole
    # transform in that launch when no stage needs the projection alone)
    var chain = False
    # C25_PROJECTION_REUSE (the IDENTICAL default): the
    # projection for every d through classical_projection_kernel. Restored 2026-10-10
    # from the tombstone patch after grid pass 2 (vendor geo-mean 0.903x, worst 0.983x).
    comptime if RBF_IDN_FUSED or C25_PROJECTION_REUSE:
        chain = (C25_PROJECTION_REUSE or d <= RBF_FUSED_MAX_D) and n_rows * dd > 0
        fused = chain and not trace.enabled
        if chain:
            _rbf_idn_fused_launch(ctx, dp, dx, dw, db, n_rows, d, dd, model.scale, fused)
    if not fused and not chain:
        identical_gemm_into(ctx, dp, dx, dw, gws, n_rows, dd, d, OP_NN)
    ctx.synchronize()
    var t2 = Int(perf_counter_ns())
    trace.record_device(ctx, "rf.projection", dp, n_rows * dd)
    if not fused:
        km_feature_map_epilogue(
            ctx, dp, db, n_rows, dd, model.scale, tpb
        )
    ctx.synchronize()
    var t3 = Int(perf_counter_ns())
    trace.record_device(ctx, "rf.feature_map", dp, n_rows * dd)
    fold_x_emit(ctx, dp, Int(output), n_rows * dd)  # (lane w1042: to the host, or into a hand-off slot; waits)
    if st_on:
        print("RBF_TRANSFORM_STAGES rows=" + String(n_rows) + " alloc_upload_ms=" + String((t1 - t0) // 1000000)
              + " gemm_ms=" + String((t2 - t1) // 1000000) + " epilogue_ms=" + String((t3 - t2) // 1000000)
              + " copy_out_ms=" + String((Int(perf_counter_ns()) - t3) // 1000000))
    _ = dw^
    _ = db^
    _ = dp^
    _ = gws^
