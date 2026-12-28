# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`raft/sparse/solver/detail/lanczos.cuh`: the thick-restart Lanczos
eigensolver cuVS's spectral embedding calls, function for function.

WHICH VARIANT THEIRS IS, read from the file: a single-vector Lanczos with
FULL REORTHOGONALIZATION at every step (`lanczos_aux:343-369`: `uu = V^T u`
over `V[0..i]`, `u -= V uu`, `alpha_i += uu_i`), a CLAMP of `alpha_i` below
`1e-9`, of `u`'s entries below `1e-7` and of `beta_i` below `1e-6` to zero
(`:374-389`), a projected `ncv x ncv` matrix solved by cuSOLVER `syevd`
(`lanczos_solve_ritz:175`), the `k` wanted Ritz pairs sliced by `which`,
and a THICK RESTART (`lanczos_smallest:537-748`): the `k` Ritz vectors
become `V[0..k)`, `beta_k = beta[ncv-1] * s` (the last row of the selected
eigenvectors) is written into row and column `k` of the next projected
matrix, a new `V[k]` is the residual re-orthogonalized against the Ritz
vectors, and the iteration continues from `k + 1`. Convergence is `res =
||beta_k|| <= tol` or `iter >= maxIter` where `iter` counts Lanczos steps
(`ncv`, then `+= ncv - k` per restart). This is CuPy's `eigsh` structure,
which the RAFT file is an implementation of.

THE LAYOUT, which is most of what can go wrong here. Theirs: `V` is `ncv x
n` ROW-MAJOR (row `j` = Lanczos vector `j`), and cuBLAS reads the same bytes
as an `n x ncv` COLUMN-MAJOR matrix with `lda = n`, so `CUBLAS_OP_T` on it
is `V u` (one dot per Lanczos vector) and `CUBLAS_OP_N` is `V^T uu` (one
`(i+1)`-term contraction per coordinate). `eigVecs_dev` is `n x k`
COLUMN-MAJOR, i.e. the SAME BYTES as `k x n` row-major with Ritz vector `c`
contiguous -- which is why `x_T = ritz as k x n` can be copied straight into
`V[0..k)` at the restart (`:544-547`). Ours keeps every one of those
layouts: `V` is `ncv * n` floats row-major, the Ritz vectors are `k * n`
floats with vector `c` at `[c*n, (c+1)*n)`.

WHAT IS VENDOR-SHAPED IN THEIRS, and what stands where
------------------------------------------------------
  cusparse SpMV (COO ALG2)        -> `spmv_kernel`: one thread per row, the
                                     row's entries ASCENDING BY COLUMN (the
                                     COO is canonically sorted), `acc =
                                     ftz(fma(val, x[col], acc))` seeded
                                     `+0.0`. A pure function of the row.
  cublas dot / raft norm (over n)  -> `gemm/checks/gemm_identical.mojo::
                                     identical_gemm` at `m = n = 1, k = n`,
                                     `OP_NT` -- profile `mojolearn.identical.
                                     gemm.fp32.v1`'s fixed tree over `n`,
                                     FROZEN, imported, never re-spelled.
                                     `sqrt` of the 1x1 through
                                     `identical_sqrt` on the host.
  cublas gemv OP_T (V u)          -> `identical_gemm` `OP_NT`, `m = i + 1`,
                                     `n = 1`, `k = n`.
  cublas gemv OP_N (V^T uu)       -> `identical_gemm` `OP_TN`, `m = n`,
                                     `n = 1`, `k = i + 1`, then one
                                     subtraction per coordinate (cuBLAS's
                                     `alpha = -1, beta = 1` epilogue).
  cublas gemm (V^T E_k)           -> `identical_gemm` `OP_TN`, `m = k`,
                                     `n = n`, `k = ncv`, producing the Ritz
                                     vectors `k x n` row-major directly.
  cublas axpy                     -> `axpy_kernel`: `y = ftz(fma(a, x, y))`.
  cusolver syevd                  -> `spectral/checks/symmetric_eig_host.
                                     mojo` (DEVIATIONS 770, 771).
  the small host-read scalars     -> host, through `identical_*`; `res`
  (alpha_i + uu_i, clamps, res)      is the device `identical_gemm`.
Every division is a single IEEE `/` (row 10: correct on normals on every
column measured); every seam a kernel writes is flushed.

============ DEVIATION 772: THE START VECTOR `v0` ==========================
REFERENCE: `lanczos_compute_eigenpairs:777-794` draws `v0 ~ U(0, 1)^n` from
`raft::random::uniform` on `RngState(seed)` (Philox 4x32-10 through RAFT's
generator, on the device), or from `std::random_device` when no seed is
given. cuVS passes the user's seed (`spectral_embedding.cuh:70`).
HERE: `v0[i] = splitmix64(seed, i) >> 40` as a 24-bit integer times `2^-24`
-- a host hashed uniform in `[0, 1)` that is a pure function of `(seed, n)`
and performs no host rounding -- uploaded once, recorded as `spectral.
lanczos.v0`. RAFT's Philox + uniform mapping is not implemented: it is ~600
lines of generator whose only output here is a start vector, and the
eigenpairs Lanczos CONVERGES TO do not depend on it (to the tolerance).
The bits of the trajectory do, which is why the card records it. The
no-seed arm is REFUSED BY NAME (`seed=None: std::random_device is not
reproducible; pass a seed`).
============ DEVIATION 773: `V` IS ZERO-FILLED ============================
REFERENCE: `V = make_device_matrix(ncv, n)` (`:429`) is NOT initialized, and
the first `lanczos_aux` pass at `i = 0` reads `V[(0 - 1 + ncv) % ncv] =
V[ncv - 1]` scaled by `beta[ncv - 1] = 0` (`:333-340`). `0 * garbage` is
`0` unless the garbage is `inf`/`NaN`, in which case the first `u` is
poisoned.
HERE: `V` is memset to zero. `fma(0, 0, vv) == vv` bit for bit, so against
a zero `V[ncv - 1]` the axpy is an exact no-op and the bits equal a
reference-BLAS `saxpy` that returns early on `alpha == 0`; the deviation
only removes the poison arm.
============ DEVIATION 779: `u -= V^T uu` IS TWO ROUNDINGS, NOT ONE =======
REFERENCE: ONE `cublas gemv` with `CUBLAS_OP_N`, `alpha = -1`, `beta = 1`
(`:357-369`), which is free to fuse its `beta` epilogue into the last
accumulation of each coordinate.
HERE: `identical_gemm` `OP_TN` into a temporary, then `sub_kernel`'s
`ftz(y - x)`. ONE EXTRA ROUNDING PER COORDINATE, taken deliberately:
the contraction belongs to profile `mojolearn.identical.gemm.fp32.v1`,
which owns the rounding of its own accumulator and has no `beta` entry
point. The same shape applies to the restart's `u -= 1 * temp`
(`:664-671`), where the `1 *` moves no bits either way. Named here so
nobody rediscovers it from a diff. Contract section 5.2, seam K6.
============ DEVIATION 780: THE SOLVER BOUNDS THAT ARE ACTUALLY OURS ======
**THREE OF THIS DEVIATION'S ORIGINAL FIVE CLAUSES ARE STRUCK. THEY WERE
NEVER DEVIATIONS.** They were recorded as ours on 2026-08-23 while no cuVS
26.08 existed on this machine, by comparing against cuVS 25.08, which
spells the same three things as literals. cuVS 26.08 landed at
`~/CascadeProjects/upstream/cuvs-v26.08.00` (tag v26.08.00, `6ba2ce2`) and
says, VERBATIM, what this lane computes:

    detail/spectral_embedding.cuh:64  config.max_iterations = 10 * n_samples;
    detail/spectral_embedding.cuh:65-66
        RAFT_EXPECTS(n_samples - config.n_components > 0,
                     "Please set `ncv` to a value in (0, n_samples)");
    detail/spectral_embedding.cuh:67
        config.ncv = std::min(n_samples - config.n_components,
                              std::max(2 * config.n_components + 1, 20));
    detail/spectral_embedding.cuh:68  config.tolerance = spectral_embedding_config.tolerance;

So STRUCK: C1 (`ncv`), C2 (`max_iterations`) and C3 (a plumbed
`tolerance`; the field is real, `preprocessing/spectral_embedding.hpp:59`,
defaulted `1e-5f`). The `n - k` clamp this header once described as
"repairing a hole in theirs" IS THEIRS, and so is the RAFT_EXPECTS beside
it, down to the message string this lane raises. Reading the wrong tree
does not only invent defects in our code, it invents ORIGINALITY we do not
have, and claiming a deviation we did not make is exactly as bad as
missing one.

WHAT REMAINS UNDER 780, and both live in code that stands where a CLOSED
vendor library does, not in the referenced driver:
  (a) the host Jacobi's sweep cap of 60, which RETURNS an unconverged
      basis instead of raising, where Numerical Recipes uses 50 and calls
      `nrerror` (`checks/symmetric_eig_host.mojo`, contract seam J6);
  (b) `lanczos_smallest`'s admissibility guard below, which admits
      `ncv == n` where `lanczos_types.hpp:50` says `n_components + 1 < ncv
      < n`, strict at both ends. Unreachable through the implemented driver,
      since theirs computes `ncv <= n - k < n`; it can only be reached by
      a direct caller.
The `NCV` and `MAXITER` sabotage arms below KEEP THEIR VALUE and change
their meaning: they no longer test a choice of ours, they inject cuVS
25.08's older spelling and so test that this lane matches the 26.08 one.
============ THEIR TRANSPOSED LAUNCH BOUNDS, NOT IMPLEMENTED, NO BITS MOVED ====
`lanczos_solve_ritz` launches `kernel_triangular_populate` as
`<<<blockSize, numBlocks>>>` (`:161-162`) with `blockSize = 256` and
`numBlocks = ceil(ncv / 256)`: the two arguments are SWAPPED relative to
its neighbor `kernel_triangular_beta_k` (`:165-168`), so it runs 256
blocks of `ceil(ncv/256)` threads instead of the reverse. It happens to
COVER every row, because `256 * ceil(ncv/256) >= ncv` at every `ncv`, and
the kernel writes each cell once, so NO BIT MOVES. Recorded, not implemented:
ours builds the projected matrix in a host loop over all `ncv` rows.
============ DEVIATION 774: A BREAKDOWN IS TAKEN, NOT DIVIDED OR REFUSED ===
(rewritten by lane r17-diffmap-lanczos, 2026-12-01; it refused a restart
breakdown by name and let a step's breakdown through.)
REFERENCE: a step clamps `u` at `1e-7` AFTER taking `beta_i = ||u||`
(`:376-389`), normalizes by `beta_i == 0 ? 1 : beta_i` (`:106-110`), and the
restart divides by `beta[k]` with no guard (`:681-687`). On a near rank-one
operator the normalized vector is mostly the clamp's error, V loses
orthogonality and the one re-orthogonalization pass amplifies it to inf and
NaN within ~25 steps (`wide` DiffusionMap / SpectralEmbedding, L40S probe
2026-12-01); a zero `beta[k]` gives inf/NaN eigenpairs.
HERE: the u clamp runs before a SECOND re-orthogonalization pass, beta is
the norm after it (clamped at `1e-6`), the restart re-orthogonalizes twice,
and a beta (or the restart's `||u||`) that clamps to zero takes a fixed,
orthogonalized breakdown vector (`_breakdown_vector`, the BREAKDOWN block
below `_norm2`). The only refusal left is `lanczos_exhausted_message`. Same
words on every column and in the host oracle.
======================================================================
"""
from core.classical_fast_nvamd import CF_LANCZOS_ID_DEV, CF_IDN_SPECTRAL_VECS_DEVICE, CF_LANCZOS_FAST
from spectral.impl.sparse.solver.detail.lanczos_fast_wave import FL_TPB, _fl_block_sum, fl_spmv_warp_kernel
from checks.numerics import identical_mul
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from max.gpu import WARP_SIZE, block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from std.math import sqrt as _fl_sqrt
from std.sys.info import has_accelerator
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.atomic import Atomic

from core.device_zero import enqueue_fill_n
from core.identity_trace import IdentityTrace
from gemm.checks.gemm_identical import (
    identical_gemm,
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NT, OP_TN
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul_add,
    identical_sqrt,
)
from spectral.checks.device_io import download_f32, upload_f32
from core.seed_none import seed_of_none, SEED_NONE_SOLVER
from spectral.checks.symmetric_eig_host import (
    SAB_ROTATE_UNFUSED,
    SAB_SWEEP_CAP,
    SAB_TIE_REVERSE,
)
from x_decomp.cells import F32Ptr
from x_decomp.device import DevExec
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.spmv_order import IDN_SPMV_LANES, SPMV_LANES
from spectral.impl.sparse.matrix.detail.diagonal import SAB_LAPLACIAN_SEAM
from spectral.impl.sparse.solver.lanczos_types import (
    LanczosSolverConfig,
    LanczosStatus,
    lanczos_which_split,
)
from gemm.fast_matrix_units import GEMM_FAST_MAX_MATMUL
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_NVIDIA

# ---------------------------------------------------------------------------
# THE SOLVER'S PRODUCTS (lane w495, audit w495a, 2026-12-18). Every GEMM-entry
# product of this file goes through `_lz_gemm` / `_lz_gemm_into`. In a `fast`
# build on NVIDIA the classical entry sends every product to MAX's matmul, whose
# fp32 operands are TF32 there. The product that matters is the Ritz product
# `ritz = E_k^T V` (OP_TN, `k x n x ncv`: transposed into the workspace, then
# MAX's NN matmul): it becomes V[0..k) at every restart and is the returned
# eigenvector block, so a TF32 operand (2^-11) moves each Ritz vector by about
# 1e-3, the restarted basis loses orthogonality to that level, and a 1e-5 solve
# cannot converge (umap_device_checks `test_spectral_components`, NVIDIA sm_80
# fast at 26f7ee572c: residual 2.6e-4). On the LANCZOS_FAST route (the NVIDIA
# and AMD fast default) the per-step dots and re-orthogonalizations are the
# fp32 `fl_*` kernels and do not pass here; the start vector, a breakdown, the
# careful restart and a traced solve do, and take the same rule so the solver
# has one product rule. They keep full fp32 operands through the one fast-only
# body, gemm/fp32_operands_fast.mojo (Nystroem's products use it too). AMD's
# fp32 MFMA and Apple keep their route; the host column and an identical build
# compile the `else` lines, the calls this file made before.
# ---------------------------------------------------------------------------
comptime LZ_FAST_FP32_PRODUCTS = GEMM_FAST_MAX_MATMUL and TARGET_COLUMN == COLUMN_NVIDIA


@always_inline
def _lz_gemm_into(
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
    """A Lanczos product (`identical_gemm_into`'s contract: asynchronous, `ws` caller-owned)."""
    comptime if LZ_FAST_FP32_PRODUCTS:
        from gemm.fp32_operands_fast import fp32_operands_gemm_into
        fp32_operands_gemm_into(ctx, c, a, b, ws, m, n, k, op)
    else:
        identical_gemm_into(ctx, c, a, b, ws, m, n, k, op)


@always_inline
def _lz_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """A Lanczos product (`identical_gemm`'s contract: it waits before it returns)."""
    comptime if LZ_FAST_FP32_PRODUCTS:
        from gemm.fp32_operands_fast import fp32_operands_gemm
        fp32_operands_gemm(ctx, c, a, b, m, n, k, op)
    else:
        identical_gemm(ctx, c, a, b, m, n, k, op)


# ---------------------------------------------------------------------------
# SABOTAGES (build defines; never on by default; each must make a gate FAIL
# or be recorded as inert in the README). The pattern is gemm_identical's.
# ---------------------------------------------------------------------------
#: Rotate the matvec's per-row contraction start by the block index: the
#: order becomes a function of launch geometry. Must fail device == oracle.
comptime SAB_SPMV_ROTATE = is_defined["MOJOLEARN_SPECTRAL_SABOTAGE_SPMV_ROTATE"]()
#: Re-flip every selected T-eigenvector's sign on the DEVICE ARM ONLY after
#: the shared host solve: DEVIATION 770's rule broken on one side. Must
#: fail device == oracle at the first Ritz-vector stage.
comptime SAB_SIGN_FLIP = is_defined["MOJOLEARN_SPECTRAL_SABOTAGE_SIGN_FLIP"]()
#: The norms' host `sqrt` through `std.math.sqrt` instead of
#: `identical_sqrt`. On a host with a correctly rounded sqrt this is INERT
#: (reported, not asserted); it exists to be measured on each host.
comptime SAB_STD_SQRT = is_defined["MOJOLEARN_SPECTRAL_SABOTAGE_STD_SQRT"]()
#: MIRROR-FIDELITY ARM (DEVIATION 780). Drop the `n - k` clamp from `ncv`,
#: so `ncv = min(n_samples, max(2k + 1, 20))` -- cuVS 25.08's spelling,
#: which 26.08 replaced (`detail/spectral_embedding.cuh:67`). This is not a
#: choice of ours being tested; it is a REGRESSION ARM against the older
#: reference. READ BY
#: `impl/preprocessing/detail/spectral_embedding.mojo`; it
#: lives here because that module imports this one and the reverse would
#: be a cycle. The device arm's `ncv` then differs from the oracle's, which
#: recomputes it, so the two cards carry DIFFERENT NUMBERS OF STAGES: this
#: arm must fail as a STRUCTURAL divergence, which is the shape a changed
#: bound has and is why the card records `converged_restarts_iter`.
comptime SAB_NCV = is_defined["MOJOLEARN_SPECTRAL_SABOTAGE_NCV"]()
#: MIRROR-FIDELITY ARM (DEVIATION 780). `max_iterations = 1000`, cuVS
#: 25.08's literal, where 26.08 writes `10 * n_samples`
#: (`detail/spectral_embedding.cuh:64`). REPORT, not FAIL: on every fixture in
#: this lane the residual converges long before either bound, so this arm
#: is EXPECTED TO BE INERT and its value is telling us so. A fixture it
#: does not move is a fixture that does not test the bound, and the lane
#: OWES one that does (README).
comptime SAB_MAXITER = is_defined["MOJOLEARN_SPECTRAL_SABOTAGE_MAXITER"]()


def spectral_sabotage_name() -> String:
    """Every sabotage arm this lane defines, named in one string, so a card
    and a gate line both carry which arms were compiled in. An arm that is
    on and unnamed is the worst state an instrument of this kind can be
    in."""
    var s = String("")
    comptime if SAB_SPMV_ROTATE:
        s += "SPMV_ROTATE "
    comptime if SAB_SIGN_FLIP:
        s += "SIGN_FLIP "
    comptime if SAB_STD_SQRT:
        s += "STD_SQRT "
    comptime if SAB_NCV:
        s += "NCV "
    comptime if SAB_MAXITER:
        s += "MAXITER "
    comptime if SAB_LAPLACIAN_SEAM:
        s += "LAPLACIAN_SEAM "
    comptime if SAB_SWEEP_CAP:
        s += "SWEEP_CAP "
    comptime if SAB_ROTATE_UNFUSED:
        s += "ROTATE_UNFUSED "
    comptime if SAB_TIE_REVERSE:
        s += "TIE_REVERSE "
    if s == "":
        return String("none")
    return s


#: Scheduling width of every elementwise / per-row launch below. Nothing
#: here folds across threads, so it cannot reach a bit; the gates vary it.
comptime LANCZOS_TPB = 256

#: The three clamps, `lanczos.cuh:374, 386, 389`.
comptime LANCZOS_ALPHA_CLAMP = Float32(1e-9)
comptime LANCZOS_U_CLAMP = Float32(1e-7)
comptime LANCZOS_BETA_CLAMP = Float32(1e-6)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def spmv_kernel(
    result: MutPointer[Float32, MutAnyOrigin],
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`cusparseSpMV(A, v) -> u` (`:304-313`): one thread per row, the
    row's entries in their canonical (ascending column) order, `acc =
    ftz(identical_mul_add(val, x[col], acc))` from `+0.0`. THE FIXED-ORDER
    CONTRACTION of the matvec: a pure function of the row's bits and of
    nothing about the launch."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r >= Int(n_in):
        return
    var lo = Int(indptr.unsafe_load(r))
    var hi = Int(indptr.unsafe_load(r + 1))
    var acc = Float32(0.0)
    comptime if SAB_SPMV_ROTATE:
        var cnt = hi - lo
        if cnt > 0:
            var start = lo + (Int(block_idx.x) % cnt)
            for jj in range(cnt):
                var j = lo + ((start - lo + jj) % cnt)
                acc = ftz(
                    identical_mul_add(
                        vals.unsafe_load(j), x.unsafe_load(Int(cols.unsafe_load(j))), acc
                    )
                )
    else:
        for j in range(lo, hi):
            acc = ftz(
                identical_mul_add(
                    vals.unsafe_load(j), x.unsafe_load(Int(cols.unsafe_load(j))), acc
                )
            )
    result.unsafe_store(r, acc)


#: Rows a block of `id_spmv_lanes_kernel` serves (one lane group each).
comptime ID_SPMV_ROWS = 8
comptime ID_SPMV_TPB = SPMV_LANES * ID_SPMV_ROWS


def id_spmv_lanes_kernel(
    result: MutPointer[Float32, MutAnyOrigin],
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`spmv_kernel` in the lane order of `spectral/spmv_order.mojo`: one
    thread per lane of a row (SPMV_LANES lanes, ID_SPMV_ROWS rows a block),
    each a strided `fma` chain over the row's ascending entries, then the
    row's lane 0 folds the SPMV_LANES lane sums in the fixed pairwise tree.
    A pure function of the row's bits: the block shape only schedules."""
    var part = stack_allocation[
        ID_SPMV_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var t = Int(thread_idx.x)
    var slot = t // SPMV_LANES
    var lane = t % SPMV_LANES
    var r = Int(block_idx.x) * ID_SPMV_ROWS + slot
    var live = r < Int(n_in)
    var acc = Float32(0.0)
    if live:
        var hi = Int(indptr.unsafe_load(r + 1))
        var j = Int(indptr.unsafe_load(r)) + lane
        comptime if SAB_SPMV_ROTATE:
            j = Int(indptr.unsafe_load(r)) + ((lane + Int(block_idx.x)) % SPMV_LANES)
        while j < hi:
            acc = ftz(
                identical_mul_add(
                    vals.unsafe_load(j), x.unsafe_load(Int(cols.unsafe_load(j))), acc
                )
            )
            j += SPMV_LANES
    part[unsafe_offset=t] = acc
    barrier()
    if live and lane == 0:
        var base = slot * SPMV_LANES
        var w = SPMV_LANES // 2
        while w >= 1:
            for l in range(w):
                part[unsafe_offset=base + l] = ftz(part[unsafe_offset=base + l] + part[unsafe_offset=base + l + w])
            w = w // 2
        result.unsafe_store(r, part[unsafe_offset=base])


# TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-13-cluster (non-owner; owner expdel2-05-base); code recoverable at 7c24f5181f.
# Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-13-cluster.patch; record in docs/TOMBSTONES.md.


def spmv_enqueue(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut ub: DeviceBuffer[DType.float32],
    mut xb: DeviceBuffer[DType.float32],
    x_off: Int,
    n: Int,
    tpb: Int,
) raises:
    """`u = A x` for the pinned step, enqueued: the lane kernel under
    `IDN_SPMV_LANES`, the per-row chain otherwise. `x` is `xb` from float
    `x_off`."""
    var u = ub.unsafe_ptr()
    var x = xb.unsafe_ptr().unsafe_offset(x_off)
    comptime if IDN_SPMV_LANES:
        ctx.enqueue_function[id_spmv_lanes_kernel](
            u, A.indptr.unsafe_ptr(), A.cols.unsafe_ptr(),
            A.vals.unsafe_ptr(), x, Int32(n),
            grid_dim=((n + ID_SPMV_ROWS - 1) // ID_SPMV_ROWS, 1, 1),
            block_dim=(ID_SPMV_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[spmv_kernel](
            u, A.indptr.unsafe_ptr(), A.cols.unsafe_ptr(),
            A.vals.unsafe_ptr(), x, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )


def scale_vector_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    scalar: Float32,
    n_in: Int32,
):
    """`unary_op(y -> y / *device_scalar)` (`:445-448`, `:588-592`,
    `:681-687`): one division per element, flushed."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i, ftz(src.unsafe_load(i) / scalar))


def kernel_normalize(
    u: MutPointer[Float32, MutAnyOrigin],
    beta_j: Float32,
    v: MutPointer[Float32, MutAnyOrigin],
    v_next: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`kernel_normalize` (`:100-113`): `v = u / (beta[j] == 0 ? 1 :
    beta[j])`, then `V[j + 1] = v`. `v_next` is `V + (j + 1) * n`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var val: Float32
    if beta_j == Float32(0.0):
        val = ftz(u.unsafe_load(i) / Float32(1.0))
    else:
        val = ftz(u.unsafe_load(i) / beta_j)
    v.unsafe_store(i, val)
    v_next.unsafe_store(i, val)


def axpy_kernel(
    y: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    a: Float32,
    n_in: Int32,
):
    """`cublas axpy` / `binary_op(u - s * V)`: `y = ftz(fma(a, x, y))`. With
    `a = -1` this is `y - x` in one rounding; with `a = -alpha` it is the
    restart's `u_element - alpha * V_0_element` (`:631-638`), which nvcc
    contracts to the same fma by default."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    y.unsafe_store(i, ftz(identical_mul_add(a, x.unsafe_load(i), y.unsafe_load(i))))


def sub_kernel(
    y: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """The `alpha = -1, beta = 1` gemv epilogue and `u - 1 * temp`
    (`:664-671`): `y = ftz(y - x)`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    y.unsafe_store(i, ftz(y.unsafe_load(i) - x.unsafe_load(i)))


def clamp_down_vector_kernel(
    vec: MutPointer[Float32, MutAnyOrigin], threshold: Float32, n_in: Int32
):
    """`kernel_clamp_down_vector` (`:121-126`): `fabs(x) < thr ? 0 : x`. A
    SELECT, not a `max`/`min`, so ADDENDUM 11 does not apply; `-0.0` has
    `fabs == 0 < thr` and becomes `+0.0`, which `check_spectral_signed_zero`
    plants and asserts on device and host."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var x = vec.unsafe_load(i)
    if abs(x) < threshold:
        vec.unsafe_store(i, Float32(0.0))


def copy_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i, src.unsafe_load(i))


# ---------------------------------------------------------------------------
# Host-side scalar seams (their `kernel_clamp_down<<<1,1>>>`, the
# `raft::linalg::add` of two device scalars, the norms' sqrt).
# ---------------------------------------------------------------------------


def clamp_down(value: Float32, threshold: Float32) -> Float32:
    """`kernel_clamp_down` (`:115-119`)."""
    if abs(value) < threshold:
        return Float32(0.0)
    return value


def _host_sqrt(x: Float32) -> Float32:
    comptime if SAB_STD_SQRT:
        from std.math import sqrt

        return sqrt(x)
    else:
        return identical_sqrt(x)


def _grid(n: Int, tpb: Int) -> Int:
    return (n + tpb - 1) // tpb


# ---------------------------------------------------------------------------
# The reductions over n: v1 GEMM, 1x1 / (i+1)x1 / nx1 / kxn.
# ---------------------------------------------------------------------------


def _dot(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32],
    n: Int,
) raises -> Float32:
    """`raft::linalg::dot(v, u)` / the squared norm: `identical_gemm` at
    `m = n = 1, k = n`, `OP_NT`."""
    var c = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.synchronize()
    _lz_gemm(ctx, c, x, y, 1, 1, n, OP_NT)
    var out = download_f32(ctx, c, 1)
    _ = c^
    return out[0]


def _norm2(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], n: Int
) raises -> Float32:
    """`raft::linalg::norm<L2Norm, ALONG_ROWS>(..., sqrt_op())`: the fixed
    tree over `n` then `identical_sqrt` on the host."""
    # A second VIEW of the same bytes: `identical_gemm` takes `a` and `b`
    # mutably and Mojo refuses one buffer in both slots.
    var xv = x.create_sub_buffer[DType.float32](0, n)
    var sq = _dot(ctx, x, xv, n)
    _ = xv^
    return ftz(_host_sqrt(sq))


# ---------------------------------------------------------------------------
# BREAKDOWN (DEVIATION 774, rewritten by lane r17-diffmap-lanczos, 2026-12-01)
# ---------------------------------------------------------------------------
# A near rank-one operator (the `wide` diffusion-map affinity: every entry
# within 1e-4 of 1, so -L_sym(K) has one eigenvalue at 0 and 63 within 1.5e-5
# of -1.0159) exhausts the Krylov space in two or three steps. cuVS's step
# then normalizes a residual of norm ~1e-6 AFTER zeroing its entries below
# 1e-7, so the new Lanczos vector is mostly the clamp's error, is not
# orthogonal to V, and the one re-orthogonalization pass (which assumes an
# orthonormal V) amplifies it: beta grew ~10x per step to inf, then NaN, at
# step 25-27 of the first pass on the L40S (`diffmap_gpu_trace.txt`), and
# the projected solve refused with route-specific words. ONE RULE, on every
# column and in the host oracle (`spectral/host/spectral_oracle.mojo`):
#   * a step clamps u (`1e-7`) BEFORE a second re-orthogonalization pass
#     against V[0..i] (classical Gram-Schmidt twice), and beta_i is the norm
#     AFTER it, clamped at `1e-6` as before. V stays orthonormal to working
#     precision whatever the size of the residual;
#   * beta_i == 0 (an invariant subspace) is a BREAKDOWN: T decouples there
#     (beta_i = 0 is exact), and V[i + 1] is the fixed vector
#     `lanczos_breakdown_kernel(LANCZOS_BREAKDOWN_SALT + i + 1)`
#     orthogonalized twice against V[0..i] and normalized
#     (`_breakdown_vector`). The same rule covers the restart's V[k] and
#     V[k + 1]; the restart's residual is re-orthogonalized twice too.
# The refusal that remains (`lanczos_exhausted_message`) is reachable only if
# the fixed vector lies in span(V) to 1e-6, and its words are the same on
# every column and in the oracle.
comptime LANCZOS_BREAKDOWN_SALT = UInt64(0xD1B54A32D192ED03)


def lanczos_exhausted_message(rows: Int, n: Int) -> String:
    """The one refusal of a breakdown, the same words on every column."""
    return (
        "lanczos: the Krylov space is exhausted: no direction is left"
        " orthogonal to the first " + String(rows) + " Lanczos vectors (n = "
        + String(n) + ")"
    )


def lanczos_breakdown_kernel(
    output: MutPointer[Float32, MutAnyOrigin], seed: UInt64, n_in: Int32
):
    """The breakdown start vector: `lanczos_v0_kernel`'s hash of `(seed,
    i)`, the top 24 bits scaled by `2^-24`, minus `0.5` (exact: the result
    is `(top - 2^23) * 2^-24`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var z = seed * UInt64(0x9E3779B97F4A7C15) + UInt64(i) + UInt64(1)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    z = z ^ (z >> 31)
    var top = Int32(UInt32((z >> 40) & UInt64(0xFFFFFF))) - Int32(8388608)
    output.unsafe_store(i, Float32(top) * Float32(5.9604644775390625e-08))


def _reorth_twice(
    ctx: DeviceContext,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut uu: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    rows: Int,
    n: Int,
    tpb: Int,
) raises:
    """`u -= V[0..rows)^T (V[0..rows) u)`, twice: `identical_gemm` `OP_NT`,
    `OP_TN`, then `sub_kernel`, per pass."""
    for _ in range(2):  # driver-loop: over the two Gram-Schmidt passes
        _lz_gemm(ctx, uu, V, u, rows, 1, n, OP_NT)
        _lz_gemm(ctx, tmp, V, uu, n, 1, rows, OP_TN)
        ctx.enqueue_function[sub_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()


def _breakdown_vector(
    ctx: DeviceContext,
    mut V: DeviceBuffer[DType.float32],
    j: Int,
    n: Int,
    mut w: DeviceBuffer[DType.float32],
    mut uu: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    tpb: Int,
) raises:
    """`V[j + 1]` = the breakdown start vector for slot `j + 1`,
    orthogonalized twice against `V[0..j]` and normalized (`_norm2`, one
    flushed division per element). `w` is an `n`-float scratch vector, `uu`
    holds `j + 1` floats. Raises `lanczos_exhausted_message` when the
    orthogonalized norm clamps to zero at `LANCZOS_BETA_CLAMP`."""
    var rows = j + 1
    ctx.enqueue_function[lanczos_breakdown_kernel](
        w.unsafe_ptr(), LANCZOS_BREAKDOWN_SALT + UInt64(rows), Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    _reorth_twice(ctx, V, w, uu, tmp, rows, n, tpb)
    var nrm = _norm2(ctx, w, n)
    if clamp_down(nrm, LANCZOS_BETA_CLAMP) == Float32(0.0):
        raise Error(lanczos_exhausted_message(rows, n))
    ctx.enqueue_function[scale_vector_kernel](
        V.unsafe_ptr().unsafe_offset(rows * n), w.unsafe_ptr(), nrm, Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()


# ---------------------------------------------------------------------------
# THE COMPONENTS RULE (audit-o1, 2026-12-05): the null space of a graph with
# several components is locked, the host column's `host_null_lock`
# (spectral/host/spectral_oracle.mojo, the rule and its reason) on the device.
# The component labels are integers (each vertex's lowest connected vertex),
# found by hook-and-jump rounds over the operator's stored off-diagonal
# nonzeros (hierarchy/impl/cluster/detail/dendrogram_device.mojo's pattern:
# an integer `Atomic.min`, so the order the hooks land in moves only the round
# count); the roots are found lowest first by an integer min per component;
# each locked vector is built per element, then orthogonalized and normalized
# by `_reorth_twice` / `_norm2` / `scale_vector_kernel`, the breakdown
# vector's statements, so its words are the host's.
# ---------------------------------------------------------------------------
comptime _LOCK_I32P = MutPointer[Int32, MutAnyOrigin]
comptime _LOCK_F32P = MutPointer[Float32, MutAnyOrigin]
#: `lock_mode` words of `lanczos_smallest_dev`
comptime LANCZOS_LOCK_OFF = 0
comptime LANCZOS_LOCK_NORMALIZED = 1  # D^(1/2) 1_C over components with an edge
comptime LANCZOS_LOCK_PLAIN = 2  # 1_C over every component


def lock_init_kernel(par: _LOCK_I32P, has: _LOCK_I32P, n_in: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    par.unsafe_store(i, Int32(i))
    has.unsafe_store(i, Int32(0))


def lock_hook_kernel(rows: _LOCK_I32P, cols: _LOCK_I32P, vals: _LOCK_F32P, par: _LOCK_I32P, has: _LOCK_I32P,
                     flag: _LOCK_I32P, nnz_in: Int32):
    """One stored entry: an off-diagonal nonzero marks both ends and hooks
    the larger of the two parents to the smaller (integer min)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(nnz_in):
        return
    var r = Int(rows.unsafe_load(e))
    var c = Int(cols.unsafe_load(e))
    if r == c or vals.unsafe_load(e) == Float32(0.0):
        return
    has.unsafe_store(r, Int32(1))
    has.unsafe_store(c, Int32(1))
    var pa = par.unsafe_load(r)
    var pb = par.unsafe_load(c)
    if pa != pb:
        flag.unsafe_store(0, Int32(1))
        var hi = pa if pa > pb else pb
        var lo = pb if pa > pb else pa
        _ = Atomic.min(par.unsafe_offset(Int(hi)), lo)


def lock_jump_kernel(par: _LOCK_I32P, n_in: Int32):
    """Each vertex points at its root (parents only decrease: the walk ends)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var r = Int(par.unsafe_load(i))
    while Int(par.unsafe_load(r)) != r:
        r = Int(par.unsafe_load(r))
    par.unsafe_store(i, Int32(r))


def lock_next_root_kernel(par: _LOCK_I32P, has: _LOCK_I32P, best: _LOCK_I32P, after: Int32, need_edge: Int32,
                          n_in: Int32):
    """best[0] = the lowest root above `after` (with an edge when `need_edge`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in) or i <= Int(after):
        return
    if Int(par.unsafe_load(i)) == i and (need_edge == 0 or has.unsafe_load(i) != 0):
        _ = Atomic.min(best.unsafe_offset(0), Int32(i))


def lock_vector_kernel(w: _LOCK_F32P, par: _LOCK_I32P, diag: _LOCK_F32P, root: Int32, use_diag: Int32, n_in: Int32):
    """w = the component's indicator, weighted by the Laplacian's `diag`
    (sqrt degree) when normalized: `host_null_lock`'s element."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var value = Float32(0.0)
    if par.unsafe_load(i) == root:
        if use_diag != 0:
            value = diag.unsafe_load(i)
        else:
            value = Float32(1.0)
    w.unsafe_store(i, value)


def lanczos_null_lock(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    k: Int,
    lock_mode: Int,
    lock_diag: Int,
    tpb: Int,
) raises -> Int:
    """`host_null_lock` on the device: V[0..locked) = the locked null
    vectors; returns `locked` (0 for a connected graph or LANCZOS_LOCK_OFF:
    V is untouched). Once per fit: the labeling rounds (one flag word read
    back per round), at most max(k, 2) root queries (one word each), and per
    locked vector one element pass and the breakdown vector's statements."""
    if lock_mode == LANCZOS_LOCK_OFF or k < 1:
        return 0
    var n = A.n
    var par = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var has = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    var best = ctx.enqueue_create_buffer[DType.int32](1)
    var h_word = ctx.enqueue_create_host_buffer[DType.int32](1)
    var p_par = par.unsafe_ptr()
    var p_has = has.unsafe_ptr()
    var p_flag = flag.unsafe_ptr()
    var p_best = best.unsafe_ptr()
    var p_rows = A.rows.unsafe_ptr()
    var p_cols = A.cols.unsafe_ptr()
    var p_vals = A.vals.unsafe_ptr()
    ctx.enqueue_function[lock_init_kernel](
        p_par, p_has, Int32(n), grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    var more = True
    while more:  # driver-loop: over the hook-and-jump rounds of the component labels (one word read back)
        ctx.enqueue_memset(flag, Int32(0))
        ctx.enqueue_function[lock_hook_kernel](
            p_rows, p_cols, p_vals, p_par, p_has, p_flag, Int32(A.nnz),
            grid_dim=(_grid(A.nnz, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_function[lock_jump_kernel](
            p_par, Int32(n), grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=h_word.unsafe_ptr(), src_buf=flag)
        ctx.synchronize()
        more = h_word.unsafe_ptr()[unsafe_offset=0] != 0
    var need_edge = Int32(1) if lock_mode == LANCZOS_LOCK_NORMALIZED else Int32(0)
    var roots = List[Int]()
    var after = -1
    var want = max(k, 2)
    while len(roots) < want:  # driver-loop: over the components, lowest first, at most max(k, 2)
        ctx.enqueue_memset(best, Int32(n))
        ctx.enqueue_function[lock_next_root_kernel](
            p_par, p_has, p_best, Int32(after), need_edge, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=h_word.unsafe_ptr(), src_buf=best)
        ctx.synchronize()
        var r = Int(h_word.unsafe_ptr()[unsafe_offset=0])
        if r >= n:
            break
        roots.append(r)
        after = r
    var locked = 0
    if len(roots) >= 2:
        locked = min(len(roots), k)
        var w = ctx.enqueue_create_buffer[DType.float32](n)
        var uu = ctx.enqueue_create_buffer[DType.float32](max(locked, 1))
        var tmp = ctx.enqueue_create_buffer[DType.float32](n)
        var use_diag = Int32(1) if lock_mode == LANCZOS_LOCK_NORMALIZED else Int32(0)
        # the diag address travels as a pointer: an Int is not device-passable (Metal refuses the launch); it is read
        # only when use_diag is set, so a null pointer for the unnormalized mode is never loaded
        var p_diag = _LOCK_F32P(unsafe_from_address=lock_diag)
        for j in range(locked):  # driver-loop: over the locked components (at most k)
            ctx.enqueue_function[lock_vector_kernel](
                w.unsafe_ptr(), p_par, p_diag, Int32(roots[j]), use_diag, Int32(n),
                grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
            )
            ctx.synchronize()
            if j > 0:
                _reorth_twice(ctx, V, w, uu, tmp, j, n, tpb)
            var nrm = _norm2(ctx, w, n)
            ctx.enqueue_function[scale_vector_kernel](
                V.unsafe_ptr().unsafe_offset(j * n), w.unsafe_ptr(), nrm, Int32(n),
                grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
            )
            ctx.synchronize()
        _ = w^
        _ = uu^
        _ = tmp^
    ctx.synchronize()
    _ = par^
    _ = has^
    _ = flag^
    _ = best^
    _ = h_word^
    return locked


# ---------------------------------------------------------------------------
# lanczos_aux (`:247-399`)
# ---------------------------------------------------------------------------


#: FAST on Apple: a Lanczos step stays on the device. alpha / beta live in
#: device arrays (uploaded once per `lanczos_aux` call, read back once at its
#: end), the dots and the norm are block-partial reductions, and the
#: re-orthogonalization is two fused kernels -- no host round trip per step,
#: where the pinned step drains about six times. Same recurrence, clamps and
#: normalization; FAST arithmetic.
# TOMBSTONE: MOJOLEARN_LANCZOS_FAST_OFF (old path, no A/B recorded beside the Apple fast default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 06b1ed7060.
# Restore: git apply experiments/removed/MOJOLEARN_LANCZOS_FAST_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-3-classical (2026-12-02): `or CF_LANCZOS_FAST` makes this route (and SPMV_WARP, LANCZOS_RESTART_FAST)
# the NVIDIA/AMD fast default too (Andrew, no A/B); it is taken before LANCZOS_ID_DEV at every site.
comptime LANCZOS_FAST = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_LANCZOS_FAST
comptime FL_G = 256
# lane fast-3-classical (2026-12-02): FL_TPB, `_fl_block_sum` and `fl_spmv_warp_kernel` live in the fast-only
# lanczos_fast_wave.mojo, written for the hardware warp width (32 on Apple and NVIDIA, 64 on AMD; Apple's
# arithmetic is unchanged).


def fl_dot_partial_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """part[block] = sum over the block's grid-stride slice of x . y."""
    var n = Int(n_in)
    var i = Int(block_idx.x) * FL_TPB + Int(thread_idx.x)
    var acc = Float32(0)
    while i < n:
        acc += x[unsafe_offset=i] * y[unsafe_offset=i]
        i += FL_G * FL_TPB
    var s = _fl_block_sum(acc)
    if Int(thread_idx.x) == 0:
        part[unsafe_offset=Int(block_idx.x)] = s


def fl_alpha0_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    scal: MutPointer[Float32, MutAnyOrigin],
):
    """scal[0] = the partials' sum (the step's raw alpha)."""
    var t = Int(thread_idx.x)
    var s = _fl_block_sum(part[unsafe_offset=t] if t < FL_G else Float32(0))
    if t == 0:
        scal[unsafe_offset=0] = s


def fl_three_term_kernel(
    u: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    vprev: MutPointer[Float32, MutAnyOrigin],
    scal: MutPointer[Float32, MutAnyOrigin],
    beta: MutPointer[Float32, MutAnyOrigin],
    prev_in: Int32,
    n_in: Int32,
):
    """u -= alpha * v + beta[prev] * V[prev]."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var vv = scal[unsafe_offset=0] * v[unsafe_offset=i] + beta[unsafe_offset=Int(prev_in)] * vprev[unsafe_offset=i]
    u[unsafe_offset=i] = u[unsafe_offset=i] - vv


def fl_reorth_partial_kernel(
    V: MutPointer[Float32, MutAnyOrigin],
    u: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """part[r * FL_G + block] = partial of V[r] . u (grid.y = r)."""
    var n = Int(n_in)
    var r = Int(block_idx.y)
    var i = Int(block_idx.x) * FL_TPB + Int(thread_idx.x)
    var acc = Float32(0)
    while i < n:
        acc += V[unsafe_offset=r * n + i] * u[unsafe_offset=i]
        i += FL_G * FL_TPB
    var s = _fl_block_sum(acc)
    if Int(thread_idx.x) == 0:
        part[unsafe_offset=r * FL_G + Int(block_idx.x)] = s


def fl_reorth_finish_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    uu: MutPointer[Float32, MutAnyOrigin],
    scal: MutPointer[Float32, MutAnyOrigin],
    alpha: MutPointer[Float32, MutAnyOrigin],
    i_in: Int32,
):
    """uu[r] = sum of row r's partials (block r); block i also finishes
    alpha[i] = clamp_down(alpha + uu[i])."""
    var r = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var s = _fl_block_sum(part[unsafe_offset=r * FL_G + t] if t < FL_G else Float32(0))
    if t == 0:
        uu[unsafe_offset=r] = s
        if r == Int(i_in):
            var a = scal[unsafe_offset=0] + s
            if abs(a) < LANCZOS_ALPHA_CLAMP:
                a = Float32(0.0)
            alpha[unsafe_offset=r] = a


def fl_reorth_sub_kernel(
    V: MutPointer[Float32, MutAnyOrigin],
    uu: MutPointer[Float32, MutAnyOrigin],
    u: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32,
    n_in: Int32,
):
    """u -= V[0:rows]^T uu, then part[block] = partial of |u|^2."""
    var n = Int(n_in)
    var rows = Int(rows_in)
    var i = Int(block_idx.x) * FL_TPB + Int(thread_idx.x)
    var acc = Float32(0)
    while i < n:
        var x = u[unsafe_offset=i]
        for r in range(rows):
            x -= V[unsafe_offset=r * n + i] * uu[unsafe_offset=r]
        u[unsafe_offset=i] = x
        acc += x * x
        i += FL_G * FL_TPB
    var s = _fl_block_sum(acc)
    if Int(thread_idx.x) == 0:
        part[unsafe_offset=Int(block_idx.x)] = s


def fl_beta_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    beta: MutPointer[Float32, MutAnyOrigin],
    i_in: Int32,
):
    var t = Int(thread_idx.x)
    var s = _fl_block_sum(part[unsafe_offset=t] if t < FL_G else Float32(0))
    if t == 0:
        var b = _fl_sqrt(s)
        if abs(b) < LANCZOS_BETA_CLAMP:
            b = Float32(0.0)
        beta[unsafe_offset=Int(i_in)] = b


def fl_clamp_normalize_kernel(
    u: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    vnext: MutPointer[Float32, MutAnyOrigin],
    beta: MutPointer[Float32, MutAnyOrigin],
    i_in: Int32,
    write_next: Int32,
    n_in: Int32,
):
    """(unless last, or a BREAKDOWN `beta[i] == 0` that the host handles
    after the read-back) v = V[i+1] = u / beta[i]. The u clamp runs before
    the second re-orthogonalization pass (`_aux_fast_steps`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    if write_next != 0:
        var b = beta[unsafe_offset=Int(i_in)]
        if b != Float32(0.0):
            var val = u[unsafe_offset=i] / b
            v[unsafe_offset=i] = val
            vnext[unsafe_offset=i] = val


#: FAST on Apple: rows averaging at least `FL_SPMV_WARP_MIN` entries (the
#: kNN graph at its default k = n / 10 holds ~2k per row) are contracted by
#: one simdgroup per row, 32 lanes striding the row and a simd sum, instead
#: of one thread walking the row alone.
# TOMBSTONE: MOJOLEARN_SPMV_WARP_OFF (old path, no A/B recorded beside the Apple fast default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 07958a8a2f.
# Restore: git apply experiments/removed/MOJOLEARN_SPMV_WARP_OFF.patch; record in docs/TOMBSTONES.md.
comptime SPMV_WARP = LANCZOS_FAST
comptime FL_SPMV_WARP_MIN = 64
# TOMBSTONE: MOJOLEARN_AFCL_G11 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at cb24771468.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_G11.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_G11: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime FL_SPMV_ROWS_PER_TG = 8


def _spmv_fast(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut ub: DeviceBuffer[DType.float32],
    mut xb: DeviceBuffer[DType.float32],
    x_off: Int,
    n: Int,
    tpb: Int,
) raises:
    """`u = A x` for the FAST step: the simdgroup-per-row kernel on long
    rows, the per-row thread otherwise."""
    var u = ub.unsafe_ptr()
    var x = xb.unsafe_ptr().unsafe_offset(x_off)
    comptime if SPMV_WARP:
        if A.nnz >= FL_SPMV_WARP_MIN * n:
            ctx.enqueue_function[fl_spmv_warp_kernel[FL_SPMV_ROWS_PER_TG]](
                u, A.indptr.unsafe_ptr(), A.cols.unsafe_ptr(),
                A.vals.unsafe_ptr(), x, Int32(n),
                grid_dim=((n + FL_SPMV_ROWS_PER_TG - 1) // FL_SPMV_ROWS_PER_TG, 1, 1),
                block_dim=(WARP_SIZE * FL_SPMV_ROWS_PER_TG, 1, 1),
            )
            return
    ctx.enqueue_function[spmv_kernel](
        u, A.indptr.unsafe_ptr(), A.cols.unsafe_ptr(),
        A.vals.unsafe_ptr(), x, Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )


def lanczos_aux_fast(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
    start_idx: Int,
    end_idx: Int,
    ncv: Int,
    mut v: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut step: Int,
    tpb: Int,
) raises:
    """`lanczos_aux` with the step on the device (LANCZOS_FAST), in
    segments split at a BREAKDOWN as `lanczos_aux_identical_dev`'s are."""
    var n = A.n
    var d_alpha = ctx.enqueue_create_buffer[DType.float32](ncv)
    var d_beta = ctx.enqueue_create_buffer[DType.float32](ncv)
    var h_ab = ctx.enqueue_create_host_buffer[DType.float32](2 * ncv)
    var scal = ctx.enqueue_create_buffer[DType.float32](2)
    var part = ctx.enqueue_create_buffer[DType.float32](ncv * FL_G)
    var uu = ctx.enqueue_create_buffer[DType.float32](ncv)
    ctx.synchronize()
    for j in range(ncv):
        h_ab.unsafe_ptr().unsafe_store(j, alpha[j])
        h_ab.unsafe_ptr().unsafe_store(ncv + j, beta[j])
    ctx.enqueue_copy(dst_buf=d_alpha, src_ptr=h_ab.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_beta, src_ptr=h_ab.unsafe_ptr().unsafe_offset(ncv))
    var step0 = step
    var s = start_idx
    var single = False
    while s < end_idx:  # driver-loop: over the breakdown segments of one Lanczos pass
        var seg_end = s + 1 if single else end_idx
        step = step0 + s - start_idx
        _aux_fast_steps(
            ctx, A, V, u, v, d_alpha, d_beta, scal, part, uu, s, seg_end,
            end_idx, ncv, step, tpb,
        )
        ctx.enqueue_copy(dst_ptr=h_ab.unsafe_ptr(), src_buf=d_alpha)
        ctx.enqueue_copy(dst_ptr=h_ab.unsafe_ptr().unsafe_offset(ncv), src_buf=d_beta)
        ctx.synchronize()
        var broke = -1
        for j in range(s, seg_end):  # small-loop(end_idx: Lanczos alpha/beta words, end_idx <= ncv <= max of 2k+1 and 20): the Krylov basis dimension, independent of the sample count
            alpha[j] = h_ab.unsafe_ptr().unsafe_load(j)
            beta[j] = h_ab.unsafe_ptr().unsafe_load(ncv + j)
            if beta[j] == Float32(0.0) and j < end_idx - 1:
                broke = j
                break
        if broke < 0:
            s = seg_end
            continue
        step = step0 + broke + 1 - start_idx
        _breakdown_vector(ctx, V, broke, n, vv, uu, tmp, tpb)
        s = broke + 1
        single = True
    _ = d_alpha^
    _ = d_beta^
    _ = scal^
    _ = part^
    _ = uu^
    _ = h_ab^


def _aux_fast_steps(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut v: DeviceBuffer[DType.float32],
    mut d_alpha: DeviceBuffer[DType.float32],
    mut d_beta: DeviceBuffer[DType.float32],
    mut scal: DeviceBuffer[DType.float32],
    mut part: DeviceBuffer[DType.float32],
    mut uu: DeviceBuffer[DType.float32],
    start_idx: Int,
    end_idx: Int,
    final_idx: Int,
    ncv: Int,
    mut step: Int,
    tpb: Int,
) raises:
    """The FAST Lanczos steps `start_idx..end_idx`, enqueued only (alpha and
    beta stay in `d_alpha` / `d_beta`; nothing is synchronized). The step
    is the identical one's shape (BREAKDOWN): u clamped, re-orthogonalized
    a second time, beta the norm after it; `final_idx - 1` and a zero beta
    write no next vector."""
    var n = A.n
    ctx.enqueue_function[copy_kernel](
        v.unsafe_ptr(),
        V.unsafe_ptr().unsafe_offset(start_idx * n),
        Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1),
        block_dim=(tpb, 1, 1),
    )
    for i in range(start_idx, end_idx):
        _spmv_fast(ctx, A, u, v, 0, n, tpb)
        ctx.enqueue_function[fl_dot_partial_kernel](
            v.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(), Int32(n),
            grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_alpha0_kernel](
            part.unsafe_ptr(), scal.unsafe_ptr(),
            grid_dim=(1, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        var prev = (i - 1 + ncv) % ncv
        ctx.enqueue_function[fl_three_term_kernel](
            u.unsafe_ptr(), v.unsafe_ptr(),
            V.unsafe_ptr().unsafe_offset(prev * n), scal.unsafe_ptr(),
            d_beta.unsafe_ptr(), Int32(prev), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_partial_kernel](
            V.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(), Int32(n),
            grid_dim=(FL_G, i + 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_finish_kernel](
            part.unsafe_ptr(), uu.unsafe_ptr(), scal.unsafe_ptr(),
            d_alpha.unsafe_ptr(), Int32(i),
            grid_dim=(i + 1, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_sub_kernel](
            V.unsafe_ptr(), uu.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(),
            Int32(i + 1), Int32(n),
            grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        # clamp_down_vector(u, 1e-7), then the second pass (no alpha update)
        ctx.enqueue_function[clamp_down_vector_kernel](
            u.unsafe_ptr(), LANCZOS_U_CLAMP, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_partial_kernel](
            V.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(), Int32(n),
            grid_dim=(FL_G, i + 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_finish_kernel](
            part.unsafe_ptr(), uu.unsafe_ptr(), scal.unsafe_ptr(),
            d_alpha.unsafe_ptr(), Int32(-1),
            grid_dim=(i + 1, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_sub_kernel](
            V.unsafe_ptr(), uu.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(),
            Int32(i + 1), Int32(n),
            grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_beta_kernel](
            part.unsafe_ptr(), d_beta.unsafe_ptr(), Int32(i),
            grid_dim=(1, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        var last = i >= final_idx - 1
        var nxt = (i + 1) if not last else i
        ctx.enqueue_function[fl_clamp_normalize_kernel](
            u.unsafe_ptr(), v.unsafe_ptr(),
            V.unsafe_ptr().unsafe_offset(nxt * n), d_beta.unsafe_ptr(),
            Int32(i), Int32(0) if last else Int32(1), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        step += 1


#: FAST on Apple: a whole restart of `lanczos_smallest` (the ritz copy, the
#: re-orthogonalization against the kept vectors, the new V[k], its alpha,
#: the beta_k correction, beta[k], V[k + 1]) and the following steps are
#: enqueued as one device sequence with one synchronization, where the
#: pinned restart drains a dozen times and contracts `V[0..k) . u` with
#: one thread per output over all n.
# TOMBSTONE: MOJOLEARN_LANCZOS_RESTART_FAST_OFF (old path, no A/B recorded beside the Apple fast default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at d4b9009922.
# Restore: git apply experiments/removed/MOJOLEARN_LANCZOS_RESTART_FAST_OFF.patch; record in docs/TOMBSTONES.md.
comptime LANCZOS_RESTART_FAST = LANCZOS_FAST


def fl_norm_div_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    scal: MutPointer[Float32, MutAnyOrigin],
    idx_in: Int32,
):
    """scal[idx] = sqrt(sum of the partials) (a norm to divide by)."""
    var t = Int(thread_idx.x)
    var s = _fl_block_sum(part[unsafe_offset=t] if t < FL_G else Float32(0))
    if t == 0:
        scal[unsafe_offset=Int(idx_in)] = _fl_sqrt(s)


def fl_div_by_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    s: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """dst = src / s[0]."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst[unsafe_offset=i] = src[unsafe_offset=i] / s[unsafe_offset=0]


def fl_alpha_store_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    scal: MutPointer[Float32, MutAnyOrigin],
    alpha: MutPointer[Float32, MutAnyOrigin],
    k_in: Int32,
):
    """scal[0] = alpha[k] = the partials' sum (the restart's alpha_k)."""
    var t = Int(thread_idx.x)
    var s = _fl_block_sum(part[unsafe_offset=t] if t < FL_G else Float32(0))
    if t == 0:
        scal[unsafe_offset=0] = s
        alpha[unsafe_offset=Int(k_in)] = s


def fl_restart_update_kernel(
    V: MutPointer[Float32, MutAnyOrigin],
    u: MutPointer[Float32, MutAnyOrigin],
    scal: MutPointer[Float32, MutAnyOrigin],
    beta_k: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    k_in: Int32,
    n_in: Int32,
):
    """u -= alpha_k * V[k] + V[0..k)^T beta_k, then part[block] = partial
    of |u|^2."""
    var n = Int(n_in)
    var k = Int(k_in)
    var i = Int(block_idx.x) * FL_TPB + Int(thread_idx.x)
    var acc = Float32(0)
    var a = scal[unsafe_offset=0]
    while i < n:
        var x = u[unsafe_offset=i] - a * V[unsafe_offset=k * n + i]
        var t = Float32(0)
        for r in range(k):
            t += V[unsafe_offset=r * n + i] * beta_k[unsafe_offset=r]
        x -= t
        u[unsafe_offset=i] = x
        acc += x * x
        i += FL_G * FL_TPB
    var s = _fl_block_sum(acc)
    if Int(thread_idx.x) == 0:
        part[unsafe_offset=Int(block_idx.x)] = s


def fl_beta_store_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    beta: MutPointer[Float32, MutAnyOrigin],
    k_in: Int32,
):
    """beta[k] = ||u|| (no clamp: the restart's beta has none)."""
    var t = Int(thread_idx.x)
    var s = _fl_block_sum(part[unsafe_offset=t] if t < FL_G else Float32(0))
    if t == 0:
        beta[unsafe_offset=Int(k_in)] = _fl_sqrt(s)


def lanczos_restart_fast(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut ritz: DeviceBuffer[DType.float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
    beta_k: List[Float32],
    k: Int,
    ncv: Int,
    mut v: DeviceBuffer[DType.float32],
    mut aux_uu: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut u_save: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    mut step: Int,
    tpb: Int,
    restarts: Int,
) raises:
    """One restart of `lanczos_smallest` (`:538-701`) on the device: the
    caller has set alpha[0..k) to the ritz values and beta[0..k) to 0. The
    re-orthogonalizations run twice (BREAKDOWN); a breakdown seen at the
    read-back restores `u` from `u_save` and re-runs the restart as
    `lanczos_restart_careful`."""
    var n = A.n
    var step0 = step
    var h = ctx.enqueue_create_host_buffer[DType.float32](2 * ncv + k + 1)
    var dev = ctx.enqueue_create_buffer[DType.float32](2 * ncv + k + 2 + ncv * FL_G + ncv)
    var d_alpha = dev.create_sub_buffer[DType.float32](0, ncv)
    var d_beta = dev.create_sub_buffer[DType.float32](ncv, ncv)
    var d_bk = dev.create_sub_buffer[DType.float32](2 * ncv, k)
    var scal = dev.create_sub_buffer[DType.float32](2 * ncv + k, 2)
    var part = dev.create_sub_buffer[DType.float32](2 * ncv + k + 2, ncv * FL_G)
    var uu = dev.create_sub_buffer[DType.float32](2 * ncv + k + 2 + ncv * FL_G, ncv)
    ctx.synchronize()
    for j in range(ncv):
        h.unsafe_ptr().unsafe_store(j, alpha[j])
        h.unsafe_ptr().unsafe_store(ncv + j, beta[j])
    for c in range(k):
        h.unsafe_ptr().unsafe_store(2 * ncv + c, beta_k[c])
    ctx.enqueue_copy(dst_buf=dev.create_sub_buffer[DType.float32](0, 2 * ncv + k), src_ptr=h.unsafe_ptr())
    ctx.enqueue_function[copy_kernel](
        u_save.unsafe_ptr(), u.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    # V[0..k) = ritz vectors
    ctx.enqueue_function[copy_kernel](
        V.unsafe_ptr(), ritz.unsafe_ptr(), Int32(k * n),
        grid_dim=(_grid(k * n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    # uu = V[0..k) u; u -= V[0..k)^T uu, twice; |u|
    for _ in range(2):  # driver-loop: over the two Gram-Schmidt passes
        ctx.enqueue_function[fl_reorth_partial_kernel](
            V.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(), Int32(n),
            grid_dim=(FL_G, k, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_finish_kernel](
            part.unsafe_ptr(), uu.unsafe_ptr(), scal.unsafe_ptr(),
            d_alpha.unsafe_ptr(), Int32(-1),
            grid_dim=(k, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_sub_kernel](
            V.unsafe_ptr(), uu.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(),
            Int32(k), Int32(n),
            grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
    ctx.enqueue_function[fl_norm_div_kernel](
        part.unsafe_ptr(), scal.unsafe_ptr(), Int32(1),
        grid_dim=(1, 1, 1), block_dim=(FL_TPB, 1, 1),
    )
    var un_cell = scal.create_sub_buffer[DType.float32](1, 1)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr().unsafe_offset(2 * ncv).unsafe_offset(k), src_buf=un_cell)
    # V[k] = u / ||u||
    ctx.enqueue_function[fl_div_by_kernel](
        V.unsafe_ptr().unsafe_offset(k * n), u.unsafe_ptr(),
        scal.unsafe_ptr().unsafe_offset(1), Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    # u = A V[k]; alpha[k] = V[k] . u
    _spmv_fast(ctx, A, u, V, k * n, n, tpb)
    ctx.enqueue_function[fl_dot_partial_kernel](
        V.unsafe_ptr().unsafe_offset(k * n), u.unsafe_ptr(), part.unsafe_ptr(), Int32(n),
        grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
    )
    ctx.enqueue_function[fl_alpha_store_kernel](
        part.unsafe_ptr(), scal.unsafe_ptr(), d_alpha.unsafe_ptr(), Int32(k),
        grid_dim=(1, 1, 1), block_dim=(FL_TPB, 1, 1),
    )
    # u -= alpha_k V[k] + V[0..k)^T beta_k; beta[k] = ||u||; V[k + 1] = u / beta[k]
    ctx.enqueue_function[fl_restart_update_kernel](
        V.unsafe_ptr(), u.unsafe_ptr(), scal.unsafe_ptr(), d_bk.unsafe_ptr(),
        part.unsafe_ptr(), Int32(k), Int32(n),
        grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
    )
    # the residual orthogonalized twice against V[0..k] (BREAKDOWN)
    for _ in range(2):  # driver-loop: over the two Gram-Schmidt passes
        ctx.enqueue_function[fl_reorth_partial_kernel](
            V.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(), Int32(n),
            grid_dim=(FL_G, k + 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_finish_kernel](
            part.unsafe_ptr(), uu.unsafe_ptr(), scal.unsafe_ptr(),
            d_alpha.unsafe_ptr(), Int32(-1),
            grid_dim=(k + 1, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
        ctx.enqueue_function[fl_reorth_sub_kernel](
            V.unsafe_ptr(), uu.unsafe_ptr(), u.unsafe_ptr(), part.unsafe_ptr(),
            Int32(k + 1), Int32(n),
            grid_dim=(FL_G, 1, 1), block_dim=(FL_TPB, 1, 1),
        )
    ctx.enqueue_function[fl_beta_store_kernel](
        part.unsafe_ptr(), d_beta.unsafe_ptr(), Int32(k),
        grid_dim=(1, 1, 1), block_dim=(FL_TPB, 1, 1),
    )
    ctx.enqueue_function[fl_div_by_kernel](
        V.unsafe_ptr().unsafe_offset((k + 1) * n), u.unsafe_ptr(),
        d_beta.unsafe_ptr().unsafe_offset(k), Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    step += 1
    _aux_fast_steps(
        ctx, A, V, u, v, d_alpha, d_beta, scal, part, uu, k + 1, ncv, ncv,
        ncv, step, tpb,
    )
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_alpha)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr().unsafe_offset(ncv), src_buf=d_beta)
    ctx.synchronize()
    for j in range(k, ncv):  # small-loop(ncv: Lanczos alpha/beta words, ncv <= max of 2k+1 and 20): the Krylov basis dimension, independent of the sample count
        alpha[j] = h.unsafe_ptr().unsafe_load(j)
        beta[j] = h.unsafe_ptr().unsafe_load(ncv + j)
    # BREAKDOWN anywhere in the restart: re-run it host-sequenced
    var broke = clamp_down(h.unsafe_ptr().unsafe_load(2 * ncv + k), LANCZOS_BETA_CLAMP) == Float32(0.0)
    broke = broke or clamp_down(beta[k], LANCZOS_BETA_CLAMP) == Float32(0.0)
    for j in range(k + 1, ncv - 1):  # small-loop(ncv: Lanczos beta words, ncv <= max of 2k+1 and 20): the Krylov basis dimension, independent of the sample count
        broke = broke or beta[j] == Float32(0.0)
    if broke:
        ctx.enqueue_function[copy_kernel](
            u.unsafe_ptr(), u_save.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        step = step0
        lanczos_restart_careful(
            ctx, A, V, u, alpha, beta, beta_k, k, ncv, v, aux_uu, vv, tmp,
            trace, step, tpb,
        )
    _ = un_cell^
    _ = dev^
    _ = h^

# ---------------------------------------------------------------------------
# IDENTICAL on Apple: the pinned step without the host round trips.
# ---------------------------------------------------------------------------


#: IDENTICAL on every GPU (Apple first, 2026-09-26; NVIDIA and AMD from
#: lane/algos-decomp 2026-09-28, where the host-driven step's per-dot
#: buffer create / free / drain was most of a SpectralEmbedding fit):
#: `lanczos_aux` with alpha / beta in device
#: arrays and every reduction still the pinned `identical_gemm` (through
#: `identical_gemm_into` on one caller-owned workspace). The host scalar
#: seams (`alpha + uu_i`, the clamps, `identical_sqrt`, the normalize's
#: zero test) run as one-thread kernels on the same words, so the arithmetic
#: is the pinned step's; only the per-step waits and read-backs are gone.
# TOMBSTONE: MOJOLEARN_LANCZOS_ID_DEV_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 3f2857a7e3.
# Restore: git apply experiments/removed/MOJOLEARN_LANCZOS_ID_DEV_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_LANCZOS_ID_DEV` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime LANCZOS_ID_DEV = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and has_accelerator()) or CF_LANCZOS_ID_DEV
#: LANCZOS_ID_DEV runs the per-element launches of a step fused (the same
#: words, element by element, in the same order).
# TOMBSTONE: MOJOLEARN_LANCZOS_ID_DEV_FUSE_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at b768ccf192.
# Restore: git apply experiments/removed/MOJOLEARN_LANCZOS_ID_DEV_FUSE_OFF.patch; record in docs/TOMBSTONES.md.


def id_three_term_kernel(
    u: MutPointer[Float32, MutAnyOrigin],
    vv: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    v_prev: MutPointer[Float32, MutAnyOrigin],
    a_ptr: MutPointer[Float32, MutAnyOrigin],
    b_ptr: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`fill(vv, 0)`, `axpy(alpha_i, v, vv)`, `axpy(b, V[prev], vv)`,
    `axpy(-1, vv, u)` for one element, in that order (the four launches'
    words, one launch)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var x = ftz(identical_mul_add(a_ptr.unsafe_load(0), v.unsafe_load(i), Float32(0.0)))
    x = ftz(identical_mul_add(b_ptr.unsafe_load(0), v_prev.unsafe_load(i), x))
    vv.unsafe_store(i, x)
    u.unsafe_store(i, ftz(identical_mul_add(Float32(-1.0), x, u.unsafe_load(i))))


def id_sub_alpha_kernel(
    u: MutPointer[Float32, MutAnyOrigin],
    tmp: MutPointer[Float32, MutAnyOrigin],
    dot: MutPointer[Float32, MutAnyOrigin],
    uu: MutPointer[Float32, MutAnyOrigin],
    d_alpha: MutPointer[Float32, MutAnyOrigin],
    i_in: Int32,
    n_in: Int32,
):
    """`sub_kernel` then `clamp_down_vector(u, 1e-7)` on the same element
    (the host path's two launches, the same words), with thread 0 also
    doing the host's `alpha_i = clamp_down(ftz(alpha_i + uu_i), 1e-9)`."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t == 0:
        var i = Int(i_in)
        var a = ftz(dot.unsafe_load(0) + uu.unsafe_load(i))
        d_alpha.unsafe_store(i, clamp_down(a, LANCZOS_ALPHA_CLAMP))
    if t >= Int(n_in):
        return
    var x = ftz(u.unsafe_load(t) - tmp.unsafe_load(t))
    if abs(x) < LANCZOS_U_CLAMP:
        x = Float32(0.0)
    u.unsafe_store(t, x)


def id_clamp_beta_normalize_kernel(
    u: MutPointer[Float32, MutAnyOrigin],
    sq: MutPointer[Float32, MutAnyOrigin],
    d_beta: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    v_next: MutPointer[Float32, MutAnyOrigin],
    i_in: Int32,
    do_norm: Int32,
    n_in: Int32,
):
    """The host's `beta_i = clamp_down(ftz(sqrt(||u||^2)), 1e-6)` (the norm
    after the second pass; the u clamp moved into `id_sub_alpha_kernel`)
    and (unless this is the last step, or a BREAKDOWN, `beta_i == 0`, which
    the host side handles after the read-back) `kernel_normalize` in one
    launch. Every thread derives the same beta word from the same squared
    norm; thread 0 stores it."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var b = clamp_down(ftz(_host_sqrt(sq.unsafe_load(0))), LANCZOS_BETA_CLAMP)
    if t == 0:
        d_beta.unsafe_store(Int(i_in), b)
    if t >= Int(n_in):
        return
    if do_norm != 0 and b != Float32(0.0):
        var val = ftz(u.unsafe_load(t) / b)
        v.unsafe_store(t, val)
        v_next.unsafe_store(t, val)


def _id_dev_enqueue_steps(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut v: DeviceBuffer[DType.float32],
    mut uu: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    mut scal: DeviceBuffer[DType.float32],
    mut dot_c: DeviceBuffer[DType.float32],
    mut sq_c: DeviceBuffer[DType.float32],
    mut uv: DeviceBuffer[DType.float32],
    mut d_alpha: DeviceBuffer[DType.float32],
    mut d_beta: DeviceBuffer[DType.float32],
    start_idx: Int,
    end_idx: Int,
    final_idx: Int,
    ncv: Int,
    mut step: Int,
    tpb: Int,
) raises:
    """The steps `start_idx..end_idx` of `lanczos_aux_identical_dev`,
    enqueued only (nothing waits; the caller keeps every buffer alive).
    `final_idx` is the end of the whole pass: step `final_idx - 1` writes no
    next vector. A step whose beta clamps to zero writes none either (the
    BREAKDOWN); the steps enqueued after it run on a stale `v` and are
    discarded and re-run by the caller once it has read the betas back."""
    var n = A.n
    var g = _grid(n, tpb)
    ctx.enqueue_function[copy_kernel](
        v.unsafe_ptr(),
        V.unsafe_ptr().unsafe_offset(start_idx * n),
        Int32(n),
        grid_dim=(g, 1, 1),
        block_dim=(tpb, 1, 1),
    )
    for i in range(start_idx, end_idx):
        spmv_enqueue(ctx, A, u, v, 0, n, tpb)
        _lz_gemm_into(ctx, dot_c, v, u, ws, 1, 1, n, OP_NT)
        var prev = (i - 1 + ncv) % ncv
        ctx.enqueue_function[id_three_term_kernel](
            u.unsafe_ptr(), vv.unsafe_ptr(), v.unsafe_ptr(),
            V.unsafe_ptr().unsafe_offset(prev * n), scal.unsafe_ptr(),
            d_beta.unsafe_ptr().unsafe_offset(prev), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
        _lz_gemm_into(ctx, uu, V, u, ws, i + 1, 1, n, OP_NT)
        _lz_gemm_into(ctx, tmp, V, uu, ws, n, 1, i + 1, OP_TN)
        ctx.enqueue_function[id_sub_alpha_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), scal.unsafe_ptr(),
            uu.unsafe_ptr(), d_alpha.unsafe_ptr(), Int32(i), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
        # the second pass on the clamped u (BREAKDOWN); uu[i] was read above
        _lz_gemm_into(ctx, uu, V, u, ws, i + 1, 1, n, OP_NT)
        _lz_gemm_into(ctx, tmp, V, uu, ws, n, 1, i + 1, OP_TN)
        ctx.enqueue_function[sub_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
        # beta_i = ||u|| after the second pass.
        _lz_gemm_into(ctx, sq_c, u, uv, ws, 1, 1, n, OP_NT)
        step += 1
        var last = i >= final_idx - 1
        var nx = i if last else i + 1
        ctx.enqueue_function[id_clamp_beta_normalize_kernel](
            u.unsafe_ptr(), sq_c.unsafe_ptr(), d_beta.unsafe_ptr(),
            v.unsafe_ptr(), V.unsafe_ptr().unsafe_offset(nx * n), Int32(i),
            Int32(0) if last else Int32(1), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
        if last:
            break

def lanczos_aux_identical_dev(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
    start_idx: Int,
    end_idx: Int,
    ncv: Int,
    mut v: DeviceBuffer[DType.float32],
    mut uu: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    mut step: Int,
    tpb: Int,
) raises:
    """`lanczos_aux` (LANCZOS_ID_DEV): the pinned step, enqueued end to end.
    The card's per-step alpha / beta records are written after the one
    read-back, in step order, so a traced run exercises this path too."""
    var n = A.n
    var step0 = step
    var nws = identical_gemm_workspace_max_floats(1, 1, n)
    for i in range(start_idx, end_idx):
        nws = max(nws, identical_gemm_workspace_max_floats(i + 1, 1, n))
        nws = max(nws, identical_gemm_workspace_max_floats(n, 1, i + 1))
    var ws = ctx.enqueue_create_buffer[DType.float32](max(nws, 1))
    var d_alpha = ctx.enqueue_create_buffer[DType.float32](ncv)
    var d_beta = ctx.enqueue_create_buffer[DType.float32](ncv)
    var h_ab = ctx.enqueue_create_host_buffer[DType.float32](2 * ncv)
    var scal = ctx.enqueue_create_buffer[DType.float32](2)
    ctx.synchronize()
    for j in range(ncv):
        h_ab.unsafe_ptr().unsafe_store(j, alpha[j])
        h_ab.unsafe_ptr().unsafe_store(ncv + j, beta[j])
    ctx.enqueue_copy(dst_buf=d_alpha, src_ptr=h_ab.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_beta, src_ptr=h_ab.unsafe_ptr().unsafe_offset(ncv))
    var dot_c = scal.create_sub_buffer[DType.float32](0, 1)
    var sq_c = scal.create_sub_buffer[DType.float32](1, 1)
    # `identical_gemm_into` takes `a` and `b` mutably: the norm's second
    # operand is a view of `u`.
    var uv = u.create_sub_buffer[DType.float32](0, n)
    # The pass in segments (BREAKDOWN): the whole pass is enqueued with one
    # read-back; a step whose beta clamped to zero discards the steps after
    # it, `_breakdown_vector` writes the next V row, and the rest of the
    # pass runs one step per read-back (a near rank-one operator breaks
    # down again within a step or two). Without a breakdown this is the
    # one enqueue and the one wait it was.
    var s = start_idx
    var single = False
    while s < end_idx:  # driver-loop: over the breakdown segments of one Lanczos pass
        var seg_end = s + 1 if single else end_idx
        var step_s = step0 + s - start_idx
        step = step_s
        _id_dev_enqueue_steps(
            ctx, A, V, u, v, uu, vv, tmp, ws, scal, dot_c, sq_c, uv, d_alpha,
            d_beta, s, seg_end, end_idx, ncv, step, tpb,
        )
        ctx.enqueue_copy(dst_ptr=h_ab.unsafe_ptr(), src_buf=d_alpha)
        ctx.enqueue_copy(dst_ptr=h_ab.unsafe_ptr().unsafe_offset(ncv), src_buf=d_beta)
        ctx.synchronize()
        var broke = -1
        for j in range(s, seg_end):  # small-loop(end_idx: Lanczos alpha/beta words, end_idx <= ncv <= max of 2k+1 and 20): the Krylov basis dimension, independent of the sample count
            alpha[j] = h_ab.unsafe_ptr().unsafe_load(j)
            beta[j] = h_ab.unsafe_ptr().unsafe_load(ncv + j)
            trace.record_scalar_f32(_step_tag(step0 + j - start_idx, "alpha"), alpha[j])
            trace.record_scalar_f32(_step_tag(step0 + j - start_idx, "beta"), beta[j])
            if beta[j] == Float32(0.0) and j < end_idx - 1:
                broke = j
                break
        if broke < 0:
            s = seg_end
            continue
        step = step0 + broke + 1 - start_idx
        _breakdown_vector(ctx, V, broke, n, vv, uu, tmp, tpb)
        s = broke + 1
        single = True
    _ = uv^
    _ = dot_c^
    _ = sq_c^
    _ = scal^
    _ = ws^
    _ = d_alpha^
    _ = d_beta^
    _ = h_ab^


def id_norm_finish_kernel(
    sq: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """The host's `_norm2` tail: `ftz(sqrt(||u||^2))`, no clamp."""
    if Int(thread_idx.x) != 0 or Int(block_idx.x) != 0:
        return
    dst.unsafe_store(0, ftz(_host_sqrt(sq.unsafe_load(0))))


def id_axpy_neg_dev_kernel(
    y: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    a_ptr: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`axpy_kernel` with `a = -(device scalar)` (the negation is exact)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var a = -a_ptr.unsafe_load(0)
    y.unsafe_store(i, ftz(identical_mul_add(a, x.unsafe_load(i), y.unsafe_load(i))))


def lanczos_aux(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
    start_idx: Int,
    end_idx: Int,
    ncv: Int,
    mut v: DeviceBuffer[DType.float32],
    mut uu: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    mut step: Int,
    tpb: Int,
) raises:
    """`lanczos_aux` (`:247-399`), line for line except DEVIATION 774 (the
    u clamp before a second re-orthogonalization pass, beta after it, and a
    zero beta taking `_breakdown_vector`). `step` is the running Lanczos
    step counter the card tags are named by."""
    comptime if LANCZOS_FAST:
        if not trace.enabled:
            lanczos_aux_fast(
                ctx, A, V, u, alpha, beta, start_idx, end_idx, ncv, v, vv, tmp,
                step, tpb,
            )
            return
    comptime if LANCZOS_ID_DEV:
        lanczos_aux_identical_dev(
            ctx, A, V, u, alpha, beta, start_idx, end_idx, ncv, v, uu, vv,
            tmp, trace, step, tpb,
        )
        return
    var n = A.n
    # raft::copy(v, V[start_idx])  (:279-280)
    ctx.enqueue_function[copy_kernel](
        v.unsafe_ptr(),
        V.unsafe_ptr().unsafe_offset(start_idx * n),
        Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1),
        block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    for i in range(start_idx, end_idx):
        # cusparsespmv: u = A v  (:304-313)
        spmv_enqueue(ctx, A, u, v, 0, n, tpb)
        ctx.synchronize()
        # alpha_i = dot(v, u)  (:315-317)
        var alpha_i = _dot(ctx, v, u, n)
        # fill(vv, 0)  (:319)
        enqueue_fill_n(ctx, vv, n, Float32(0.0))
        # b = beta[(i - 1 + ncv) % ncv]; alpha_i_host = alpha_i  (:327-330)
        var prev = (i - 1 + ncv) % ncv
        var b = beta[prev]
        # axpy(alpha_i_host, v, vv); axpy(b, V[prev], vv); axpy(-1, vv, u)
        # (:332-341)
        ctx.enqueue_function[axpy_kernel](
            vv.unsafe_ptr(), v.unsafe_ptr(), alpha_i, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_function[axpy_kernel](
            vv.unsafe_ptr(), V.unsafe_ptr().unsafe_offset(prev * n), b, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.enqueue_function[axpy_kernel](
            u.unsafe_ptr(), vv.unsafe_ptr(), Float32(-1.0), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        # gemv OP_T: uu[0..i] = V[0..i] u  (:343-355)
        _lz_gemm(ctx, uu, V, u, i + 1, 1, n, OP_NT)
        # gemv OP_N: u = -V^T uu + u  (:357-369)
        _lz_gemm(ctx, tmp, V, uu, n, 1, i + 1, OP_TN)
        ctx.enqueue_function[sub_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        # alpha_i = alpha_i + uu_i  (:371-372); clamp_down(alpha_i, 1e-9)
        var uu_h = download_f32(ctx, uu, i + 1)
        alpha_i = ftz(alpha_i + uu_h[i])
        alpha_i = clamp_down(alpha_i, LANCZOS_ALPHA_CLAMP)
        alpha[i] = alpha_i
        # clamp_down_vector(u, 1e-7)  (:385-386), BEFORE the second pass
        # (BREAKDOWN above: the clamp's error is projected out of V again)
        ctx.enqueue_function[clamp_down_vector_kernel](
            u.unsafe_ptr(), LANCZOS_U_CLAMP, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        # the second pass: uu = V[0..i] u; u = u - V^T uu (not added to alpha)
        _lz_gemm(ctx, uu, V, u, i + 1, 1, n, OP_NT)
        _lz_gemm(ctx, tmp, V, uu, n, 1, i + 1, OP_TN)
        ctx.enqueue_function[sub_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        # beta_i = ||u|| after the second pass, clamp_down(beta_i, 1e-6)
        var beta_i = clamp_down(_norm2(ctx, u, n), LANCZOS_BETA_CLAMP)
        beta[i] = beta_i
        trace.record_scalar_f32(_step_tag(step, "alpha"), alpha_i)
        trace.record_scalar_f32(_step_tag(step, "beta"), beta_i)
        step += 1
        if i >= end_idx - 1:
            break
        if beta_i == Float32(0.0):
            # BREAKDOWN: V[i + 1] = the fixed vector, orthogonal to V[0..i]
            _breakdown_vector(ctx, V, i, n, vv, uu, tmp, tpb)
            ctx.enqueue_function[copy_kernel](
                v.unsafe_ptr(), V.unsafe_ptr().unsafe_offset((i + 1) * n), Int32(n),
                grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
            )
            ctx.synchronize()
            continue
        # kernel_normalize: v = u / beta_i; V[i + 1] = v  (:393-397)
        ctx.enqueue_function[kernel_normalize](
            u.unsafe_ptr(),
            beta_i,
            v.unsafe_ptr(),
            V.unsafe_ptr().unsafe_offset((i + 1) * n),
            Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1),
            block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()


def _step_tag(step: Int, what: StringSlice) -> String:
    var s = String(step)
    while s.byte_length() < 4:
        s = "0" + s
    return "spectral.lanczos.step" + s + "." + String(what)


# ---------------------------------------------------------------------------
# lanczos_solve_ritz (`:128-245`)
# ---------------------------------------------------------------------------


def lanczos_ritz_slice(
    evals: List[Float32],
    evecs: List[Float32],
    k: Int,
    which: Int,
    ncv: Int,
    mut eigenvalues_k: List[Float32],
    mut eigenvectors_k: List[Float32],
) raises:
    """The `which` slice of the projected solve's `ncv` ascending pairs, `eigenvectors_k` `ncv x k` row-major: `low`
    pairs of the low end, then a block of k - low (`lanczos_which_split`; still ascending). Once per projected
    solve."""
    var split = lanczos_which_split(evals, ncv, k, which)
    var low = split[0]
    var first = split[1]
    eigenvalues_k.clear()
    eigenvectors_k.clear()
    for c in range(low):  # small-loop(k: selected Ritz values)
        eigenvalues_k.append(evals[c])
    for c in range(low, k):  # small-loop(k: selected Ritz values, one per requested eigenpair): k is the eigenpair count, independent of the sample count
        eigenvalues_k.append(evals[first + c])
    for j in range(ncv):  # small-loop(ncv: the ncv x k Ritz slice, ncv <= max of 2k+1 and 20): the projected problem, independent of the sample count
        for c in range(low):  # small-loop(k: selected Ritz vectors)
            var e = evecs[j * ncv + c]
            comptime if SAB_SIGN_FLIP:
                e = -e
            eigenvectors_k.append(e)
        for c in range(low, k):  # small-loop(k: selected Ritz vectors, one per requested eigenpair): k is the eigenpair count, independent of the sample count
            var e = evecs[j * ncv + (first + c)]
            comptime if SAB_SIGN_FLIP:
                e = -e
            eigenvectors_k.append(e)


def lanczos_solve_ritz(
    ctx: DeviceContext,
    alpha: List[Float32],
    beta: List[Float32],
    beta_k: List[Float32],
    has_beta_k: Bool,
    k: Int,
    which: Int,
    ncv: Int,
    mut eigenvalues_k: List[Float32],
    mut eigenvectors_k: List[Float32],
) raises -> Int:
    """`lanczos_solve_ritz`: the projected matrix (`alpha` on the diagonal,
    `beta[0..ncv-2]` on both off-diagonals, `beta_k[0..k)` in row `k` and
    column `k` after a restart, `:148-169`), `eig_dc` (here x_decomp's
    round-robin Jacobi ON THE DEVICE, `DevExec._eigh_par_on`: every round's
    disjoint rotations at once; cgr-decomp 2026-10-03 replaced the host solve
    of DEVIATION 771, and the column signs are now `sign_flip_kernel`'s rule,
    the largest |component| positive, in place of DEVIATION 770's first
    nonzero; the host column's oracle runs the same rounds and rule,
    x_decomp/rr_solve.mojo), then the `which` slice (`:182-195`). `eigenvectors_k`
    comes back `ncv x k` ROW-MAJOR (`E[j * k + c]` = component `j` of
    selected vector `c`), `eigenvalues_k` ascending. Returns the solver's
    sweep count. The selection of SM, LM and BE is `lanczos_which_split`'s
    (theirs is a `thrust::sort` by magnitude, `:196-243`, without a rule for
    a tie; ours states one)."""
    # kernel_triangular_populate (:72-84) and kernel_triangular_beta_k
    # (:86-98) on the device (lane cpu3-neighbors, 2026-10-04): alpha, beta
    # and beta_k go up and `id_build_t_kernel` writes the ncv x ncv cells,
    # one thread each, the host assembly's stores (copies only, no bit
    # moves). Without a beta_k the row/column key is -1, which no cell has.
    var dt = ctx.enqueue_create_buffer[DType.float32](ncv * ncv)
    var d_ta = upload_f32(ctx, alpha)
    var d_tb = upload_f32(ctx, beta)
    var d_tk = upload_f32(ctx, beta_k)
    ctx.enqueue_function[id_build_t_kernel](
        dt.unsafe_ptr(), d_ta.unsafe_ptr(), d_tb.unsafe_ptr(), d_tk.unsafe_ptr(),
        Int32(ncv), Int32(k if has_beta_k else -1),
        grid_dim=(_grid(ncv * ncv, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
    )
    var evals = List[Float32](length=ncv, fill=Float32(0.0))
    var evecs = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    # lane n9-decomp-eigh-families (2026-11-09): the executor op
    # x_decomp/eigh_ops.mojo `eigh_op_dense` (`DevExec._eigh_jacobi_on`: the
    # one-block Jacobi at every ncv, the same words as the per-round launches
    # and per-sweep waits of `_eigh_par_on`, deleted, and as the host
    # oracle's) with one sync. The op does not report sweeps: 0, as the
    # small route already reported for ncv <= 32.
    DevExec._eigh_jacobi_on(
        ctx, dt, F32Ptr(unsafe_from_address=Int(evals.unsafe_ptr())), F32Ptr(unsafe_from_address=Int(evecs.unsafe_ptr())),
        ncv,
    )
    var sweeps = 0
    _ = dt^
    _ = d_ta^
    _ = d_tb^
    _ = d_tk^
    lanczos_ritz_slice(evals, evecs, k, which, ncv, eigenvalues_k, eigenvectors_k)
    return sweeps


# ---------------------------------------------------------------------------
# IDENTICAL: one restart on buffers pooled for the whole solve.
# ---------------------------------------------------------------------------


#: IDENTICAL, every GPU (fam2-cluster, 2026-10-04): a restart of the
#: LANCZOS_ID_DEV path allocated seven buffers and waited on them, read
#: alpha / beta back, rebuilt the projected matrix on the host and uploaded
#: it (a buffer and a wait), and took the residual norm through a fresh
#: upload, a fresh 1-word buffer and two more waits. Here the workspace,
#: the device alpha / beta / E / beta_k, the scalar cells, the projected
#: matrix and the host staging block are allocated ONCE per solve; the
#: projected matrix is assembled on the device from the device alpha / beta
#: / beta_k (copies of the words the host assembly copied); the alpha / beta
#: read-back rides the Ritz solve's own wait; and the residual norm is one
#: `identical_gemm_into` on the pooled cells. Every float operation is the
#: one LANCZOS_ID_DEV ran, on the same words, so no bit moves and the host
#: column is unchanged.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster (non-owner; owner expdel2-37-series); code recoverable at c089be9c4a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-13-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_LANCZOS_POOL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 9464ff72b3.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LANCZOS_POOL_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_LANCZOS_POOL = LANCZOS_ID_DEV


def lanczos_pool_ws_floats(n: Int, k: Int, ncv: Int) -> Int:
    """The largest `identical_gemm_into` workspace a pooled restart and its
    residual ask for."""
    var nws = identical_gemm_workspace_max_floats(k, n, ncv)
    nws = max(nws, identical_gemm_workspace_max_floats(k, 1, n))
    nws = max(nws, identical_gemm_workspace_max_floats(n, 1, k))
    nws = max(nws, identical_gemm_workspace_max_floats(1, 1, n))
    nws = max(nws, identical_gemm_workspace_max_floats(1, 1, k))
    for i in range(k, ncv):
        nws = max(nws, identical_gemm_workspace_max_floats(i + 1, 1, n))
        nws = max(nws, identical_gemm_workspace_max_floats(n, 1, i + 1))
    return max(nws, 1)


def lanczos_pool_host_floats(k: Int, ncv: Int) -> Int:
    """The staging block: alpha, beta, E (`ncv x k`), beta_k, 4 scalars."""
    return 2 * ncv + ncv * k + k + 4


def id_build_t_kernel(
    t: MutPointer[Float32, MutAnyOrigin],
    d_alpha: MutPointer[Float32, MutAnyOrigin],
    d_beta: MutPointer[Float32, MutAnyOrigin],
    d_bk: MutPointer[Float32, MutAnyOrigin],
    ncv_in: Int32,
    k_in: Int32,
):
    """`lanczos_solve_ritz`'s projected matrix after a restart, one thread
    per cell: `alpha` on the diagonal, `beta[row]` right of it and
    `beta[row - 1]` left of it, then `beta_k` over row `k` and column `k`
    (the host assembly's later stores). Copies only."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var ncv = Int(ncv_in)
    var k = Int(k_in)
    if i >= ncv * ncv:
        return
    var r = i // ncv
    var c = i - r * ncv
    var x = Float32(0.0)
    if r == c:
        x = d_alpha.unsafe_load(r)
    elif c == r + 1:
        x = d_beta.unsafe_load(r)
    elif c == r - 1:
        x = d_beta.unsafe_load(c)
    if r == k and c < k:
        x = d_bk.unsafe_load(c)
    elif c == k and r < k:
        x = d_bk.unsafe_load(r)
    t.unsafe_store(i, x)


def lanczos_solve_ritz_device_t(
    ctx: DeviceContext,
    mut d_t: DeviceBuffer[DType.float32],
    k: Int,
    which: Int,
    ncv: Int,
    mut eigenvalues_k: List[Float32],
    mut eigenvectors_k: List[Float32],
) raises -> Int:
    """`lanczos_solve_ritz` from the projected matrix already on the device
    (`id_build_t_kernel`): the same solve and the same `which` slice."""
    var evals = List[Float32](length=ncv, fill=Float32(0.0))
    var evecs = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    # lane n9-decomp-eigh-families (2026-11-09): the executor op
    # x_decomp/eigh_ops.mojo `eigh_op_dense` (`DevExec._eigh_jacobi_on`: the
    # one-block Jacobi at every ncv, the same words as the per-round launches
    # and per-sweep waits of `_eigh_par_on`, deleted, and as the host
    # oracle's) with one sync. The op does not report sweeps: 0, as the
    # small route already reported for ncv <= 32.
    DevExec._eigh_jacobi_on(
        ctx, d_t, F32Ptr(unsafe_from_address=Int(evals.unsafe_ptr())), F32Ptr(unsafe_from_address=Int(evecs.unsafe_ptr())),
        ncv,
    )
    var sweeps = 0
    lanczos_ritz_slice(evals, evecs, k, which, ncv, eigenvalues_k, eigenvectors_k)
    return sweeps


def id_norm_scale_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    sq: MutPointer[Float32, MutAnyOrigin],
    nrm_out: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`id_norm_finish_kernel` then a division by that device norm in one launch:
    every thread derives the same norm word from the same squared norm,
    thread 0 stores it, each element is divided by it."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var s = ftz(_host_sqrt(sq.unsafe_load(0)))
    if t == 0:
        nrm_out.unsafe_store(0, s)
    if t >= Int(n_in):
        return
    dst.unsafe_store(t, ftz(src.unsafe_load(t) / s))


def lanczos_restart_careful(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
    beta_k: List[Float32],
    k: Int,
    ncv: Int,
    mut v: DeviceBuffer[DType.float32],
    mut aux_uu: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    mut step: Int,
    tpb: Int,
) raises:
    """One restart of `lanczos_smallest` (`:548-701`) from `V[0..k)` = the
    Ritz vectors and `u` = the last residual, host-sequenced, with the
    BREAKDOWN rule: `u` is orthogonalized twice against `V[0..k)` into
    `V[k]`; `u = A V[k] - alpha_k V[k] - V[0..k)^T beta_k` is orthogonalized
    twice against `V[0..k]`; `beta[k] = clamp_down(||u||, 1e-6)`; a norm
    that clamps to zero takes `_breakdown_vector`; then `lanczos_aux` from
    `k + 1`. The pooled and the FAST restarts compute the same words and
    fall back to this one when they meet a breakdown."""
    var n = A.n
    # uu = V[0..k) u; u = u - V^T uu, twice  (:552-578)
    _reorth_twice(ctx, V, u, aux_uu, tmp, k, n, tpb)
    # unrm = ||u||; V[k] = u / unrm  (:580-592)
    var unrm = _norm2(ctx, u, n)
    if clamp_down(unrm, LANCZOS_BETA_CLAMP) == Float32(0.0):
        _breakdown_vector(ctx, V, k - 1, n, vv, aux_uu, tmp, tpb)
    else:
        ctx.enqueue_function[scale_vector_kernel](
            V.unsafe_ptr().unsafe_offset(k * n), u.unsafe_ptr(), unrm, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
    # u = A V[k]  (:594-624)
    comptime if SPMV_WARP:
        _spmv_fast(ctx, A, u, V, k * n, n, tpb)
    else:
        spmv_enqueue(ctx, A, u, V, k * n, n, tpb)
    ctx.synchronize()
    # alpha[k] = dot(V[k], u)  (:626-629)
    var vk = V.create_sub_buffer[DType.float32](k * n, n)
    var alpha_k = _dot(ctx, vk, u, n)
    alpha[k] = alpha_k
    # u = u - alpha_k * V[k]  (:631-638)
    ctx.enqueue_function[axpy_kernel](
        u.unsafe_ptr(), V.unsafe_ptr().unsafe_offset(k * n), -alpha_k, Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    # temp = V[0..k)^T beta_k; u = u - 1 * temp  (:640-671)
    var d_beta_k = upload_f32(ctx, beta_k)
    _lz_gemm(ctx, tmp, V, d_beta_k, n, 1, k, OP_TN)
    ctx.enqueue_function[sub_kernel](
        u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    # BREAKDOWN: the residual orthogonalized twice against V[0..k]
    _reorth_twice(ctx, V, u, aux_uu, tmp, k + 1, n, tpb)
    # beta[k] = ||u||  (:673-676), clamped at 1e-6 like every other beta
    var beta_kk = clamp_down(_norm2(ctx, u, n), LANCZOS_BETA_CLAMP)
    beta[k] = beta_kk
    trace.record_scalar_f32(_step_tag(step, "alpha"), alpha_k)
    trace.record_scalar_f32(_step_tag(step, "beta"), beta_kk)
    step += 1
    # V[k + 1] = u / beta[k]  (:678-687); a zero beta[k] is a BREAKDOWN
    if beta_kk == Float32(0.0):
        _breakdown_vector(ctx, V, k, n, vv, aux_uu, tmp, tpb)
    else:
        ctx.enqueue_function[scale_vector_kernel](
            V.unsafe_ptr().unsafe_offset((k + 1) * n), u.unsafe_ptr(), beta_kk, Int32(n),
            grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
    # lanczos_aux from k + 1  (:689-701)
    lanczos_aux(ctx, A, V, u, alpha, beta, k + 1, ncv, ncv, v, aux_uu, vv, tmp, trace, step, tpb)
    _ = vk^
    _ = d_beta_k^


def lanczos_restart_pooled(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    mut V: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut ritz: DeviceBuffer[DType.float32],
    mut eigenvalues_k: List[Float32],
    mut eigenvectors_k: List[Float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
    mut beta_k: List[Float32],
    k: Int,
    ncv: Int,
    which: Int,
    mut v: DeviceBuffer[DType.float32],
    mut aux_uu: DeviceBuffer[DType.float32],
    mut vv: DeviceBuffer[DType.float32],
    mut tmp: DeviceBuffer[DType.float32],
    mut u_save: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    mut d_alpha: DeviceBuffer[DType.float32],
    mut d_beta: DeviceBuffer[DType.float32],
    mut d_e: DeviceBuffer[DType.float32],
    mut d_bk: DeviceBuffer[DType.float32],
    mut d_t: DeviceBuffer[DType.float32],
    mut scal: DeviceBuffer[DType.float32],
    mut h: HostBuffer[DType.float32],
    mut trace: IdentityTrace,
    mut step: Int,
    tpb: Int,
    restarts: Int,
    mut sweeps: Int,
) raises -> Float32:
    """The LANCZOS_ID_DEV restart + `lanczos_solve_ritz` + `_residual`
    on the solve's pooled buffers (`IDN_LANCZOS_POOL`). `alpha[0..k)` /
    `beta[0..k)` hold the caller's restart values on entry. Returns the
    residual; `eigenvalues_k`, `eigenvectors_k`, `beta_k`, `alpha`, `beta`
    and `sweeps` come back as the three calls leave them. A BREAKDOWN
    anywhere in the restart (V[k]'s norm or beta[k] clamping to zero, or a
    zero beta in the steps after it) is seen at the read-back: `u` is
    restored from `u_save` and the restart re-runs as
    `lanczos_restart_careful`, which computes the same words up to the
    breakdown and takes it."""
    var n = A.n
    var step0 = step
    var hp = h.unsafe_ptr()
    for j in range(ncv):
        hp.unsafe_store(j, alpha[j])
        hp.unsafe_store(ncv + j, beta[j])
    for j in range(ncv * k):
        hp.unsafe_store(2 * ncv + j, eigenvectors_k[j])
    for j in range(k):
        hp.unsafe_store(2 * ncv + ncv * k + j, beta_k[j])
    ctx.enqueue_copy(dst_buf=d_alpha, src_ptr=hp)
    ctx.enqueue_copy(dst_buf=d_beta, src_ptr=hp.unsafe_offset(ncv))
    ctx.enqueue_copy(dst_buf=d_e, src_ptr=hp.unsafe_offset(2 * ncv))
    ctx.enqueue_copy(dst_buf=d_bk, src_ptr=hp.unsafe_offset(2 * ncv).unsafe_offset(ncv * k))
    var dot_c = scal.create_sub_buffer[DType.float32](0, 1)
    var sq_c = scal.create_sub_buffer[DType.float32](1, 1)
    var r_sq = scal.create_sub_buffer[DType.float32](2, 1)
    var r_nrm = scal.create_sub_buffer[DType.float32](3, 1)
    var uv = u.create_sub_buffer[DType.float32](0, n)
    var vk = V.create_sub_buffer[DType.float32](k * n, n)
    var dak = d_alpha.create_sub_buffer[DType.float32](k, 1)
    var bkv = d_bk.create_sub_buffer[DType.float32](0, k)
    var g = _grid(n, tpb)
    var un_slot = 2 * ncv + ncv * k + k
    ctx.enqueue_function[copy_kernel](
        u_save.unsafe_ptr(), u.unsafe_ptr(), Int32(n),
        grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
    )
    # ritz = E_k^T V (the previous solve's), then V[0..k) = ritz  (:544-547)
    _lz_gemm_into(ctx, ritz, d_e, V, ws, k, n, ncv, OP_TN)
    ctx.enqueue_function[copy_kernel](
        V.unsafe_ptr(), ritz.unsafe_ptr(), Int32(k * n),
        grid_dim=(_grid(k * n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    # uu = V[0..k) u; u = u - V^T uu  (:552-578), twice (BREAKDOWN)
    for _ in range(2):  # driver-loop: over the two Gram-Schmidt passes
        _lz_gemm_into(ctx, aux_uu, V, u, ws, k, 1, n, OP_NT)
        _lz_gemm_into(ctx, tmp, V, aux_uu, ws, n, 1, k, OP_TN)
        ctx.enqueue_function[sub_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
    # unrm = ||u||; V[k] = u / unrm  (:580-592)
    _lz_gemm_into(ctx, r_sq, u, uv, ws, 1, 1, n, OP_NT)
    ctx.enqueue_function[id_norm_scale_kernel](
        V.unsafe_ptr().unsafe_offset(k * n), u.unsafe_ptr(),
        r_sq.unsafe_ptr(), r_nrm.unsafe_ptr(), Int32(n),
        grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
    )
    # ||u|| to the host for the breakdown test (a staging slot that only the
    # final residual read-back writes later)
    ctx.enqueue_copy(dst_ptr=hp.unsafe_offset(un_slot), src_buf=r_nrm)
    # u = A V[k]  (:594-624)
    spmv_enqueue(ctx, A, u, V, k * n, n, tpb)
    # alpha[k] = dot(V[k], u) straight into d_alpha[k]; u -= alpha_k V[k]
    _lz_gemm_into(ctx, dak, vk, u, ws, 1, 1, n, OP_NT)
    ctx.enqueue_function[id_axpy_neg_dev_kernel](
        u.unsafe_ptr(), V.unsafe_ptr().unsafe_offset(k * n),
        d_alpha.unsafe_ptr().unsafe_offset(k), Int32(n),
        grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
    )
    # temp = V[0..k)^T beta_k; u = u - temp  (:640-671)
    _lz_gemm_into(ctx, tmp, V, d_bk, ws, n, 1, k, OP_TN)
    ctx.enqueue_function[sub_kernel](
        u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
        grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
    )
    # BREAKDOWN: the residual orthogonalized twice against V[0..k]
    for _ in range(2):  # driver-loop: over the two Gram-Schmidt passes
        _lz_gemm_into(ctx, aux_uu, V, u, ws, k + 1, 1, n, OP_NT)
        _lz_gemm_into(ctx, tmp, V, aux_uu, ws, n, 1, k + 1, OP_TN)
        ctx.enqueue_function[sub_kernel](
            u.unsafe_ptr(), tmp.unsafe_ptr(), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
    # beta[k] = ||u|| into d_beta[k]; V[k + 1] = u / beta[k]  (:673-687)
    _lz_gemm_into(ctx, r_sq, u, uv, ws, 1, 1, n, OP_NT)
    ctx.enqueue_function[id_norm_scale_kernel](
        V.unsafe_ptr().unsafe_offset((k + 1) * n), u.unsafe_ptr(),
        r_sq.unsafe_ptr(), d_beta.unsafe_ptr().unsafe_offset(k), Int32(n),
        grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
    )
    step += 1
    # lanczos_aux from k + 1  (:689-701)
    _id_dev_enqueue_steps(
        ctx, A, V, u, v, aux_uu, vv, tmp, ws, scal, dot_c, sq_c, uv, d_alpha,
        d_beta, k + 1, ncv, ncv, ncv, step, tpb,
    )
    # The projected matrix from the device words, and alpha / beta on their
    # way to the host; the Ritz solve's own wait covers both.
    ctx.enqueue_function[id_build_t_kernel](
        d_t.unsafe_ptr(), d_alpha.unsafe_ptr(), d_beta.unsafe_ptr(),
        d_bk.unsafe_ptr(), Int32(ncv), Int32(k),
        grid_dim=(_grid(ncv * ncv, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.enqueue_copy(dst_ptr=hp, src_buf=d_alpha)
    ctx.enqueue_copy(dst_ptr=hp.unsafe_offset(ncv), src_buf=d_beta)
    var eig_failed = False
    var eig_msg = String("")
    try:
        sweeps = lanczos_solve_ritz_device_t(
            ctx, d_t, k, which, ncv, eigenvalues_k, eigenvectors_k
        )
    except e:
        eig_failed = True
        eig_msg = String(e)
    ctx.synchronize()
    for j in range(k, ncv):  # small-loop(ncv: Lanczos alpha/beta words, ncv <= max of 2k+1 and 20): the Krylov basis dimension, independent of the sample count
        alpha[j] = hp.unsafe_load(j)
        beta[j] = hp.unsafe_load(ncv + j)
    # BREAKDOWN: V[k]'s norm or beta[k] clamping to zero, or a zero beta in
    # a step that writes a next vector. Nothing has been traced yet.
    var broke = clamp_down(hp.unsafe_load(un_slot), LANCZOS_BETA_CLAMP) == Float32(0.0)
    broke = broke or clamp_down(beta[k], LANCZOS_BETA_CLAMP) == Float32(0.0)
    for j in range(k + 1, ncv - 1):  # small-loop(ncv: Lanczos beta words, ncv <= max of 2k+1 and 20): the Krylov basis dimension, independent of the sample count
        broke = broke or beta[j] == Float32(0.0)
    if broke:
        ctx.enqueue_function[copy_kernel](
            u.unsafe_ptr(), u_save.unsafe_ptr(), Int32(n),
            grid_dim=(g, 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        step = step0
        lanczos_restart_careful(
            ctx, A, V, u, alpha, beta, beta_k, k, ncv, v, aux_uu, vv, tmp,
            trace, step, tpb,
        )
        sweeps = lanczos_solve_ritz(
            ctx, alpha, beta, beta_k, True, k, which, ncv, eigenvalues_k,
            eigenvectors_k,
        )
    else:
        trace.record_scalar_f32(_step_tag(step0, "alpha"), alpha[k])
        trace.record_scalar_f32(_step_tag(step0, "beta"), beta[k])
        if eig_failed:
            raise Error(eig_msg)
        for j in range(k + 1, ncv):
            trace.record_scalar_f32(_step_tag(step0 + j - k, "alpha"), alpha[j])
            trace.record_scalar_f32(_step_tag(step0 + j - k, "beta"), beta[j])
    # `_residual`: beta_k = fma(beta[ncv - 1], s, 0) per selected vector,
    # res = ||beta_k|| through the pinned GEMM at 1 x 1 x k.
    beta_k.clear()
    var bo = 2 * ncv + ncv * k
    for c in range(k):  # small-loop(k: restart beta_k words, one per requested eigenpair): one fma per eigenpair, independent of the sample count
        var sv = eigenvectors_k[(ncv - 1) * k + c]
        var bkc = ftz(identical_mul_add(beta[ncv - 1], sv, Float32(0.0)))
        beta_k.append(bkc)
        hp.unsafe_store(bo + c, bkc)
    ctx.enqueue_copy(dst_buf=d_bk, src_ptr=hp.unsafe_offset(bo))
    _lz_gemm_into(ctx, r_sq, d_bk, bkv, ws, 1, 1, k, OP_NT)
    ctx.enqueue_function[id_norm_finish_kernel](  # small-launch(1: one scalar): one thread takes one square root, no walk
        r_sq.unsafe_ptr(), r_nrm.unsafe_ptr(),
        grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    ctx.enqueue_copy(dst_ptr=hp.unsafe_offset(bo).unsafe_offset(k), src_buf=scal)
    ctx.synchronize()
    var res = hp.unsafe_load(bo + k + 3)
    _ = uv^
    _ = vk^
    _ = dak^
    _ = bkv^
    _ = dot_c^
    _ = sq_c^
    _ = r_sq^
    _ = r_nrm^
    return res


# ---------------------------------------------------------------------------
# lanczos_smallest (`:401-754`)
# ---------------------------------------------------------------------------


#: IDENTICAL, every GPU (fam2-cluster, 2026-10-04): the Lanczos start
#: vector is drawn on the device (`lanczos_v0_kernel`, the same counter
#: hash, integer work plus one exact scale) and the Ritz vectors stay on
#: the device for the embedding gather. They were a host loop over n and an
#: upload, then a k x n download into a `List` and an upload of the same
#: floats. Copies and the same hash: no bit moves, the host column is
#: unchanged. A traced run keeps the host lists (the card records them).
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster (non-owner; owner expdel2-37-series); code recoverable at c089be9c4a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-13-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_SPECTRAL_VECS_DEVICE_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at f32202b277.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SPECTRAL_VECS_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_SPECTRAL_VECS_DEVICE` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_SPECTRAL_VECS_DEVICE = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and has_accelerator()) or CF_IDN_SPECTRAL_VECS_DEVICE


def lanczos_v0_kernel(
    output: MutPointer[Float32, MutAnyOrigin], seed: UInt64, n_in: Int32
):
    """`lanczos_v0` one thread per element: the same hash of `(seed, i)`,
    the top 24 bits scaled by `2^-24` (exact)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var z = seed * UInt64(0x9E3779B97F4A7C15) + UInt64(i) + UInt64(1)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    z = z ^ (z >> 31)
    var top = UInt32((z >> 40) & UInt64(0xFFFFFF))
    output.unsafe_store(i, Float32(top) * Float32(5.9604644775390625e-08))


def _lanczos_start_vector(
    ctx: DeviceContext,
    v0: List[Float32],
    v0_seed: UInt64,
    v0_on_device: Bool,
    n: Int,
    tpb: Int,
) raises -> DeviceBuffer[DType.float32]:
    """`u = v0` on the device: uploaded, or drawn there from the seed."""
    if not v0_on_device:
        return upload_f32(ctx, v0)
    var u = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[lanczos_v0_kernel](
        u.unsafe_ptr(), v0_seed, Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    return u^


def lanczos_smallest(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    nEigVecs: Int,
    maxIter: Int,
    restartIter: Int,
    tol: Float32,
    which: Int,
    mut eigVals_out: List[Float32],
    mut eigVecs_out: List[Float32],
    v0: List[Float32],
    mut trace: IdentityTrace,
    tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
) raises -> Int:
    """`lanczos_smallest_dev` with the start vector uploaded and the Ritz
    vectors downloaded into `eigVecs_out`."""
    var no_dev = ctx.enqueue_create_buffer[DType.float32](1)
    var status = LanczosStatus.empty()
    var restarts = lanczos_smallest_dev(
        ctx, A, nEigVecs, maxIter, restartIter, tol, which, eigVals_out,
        eigVecs_out, v0, UInt64(0), False, no_dev, False, trace, status, tpb,
        scratch_pad, scratch_poison,
    )
    _ = no_dev^
    return restarts


def lanczos_smallest_dev(
    ctx: DeviceContext,
    mut A: DeviceCoo,
    nEigVecs: Int,
    maxIter: Int,
    restartIter: Int,
    tol: Float32,
    which: Int,
    mut eigVals_out: List[Float32],
    mut eigVecs_out: List[Float32],
    v0: List[Float32],
    v0_seed: UInt64,
    v0_on_device: Bool,
    mut vecs_dev: DeviceBuffer[DType.float32],
    keep_dev: Bool,
    mut trace: IdentityTrace,
    mut status: LanczosStatus,
    tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    lock_mode: Int = 0,
    lock_diag: Int = 0,
) raises -> Int:
    """`lanczos_smallest`, the restart loop. `lock_mode` (LANCZOS_LOCK_*)
    and `lock_diag` (the address of the normalized Laplacian's `diag`, n
    floats): THE COMPONENTS RULE above (`lanczos_null_lock`); off, or a
    connected graph, runs the old statements exactly. `status` receives how the
    solve ended (restarts, iterations, `res <= tol`, the final `res`), so a
    caller can act on a solve stopped by `maxIter` (lane
    sc-ann-1-spectral, 2026-11-27: it was visible only in the trace). With `v0_on_device` the start
    vector is `lanczos_v0_kernel(v0_seed)` and `v0` is not read; with
    `keep_dev` the Ritz vectors are copied into `vecs_dev` (`nEigVecs x n`
    floats) and `eigVecs_out` comes back empty. `scratch_pad` extra floats
    filled with `scratch_poison` are allocated behind every scratch vector
    (the launch-invariance gate's padding/poison arm; nothing reads them). `eigVecs_out` is `nEigVecs x n`
    row-major (their `n x nEigVecs` column-major, the same bytes). Returns
    the number of restarts taken (their return is a constant 0; the count
    is what a card needs). `spectral.lanczos.converged` records whether
    `res <= tol` held at exit."""
    var n = A.n
    var ncv = restartIter
    var k = nEigVecs
    if k < 1 or k >= n:
        raise Error("lanczos: need 1 <= n_components < n, got " + String(k) + " for n=" + String(n))
    if ncv <= k + 1 or ncv > n:
        raise Error(
            "lanczos: need n_components + 1 < ncv <= n, got ncv=" + String(ncv)
            + " n_components=" + String(k) + " n=" + String(n)
        )
    if not v0_on_device and len(v0) != n:
        raise Error("lanczos: v0 must have n entries")

    # A DECISION, RECORDED. The solver's shape is chosen before any float
    # moves and is invisible in every other stage: two runs can agree on
    # every alpha and beta and still have been asked different questions.
    # `ncv` in particular is DEVIATION 780's surviving subject, and the
    # NCV sabotage was caught only INDIRECTLY, by a stage-count mismatch.
    # Recording the config makes a changed bound visible AT the bound.
    var cfg = List[Int32]()
    cfg.append(Int32(n))
    cfg.append(Int32(k))
    cfg.append(Int32(ncv))
    cfg.append(Int32(maxIter))
    cfg.append(Int32(which))
    trace.record_list_i32("spectral.lanczos.config", cfg)

    # V: ncv x n, ZERO-FILLED (DEVIATION 773)
    var V = ctx.enqueue_create_buffer[DType.float32](ncv * n)
    ctx.enqueue_memset(V, Float32(0.0))
    # THE COMPONENTS RULE: V[0..locked) = the locked null vectors (0 rows for a connected graph)
    var locked = lanczos_null_lock(ctx, A, V, k, lock_mode, lock_diag, tpb)
    if locked >= k:
        # every wanted pair is an exact null vector (eigenvalue 0): no step runs (`host_lanczos_smallest`)
        eigVals_out.clear()
        for _ in range(k):
            eigVals_out.append(Float32(0.0))
        if keep_dev:
            ctx.enqueue_function[copy_kernel](
                vecs_dev.unsafe_ptr(), V.unsafe_ptr(), Int32(k * n),
                grid_dim=(_grid(k * n, tpb), 1, 1), block_dim=(tpb, 1, 1),
            )
            ctx.synchronize()
            eigVecs_out.clear()
        else:
            eigVecs_out = download_f32(ctx, V, k * n)
        status = LanczosStatus(restarts=0, iterations=0, converged=True, residual=Float32(0.0))
        _ = V^
        return 0
    # u = v0  (:434-436)
    var u = _lanczos_start_vector(ctx, v0, v0_seed, v0_on_device, n, tpb)
    if locked > 0:
        # the start vector orthogonalized twice against the locked rows (the host's `_host_reorth_twice`)
        var lock_uu = ctx.enqueue_create_buffer[DType.float32](locked)
        var lock_tmp = ctx.enqueue_create_buffer[DType.float32](n)
        _reorth_twice(ctx, V, u, lock_uu, lock_tmp, locked, n, tpb)
        _ = lock_uu^
        _ = lock_tmp^
    # v0nrm = ||v0||; V[locked] = v0 / v0nrm  (:439-448; V[0] without locked rows)
    var v0nrm = _norm2(ctx, u, n)
    ctx.enqueue_function[scale_vector_kernel](
        V.unsafe_ptr().unsafe_offset(locked * n), u.unsafe_ptr(), v0nrm, Int32(n),
        grid_dim=(_grid(n, tpb), 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    var alpha = List[Float32]()
    var beta = List[Float32]()
    for _ in range(ncv):
        alpha.append(Float32(0.0))
        beta.append(Float32(0.0))
    var v = ctx.enqueue_create_buffer[DType.float32](n + scratch_pad)
    var vv = ctx.enqueue_create_buffer[DType.float32](n + scratch_pad)
    var tmp = ctx.enqueue_create_buffer[DType.float32](n + scratch_pad)
    var aux_uu = ctx.enqueue_create_buffer[DType.float32](ncv + scratch_pad)
    ctx.enqueue_memset(v, scratch_poison)
    ctx.enqueue_memset(vv, scratch_poison)
    ctx.enqueue_memset(tmp, scratch_poison)
    ctx.enqueue_memset(aux_uu, scratch_poison)
    ctx.synchronize()
    var step = 0
    lanczos_aux(ctx, A, V, u, alpha, beta, locked, ncv, ncv, v, aux_uu, vv, tmp, trace, step, tpb)

    var eigenvalues_k = List[Float32]()
    var eigenvectors_k = List[Float32]()
    var beta_k = List[Float32]()
    for _ in range(k):
        beta_k.append(Float32(0.0))
    var sweeps = lanczos_solve_ritz(
        ctx, alpha, beta, beta_k, False, k, which, ncv, eigenvalues_k, eigenvectors_k
    )

    # ritz = V^T E_k  (:501-507): ours `E_k^T V`, k x n row-major
    var ritz = ctx.enqueue_create_buffer[DType.float32](k * n + scratch_pad)
    ctx.enqueue_memset(ritz, scratch_poison)
    ctx.synchronize()
    var E = upload_f32(ctx, eigenvectors_k)
    _lz_gemm(ctx, ritz, E, V, k, n, ncv, OP_TN)
    # s = E_k[ncv - 1, :]; beta_k = beta[ncv - 1] * s; res = ||beta_k||  (:509-533)
    var res = _residual(ctx, beta[ncv - 1], eigenvectors_k, k, ncv, beta_k)
    var restarts = 0
    trace.record_list_f32("spectral.lanczos.restart0000.ritz", eigenvalues_k)
    trace.record_scalar_f32("spectral.lanczos.restart0000.res", res)
    # A DECISION, RECORDED: how many Jacobi sweeps the projected solve took.
    # The sweep CAP is DEVIATION 780's other surviving clause and this is
    # the only stage that can see it directly.
    trace.record_list_i32("spectral.lanczos.restart0000.sweeps", _one_i32(sweeps))

    var iter = ncv
    # LANCZOS_ID_DEV defers each solve's ritz GEMM to the next restart.
    var ritz_stale = False
    # IDN_LANCZOS_POOL: the restart's buffers, once per solve (one float
    # each when the arm is compiled out).
    var pool_ws_n = 1
    var pool_ab_n = 1
    var pool_e_n = 1
    var pool_bk_n = 1
    var pool_t_n = 1
    var pool_h_n = 1
    comptime if IDN_LANCZOS_POOL:
        pool_ws_n = lanczos_pool_ws_floats(n, k, ncv)
        pool_ab_n = ncv
        pool_e_n = ncv * k
        pool_bk_n = k
        pool_t_n = ncv * ncv
        pool_h_n = lanczos_pool_host_floats(k, ncv)
    var pool_ws = ctx.enqueue_create_buffer[DType.float32](pool_ws_n)
    var pool_alpha = ctx.enqueue_create_buffer[DType.float32](pool_ab_n)
    var pool_beta = ctx.enqueue_create_buffer[DType.float32](pool_ab_n)
    var pool_e = ctx.enqueue_create_buffer[DType.float32](pool_e_n)
    var pool_bk = ctx.enqueue_create_buffer[DType.float32](pool_bk_n)
    var pool_t = ctx.enqueue_create_buffer[DType.float32](pool_t_n)
    var pool_scal = ctx.enqueue_create_buffer[DType.float32](4)
    var pool_h = ctx.enqueue_create_host_buffer[DType.float32](pool_h_n)
    # BREAKDOWN: the pooled and FAST restarts keep the incoming residual
    # here, so a restart that meets a breakdown can re-run host-sequenced.
    var u_save_n = 1
    comptime if IDN_LANCZOS_POOL or LANCZOS_RESTART_FAST:
        u_save_n = n
    var u_save = ctx.enqueue_create_buffer[DType.float32](u_save_n)
    ctx.synchronize()
    while res > tol and iter < maxIter:
        restarts += 1
        # beta[0..k) = 0; alpha[0..k) = ritz values  (:538-542)
        for c in range(k):
            beta[c] = Float32(0.0)
            alpha[c] = eigenvalues_k[c]
        comptime if LANCZOS_RESTART_FAST:
            if not trace.enabled:
                lanczos_restart_fast(
                    ctx, A, V, u, ritz, alpha, beta, beta_k, k, ncv, v, aux_uu,
                    vv, tmp, u_save, trace, step, tpb, restarts,
                )
                iter += ncv - k
                sweeps = lanczos_solve_ritz(
                    ctx, alpha, beta, beta_k, True, k, which, ncv, eigenvalues_k,
                    eigenvectors_k,
                )
                var E3 = upload_f32(ctx, eigenvectors_k)
                _lz_gemm(ctx, ritz, E3, V, k, n, ncv, OP_TN)
                res = _residual(ctx, beta[ncv - 1], eigenvectors_k, k, ncv, beta_k)
                _ = E3^
                continue
        comptime if IDN_LANCZOS_POOL:
            res = lanczos_restart_pooled(
                ctx, A, V, u, ritz, eigenvalues_k, eigenvectors_k, alpha, beta,
                beta_k, k, ncv, which, v, aux_uu, vv, tmp, u_save, pool_ws, pool_alpha,
                pool_beta, pool_e, pool_bk, pool_t, pool_scal, pool_h, trace,
                step, tpb, restarts, sweeps,
            )
            iter += ncv - k
            trace.record_list_f32(_restart_tag(restarts, "ritz"), eigenvalues_k)
            trace.record_scalar_f32(_restart_tag(restarts, "res"), res)
            trace.record_list_i32(_restart_tag(restarts, "sweeps"), _one_i32(sweeps))
            ritz_stale = True
            continue
        # V[0..k) = ritz vectors (x_T, k x n)  (:544-547)
        ctx.enqueue_function[copy_kernel](
            V.unsafe_ptr(), ritz.unsafe_ptr(), Int32(k * n),
            grid_dim=(_grid(k * n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        # V[k], alpha[k], beta[k], V[k + 1], then lanczos_aux from k + 1
        lanczos_restart_careful(
            ctx, A, V, u, alpha, beta, beta_k, k, ncv, v, aux_uu, vv, tmp,
            trace, step, tpb,
        )
        iter += ncv - k
        # solve_ritz with beta_k  (:703-716)
        sweeps = lanczos_solve_ritz(
            ctx, alpha, beta, beta_k, True, k, which, ncv, eigenvalues_k, eigenvectors_k
        )
        var E2 = upload_f32(ctx, eigenvectors_k)
        _lz_gemm(ctx, ritz, E2, V, k, n, ncv, OP_TN)
        res = _residual(ctx, beta[ncv - 1], eigenvectors_k, k, ncv, beta_k)
        trace.record_list_f32(_restart_tag(restarts, "ritz"), eigenvalues_k)
        trace.record_scalar_f32(_restart_tag(restarts, "res"), res)
        trace.record_list_i32(_restart_tag(restarts, "sweeps"), _one_i32(sweeps))
        _ = E2^

    if ritz_stale:
        var E4 = upload_f32(ctx, eigenvectors_k)
        _lz_gemm(ctx, ritz, E4, V, k, n, ncv, OP_TN)
        _ = E4^
    eigVals_out.clear()
    for c in range(k):
        eigVals_out.append(eigenvalues_k[c])
    if keep_dev:
        ctx.enqueue_function[copy_kernel](
            vecs_dev.unsafe_ptr(), ritz.unsafe_ptr(), Int32(k * n),
            grid_dim=(_grid(k * n, tpb), 1, 1), block_dim=(tpb, 1, 1),
        )
        ctx.synchronize()
        eigVecs_out.clear()
    else:
        eigVecs_out = download_f32(ctx, ritz, k * n)
    var conv = List[Int32]()
    conv.append(Int32(1) if res <= tol else Int32(0))
    conv.append(Int32(restarts))
    conv.append(Int32(iter))
    trace.record_list_i32("spectral.lanczos.converged_restarts_iter", conv)
    status = LanczosStatus(restarts=restarts, iterations=iter, converged=res <= tol, residual=res)
    _ = V^
    _ = u^
    _ = v^
    _ = vv^
    _ = tmp^
    _ = aux_uu^
    _ = ritz^
    _ = E^
    _ = pool_ws^
    _ = pool_alpha^
    _ = pool_beta^
    _ = pool_e^
    _ = pool_bk^
    _ = pool_t^
    _ = pool_scal^
    _ = pool_h^
    _ = u_save^
    return restarts


def _one_i32(v: Int) -> List[Int32]:
    """One integer as a list, so it can go through `record_list_i32`."""
    var out = List[Int32]()
    out.append(Int32(v))
    return out^


def _restart_tag(r: Int, what: StringSlice) -> String:
    var s = String(r)
    while s.byte_length() < 4:
        s = "0" + s
    return "spectral.lanczos.restart" + s + "." + String(what)


def _residual(
    ctx: DeviceContext,
    beta_last: Float32,
    eigenvectors_k: List[Float32],
    k: Int,
    ncv: Int,
    mut beta_k: List[Float32],
) raises -> Float32:
    """`:509-533` / `:726-746`: `s = E_k[ncv - 1, :]`, `beta_k = fma(beta[ncv
    - 1], s, 0)` (an axpy into a zero fill: one rounding), `res = ||beta_k||`
    through the device GEMM (`_norm2`, `identical_gemm` `OP_NT` at
    `1 x 1 x k`), the same pinned contract the oracle restates."""
    beta_k.clear()
    for c in range(k):  # small-loop(k: residual beta_k words, one per requested eigenpair): one fma per eigenpair, independent of the sample count
        var s = eigenvectors_k[(ncv - 1) * k + c]
        beta_k.append(ftz(identical_mul_add(beta_last, s, Float32(0.0))))
    var d_bk = upload_f32(ctx, beta_k)
    var res = _norm2(ctx, d_bk, k)
    _ = d_bk^
    return res


# ---------------------------------------------------------------------------
# lanczos_compute_eigenpairs (`:756-796`)
# ---------------------------------------------------------------------------


# `lanczos_v0` (the host loop over n) moved: the start vector is drawn on
# the device (`lanczos_v0_kernel`, the same hash: exact), and the host column
# keeps its own spelling in spectral/host/spectral_oracle.mojo.


def _lanczos_seed_or_entropy(config: LanczosSolverConfig) raises -> UInt64:
    """The start vector's seed: the caller's, else (seed=None, the reference's std::random_device) a refusal under
    IDENTICAL (DEVIATION 772: not reproducible) and, fast-refusals 2026-12-07, core/seed_none.mojo
    `seed_of_none(SEED_NONE_SOLVER)` under FAST: the solver group's fixed seed 0 (Andrew, 2026-12-08; lane seeds:
    was the clock). Once per solve, before the device loop."""
    if config.has_seed:
        return config.seed
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        raise Error(
            "lanczos: seed=None draws a start vector that is not"
            " reproducible; pass a seed"
        )
    else:
        # lane seeds: the one meaning of a None seed (core/seed_none.mojo), not the clock (two solves in one clock
        # tick drew the same start; the clock is no seed source)
        return seed_of_none(SEED_NONE_SOLVER, String("lanczos"))


def lanczos_compute_eigenpairs(
    ctx: DeviceContext,
    config: LanczosSolverConfig,
    mut A: DeviceCoo,
    v0: List[Float32],
    has_v0: Bool,
    mut eigenvalues: List[Float32],
    mut eigenvectors: List[Float32],
    mut trace: IdentityTrace,
    mut status: LanczosStatus,
    tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    lock_mode: Int = 0,
    lock_diag: Int = 0,
) raises -> Int:
    """`lanczos_compute_eigenpairs` (`:756-796`): the optional `v0`, else
    the seeded start vector (DEVIATION 772), then `lanczos_smallest`.
    `status` receives how the solve ended (`lanczos_smallest_dev`)."""
    if has_v0:
        trace.record_list_f32("spectral.lanczos.v0", v0)
        var no_dev_v0 = ctx.enqueue_create_buffer[DType.float32](1)
        var restarts_v0 = lanczos_smallest_dev(
            ctx, A, config.n_components, config.max_iterations, config.ncv,
            config.tolerance, config.which, eigenvalues, eigenvectors, v0,
            UInt64(0), False, no_dev_v0, False, trace, status, tpb,
            scratch_pad, scratch_poison, lock_mode, lock_diag,
        )
        _ = no_dev_v0^
        return restarts_v0
    var seed = _lanczos_seed_or_entropy(config)
    # the seeded start vector drawn on the device (`lanczos_v0_kernel`, the
    # same hash as the host column's `lanczos_v0`: exact), recorded from
    # there; the solver draws its own copy in place (no host loop over n)
    if trace.enabled:
        var no_start = List[Float32]()
        var d_v0 = _lanczos_start_vector(ctx, no_start, seed, True, A.n, tpb)
        trace.record_device(ctx, "spectral.lanczos.v0", d_v0, A.n)
        _ = d_v0^
    var no_v0 = List[Float32]()
    var no_dev = ctx.enqueue_create_buffer[DType.float32](1)
    var restarts = lanczos_smallest_dev(
        ctx,
        A,
        config.n_components,
        config.max_iterations,
        config.ncv,
        config.tolerance,
        config.which,
        eigenvalues,
        eigenvectors,
        no_v0,
        seed,
        True,
        no_dev,
        False,
        trace,
        status,
        tpb,
        scratch_pad,
        scratch_poison,
        lock_mode,
        lock_diag,
    )
    _ = no_dev^
    return restarts


def lanczos_compute_eigenpairs_dev(
    ctx: DeviceContext,
    config: LanczosSolverConfig,
    mut A: DeviceCoo,
    mut eigenvalues: List[Float32],
    mut vecs_dev: DeviceBuffer[DType.float32],
    mut trace: IdentityTrace,
    mut status: LanczosStatus,
    tpb: Int = LANCZOS_TPB,
    scratch_pad: Int = 0,
    scratch_poison: Float32 = 0.0,
    lock_mode: Int = 0,
    lock_diag: Int = 0,
) raises -> Int:
    """`lanczos_compute_eigenpairs` with the seeded start vector drawn on
    the device and the Ritz vectors left there (`IDN_SPECTRAL_VECS_DEVICE`):
    `vecs_dev` receives `n_components x n` floats, row-major. For untraced
    runs (the card records the host lists)."""
    var seed = _lanczos_seed_or_entropy(config)
    var no_v0 = List[Float32]()
    var no_vecs = List[Float32]()
    return lanczos_smallest_dev(
        ctx,
        A,
        config.n_components,
        config.max_iterations,
        config.ncv,
        config.tolerance,
        config.which,
        eigenvalues,
        no_vecs,
        no_v0,
        seed,
        True,
        vecs_dev,
        True,
        trace,
        status,
        tpb,
        scratch_pad,
        scratch_poison,
        lock_mode,
        lock_diag,
    )
