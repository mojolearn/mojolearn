# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`SmoSolver`: the outer decomposition loop.

Reference: `cuml/cpp/src/svm/smosolver.h` + `smosolver.cuh` (cuML v26.08.00):
`Solve`, `UpdateF`, `Initialize`, `InitPenalty` (its weighted arm as `c_rows`), `SvcInit`,
`SvrInit`, the `EPSILON_SVR` doubling and its second `UpdateF` gemv,
`GetNonzeroDeltaAlpha`, `CheckStoppingCondition`, `GetDefaultMaxIter`,
`ResizeBuffers`. NOT implemented: the log lines
(`CUML_LOG_DEBUG`/`ERROR`; the "not converging monotonically" advice is a
message, the counter behind it is kept). This paragraph listed `SvrInit`
and the doubling as unimplemented until `fea6becc` (2026-08-31), when both were
gated 44 of 44 and the refusal in `solve` came out.

    cudaMemsetAsync(delta_alpha, 0)          -> fill_f32_kernel
    thrust::fill(C_vec, C)                   -> fill_f32_kernel
    unaryOp(f = -y)                          -> svc_init_kernel
    thrust::copy_if (GetNonzeroDeltaAlpha)   -> flag_nonzero + SelectScratch
    raft::update_host(host_return_buff)      -> one 2-float read, per outer
                                                iteration, as the reference
    cublasgemv (UpdateF)                     -> update_f_kernel (DEVIATION 634)

# =========================================================================
# DEVIATION 634 (svm/README.md, identity content section 4): `UpdateF` is
# a hand GEMV, one thread per training row of the batch, `acc =
# ftz(fma(K[j, i], da_j, acc))` over the nonzero deltas in ASCENDING
# TRAINING INDEX, then `f_i = ftz(f_i + acc)` (`alpha * acc + beta * y` at
# 1, 1). Theirs is `cublasgemv`, a closed library, whose fold over the
# working-set axis is unspecified and runs over the columns in the order
# the kernel cache permuted them into. The rank permutation `fold_order`
# is computed on the HOST from the `<= n_ws` nonzero indices (one small
# read-back per outer iteration, beside their `n_nz` read-back) so the
# fold order cannot see the cache permutation at all. Reach: the
# rotate-by-block fault arm (svm/checks/sabotage/w1084e_fold_rotate.patch)
# must FAIL the device-vs-oracle gate.
# =========================================================================

# =========================================================================
# DEVIATION 637 (IDENTITY_PATHS row 39, FACT 2): a NaN in `alpha` or `f`
# RAISES at the end of the outer iteration that produced it, BEFORE that
# iteration's card records, with ours by name (`SVM_NAN_FIT_REFUSAL`,
# svm_parameter.mojo; theirs is "SMO error: NaN found during fitting",
# whose fp64 / gamma='scale' advice is not offered). Theirs throws only on
# a NaN `diff`, and `diff` is the
# FIRST inner iteration's value (`return_buff[0]` is written at `n_iter ==
# 0` only), so a NaN born at a later inner iteration (float overflow with
# finite inputs: `inf - inf` in `f += q * (Kui - Kli)`, or a NaN kernel
# cell from an overflowed norm) propagates through `delta_alpha` and
# `UpdateF` into every `f` while the host sees a finite `diff`; theirs
# then either throws one outer iteration later or, when the NaN lands on
# a masked lane of the next reduce, finishes with NaN alphas. Ours scans
# `alpha` and `f` once per outer iteration (`flag_nan_f32_kernel`, one
# Int32 flag read back beside their `host_return_buff` read) and raises.
# Why it matters here and not there: a computed NaN's payload is the
# vendor's (Apple 0x7fc00000, NVIDIA 0x7fffffff, AMD 0xffc00000), so a
# NaN in a hashed stage is a cross-vendor divergence that is not a defect
# of the solver. Bits move for no finite-valued fit. `svm.b` gets the same
# check (`inf + -inf` in the bound-only arm). Gated by
# `svc_check.mojo::check_nan_never_recorded` (an overflowing fixture).
# =========================================================================

THE STOPPING RULE is host Float64 exactly as the reference is host double on a
float `diff`: `diff > diff_prev * 1.5` and `abs(diff - diff_prev) < 0.001
* tol` promote through the double literals, `diff < tol` is float. The
`nochange_steps` rule and its `n_small_diff` counter are implemented; the
NaN throw is the same sentence.
"""

from core.classical_fast_nvamd import CF_SVM_IDN_NAN_SCAN_ONE, CF_SVM_FUSED_UPDATE_F
from core.device_plan import DevicePlan
from std.builtin.sort import sort
from max.gpu import block_dim, block_idx, thread_idx
from std.math import isnan
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from core.identity_trace import IdentityTrace, fnv1a64_bytes, FNV_OFFSET
from ensemble.instruments import StageTimes
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_mul_add
from std.memory import stack_allocation
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from svm.checks.device_select import (
    SEL_TPB,
    SelectScratch,
    fill_f32_kernel,
    flag_nan_f32_kernel,
    flag_nonzero_f32_kernel,
    read_f32,
    read_i32,
    set_i32_kernel,
    upload_f32,
    upload_i32,
)
from svm.impl.kernelcache import BatchDescriptor, CACHE_READY, CACHE_WS_INITIALIZED, KernelCache
from svm.impl.nu_rule import NuStart
from svm.impl.nu_start_device import NuStartThere
# `fast_update_f` (svm/impl/fast_update_f.mojo, fast-only) is NOT imported at module scope: its import is
# function-local, inside `comptime if SVM_FUSED_UPDATE_F` in `_fast_update_f_arm` below.
from svm.impl.idn_update_f import idn_update_f
from std.os import getenv
from svm.impl.results import Results
from svm.impl.smoblocksolve import (
    SMO_GRID_MAX_BLOCKS,
    SMO_GRID_SLOT,
    SMO_GRID_TPB,
    SMO_GRID_TPB_MIN,
    SMO_GRID_WS_MAX,
    SMO_WS_SIZE,
    smo_grid_reset_kernel,
    smo_grid_solve_kernel,
)
from svm.impl.svm_parameter import (
    check_c_rows,
    C_SVC,
    NU_SVC,
    KERNEL_LINEAR,
    KERNEL_RBF,
    KernelParams,
    SVM_NAN_FIT_REFUSAL,
    SvmModel,
    SvmParameter,
    svm_is_nu,
    svm_is_svr,
)
from svm.impl.workingset import SVM_WS_MAX, WorkingSet, svm_ws_cap


#: `int max_inner_iter = 10000` (`smosolver.h:124`, `Solve`'s default).
comptime SMO_MAX_INNER_ITER = 10000

#: DEVIATION 634's fold order is ranked on the device
#: (`fold_order_rank_kernel`, the permutation `fold_order_for` computes), the
#: nonzero delta_alpha values scatter through the offsets the index select
#: just scanned from the same flags, and the NaN flag lands with the next
#: iteration's drain (checked again at the loop's exit). All three are
#: bit-preserving by construction: the ranked permutation is the host sort's,
#: the scatter reuses offsets scanned from the SAME flags over the SAME n,
#: and a NaN fit still raises before any output is returned. Every column,
#: every mode (cpu-gpu-cleanup c-svm, 2026-10-02: the host sort and upload of
#: the fold order and its `MOJOLEARN_SVM_*SYNCS_OFF` switches are gone).

# lane fast-3-classical (2026-12-02): `or CF_SVM_FUSED_UPDATE_F` makes it the NVIDIA/AMD fast default too (Andrew, no
# A/B); the site takes it on one device only, as the identical fused update.
comptime SVM_FUSED_UPDATE_F = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and not is_defined[
    "MOJOLEARN_SVM_FUSED_UPDATE_F_OFF"
]()) or CF_SVM_FUSED_UPDATE_F
"""FAST on Apple: the gradient update computes each kernel value where it
is used (`fast_update_f.mojo`) instead of writing the `nnz x batch` kernel
tile and reading it back; RBF and linear kernels, n_cols <= 64."""


#: lane/fam-linear (2026-10-04): IDENTICAL, every vendor. The gradient update
#: computes each kernel value where it is used (`idn_update_f.mojo`) instead
#: of writing the `nnz x batch` kernel tile (identical GEMM + RBF epilogue
#: launch) and reading it back: RBF and linear kernels, n_cols <= 64, one
#: device. Same expressions in the same order per cell, so no bit moves and
#: the host column is untouched.
# TOMBSTONE: MOJOLEARN_SVM_IDN_FUSED_UPDATE_F_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at 30ab49dcd7.
# Restore: git apply experiments/removed/MOJOLEARN_SVM_IDN_FUSED_UPDATE_F_OFF.patch; record in docs/TOMBSTONES.md.
comptime SVM_IDN_FUSED_UPDATE_F = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


#: lane/fam-linear (2026-10-04): IDENTICAL, every vendor. DEVIATION 637's NaN
#: scan of `alpha` and `f` was three launches per outer iteration (clear the
#: flag, scan alpha, scan f); it is one: the flag is cleared once before the
#: loop, and a set flag raises, so nothing ever needs it cleared again. The
#: same verdict on the same words; no arithmetic.
# TOMBSTONE: MOJOLEARN_SVM_IDN_NAN_SCAN_ONE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at 788f90f025.
# Restore: git apply experiments/removed/MOJOLEARN_SVM_IDN_NAN_SCAN_ONE_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_SVM_IDN_NAN_SCAN_ONE` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime SVM_IDN_NAN_SCAN_ONE = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_SVM_IDN_NAN_SCAN_ONE


def flag_nan2_f32_kernel(
    flag: MutPointer[Int32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`flag_nan_f32_kernel` over two vectors of the same length: `flag[0] =
    1` if any `a[i]` or `b[i]` is NaN. Plain stores of the same value."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        var x = a.unsafe_load(i)
        var y = b.unsafe_load(i)
        if x != x or y != y:
            flag.unsafe_store(0, Int32(1))


def fold_order_rank_kernel(
    nz_idx: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
    order: MutPointer[Int32, MutAnyOrigin],
):
    """One thread per nonzero position over the grid: `order[rank(p)] =
    p`, rank by (training index, position), `fold_order_for` on the device.
    The position breaks ties: EPSILON_SVR's projected indices repeat (rows i
    and i + n of one working set both project to i), and a rank by index
    alone gave two positions one slot and left another unwritten
    (lane/neighbors-apple, 2026-09-28: SVR DIVERGENT on the M3 Ultra)."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < n:
        var mine = nz_idx.unsafe_load(t)
        var r = 0
        for q in range(n):
            var other = nz_idx.unsafe_load(q)
            if other < mine or (other == mine and q < t):
                r += 1
        order.unsafe_store(r, Int32(t))


def _grid(n: Int) -> Int:
    return (n + SEL_TPB - 1) // SEL_TPB


@always_inline
def _fast_update_f_arm(
    ctx: DeviceContext,
    mut f: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut norm_x: DeviceBuffer[DType.float32],
    mut xw: DeviceBuffer[DType.float32],
    mut norm_w: DeviceBuffer[DType.float32],
    mut da: DeviceBuffer[DType.float32],
    nnz: Int,
    n_rows: Int,
    k: Int,
    gain: Float32,
    rbf: Bool,
    svr: Bool,
) raises -> Bool:
    """`fast_update_f` with the same arguments, named only inside the fast branch: the import is function-local
    so that no identical build reads svm/impl/fast_update_f.mojo. The solver calls it only under
    SVM_FUSED_UPDATE_F."""
    comptime if SVM_FUSED_UPDATE_F:
        from svm.impl.fast_update_f import fast_update_f
        return fast_update_f(ctx, f, x, norm_x, xw, norm_w, da, nnz, n_rows, k, gain, rbf, svr)
    else:
        return False


def svc_init_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`SvcInit`: `f = -y` (`raft::linalg::unaryOp`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        f.unsafe_store(i, -y.unsafe_load(i))


def svr_init_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    y_train: MutPointer[Float32, MutAnyOrigin],
    yr: MutPointer[Float32, MutAnyOrigin],
    epsilon_in: Float32,
    n_rows_in: Int32,
):
    """`SvrInit(yr, n_rows, yc, f)`, `smosolver.cuh:395-411`.

    Three of their calls in one launch, because all three are elementwise
    over the same `n_rows` and splitting them would only add two launches:

        yc = [1] * n_rows ++ [-1] * n_rows      (two thrust::copy)
        f[i]          = epsilon - y_i           (raft::linalg::unaryOp)
        f[i + n_rows] = -epsilon - y_i          (raft::linalg::unaryOp)

    NO `ftz`, NO `identical_mul_add`, and that is not an oversight. Each
    line is ONE IEEE subtraction of two finite float32s, which is correctly
    rounded and therefore the same bits on every vendor with nothing to
    pin. `svc_init_kernel` above is written the same way for the same
    reason. The signed zero this CAN produce is a different matter and is
    dealt with where it lands: `epsilon - y` and `-epsilon - y` put +0.0 and
    -0.0 into the SAME vector whenever `y == epsilon`, which is reachable
    from ordinary input here and was only reachable from a planted fixture
    under C_SVC. See svm/README.md's signed-zero section."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_rows_in)
    if i < n:
        var yi = yr.unsafe_load(i)
        y_train.unsafe_store(i, Float32(1.0))
        y_train.unsafe_store(i + n, Float32(-1.0))
        f.unsafe_store(i, epsilon_in - yi)
        f.unsafe_store(i + n, -epsilon_in - yi)


def update_f_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    offset_in: Int32,
    batch_in: Int32,
    delta_alpha: MutPointer[Float32, MutAnyOrigin],
    nnz_in: Int32,
    tile: MutPointer[Float32, MutAnyOrigin],
    fold_order: MutPointer[Int32, MutAnyOrigin],
):
    """`UpdateF(f + offset, batch_size, nz_da, nnz_da, kernel_data)`:
    `f_i += sum_j K[j, i] * da_j`, DEVIATION 634's fold. `tile` is
    `[nnz x batch]` row-major (`tile[j * batch + i]`)."""
    var batch = Int(batch_in)
    var nnz = Int(nnz_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < batch:
        var acc = Float32(0.0)
        for r in range(nnz):
            var j = Int(fold_order.unsafe_load(r))
            acc = ftz(
                identical_mul_add(
                    tile.unsafe_load(j * batch + i),
                    delta_alpha.unsafe_load(j),
                    acc,
                )
            )
        var p = Int(offset_in) + i
        f.unsafe_store(p, ftz(f.unsafe_load(p) + acc))


#: svc-tsne D4 (IDENTICAL, NVIDIA and AMD, DEFAULT OFF, lane svc-tsne
#: 2026-10-11): THE BLOCK SOLVE AS ONE BLOCK whenever the working set fits
#: the 1024-thread block every NVIDIA and AMD column launches. Structural
#: reason: at the default 256-thread width a 1024-element working set runs on
#: 4 blocks, and each inner iteration pays two grid exchanges (`_publish` /
#: `_await` flag spins through global memory) on top of the block trees; one
#: block of up to 1024 threads skips the exchange (`n_blocks == 1`), so every
#: selection is barrier-only (cuML's own `SmoBlockSolve<<<1, n_ws>>>` shape).
#: The cap is the hardware block limit, not a dataset size: any n_ws <= 1024
#: gets the smallest power-of-two block >= n_ws, larger sets keep the grid.
#: Bits none: the selections are over the total order (value, then the
#: smaller training index), so the winner, and every word, is the same at any
#: block width (the launch-invariance gate already passes 1024); the host
#: oracle is unchanged. Expected ~6.5 -> ~2.5 us per inner iteration: svc taxi
#: NV ~1202 -> ~750 ms.
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): svc istella 0.720 (NV 0.685, AMD 0.755),
#: taxi 0.663 (NV 0.629, AMD 0.697); same bits; runs v0127/a1709 vs A v0126/a1708.
# TOMBSTONE: MOJOLEARN_IDN_SVC_ONE_BLOCK_OFF (old path of the promoted default, EXP:2062) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at ed4cab202e.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SVC_ONE_BLOCK_OFF.patch; record in docs/TOMBSTONES.md.
comptime SMO_GRID_TPB_CAP = 1024


def _block_solve_threads_for(n_ws: Int, requested: Int) -> Int:
    """The block width of the grid solve: `requested` if given (the
    launch-invariance gate passes 1024, theirs, and the smallest power of
    two), raised to `SMO_GRID_TPB_MIN`; otherwise `SMO_GRID_TPB`, or the
    smallest power of two `>= n_ws` (at least `SMO_GRID_TPB_MIN`) when the
    working set fits one block. A SCHEDULING choice: the solve's reductions
    are selections over a total order."""
    if requested > 0:
        return requested if requested > SMO_GRID_TPB_MIN else SMO_GRID_TPB_MIN
    var b = SMO_GRID_TPB_MIN
    while b < n_ws and b < SMO_GRID_TPB_CAP:
        b *= 2
    return b


struct SmoGridScratch(Movable):
    """The grid solve's exchange: per-block partials (double-buffered by
    epoch parity) and the per-block epoch flags."""

    var xf: DeviceBuffer[DType.float32]
    var xi: DeviceBuffer[DType.int32]
    var flags: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext) raises:
        comptime cells = 2 * SMO_GRID_MAX_BLOCKS * SMO_GRID_SLOT
        self.xf = ctx.enqueue_create_buffer[DType.float32](cells)
        self.xi = ctx.enqueue_create_buffer[DType.int32](cells)
        self.flags = ctx.enqueue_create_buffer[DType.int32](SMO_GRID_MAX_BLOCKS)


@always_inline
def _launch_grid_solve[TPB: Int, NU: Bool](
    ctx: DeviceContext,
    blocks: Int,
    mut y: DeviceBuffer[DType.float32],
    n_train: Int,
    mut alpha: DeviceBuffer[DType.float32],
    n_ws: Int,
    mut delta_alpha: DeviceBuffer[DType.float32],
    mut f: DeviceBuffer[DType.float32],
    mut kernel_tile: DeviceBuffer[DType.float32],
    mut ws_idx: DeviceBuffer[DType.int32],
    mut C_vec: DeviceBuffer[DType.float32],
    eps: Float32,
    mut return_buff: DeviceBuffer[DType.float32],
    max_iter: Int,
    mut scratch: SmoGridScratch,
) raises:
    ctx.enqueue_function[smo_grid_reset_kernel](
        scratch.flags.unsafe_ptr(),
        grid_dim=1, block_dim=SMO_GRID_MAX_BLOCKS,  # 32 flags, a constant
    )
    ctx.enqueue_function[smo_grid_solve_kernel[TPB, NU]](
        y.unsafe_ptr(), Int32(n_train), alpha.unsafe_ptr(), Int32(n_ws),
        delta_alpha.unsafe_ptr(), f.unsafe_ptr(), kernel_tile.unsafe_ptr(),
        ws_idx.unsafe_ptr(), C_vec.unsafe_ptr(), eps,
        return_buff.unsafe_ptr(), Int32(max_iter),
        scratch.xf.unsafe_ptr(), scratch.xi.unsafe_ptr(),
        scratch.flags.unsafe_ptr(),
        grid_dim=blocks, block_dim=TPB,
    )


#: FAST on Apple: the working set is solved by one block whose folds are warp butterflies, of the smallest power of two
#: of threads that holds it, and of 512 threads by 2 or 4 rows once it is wider than that (`svm/impl/fast_block_solve.mojo`,
#: whose docstring has the measurements that made it the default on 2026-09-25 and the reason for 512). The grid solve
#: replaced it (d27b22d74b, 2d6be18c17) with no measurement on Apple; back as the default (lane w1141).
#: `-D MOJOLEARN_SVM_FAST_BLOCK_SOLVE_OFF` is the grid solve, the B arm of the A/B still owed (docs/apple-fast/EXPERIMENTS.md).
#: NVIDIA and AMD `fast` keep the grid: the warp folds were slower there (H100, block_argext_lane0: 1,700 ms against 783).
comptime SVM_FAST_BLOCK_SOLVE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and not is_defined[
    "MOJOLEARN_SVM_FAST_BLOCK_SOLVE_OFF"
]()


@always_inline
def _fast_block_solve_arm(
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut alpha: DeviceBuffer[DType.float32],
    n_ws: Int,
    mut delta_alpha: DeviceBuffer[DType.float32],
    mut f: DeviceBuffer[DType.float32],
    mut kernel_tile: DeviceBuffer[DType.float32],
    mut ws_idx: DeviceBuffer[DType.int32],
    mut C_vec: DeviceBuffer[DType.float32],
    eps: Float32,
    mut return_buff: DeviceBuffer[DType.float32],
    max_iter: Int,
) raises:
    """`fast_block_solve` with the same arguments, named only inside the fast branch (as `_fast_update_f_arm`)."""
    comptime if SVM_FAST_BLOCK_SOLVE:
        from svm.impl.fast_block_solve import fast_block_solve
        fast_block_solve(ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)


def launch_block_solve[NU: Bool](
    ctx: DeviceContext,
    threads: Int,
    mut y: DeviceBuffer[DType.float32],
    n_train: Int,
    mut alpha: DeviceBuffer[DType.float32],
    n_ws: Int,
    mut delta_alpha: DeviceBuffer[DType.float32],
    mut f: DeviceBuffer[DType.float32],
    mut kernel_tile: DeviceBuffer[DType.float32],
    mut ws_idx: DeviceBuffer[DType.int32],
    mut C_vec: DeviceBuffer[DType.float32],
    eps: Float32,
    mut return_buff: DeviceBuffer[DType.float32],
    max_iter: Int,
    mut scratch: SmoGridScratch,
) raises:
    """`SmoBlockSolve<math_t, SMO_WS_SIZE><<<1, n_ws, 0, stream>>>(...)` as
    a grid solve: `ceil(n_ws / threads)` blocks of `threads` (a power of two
    in 64..1024), one working-set element per thread. `NU`: a nu problem's
    pairs (`smo_grid_solve_kernel` NU)."""
    if n_ws < 1 or n_ws > SMO_GRID_WS_MAX:
        raise Error(
            "svm launch_block_solve: n_ws=" + String(n_ws) + " outside 1.."
            + String(SMO_GRID_WS_MAX)
        )
    comptime if SVM_FAST_BLOCK_SOLVE and not NU:
        # one compare a launch: every fit's own width; another width that a check asks for is the grid's
        if threads == _block_solve_threads_for(n_ws, 0):
            _fast_block_solve_arm(ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff,
                                  max_iter)
            return
    var blocks = (n_ws + threads - 1) // threads
    if threads == 64:
        _launch_grid_solve[64, NU](
            ctx, blocks, y, n_train, alpha, n_ws, delta_alpha, f, kernel_tile,
            ws_idx, C_vec, eps, return_buff, max_iter, scratch,
        )
    elif threads == 128:
        _launch_grid_solve[128, NU](
            ctx, blocks, y, n_train, alpha, n_ws, delta_alpha, f, kernel_tile,
            ws_idx, C_vec, eps, return_buff, max_iter, scratch,
        )
    elif threads == 256:
        _launch_grid_solve[256, NU](
            ctx, blocks, y, n_train, alpha, n_ws, delta_alpha, f, kernel_tile,
            ws_idx, C_vec, eps, return_buff, max_iter, scratch,
        )
    elif threads == 512:
        _launch_grid_solve[512, NU](
            ctx, blocks, y, n_train, alpha, n_ws, delta_alpha, f, kernel_tile,
            ws_idx, C_vec, eps, return_buff, max_iter, scratch,
        )
    elif threads == 1024:
        _launch_grid_solve[1024, NU](
            ctx, blocks, y, n_train, alpha, n_ws, delta_alpha, f, kernel_tile,
            ws_idx, C_vec, eps, return_buff, max_iter, scratch,
        )
    else:
        raise Error(
            "svm launch_block_solve: threads must be one of 64..1024 powers"
            " of two, got " + String(threads)
        )


struct SmoTrace(Movable):
    """What a check wants from a fit beyond the model: the working-set
    sequence and the per-outer-iteration hashes of `alpha` and `f` (the
    oracle records the same), and the stopping trajectory. Filled only
    when `record_iterations` is on, because each record DRAINS."""

    var ws_seq: List[List[Int32]]
    var alpha_hash_seq: List[UInt64]
    var f_hash_seq: List[UInt64]
    var diff_seq: List[Float32]
    var inner_iter_seq: List[Int]
    var nnz_seq: List[Int]

    def __init__(out self):
        self.ws_seq = List[List[Int32]]()
        self.alpha_hash_seq = List[UInt64]()
        self.f_hash_seq = List[UInt64]()
        self.diff_seq = List[Float32]()
        self.inner_iter_seq = List[Int]()
        self.nnz_seq = List[Int]()


def hash_f32_list(values: List[Float32]) -> UInt64:
    """FNV-1a64 over the raw bytes, the same function the card uses."""
    var tmp = values.copy()
    var p = tmp.unsafe_ptr().unsafe_bitcast[UInt8]()
    var h = fnv1a64_bytes(FNV_OFFSET, p, len(tmp) * 4)
    _ = tmp^
    return h


def tile_rows_f32_kernel(
    dst: MutPointer[Float32, MutAnyOrigin], src: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32, n_in: Int32,
):
    """dst[i] = src[i % n_rows] for i < n (the `InitPenalty` weighted arm:
    row i's bound at i and, under EPSILON_SVR, again at i + n_rows)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, src.unsafe_load(i % Int(n_rows_in)))


def fold_order_for_host(nz_idx: List[Int32]) -> List[Int32]:
    """DEVIATION 634's rank permutation: `order[r]` is the POSITION (in the
    nonzero list) of the r-th smallest training index. Indices are
    distinct within a working set, so the order is total."""
    var keys = List[UInt64]()
    for p in range(len(nz_idx)):
        keys.append(
            (UInt64(Int(nz_idx[p]) & 0xFFFFFFFF) << 32) | UInt64(p)
        )
    sort(keys)
    var order = List[Int32]()
    for r in range(len(keys)):
        order.append(Int32(Int(keys[r] & UInt64(0xFFFFFFFF))))
    return order^


struct SmoThere(Movable):
    """What a solve whose labels and bounds lie in device slots reads in
    place of host lists (lane w1090f), in buffers of the solver's context:
    `bounds`, one bound per row, and a nu problem's start (one value; none
    for the others)."""

    var bounds: DeviceBuffer[DType.float32]
    var start: List[NuStartThere]

    def __init__(out self, var bounds: DeviceBuffer[DType.float32]):
        self.bounds = bounds^
        self.start = List[NuStartThere]()


struct SmoSolver(Movable):
    """`SmoSolver<float>` for `C_SVC`. One instance per fit."""

    var C: Float32
    var tol: Float32
    var kp: KernelParams
    var cache_size: Float64
    var nochange_steps: Int
    var svmType: Int
    var n_rows: Int
    var n_cols: Int
    var n_ws: Int
    var n_train: Int

    var epsilon: Float32
    """The eps-insensitive tube's half width. Zero and unused for C_SVC,
    which `check_rung1_scope` enforces."""

    var alpha: DeviceBuffer[DType.float32]
    var f: DeviceBuffer[DType.float32]
    var y_train: DeviceBuffer[DType.float32]
    """THE SOLVER'S OWN LABEL VECTOR, LENGTH `n_train`, AND IT REPLACES
    UPSTREAM'S POINTER SWAP.

    `Initialize(math_t** y, ...)` takes y BY DOUBLE POINTER and, for SVR,
    overwrites the caller's pointer with `y_label.data()` before returning
    (`smosolver.cuh:317-318`, with their own comment "the target values are
    not needed anymore, they are incorporated in f"). Mojo has no shape for
    that: a `mut DeviceBuffer` parameter cannot be repointed at a field.

    So the solver keeps its own copy in BOTH problem types and every consumer
    below reads it rather than the caller's `y`. For C_SVC it is a bitwise
    copy of `y` over `n_rows`, which costs one n-element device copy per fit
    and changes no number; for EPSILON_SVR it is `[+1]*n_rows ++ [-1]*n_rows`,
    which is exactly what the reference's `y_label` holds at the same point. ONE
    code path, no branch at four call sites, and no way for one of those
    sites to be left reading the regression targets."""
    var C_vec: DeviceBuffer[DType.float32]
    var delta_alpha: DeviceBuffer[DType.float32]
    var return_buff: DeviceBuffer[DType.float32]
    var host_return_buff: HostBuffer[DType.float32]
    var nz_da: DeviceBuffer[DType.float32]
    var nz_da_idx: DeviceBuffer[DType.int32]
    var nz_flags: DeviceBuffer[DType.uint8]
    var fold_order: DeviceBuffer[DType.int32]
    var select: SelectScratch
    var nan_flag: DeviceBuffer[DType.int32]
    var host_nan_flag: HostBuffer[DType.int32]
    var grid: SmoGridScratch

    # Variables to track convergence of training
    var diff_prev: Float32
    var n_small_diff: Int
    var n_increased_diff: Int
    var n_outer_iter: Int
    var n_iter: Int
    var report_increased_diff: Bool

    # ours: knobs the gates turn, and the recorder
    var kernel_tile_byte_limit: Int
    var block_solve_threads: Int
    var record_iterations: Bool
    var scratch_pad: Int
    var scratch_poison: Float32
    var trace: SmoTrace
    # `InitPenalty`'s weighted arm: one bound per ROW (the caller's C * w,
    # rounded to float32 once on the host); empty = C at every index.
    var c_rows: List[Float32]
    var start: NuStart
    """A nu problem's start (svm/impl/nu_rule.mojo), set by its fit entry
    before `solve`; empty for the others, whose alpha starts at zero."""
    var there: List[SmoThere]
    """One value, set by its fit entry before `solve[.., True]`, for a fit
    whose labels and bounds lie in device slots (lane w1090f): `c_rows` and
    `start` in device buffers. Empty, and not read, for every other."""
    var plan: DevicePlan
    """The device plan the fit entry read once. `plan.single()` selects the
    one-device kernels; the kernel tiles shard over it (svm/multi_gpu.mojo)."""

    def __init__(
        out self,
        ctx: DeviceContext,
        plan: DevicePlan,
        param: SvmParameter,
        kp: KernelParams,
        n_rows: Int,
        n_cols: Int,
        kernel_tile_byte_limit: Int = 1 << 30,
        block_solve_threads: Int = 0,
        record_iterations: Bool = False,
        scratch_pad: Int = 0,
        scratch_poison: Float32 = 0.0,
        c_rows: List[Float32] = List[Float32](),
    ) raises:
        """`SmoSolver(handle, param, kernel_type, kernel)` plus
        `Initialize`'s `ResizeBuffers` (theirs defers it to `Solve`;
        buffers are fields here so they outlive every launch)."""
        self.C = Float32(param.C)
        self.tol = Float32(param.tol)
        self.kp = kp.copy()
        self.cache_size = param.cache_size
        self.nochange_steps = param.nochange_steps
        self.svmType = param.svmType
        self.epsilon = Float32(param.epsilon)
        self.n_rows = n_rows
        self.n_cols = n_cols
        # `n_train = (svmType == EPSILON_SVR) ? n_rows * 2 : n_rows`,
        # `smosolver.cuh:307`. The SVR dual carries alpha+ and alpha- as one
        # 2n vector; `WorkingSet` has derived its own `n_train` this way
        # since DEVIATION 515 and the arm had never been reachable.
        self.n_train = n_rows * 2 if svm_is_svr(param.svmType) else n_rows
        # `n_ws = min(1024, n_train)`, over the DOUBLED domain for SVR:
        # the reference's SetSize takes n_train, not n_rows.
        var ws = svm_ws_cap(self.n_train)
        if ws > self.n_train:
            ws = self.n_train
        self.n_ws = ws
        var nt = self.n_train
        if nt < 1:
            nt = 1
        self.alpha = ctx.enqueue_create_buffer[DType.float32](nt)
        self.f = ctx.enqueue_create_buffer[DType.float32](nt)
        self.y_train = ctx.enqueue_create_buffer[DType.float32](nt)
        self.C_vec = ctx.enqueue_create_buffer[DType.float32](nt)
        self.delta_alpha = ctx.enqueue_create_buffer[DType.float32](ws + scratch_pad)
        self.return_buff = ctx.enqueue_create_buffer[DType.float32](2)
        self.host_return_buff = ctx.enqueue_create_host_buffer[DType.float32](2)
        self.nz_da = ctx.enqueue_create_buffer[DType.float32](ws)
        self.nz_da_idx = ctx.enqueue_create_buffer[DType.int32](ws)
        self.nz_flags = ctx.enqueue_create_buffer[DType.uint8](ws)
        self.fold_order = ctx.enqueue_create_buffer[DType.int32](ws)
        self.select = SelectScratch(ctx, ws)
        self.nan_flag = ctx.enqueue_create_buffer[DType.int32](1)
        self.host_nan_flag = ctx.enqueue_create_host_buffer[DType.int32](1)
        self.grid = SmoGridScratch(ctx)
        self.diff_prev = Float32(0.0)
        self.n_small_diff = 0
        self.n_increased_diff = 0
        self.n_outer_iter = 0
        self.n_iter = 0
        self.report_increased_diff = True
        self.kernel_tile_byte_limit = kernel_tile_byte_limit
        self.block_solve_threads = block_solve_threads
        self.record_iterations = record_iterations
        self.scratch_pad = scratch_pad
        self.scratch_poison = scratch_poison
        self.trace = SmoTrace()
        check_c_rows(c_rows, n_rows)
        self.c_rows = c_rows.copy()
        self.start = NuStart()
        self.there = List[SmoThere]()
        self.plan = plan.copy()
        ctx.synchronize()

    def get_n_iter(self) -> Int:
        return self.n_iter

    def get_default_max_iter(self, n_train: Int, max_outer_iter: Int) -> Int:
        """`GetDefaultMaxIter`."""
        var m = max_outer_iter
        if m == -1:
            if n_train < 2147483647 // 100:
                m = n_train * 100
            else:
                m = 2147483647
            if m < 100000:
                m = 100000
        return m

    def check_stopping_condition(mut self, diff: Float32) raises -> Bool:
        """`CheckStoppingCondition` (`smosolver.h:260-307`)."""
        if (
            Float64(diff) > Float64(self.diff_prev) * 1.5
            and self.n_outer_iter > 0
        ):
            self.n_increased_diff += 1
        if (
            self.report_increased_diff
            and self.n_outer_iter > 100
            and Float64(self.n_increased_diff) > Float64(self.n_outer_iter) * 0.1
        ):
            # CUML_LOG_DEBUG("Solver is not converging monotonically...")
            self.report_increased_diff = False
        var keep_going = True
        var d = abs(diff - self.diff_prev)
        if Float64(d) < 0.001 * Float64(self.tol):
            self.n_small_diff += 1
        else:
            self.diff_prev = diff
            self.n_small_diff = 0
        if self.n_small_diff > self.nochange_steps:
            # CUML_LOG_ERROR("SMO error: Stopping due to unchanged diff over
            # %d consecutive steps", nochange_steps)
            keep_going = False
        if diff < self.tol:
            keep_going = False
        if isnan(diff):
            raise Error(SVM_NAN_FIT_REFUSAL)
        return keep_going

    def _alpha_there(mut self, ctx: DeviceContext) raises:
        """`initialize`'s start of a nu problem from device buffers."""
        var nt = self.n_train
        var da = self.there[0].start[0].alpha.copy()  # (a handle copy)
        ctx.enqueue_function[tile_rows_f32_kernel](
            self.alpha.unsafe_ptr(), da.unsafe_ptr(), Int32(self.n_rows), Int32(nt),
            grid_dim=_grid(nt), block_dim=SEL_TPB,
        )
        ctx.synchronize()
        _ = da^

    def _bounds_there(mut self, ctx: DeviceContext) raises:
        """`InitPenalty`'s weighted arm from a device buffer."""
        var nt = self.n_train
        var dc = self.there[0].bounds.copy()  # (a handle copy)
        ctx.enqueue_function[tile_rows_f32_kernel](
            self.C_vec.unsafe_ptr(), dc.unsafe_ptr(), Int32(self.n_rows), Int32(nt),
            grid_dim=_grid(nt), block_dim=SEL_TPB,
        )
        ctx.synchronize()
        _ = dc^

    def initialize[NU: Bool, SLOTS: Bool = False](
        mut self,
        ctx: DeviceContext,
        mut y: DeviceBuffer[DType.float32],
    ) raises:
        """`Initialize(&y, sample_weight, n_rows, n_cols)`: zero alpha,
        `InitPenalty` (C everywhere over n_train), then the problem's own
        gradient init.

        Both arms leave `self.y_train` holding the labels the REST OF THE
        SOLVER reads; see the field's own docstring for why that replaces
        the reference's `*y = y_label.data()` pointer swap."""
        var nt = self.n_train
        comptime if NU and SLOTS:
            self._alpha_there(ctx)
        elif NU:
            # lane w732: libsvm's start, one word per row, tiled over both
            # halves of NU_SVR
            if len(self.start.alpha) != self.n_rows:
                raise Error("svm: a nu problem starts from one word per row, got " + String(len(self.start.alpha)))
            var da = upload_f32(ctx, self.start.alpha)
            ctx.enqueue_function[tile_rows_f32_kernel](
                self.alpha.unsafe_ptr(), da.unsafe_ptr(), Int32(self.n_rows), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
            ctx.synchronize()
            _ = da^
        else:
            ctx.enqueue_function[fill_f32_kernel](
                self.alpha.unsafe_ptr(), Float32(0.0), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
        if len(self.c_rows) == 0:
            ctx.enqueue_function[fill_f32_kernel](
                self.C_vec.unsafe_ptr(), self.C, Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
        else:
            # `InitPenalty` weighted arm: `C_vec[i] = C * sample_weight[i]`,
            # the product formed once on the host (the caller's bounds), row
            # i's bound at i and, under EPSILON_SVR, again at i + n_rows.
            # (lane cpu3-core) the n_rows bounds go up once and a kernel
            # tiles them over n_train, no host loop over the rows
            var dc = ctx.enqueue_create_buffer[DType.float32](self.n_rows)
            ctx.enqueue_copy(dst_buf=dc, src_ptr=self.c_rows.unsafe_ptr())
            ctx.enqueue_function[tile_rows_f32_kernel](
                self.C_vec.unsafe_ptr(), dc.unsafe_ptr(), Int32(self.n_rows), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
            ctx.synchronize()
            _ = dc^
        comptime if SLOTS:
            self._bounds_there(ctx)  # (over the fill above: `c_rows` is empty then)
        if self.svmType == C_SVC:
            ctx.enqueue_function[svc_init_kernel](
                self.f.unsafe_ptr(), y.unsafe_ptr(), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
            # The labels ARE the caller's y here, copied so that every
            # consumer below has one thing to read.
            ctx.enqueue_copy(dst_buf=self.y_train, src_buf=y)
        elif self.svmType == NU_SVC:
            # `solve_nu_svc` has no linear term: the gradient is the start's
            # kernel fold, added by `_nu_start_gradient`
            ctx.enqueue_function[fill_f32_kernel](
                self.f.unsafe_ptr(), Float32(0.0), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
            ctx.enqueue_copy(dst_buf=self.y_train, src_buf=y)
        elif svm_is_svr(self.svmType):
            # NU_SVR's linear term is EPSILON_SVR's at epsilon = 0
            ctx.enqueue_function[svr_init_kernel](
                self.f.unsafe_ptr(),
                self.y_train.unsafe_ptr(),
                y.unsafe_ptr(),
                self.epsilon,
                Int32(self.n_rows),
                grid_dim=_grid(self.n_rows), block_dim=SEL_TPB,
            )
        else:
            # The reference's own sentence (`smosolver.cuh:321`); `check_rung1_scope`
            # admits no other type.
            raise Error(
                "SMO initialization not implemented SvmType="
                + String(self.svmType)
            )
        ctx.synchronize()

    def solve[NU: Bool, SLOTS: Bool = False](
        mut self,
        ctx: DeviceContext,
        mut x: DeviceBuffer[DType.float32],
        mut y: DeviceBuffer[DType.float32],
        mut model: SvmModel,
        mut card: IdentityTrace,
        max_iter: Int = -1,
        max_outer_iter_in: Int = -1,
        max_inner_iter: Int = SMO_MAX_INNER_ITER,
    ) raises:
        """`Solve(matrix, n_rows, n_cols, y, sample_weight, &dual_coefs,
        &n_support, &support_matrix, &idx, &b, max_iter, max_outer_iter,
        max_inner_iter)` (reference: `smosolver.cuh:99-221`). `card` is
        the stage recorder (DISABLED is a no-op). `NU`: NU_SVC and NU_SVR
        (svm/impl/nu_rule.mojo), chosen once by the fit entry; every nu arm
        is compiled out of the C_SVC and EPSILON_SVR solve. `SLOTS`: the
        bounds, and a nu problem's start, are read from `there`; compiled
        out of every other solve."""
        if svm_is_nu(self.svmType) != NU:
            raise Error("svm: svmType=" + String(self.svmType) + " solved with the other kind's arms")
        var n_rows = self.n_rows
        var n_cols = self.n_cols
        # SVR IS GATED AS OF 2026-08-31 AND THE REFUSAL THAT STOOD HERE IS
        # GONE. It read "EPSILON_SVR is fully implemented and REFUSES because it is
        # UNGATED", and that was the honest state for exactly as long as it
        # took to write the gates. What removed it, in `svm/checks/`:
        #
        #   * an eps-insensitive dual W, a KKT gap and an eps-tube bound
        #     DERIVED FROM THE FORMULATION rather than from this solver, so a
        #     shared misreading of SvrInit's signs cannot pass them. The
        #     independence is measured, not asserted: the gradient recomputed
        #     from alpha alone matches this solver's `f` to 1.5e-07.
        #   * six regression fixtures, including one at n=1030 so the 2n
        #     working set exceeds SMO_WS_SIZE and the FIFO and the sort run,
        #     one with every row duplicated, and one at epsilon=0 that plants
        #     both signed zeros in `f` FROM ORDINARY INPUT.
        #   * sabotage reach reported per fixture, with the arms that are
        #     INERT on regression data named as inert rather than counted as
        #     passes.
        #
        # 24 of 24 gates green. `svm/svc_main.mojo -- svr-oracle` is the
        # command; the device arm is beside it.
        var ws = WorkingSet(ctx, n_rows, SVM_WS_MAX, self.svmType)
        self.n_ws = ws.get_size()
        self.initialize[NU, SLOTS](ctx, y)
        var cache = KernelCache(
            ctx, self.plan, x, n_rows, n_cols, self.n_ws, self.kp, self.cache_size,
            self.kernel_tile_byte_limit, self.scratch_pad,
            self.scratch_poison, self.svmType,
        )
        var n_ws = self.n_ws
        var threads = _block_solve_threads_for(n_ws, self.block_solve_threads)

        # Init counters
        var max_outer_iter = self.get_default_max_iter(self.n_train, max_outer_iter_in)
        self.n_outer_iter = 0
        self.n_iter = 0
        self.diff_prev = Float32(0.0)
        self.n_small_diff = 0
        self.n_increased_diff = 0
        self.report_increased_diff = True
        var keep_going = True

        # MOJOLEARN_STAGE_TIMES=1: the outer loop's phases as a wall table
        # (ensemble/instruments.mojo, DEVIATION 402); a staged run drains per
        # phase and is not a timing. Zero cost when unset.
        var st = StageTimes()
        var t_fit = st.start()
        # SVM_IDN_FUSED_UPDATE_F serves one device; the multi-device kernel
        # rows (svm/multi_gpu.mojo::kernel_matrix_dispatch) keep the tile
        # path. `plan.single()` is the old `setting == "" or setting == "1"`
        # test on the same MOJOLEARN_SVM_DEVICE_COUNT setting: same truth table.
        var one_device = self.plan.single()
        comptime if NU and SLOTS:
            var held_rows = self.there[0].start[0].rows.copy()  # (handle copies)
            var held_words = self.there[0].start[0].delta.copy()
            var held_total = self.there[0].start[0].total
            self._nu_start_tiles(ctx, x, cache, one_device, st, held_rows, held_words, held_total)
        elif NU:
            self._nu_start_gradient(ctx, x, cache, one_device, st)
        card.record_device[DType.float32](ctx, "svm.init.f", self.f, self.n_train)

        self.host_nan_flag.unsafe_ptr().unsafe_store(0, Int32(0))
        comptime if SVM_IDN_NAN_SCAN_ONE:
            ctx.enqueue_function[set_i32_kernel](
                self.nan_flag.unsafe_ptr(), Int32(0), grid_dim=1, block_dim=1,
            )
        while keep_going:
            var t0 = st.start()
            ctx.enqueue_function[fill_f32_kernel](
                self.delta_alpha.unsafe_ptr(), Float32(0.0), Int32(n_ws),
                grid_dim=_grid(n_ws), block_dim=SEL_TPB,
            )
            ws.select_ws[NU](
                ctx, self.f, self.alpha, self.y_train, self.C_vec
            )
            st.stop(ctx, "smo.select_ws", t0)
            t0 = st.start()
            cache.init_working_set(ctx, ws.idx)
            cache.get_square_tile_without_caching(ctx, x)
            st.stop(ctx, "smo.square_tile", t0)
            t0 = st.start()

            var max_iter_this_block = max_inner_iter
            if max_iter != -1:
                var rem = max_iter - self.n_iter
                if rem < max_iter_this_block:
                    max_iter_this_block = rem
            # `cache.getKernelIndices(true)`, `smosolver.cuh:157`: the
            # block solve addresses `alpha` and `f` over `n_train`, so it
            # needs the UNPROJECTED index. `GetNonzeroDeltaAlpha` below
            # takes `getKernelIndices(false)`, the projected one, because
            # what it feeds is a gather of rows of X. For C_SVC the two
            # buffers hold the same values.
            launch_block_solve[NU](
                ctx, threads, self.y_train, self.n_train, self.alpha, n_ws,
                self.delta_alpha, self.f, cache.kernel_tile,
                cache.ws_idx_mod_svr,
                self.C_vec, self.tol, self.return_buff, max_iter_this_block,
                self.grid,
            )
            # raft::update_host(host_return_buff, return_buff, 2)
            ctx.enqueue_copy(
                dst_ptr=self.host_return_buff.unsafe_ptr(), src_buf=self.return_buff
            )
            st.stop(ctx, "smo.block_solve", t0)
            t0 = st.start()

            # GetNonzeroDeltaAlpha
            ctx.enqueue_function[flag_nonzero_f32_kernel](
                self.nz_flags.unsafe_ptr(), self.delta_alpha.unsafe_ptr(),
                Int32(n_ws), grid_dim=_grid(n_ws), block_dim=SEL_TPB,
            )
            var nnz_da = self.select.select_i32(
                ctx, cache.ws_idx_mod, self.nz_flags, self.nz_da_idx, n_ws
            )
            self.select.scatter_f32_rescan_free(
                ctx, self.delta_alpha, self.nz_flags, self.nz_da, n_ws
            )
            st.stop(ctx, "smo.nonzero_select", t0)
            # The following should be performed only for elements with
            # nonzero delta_alpha
            if nnz_da > 0:
                self._add_delta(ctx, x, cache, nnz_da, one_device, st)
            t0 = st.start()
            # DEVIATION 637: the NaN scan of alpha and f, read back with diff.
            comptime if SVM_IDN_NAN_SCAN_ONE:
                # one launch: the flag was cleared before the loop and a set
                # flag raises, so it never needs clearing again
                ctx.enqueue_function[flag_nan2_f32_kernel](
                    self.nan_flag.unsafe_ptr(), self.alpha.unsafe_ptr(),
                    self.f.unsafe_ptr(), Int32(self.n_train),
                    grid_dim=_grid(self.n_train), block_dim=SEL_TPB,
                )
            else:
                ctx.enqueue_function[set_i32_kernel](
                    self.nan_flag.unsafe_ptr(), Int32(0), grid_dim=1, block_dim=1,
                )
                ctx.enqueue_function[flag_nan_f32_kernel](
                    self.nan_flag.unsafe_ptr(), self.alpha.unsafe_ptr(), Int32(self.n_train),
                    grid_dim=_grid(self.n_train), block_dim=SEL_TPB,
                )
                ctx.enqueue_function[flag_nan_f32_kernel](
                    self.nan_flag.unsafe_ptr(), self.f.unsafe_ptr(), Int32(self.n_train),
                    grid_dim=_grid(self.n_train), block_dim=SEL_TPB,
                )
            ctx.enqueue_copy(
                dst_ptr=self.host_nan_flag.unsafe_ptr(), src_buf=self.nan_flag
            )
            # No drain of its own: the flag lands with the next iteration's
            # drain (read below one iteration late) and the loop's exit
            # drains and checks the last one.
            st.stop(ctx, "smo.nan_scan_readback", t0)

            var diff = self.host_return_buff.unsafe_ptr().unsafe_load(0)
            var inner = Int(self.host_return_buff.unsafe_ptr().unsafe_load(1))
            keep_going = self.check_stopping_condition(diff)
            if self.host_nan_flag.unsafe_ptr().unsafe_load(0) != Int32(0):
                # NaN in alpha or f after this outer iteration, before its record.
                raise Error(SVM_NAN_FIT_REFUSAL)
            self.n_iter += inner
            self.n_outer_iter += 1
            if (max_iter != -1 and self.n_iter >= max_iter) or (
                self.n_outer_iter >= max_outer_iter
            ):
                keep_going = False

            if card.enabled:  # (the five names of an iteration are built for a card that is kept)
                var tag = "svm.iter" + _pad3(self.n_outer_iter - 1)
                card.record_device[DType.int32](ctx, tag + ".ws_idx", cache.ws_idx_mod, n_ws)
                card.record_scalar_f32(tag + ".diff", diff)
                card.record_device[DType.float32](ctx, tag + ".alpha", self.alpha, self.n_train)
                card.record_device[DType.float32](ctx, tag + ".f", self.f, self.n_train)
            if self.record_iterations:
                # The oracle's `ws.idx` lives in the UNPROJECTED n_train
                # space (2n for EPSILON_SVR), so the trace compares the raw
                # indices; `ws_idx_mod` is the projection into [0, n_rows)
                # that addresses rows of X. For C_SVC the two are equal.
                # Recording the projected one here was why
                # `check_svr_device_matches_oracle` reported "ws sequence
                # differs at outer iteration 0" on every SVR fixture while
                # b, the dual coefficients and every other stage agreed.
                self.trace.ws_seq.append(read_i32(ctx, cache.ws_idx_mod_svr, n_ws))
                self.trace.alpha_hash_seq.append(
                    hash_f32_list(read_f32(ctx, self.alpha, self.n_train))
                )
                self.trace.f_hash_seq.append(
                    hash_f32_list(read_f32(ctx, self.f, self.n_train))
                )
                self.trace.diff_seq.append(diff)
                self.trace.inner_iter_seq.append(inner)
                self.trace.nnz_seq.append(nnz_da)

        ctx.synchronize()
        if self.host_nan_flag.unsafe_ptr().unsafe_load(0) != Int32(0):
            # NaN in alpha or f after the last outer iteration.
            raise Error(SVM_NAN_FIT_REFUSAL)
        # CUML_LOG_DEBUG("SMO solver finished after %d outer iterations...")
        var t_res = st.start()
        var res = Results(ctx, n_rows, n_cols, self.svmType)
        res.get[NU](
            ctx, x, self.y_train, self.C_vec, self.alpha, self.f, model
        )
        st.stop(ctx, "smo.results", t_res)
        st.stop_host("fit_total", t_fit)
        if st.enabled:
            print("smo outer iterations: " + String(self.n_outer_iter) + ", inner: " + String(self.n_iter))
        st.report()
        model.n_iter = self.n_iter
        if isnan(model.b):
            # DEVIATION 637: `-(b_up + b_low)/2` with b_up = +inf, b_low = -inf
            raise Error(SVM_NAN_FIT_REFUSAL)
        card.record_scalar_f32("svm.b", model.b)
        card.record_list_f32("svm.dual_coefs", model.dual_coefs)
        card.record_list_i32("svm.support_idx", model.support_idx)
        card.record_scalar_f32("svm.n_iter", Float32(self.n_iter))
        card.record_scalar_f32("svm.n_outer_iter", Float32(self.n_outer_iter))
        # ReleaseBuffers: fields, freed with the solver.
        _ = ws^
        _ = cache^
        _ = res^

    @always_inline
    def _add_delta(
        mut self,
        ctx: DeviceContext,
        mut x: DeviceBuffer[DType.float32],
        mut cache: KernelCache,
        nnz_da: Int,
        one_device: Bool,
        mut st: StageTimes,
    ) raises:
        """`f += K[:, nz_da_idx] nz_da` over the `nnz_da >= 1` signed words in
        `nz_da` and their rows in `nz_da_idx`: an outer iteration's gradient
        update, and NU_SVC's start (`_nu_start_gradient`)."""
        var n_rows = self.n_rows
        var svr = cache.svr
        var t0 = st.start()
        # DEVIATION 634: the fold order, ranked on the device.
        ctx.enqueue_function[fold_order_rank_kernel](
            self.nz_da_idx.unsafe_ptr(), Int32(nnz_da),
            self.fold_order.unsafe_ptr(),
            grid_dim=_grid(nnz_da), block_dim=SEL_TPB,
        )
        st.stop(ctx, "smo.fold_order", t0)
        var bd = cache.init_full_tile_batching(ctx, x, self.nz_da_idx, nnz_da)
        t0 = st.start()
        var fused_f = False
        comptime if SVM_FUSED_UPDATE_F:
            if one_device and (cache.kp.kernel == KERNEL_RBF or cache.kp.kernel == KERNEL_LINEAR):
                fused_f = _fast_update_f_arm(
                    ctx, self.f, x, cache.matrix_l2, cache.x_ws_dense,
                    cache.matrix_l2_ws, self.nz_da, nnz_da, n_rows,
                    self.n_cols, Float32(cache.kp.gamma),
                    cache.kp.kernel == KERNEL_RBF, svr,
                )
                if fused_f:
                    cache.cache_state = CACHE_READY
        comptime if SVM_IDN_FUSED_UPDATE_F:
            if one_device and (
                cache.kp.kernel == KERNEL_RBF or cache.kp.kernel == KERNEL_LINEAR
            ):
                fused_f = idn_update_f(
                    ctx, self.f, x, cache.matrix_l2, cache.x_ws_dense,
                    cache.matrix_l2_ws, self.nz_da, self.fold_order,
                    nnz_da, n_rows, self.n_cols, Float32(cache.kp.gamma),
                    cache.kp.kernel == KERNEL_RBF, svr,
                )
                if fused_f:
                    cache.cache_state = CACHE_READY
        while not fused_f and cache.get_next_batch_kernel(ctx, x, bd):
            st.stop(ctx, "smo.full_tile_kernel", t0)
            t0 = st.start()
            self.update_f(
                ctx, bd.offset, bd.batch_size, nnz_da, cache.kernel_tile
            )
            # THE SECOND GEMV, `smosolver.cuh:261-278`. SVR doubled
            # the training vectors and the two halves share one
            # kernel tile and one delta_alpha; only the destination
            # moves, by `n_rows`. Upstream's own comment: "SVR has
            # doubled the number of training vectors and we need to
            # update alpha for both batches individually."
            if svr:
                self.update_f(
                    ctx,
                    bd.offset + n_rows,
                    bd.batch_size,
                    nnz_da,
                    cache.kernel_tile,
                )
            st.stop(ctx, "smo.update_f", t0)
            t0 = st.start()
        st.stop(ctx, "smo.full_tile_kernel", t0)

    def _nu_start_gradient(
        mut self,
        ctx: DeviceContext,
        mut x: DeviceBuffer[DType.float32],
        mut cache: KernelCache,
        one_device: Bool,
        mut st: StageTimes,
    ) raises:
        """NU_SVC's gradient at its start, K (y * alpha) (`solve_nu_svc`: a
        zero linear term), added to the zeroed `f` in tiles of `n_ws` nonzero
        words, ascending by row: the outer iteration's own update. NU_SVR's
        halves cancel and its list is empty. The two lists go up once, whole;
        a tile is a device-to-device copy of its slice."""
        var total = len(self.start.rows)
        if total == 0:
            return
        var rows = upload_i32(ctx, self.start.rows)
        var words = upload_f32(ctx, self.start.delta)
        self._nu_start_tiles(ctx, x, cache, one_device, st, rows, words, total)
        _ = rows^
        _ = words^

    def _nu_start_tiles(
        mut self,
        ctx: DeviceContext,
        mut x: DeviceBuffer[DType.float32],
        mut cache: KernelCache,
        one_device: Bool,
        mut st: StageTimes,
        mut rows: DeviceBuffer[DType.int32],
        mut words: DeviceBuffer[DType.float32],
        total: Int,
    ) raises:
        """`_nu_start_gradient`'s tiles over the `total` nonzero words and
        their rows on the device; waits, so the caller may drop both."""
        var at = 0
        while at < total:  # driver-loop: over the start's tiles of n_ws nonzero words
            var count = min(self.n_ws, total - at)
            var tile_rows = rows.create_sub_buffer[DType.int32](at, count)
            var tile_words = words.create_sub_buffer[DType.float32](at, count)
            var to_rows = self.nz_da_idx.create_sub_buffer[DType.int32](0, count)
            var to_words = self.nz_da.create_sub_buffer[DType.float32](0, count)
            ctx.enqueue_copy(dst_buf=to_rows, src_buf=tile_rows)
            ctx.enqueue_copy(dst_buf=to_words, src_buf=tile_words)
            cache.cache_state = CACHE_WS_INITIALIZED  # the start stands where a working set would
            self._add_delta(ctx, x, cache, count, one_device, st)
            at += count
        ctx.synchronize()  # `rows` and `words` are read by the copies above until this drain

    def update_f(
        mut self,
        ctx: DeviceContext,
        offset: Int,
        batch_size: Int,
        nnz: Int,
        mut tile: DeviceBuffer[DType.float32],
    ) raises:
        """`UpdateF(f + offset, batch_size, nz_da, nnz_da, cacheTile)`."""
        ctx.enqueue_function[update_f_kernel](
            self.f.unsafe_ptr(), Int32(offset), Int32(batch_size),
            self.nz_da.unsafe_ptr(), Int32(nnz), tile.unsafe_ptr(),
            self.fold_order.unsafe_ptr(),
            grid_dim=_grid(batch_size), block_dim=SEL_TPB,
        )


def _pad3(i: Int) -> String:
    if i < 10:
        return "00" + String(i)
    if i < 100:
        return "0" + String(i)
    return String(i)
