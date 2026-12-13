# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MATRIX-UNITS ROUTE OF `fast` ON NVIDIA AND AMD: NEURAL FP32 PRODUCTS ON THE MATRIX UNIT
(lane fx-fast-matrix-units, 2026-11-19; the default of `fast` since 2026-11-20, lane fx-verdicts6).

DEFAULT ON in every `fast` build (`FAST_BUILD`: the fast-rows set and the shipped legacy set) on the NVIDIA and AMD columns; the old route (every
product on the exact FP32 kernels, `-D MOJOLEARN_GEMM_FAST_MATRIX_UNITS_OFF`) was deleted 2026-11-25 (lane
fable-followups, A/B job nvc1-0005: median 1.00 over 13 cells, not a winner; TOMBSTONE in checks/mode_policy.mojo).

PROMOTED on A/B abf2 (2026-11-20, NVIDIA L40S host 79f003b8e8ae, base wheel e41b5148b24d, base and arm back to
back in one job nvc1-0001, R2 tag nvc-ab-20261120T224801Z-458a59, one run per arm, full datasets; arm
`fast-matrix-units-tf32-all`, then `-D MOJOLEARN_GEMM_FAST_MATRIX_UNITS=3`): 12 of 13 cells faster, 1 flat, 0
slower, median arm / base 0.93. MLP fit 0.96-0.97 (mlp-clf and mlp-reg on istella and taxi), MLP infer
0.85-0.95, gemm 0.93, lm-forward 0.90, lm-train-step 0.82, transformer-forward 0.91, transformer-decode 1.00.
Quality equal: mlp-clf accuracy 0.76790 vs 0.76795 and 0.94345 vs 0.94326; mlp-reg r2 0.5224 vs 0.5206 and
0.93011 vs 0.93015; gemm max_rel_err_vs_fp64 2.8e-4 (base 2.4e-7, expected of TF32 operands). `fast` promises no
bits; `identical` is not touched (the route is not compiled under the contract). Limits: NVIDIA only (AGENTS.md
part 8), one run per arm; AMD takes the same source untimed; the size rule's constants are reasoned.

# TOMBSTONE: MOJOLEARN_GEMM_FAST_MATRIX_UNITS (the tiers of the opt-in define: kind 1 = tf32 for the callers that
#   left the vendor route open only, 10 faster / 3 flat, median 0.96, dominated by kind 3 on every cell; kind 2 a
#   compile error; kind 3 = every neural-dispatch caller, the default now) deleted 2026-11-20 by
#   lane/fx-verdicts6; code recoverable at 06d1e8ff34.
# Restore: git apply experiments/removed/MOJOLEARN_GEMM_FAST_MATRIX_UNITS.tiers.patch

THE KERNEL. The vendor entry `linalg.matmul` (MAX stdlib): on NVIDIA TF32 operands, FP32 accumulation. This is
the only floating tensor-core product the tree can reach today: it is the kernel `_fast_vendor_gemm`
(gemm/checks/gemm_identical.mojo) calls in the old non-identical builds, and its precision class is recorded in
checks/kernel_matrix.mojo::column_vendor_fp32_matmul_is_tf32. Every caller of the neural dispatch takes it,
including the callers that closed the old unbounded vendor route (`allow_vendor=False`: the Llama stage
projections, the CNN linear products, the MoE grouped products): the measured arm routed them and their rows
(lm-forward, lm-train-step, transformer-forward) are where it gained most.

WHERE IT IS COMPILED, AND ON WHICH VENDOR. In every `fast` build (`FAST_BUILD`, checks/mode_policy.mojo): the
fast-rows set (`-D MOJOLEARN_MODE_FAST_ROWS`: the identical kernels with the contract off) and, since lane
fast-2-neural (2026-12-02), the shipped legacy `fast` set (no numeric define; packaging/linux/build_sets.sh), which
until then never took the measured route. In a legacy fast set the route is tested first and a product under the
size rule keeps that set's own vendor arm (`_fast_vendor_gemm`). In a build that promises identical bits the row
is False and nothing here is compiled into a launch (checks/mode_policy.mojo). The route is vendor-neutral source, one call of MAX
`linalg.matmul`, and is taken on NVIDIA (TF32 operands, the bound below) and on AMD (fp32 MFMA 16x16x4: operands
stay full fp32, so what is relaxed there is the vendor's fold order and K grouping; the bound below holds with
room). On Apple the products already have their matrix-unit route (gemm/afn_apple_fast.mojo), so the route is off
there and the policy row points at that route; the host column has no matrix unit and stays exact.

WHAT IS RELAXED. A routed product rounds each OPERAND to TF32 (a sign, 8 exponent bits, 10 explicit mantissa
bits; 11 significant bits) inside the matrix unit and accumulates in FP32. Per operand the relative error is at
most 2^-11 by round to nearest; the unit's own rounding of operands is not documented as nearest, so the checks
take the truncation bound 2^-10. For one cell c = sum_k a_k b_k:

    |c_tf32 - c_fp32|  <=  (2 * 2^-10 + 2^-20) * sum_k |a_k b_k|  +  the FP32 accumulation difference
                       ~=  1.95e-3 * sum_k |a_k b_k|

The bound is relative to the ABSOLUTE sum, not to c: where the terms cancel, the relative error of c is that
bound times the condition number sum|a b| / |sum a b|. With independent operand errors the typical error is
about 2^-11 sqrt(2 / 3) sqrt(sum (a_k b_k)^2), which for K terms of similar size is 4e-4 / sqrt(K) of the
absolute sum: 1.4e-5 at K = 768, 6e-6 at K = 4096. The mean of the errors is not zero when the unit truncates,
which is why a long product is checked against the bound and not against the typical value.
`matrix_units_cell_bound` is this bound as code; the native check (checks/native_tests/gemm_matrix_units.mojo)
holds every routed cell to it.

WHAT STAYS FP32, and why. (Since 2026-12-08 this list holds only under -D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF: by
default every fp32 product of a `fast` build on NVIDIA and AMD, classical callers included, is MAX's; see
GEMM_FAST_MAX_MATMUL below.)
  - Every product under the size rule below: it cannot gain.
  - The small products of the workspace-less entry `gemm/neural_dispatch.mojo::identical_gemm`: the bias
    column sums and the embedding gradient (a one-hot product: a gather, exact in FP32) have an edge under
    the rule. Its large products (the Mamba projections) are routed.
  - The bias gradient (a 1 x n x m or m x 1 x n column sum against ones): M or N is 1, under the rule; it is a
    small fan-in sum whose terms do not cancel in pairs, so operand rounding would bias it.
  - Everything that is not a GEMM of the neural dispatch: the loss and its gradient, softmax, the
    normalisations (their divisions amplify an operand error by 1 / variance), the optimizer update and the
    moments (the update is a small difference accumulated over thousands of steps: a 1e-3 relative error per
    step there is a different learning rate), gradient clipping norms, the store epilogues (bias, activation).
  - The classical callers (PCA, OLS, Gram, GP): they import gemm/checks/gemm_identical.mojo directly and are not
    this arm.
  - OP_TN whose transpose does not fit the caller's workspace (`matrix_units_workspace_floats`):
    `linalg.matmul` has no transpose_a, so A is transposed into scratch first.

THE SIZE RULE (`matrix_units_takes`): sizes and the hardware unit only, no data shape.
  1. K >= 32. The TF32 instruction (`mma.sync m16n8k8`) folds 8 terms of k; under four instructions of k the
     cell's chain is at most 31 scalar multiply-adds, the scalar kernel is not bound by its chain there, and the
     unit's operand staging is not amortized.
  2. M >= 64 and N >= 64. One instruction writes a 16 x 8 fragment for one warp; with either edge under 64 a
     block of four warps is mostly cells past the matrix. This also keeps every vector product (the bias
     sums, a matrix-vector head) on FP32.
  3. M N K >= 2^27 multiply-adds. The identical scalar kernel runs 19.5 to 25 TFLOP/s on the L40S (about 1e13
     multiply-adds a second), so 2^27 of them are about 13 microseconds of arithmetic, the order of one launch.
     Under that the call is bound by its launch and a faster unit cannot show, so it keeps its bits' worth of
     precision.
  The constants are reasoned, not measured (docs/apple-fast/EXPERIMENTS.md row).

COST PER CALL on the route: three integer compares and one multiply chain in `matrix_units_takes`; no lookup,
allocation, lock or wait. The route is one compile-time constant (`GEMM_FAST_MATRIX_UNITS`), resolved once in
checks/mode_policy.mojo; where it is False nothing here is compiled into a launch.
"""
from std.sys.compile import is_defined
from layout import TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from linalg.gemv import gemv_gpu
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.mode_policy import ROUTE_GEMM_MATRIX_UNITS
from core.column_stats import CUDA_MAX_GRID_YZ, TRANSPOSE_TILE, transpose_kernel
from gemm.contract import OP_NN, OP_NT, OP_TN

#: The route: matrix-unit products for the large neural FP32 GEMMs of a `fast` build on NVIDIA and AMD. One
#: compile-time constant, the row's route in checks/mode_policy.mojo (default on there since A/B abf2, the numbers
#: in the module docstring; the `_OFF` define of the old exact route is deleted, TOMBSTONE in checks/mode_policy.mojo).
#: True in every `fast` build (fast-rows and the shipped legacy set) on NVIDIA and AMD; False under the
#: contract, on Apple and on the host.
comptime GEMM_FAST_MATRIX_UNITS = ROUTE_GEMM_MATRIX_UNITS

# MAX'S MATMUL FOR EVERY FP32 PRODUCT OF `fast` (lane max-kernels-ab). DEFAULT ON in every `fast` build on NVIDIA
# and AMD by ANDREW'S DECISION OF 2026-12-08 ("why wait for ab if we strongly suspect it is faster? just turn on
# ... ours is slower and for fast mode bitwise identity is not needed"), WITHOUT an end-to-end A/B.
# `-D MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF` restores our kernels (the size rule below for the neural callers, the
# pinned plans for the classical ones). Evidence at the decision: kernel screening on the NVIDIA L40S
# (~/mojolearn-evidence/abtest-max-matmul/RESULT.md, Mojo 1.2.0, sm_89): MAX 1.4x to 5.4x faster than
# `identical_gemm_into` on six shapes 256^3 .. 4096^3; MAX's fp32 runs TF32 tensor cores, mean relative
# difference about 5e-4 against our exact fp32; `use_tf32=False` is refused at compile time on sm_89.
# END-TO-END MEASUREMENT OWED AFTER THE FACT (L40S, `fast` against the last fast build, quality beside time):
# neural/gemm, neural/mlp-fit, neural/lm-train-step, neural/lm-forward, neural/transformer-forward, the Mamba
# rows, algos/cnn-clf, the loop-nn / loop-lm rows, and the classical rows the shared entry now reaches (PCA /
# decomposition, linear regression / logistic, kernel ridge / SVM / kernel PCA, GP, kneighbors, k-means,
# loop-classical-*); max-kernels-ab-RESULT.md lists them.
# WHAT IT ROUTES. (1) `matrix_units_takes` answers True for any m, n, k >= 1 (no size rule), so the neural dispatch
# (both entries and GemmWorkspace), the public `linalg.matmul` entry (gemm/host_entry.mojo), the Mamba projections
# and the sequence executor's plain dense form send every product to MAX. (2) The classical entry
# (gemm/checks/gemm_identical.mojo `identical_gemm_into` / `identical_gemm`) tries `vendor_matmul_gemm_into` first
# under this constant, for every caller (allow_vendor True or False), so PCA, least squares, Gram and kernel
# matrices, GP, neighbors and clustering products go to the same body. Operand forms: OP_NN = transpose_b False,
# OP_NT = transpose_b True (n == 1: `gemv_gpu`, see below), OP_TN = A transposed into a workspace then NN. Kept on
# our kernels: an OP_TN without workspace room, the sequence executor's strided / split-K / batched forms, float64
# products (gemm/gemm_f64_fast.mojo), and every kernel launched without the entry. Never compiled under the
# contract (core/experiment_guards_neural.mojo; the constant is False in an identical build), on Apple (its fast
# products keep the afn route and `_fast_vendor_gemm`, which already calls MAX matmul) or on the host. Cost per call:
# three integer compares in place of the rule's.
comptime GEMM_FAST_MAX_MATMUL = GEMM_FAST_MATRIX_UNITS and not is_defined["MOJOLEARN_GEMM_FAST_MAX_MATMUL_OFF"]()

#: rule 1: four `m16n8k8` instructions of k
comptime MATRIX_UNITS_MIN_K = 32
#: rule 2: four 16-row fragments, eight 8-column fragments
comptime MATRIX_UNITS_MIN_EDGE = 64
#: rule 3: 2^27 multiply-adds, about one launch of arithmetic at the scalar kernel's rate
comptime MATRIX_UNITS_MIN_WORK = 134217728

#: Operand relative error of one TF32 operand, taken as truncation to 11 significant bits.
comptime MATRIX_UNITS_OPERAND_REL = Float64(1.0) / Float64(1024.0)


@always_inline
def vendor_matmul_size_rule(m: Int, n: Int, k: Int) -> Bool:
    """The size rule of the module docstring, with no route test: what a matrix unit can gain on."""
    if k < MATRIX_UNITS_MIN_K or m < MATRIX_UNITS_MIN_EDGE or n < MATRIX_UNITS_MIN_EDGE:
        return False
    return m * n * k >= MATRIX_UNITS_MIN_WORK


@always_inline
def matrix_units_takes(m: Int, n: Int, k: Int) -> Bool:
    """Whether an m x n x k product is large enough for the matrix unit (the size rule of the module
    docstring). Always False without the route."""
    comptime if not GEMM_FAST_MATRIX_UNITS:
        return False
    comptime if GEMM_FAST_MAX_MATMUL:
        # the experiment: every non-empty product (an empty one keeps the route below, which returns or zeroes)
        return m > 0 and n > 0 and k > 0
    return vendor_matmul_size_rule(m, n, k)


@always_inline
def matrix_units_workspace_floats(m: Int, n: Int, k: Int, op: Int) -> Int:
    """Floats of caller workspace the route needs for this product: `m k` for an OP_TN it takes (the transpose of
    A), else 0. `GemmWorkspace.run` grows its buffer to this; a caller-owned workspace that is shorter keeps
    the product on FP32."""
    comptime if not GEMM_FAST_MATRIX_UNITS:
        return 0
    if op == OP_TN and matrix_units_takes(m, n, k):
        return m * k
    return 0


def matrix_units_cell_bound(abs_sum: Float64, k: Int) -> Float64:
    """The bound on |c_tf32 - c_fp32| for one cell whose absolute sum of terms is `abs_sum` (module docstring):
    both operands of every term truncated to TF32, plus the FP32 accumulation of K terms in either order
    (K 2^-24 of the absolute sum for each of the two results)."""
    var operand = (
        Float64(2.0) * MATRIX_UNITS_OPERAND_REL + MATRIX_UNITS_OPERAND_REL * MATRIX_UNITS_OPERAND_REL
    )
    var fold = Float64(2.0) * Float64(k) / Float64(16777216.0)
    return (operand + fold) * abs_sum


def matrix_units_gemm_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """`C = op(A) . op(B)` on the matrix unit. True if it took the product; False leaves every buffer untouched
    and the caller runs its FP32 route. ASYNCHRONOUS like the route it replaces: stream-ordered on `ctx`, no
    wait; the caller keeps c, a, b and ws alive past its own synchronize. The caller has validated the
    operands (lengths, overlap).

    OP_NN and OP_NT are `linalg.matmul` with `transpose_b` False and True. OP_TN (`A[k x m]^T . B[k x n]`, the
    weight gradient of an NT layer) has no `transpose_a` in `linalg.matmul`: A is transposed into `ws` by
    `transpose_kernel` (data movement only, core/column_stats.mojo) and the product is the NN form over it;
    it is taken only when `ws` holds `m k` floats."""
    comptime if not GEMM_FAST_MATRIX_UNITS:
        return False
    if not matrix_units_takes(m, n, k):
        return False
    return vendor_matmul_gemm_into(ctx, c, a, b, ws, m, n, k, op)


def vendor_matmul_gemm_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """The one matrix-unit product of the tree, with no route and no size test: `C = op(A) . op(B)` on MAX
    `linalg.matmul` (NVIDIA: TF32 operands, FP32 accumulation; AMD: fp32 MFMA). The neural route above calls it behind
    its compile-time constant and size rule, so it is instantiated only in a fast-rows build with the route on. Same contract as
    `matrix_units_gemm_into`: asynchronous, False (nothing touched) for an OP_TN whose transpose does not fit
    `ws` or an unknown op."""
    if op == OP_NT or op == OP_NN:
        return vendor_matmul_nn_nt_into(ctx, c, a, b, m, n, k, op)
    if op == OP_TN:
        if len(ws) < m * k:
            return False
        # ws[m x k] = a[k x m]^T: the launch of core/gemm.mojo::gemm_tn_via_transpose
        ctx.enqueue_function[transpose_kernel](
            ws.unsafe_ptr(),
            a.unsafe_ptr(),
            Int32(k),
            Int32(m),
            grid_dim=(
                (m + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                min((k + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, CUDA_MAX_GRID_YZ),
                1,
            ),
            block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
        )
        return vendor_matmul_nn_nt_into(ctx, c, ws, b, m, n, k, OP_NN)
    return False


def vendor_matmul_nn_nt_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """THE ONE BODY of MAX's fp32 matmul in the tree (lane max-kernels-ab): `C = A . B` (OP_NN) or `C = A . B^T`
    (OP_NT), row-major and contiguous, on MAX `linalg.matmul` (an NT matrix-vector product on `gemv_gpu`). No
    workspace, no wait, asynchronous on `ctx`; False for any other op. `vendor_matmul_gemm_into` (the neural route
    and, under GEMM_FAST_MAX_MATMUL, the classical entry gemm/checks/gemm_identical.mojo) calls it for NN, NT and
    the NN product over a transposed A. A and B are read only (a self-Gram passes one buffer as both, as
    core/gemm.mojo `gemm_nt_gram` always has into `linalg.matmul`)."""
    if op == OP_NT:
        if n == 1:
            # lane max-kernels-ab: with no size rule an NT matrix-vector product reaches this body.
            # `transpose_b=True` at n == 1 leaves rows of C unwritten (measured 2026-08-19, m=64 n=1 k=32: 63 of
            # 64 rows kept a poison value; gemm/checks/gemm_identical.mojo `_fast_vendor_gemm`, DEVIATION 1876), so
            # it is MAX's matrix-vector kernel, as there: b is a contiguous k-vector, c a contiguous m-vector.
            var vz = TileTensor(c, row_major(m, 1))
            var vx = TileTensor(a, row_major(m, k))
            var vy = TileTensor(b, row_major(k, 1))
            gemv_gpu(vz, vx, vy, ctx)
            return True
        var tc = TileTensor(c, row_major(m, n))
        var ta = TileTensor(a, row_major(m, k))
        var tb = TileTensor(b, row_major(n, k))
        matmul[transpose_b=True, target="gpu"](tc, ta, tb, ctx)
        return True
    if op == OP_NN:
        var tc2 = TileTensor(c, row_major(m, n))
        var ta2 = TileTensor(a, row_major(m, k))
        var tb2 = TileTensor(b, row_major(k, n))
        matmul[transpose_b=False, target="gpu"](tc2, ta2, tb2, ctx)
        return True
    return False
