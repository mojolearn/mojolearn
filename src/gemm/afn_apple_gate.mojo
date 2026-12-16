# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The define table of the Apple `fast` GEMM (gemm/afn_apple_fast.mojo): the compile-time constants every build
reads to choose a branch, and the two entries of deleted arms that only return False. A leaf: no kernel and no
launch is here. The kernels and the live entries are in
gemm/afn_apple_fast.mojo, which is fast-only and is imported only inside a branch on one of these constants.
Every constant that selects a route has the term `AFN_GEMM_APPLE` (`GLOBAL_NUMERIC_MODE == NUMERIC_FAST`), so it is
False in every identical build; the plain numbers (window, epilogue and tile codes) select nothing."""

from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.kernel_matrix import COLUMN_APPLE, TARGET_COLUMN
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST


#: The tier and the vendor every candidate is behind.
comptime AFN_GEMM_APPLE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU and not is_defined["MOJOLEARN_COLUMN_CPU"]()
    and TARGET_COLUMN == COLUMN_APPLE
)
# (The TOMBSTONE lines of the deleted MOJOLEARN_AFN_GEMM_* defines stay at their deletion site,
# gemm/afn_apple_fast.mojo.)
# Owner-directed default (2026-10-15), scoped to existing explicit BF16 calls;
# no FP32 quantization or model wiring. Caller audit and decision:
# experiments/apple_fast_bf16_20261015/current_decision.json.
# Apple M4, frozen 30b9c0f3d, full 4096^3 public BF16xBF16 NN operation:
# 5 scored samples + first call + 1 excluded warmup per arm, whole BF16 host
# -> consumed FP32 host. Medians: 133.247791 ms FAST, 158.584500 ms shipped
# 0.8.45 IDENTICAL (16.0% less time), 356.609042 ms matched FP32-output Torch.
# All 21 outputs passed the FP64 bound; error is larger than IDENTICAL.
# 15,768,413/16,777,216 output elements differ bitwise from IDENTICAL in the
# first scored case. FAST has no cross-vendor identity guarantee.
# Retained compile06 and 23 GPU tests passed with no skips. Prior 6cec6320d
# screen: 5 scored/case, medium/neighbor 13.9%/8.6% less time, small 7.2% MORE.
# Float32-A/BF16-B and transposes have correctness, not performance evidence.
# This owner choice is not a same-source promotion A/B, estimator campaign,
# full-board result or qualification of all targets. Other builds pending.
# No dimension-dependent selection.
comptime AFN_GEMM_BF16_MMA = AFN_GEMM_APPLE
#: Imported names of deleted arms, kept as their folded constants.
comptime AFN_GEMM_EPILOGUE = False
comptime AFN_GEMM_FP32_MMA = False
#: lane/identical-gemm-ktail (2026-10-15), FAST default (was A/B define
#: `-D MOJOLEARN_GEMM_FAST_RAGGED_K`). FAST Apple fp32 GEMMs whose `k` is not
#: a whole number of this kernel's windows (`k % AFN_GEMM_KB != 0`) run on
#: the simdgroup kernel below instead of MAX's `linalg.matmul`. Cause:
#: public `mojolearn.linalg.matmul` fp32 FAST on an Apple M4 (one warmup,
#: one scored call; ~/mojolearn-evidence/bf16-vs-fp32fast-20261015/run2):
#: 3072x5120x2560 66.8 ms but 3000x5000x2500 1102.4 ms, 4096x4096x4096
#: 119.4 ms but 4096x4096x2500 1210.1 ms, while ragged N (4096x5000x4096,
#: 239.0 ms) is fine; the BF16 calls, already on this kernel, ran 94.8 and
#: 112.0 ms at the two k = 2500 shapes. MAX's GPU matmul leaves its fast
#: kernel when `k` is not a multiple of its K block. This kernel costs a
#: ragged `k` at most one zero-padded window (`_afn_gload` reads +0.0 past
#: `chunk`), so the rule keys on this kernel's own window, not on a board
#: dimension: every `k` that is whole windows keeps the vendor matmul
#: (faster there: 4096^3 MAX fp32 119.4 ms vs this kernel's BF16 152.5 ms).
#: Full fp32 products and fp32 accumulation, so no precision cut. FAST only;
#: IDENTICAL never compiles it. The A/B owed: arm A off, arm B on, k in
#: {2496, 2500, 2504, 2512, 2560} at m = n = 4096 and 3000 x 5000, plus one
#: non-board estimator fit that reaches `gemm_nt` with a ragged feature count.
#: FAST DEFAULT since 2026-10-15 (A/B on Apple M4, one run per arm, run3; arm A MAX matmul, arm B this kernel):
#: 4096x4096x2500 1974.6 -> 97.7 ms, 3000x5000x2500 1780.5 -> 86.1 ms; relative RMS error vs FP64 equal
#: (9.0e-7, 8.9e-7). Aligned k keeps MAX.
comptime AFN_GEMM_FAST_RAGGED_K = AFN_GEMM_APPLE

#: The window: steps staged per barrier. 32 stages one 64x64 page of
#: 17,920 bytes (one page on Apple's 32 KB); 16 stages two pages of 9,472.
comptime AFN_GEMM_KB = 32
#: GPU cores the grid should cover twice over (M3 Ultra: 80).
comptime AFN_GEMM_CORES = 80
#: Split-K policy bounds, for the Samba head and Mamba projection callers.
comptime AFN_GEMM_SPLIT_MAX = 16
comptime AFN_GEMM_SPLIT_MIN_STEPS = 256

#: Epilogues (`afn_gemm_fused_into`).
comptime AFN_EPI_NONE = 0
comptime AFN_EPI_BIAS = 1
comptime AFN_EPI_BIAS_RESID = 2
comptime AFN_EPI_BIAS_SILU = 3
comptime AFN_EPI_BIAS_GELU = 4
#: w2-gemm2 (2026-10-03, for the w2-lmgrad lane): `C = A.B + resid[i, j]`,
#: no bias (the residual-gradient fan-in add). `c == resid` is safe: each
#: cell is read and written by the one thread that owns it.
comptime AFN_EPI_RESID = 5
#: w2-gemm2: the SwiGLU backward on the GEMM's output `a = d_gated[i, j]`
#: (`dY . W_down^T`), with `gate = bias` and `up = resid` (both `m x n`,
#: the forward's gate_proj and up_proj outputs) and a second output `aux`:
#:     d   = exp(-g) + 1;  sg = 1 / d;  s = g / d        (silu = s)
#:     aux[i, j] = d_up   = a * s
#:     dsi                = a * u
#:     c[i, j]   = d_gate = dsi * (sg * (1 + g * (1 - sg)))
#: the VJP of transformer/checks/transformer_backward.mojo's
#: bwd_mul2_silu_backward_kernel (S21 products) + bwd_silu_backward_kernel
#: (S20: r1 = 1 - sg, r2 = g r1, r3 = 1 + r2, r4 = sg r3, dg = dsi r4, the
#: sigmoid recomputed from `g`, never from silu), in f32, same operation
#: order, `std.math.exp` (FAST: no ftz, contraction allowed).
comptime AFN_EPI_SWIGLU_BWD = 6

#: Tiles (`afn_gemm_tile`).
comptime AFN_TILE_SQUARE = 0  # 64x64: 2x2 simdgroups, 4x4 fragments
comptime AFN_TILE_SMALL = 1  # 32x32: 2x2 simdgroups, 2x2 fragments
comptime AFN_TILE_TALL = 2  # 128x32: 4x1 simdgroups, 4x4 fragments
comptime AFN_TILE_WIDE = 3  # 32x128: 1x4 simdgroups, 4x4 fragments


# The two entries of deleted arms. They launch nothing and only return False, so they stay with the constants:
# their callers name them outside any fast branch (AFN_GEMM_FP32_MMA and AFN_GEMM_EPILOGUE are False everywhere).


def afn_gemm_fp32_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """Imported name of the deleted fp32 arms: never serves (False); the
    caller keeps its own route."""
    return False


def afn_gemm_fused_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    mut bias: DeviceBuffer[DType.float32],
    mut resid: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
    epi: Int,
) raises -> Bool:
    """Imported name of the deleted epilogue arm: never serves (False); the
    caller keeps its own route."""
    return False
