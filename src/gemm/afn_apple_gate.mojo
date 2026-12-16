# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The define table of the Apple `fast` GEMM (gemm/afn_apple_fast.mojo): the compile-time constants every build
reads to choose a branch. A leaf: no kernel and no launch is here. The kernels are in gemm/afn_apple_fast.mojo and
the live entries in gemm/afn_apple_entries.mojo; the fast file is imported only inside a branch on one of these
constants. Every constant that selects a route has the term `AFN_GEMM_APPLE` (`GLOBAL_NUMERIC_MODE == NUMERIC_FAST`),
so it is False in every identical build; the plain numbers (window, epilogue and tile codes) select nothing."""

from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU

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
# TOMBSTONE: MOJOLEARN_AFN_GEMM_EPILOGUE (never measured Apple fast opt-in arm; the define was removed 2026-12-03) and
# the fp32 arm's name: the folded constants AFN_GEMM_EPILOGUE and AFN_GEMM_FP32_MMA (False in every build), the
# entries afn_gemm_fused_into and afn_gemm_fp32_into (only returned False), the epilogue codes 1-6 and the public
# linalg_fast.matmul_fused / has_fused that only refused deleted 2026-12-16; code recoverable at 83a4028f3c.
# Restore: git apply -3 ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_GEMM_EPILOGUE.public-names.patch (back
# to 83a4028f3c, then rerun the generators), then the define itself with
# ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_GEMM_EPILOGUE.purge-classical.patch; see docs/TOMBSTONES.md.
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
# (AFN_GEMM_CORES, AFN_GEMM_SPLIT_MAX and AFN_GEMM_SPLIT_MIN_STEPS, the grid and split-K policy of the deleted Samba
# head and Mamba projection callers, and the tiles AFN_TILE_SMALL / TALL / WIDE with `afn_gemm_tile_count`, read by
# nothing, deleted 2026-12-16; recoverable at 83a4028f3c.)

#: The epilogue code every live launch passes (the kernels' `EPI` parameter): a plain store. The fused codes 1-6
#: (bias, bias + residual, bias + SiLU, bias + GELU, residual, SwiGLU backward) had no live caller and were deleted
#: 2026-12-16 (see the TOMBSTONE above).
comptime AFN_EPI_NONE = 0

#: The tile (`afn_gemm_tile`): 64x64, 2x2 simdgroups, 4x4 fragments, the one every launch uses.
comptime AFN_TILE_SQUARE = 0
