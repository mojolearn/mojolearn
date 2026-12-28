# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Which AIR spelling of `air.simdgroup_matrix_8x8_load` this build must emit.

The intrinsic's signature depends on the AIR version the build targets, NOT
on the GPU family number. The older AIR takes `(ptr, i64 stride, <2 x i64>
origin, i1 transpose)`; Metal 4 AIR takes `(ptr, <2 x i64> <stride, 8>,
<2 x i64> element strides, <2 x i64> origin)`. The wrong one crashes Metal's
backend compiler at pipeline creation (XPC_ERROR_CONNECTION_INTERRUPTED).

lane/dedupe-pinned-mul (2026-09-27): the three copies of this switch read
`"metal:1" in arch or "metal:2" in arch or "metal:3" in arch`. On the M2 Pro
steward (macOS 26) the default target is `metal:2-metal4`: family 2, Metal 4
AIR. The family matched, the legacy spelling was emitted, and every
`PLAN_APPLE_MMA` GEMM failed to build its pipeline there (mamba1 batch probes
at B*L >= 128, 72 REFUSED). The M4's target never matched, which is why it was
never seen there. A `-metal4` suffix now selects the Metal 4 spelling; a
target without it keeps the legacy one exactly as before. On the M2 Pro the
fixed matrix plan equals the tile plan's hash at 128x128x32, 256x512x256 and
1024x768x768.

lane w508 (2026-12-19): the Metal libraries build for `apple-m1`, the
documented M1 target without Metal 4 (its AIR is macOS 15; its Metal 4
twin is `apple-m1-metal4`), so the wheel installs on macOS 15. A chip
spelling `apple-m<n>` without `metal4` is pre-Metal-4 AIR and takes the
4-argument load, whatever the chip; the family spellings keep their rule."""

from std.ffi import external_call
from std.sys.info import _accelerator_arch
from max.gpu.memory import AddressSpace


@always_inline
def simdgroup_load_legacy_air() -> Bool:
    """True when the target's AIR predates Metal 4 (the 4-argument load)."""
    comptime arch = _accelerator_arch()
    comptime legacy = (
        "metal:1" in arch
        or "metal:2" in arch
        or "metal:3" in arch
        or "apple-m" in arch
    ) and "metal4" not in arch
    return legacy


# THE MATRIX UNIT'S TWO WORDS, one spelling each (lane w1078, 2026-12-28: gemm/checks/gemm_identical.mojo,
# gemm/afn_apple_fast.mojo, neighbors/impl/detail/fast_mma_knn.mojo and sequence/moe_mma_fast.mojo each held them, equal
# word for word). The intrinsic itself, inlined; the kernels, their tiles and their fold orders stay each family's.
# Apple only: a kernel of another target must not reach them (gfx942 lld: undefined air.simdgroup_matrix_*).

#: one 8 x 8 float32 fragment
comptime SIMDGROUP_M64 = SIMD[DType.float32, 64]
#: the matrix intrinsics' pair of whole numbers
comptime SIMDGROUP_V2 = SIMD[DType.int64, 2]


@always_inline
def simdgroup_load_t(
    p: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED],
    stride: Int,
) -> SIMDGROUP_M64:
    """Fragment M[r][c] = p[c * stride + r] (the transposed load), in the spelling the target's AIR takes."""
    comptime if simdgroup_load_legacy_air():
        return external_call["air.simdgroup_matrix_8x8_load.v64f32.p3f32", SIMDGROUP_M64](
            p, Int64(stride), SIMDGROUP_V2(0, 0), True
        )
    else:
        return external_call["air.simdgroup_matrix_8x8_load.v64f32.p3f32", SIMDGROUP_M64](
            p, SIMDGROUP_V2(Int64(stride), 8), SIMDGROUP_V2(Int64(stride), 1), SIMDGROUP_V2(0, 0)
        )


@always_inline
def simdgroup_mma(a: SIMDGROUP_M64, b: SIMDGROUP_M64, c: SIMDGROUP_M64) -> SIMDGROUP_M64:
    """a . b + c on the matrix unit."""
    return external_call[
        "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32",
        SIMDGROUP_M64,
    ](a, b, c)
