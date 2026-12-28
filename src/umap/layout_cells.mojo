# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAYOUT OPTIMIZERS' CELLS THAT BOTH COLUMNS CALL: the gradient clip and the Philox4x32-10 draw of the negative
samples, as bodies that import no device module, so that a body written ONCE for the device kernel and for the CPU
column (umap/densmap_cells.mojo) can call them.

The Philox rounds are umap/host/umap_oracle.mojo's own statements, moved here (that file imports them back under the
names it had): `curand_Philox4x32_10`, ten rounds, the key bumped by the two Weyl constants between rounds, nine
bumps. Integer arithmetic only, so the words are those of core/philox.mojo `philox4x32_10`, which the device's
epoch kernels of umap/optimizer_identical_device.mojo call (that module imports the device API and is therefore not
importable by the CPU column: the reason this leaf exists). The clip is the `_clip` each optimizer file held.

No state, no allocation, no launch."""

#: the clip of one coordinate's move (umap-learn's `clip`: [-4, 4])
comptime UMAP_LAYOUT_GRAD_CLIP = Float32(4.0)

comptime UMAP_LAYOUT_PHILOX_W32_0: UInt32 = 0x9E3779B9
comptime UMAP_LAYOUT_PHILOX_W32_1: UInt32 = 0xBB67AE85
comptime UMAP_LAYOUT_PHILOX_M4X32_0: UInt32 = 0xD2511F53
comptime UMAP_LAYOUT_PHILOX_M4X32_1: UInt32 = 0xCD9E8D57


@always_inline
def umap_clip(value: Float32) -> Float32:
    """`value` held to [-4, 4] (a NaN passes through, as both compares are false)."""
    if value > UMAP_LAYOUT_GRAD_CLIP:
        return UMAP_LAYOUT_GRAD_CLIP
    if value < -UMAP_LAYOUT_GRAD_CLIP:
        return -UMAP_LAYOUT_GRAD_CLIP
    return value


@always_inline
def _mulhilo32(a: UInt32, b: UInt32) -> Tuple[UInt32, UInt32]:
    """The 64-bit product of two 32-bit words as `(hi, lo)`."""
    var p = (a.cast[DType.uint64]() & 0xFFFFFFFF) * (b.cast[DType.uint64]() & 0xFFFFFFFF)
    return (UInt32((p >> 32) & 0xFFFFFFFF), UInt32(p & 0xFFFFFFFF))


@always_inline
def _philox4x32_round(c: SIMD[DType.uint32, 4], k: SIMD[DType.uint32, 2]) -> SIMD[DType.uint32, 4]:
    var r0 = _mulhilo32(UMAP_LAYOUT_PHILOX_M4X32_0, c[0])
    var r1 = _mulhilo32(UMAP_LAYOUT_PHILOX_M4X32_1, c[2])
    return SIMD[DType.uint32, 4](r1[0] ^ c[1] ^ k[0], r1[1], r0[0] ^ c[3] ^ k[1], r0[1])


@always_inline
def umap_philox4x32_10(ctr: SIMD[DType.uint32, 4], key: SIMD[DType.uint32, 2]) -> SIMD[DType.uint32, 4]:
    """Philox4x32-10 of the counter `ctr` under `key`: ten rounds, nine key bumps."""
    var c = ctr
    var k = key
    for _ in range(9):
        c = _philox4x32_round(c, k)
        k[0] = k[0] + UMAP_LAYOUT_PHILOX_W32_0
        k[1] = k[1] + UMAP_LAYOUT_PHILOX_W32_1
    return _philox4x32_round(c, k)
