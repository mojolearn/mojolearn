# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Philox4x32-10, the one body: four 32-bit words of a 128-bit counter under a 64-bit key (Salmon, Moraes, Dror and
Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC 2011). Integer arithmetic only.

A leaf: it imports nothing, so the CPU column reads the same statements as a device kernel. The generator with its
counter's carries and its cached block is core/philox_state.mojo `PhiloxState`, which imports these names."""

comptime PHILOX_W32_0: UInt32 = 0x9E3779B9
comptime PHILOX_W32_1: UInt32 = 0xBB67AE85
comptime PHILOX_M4X32_0: UInt32 = 0xD2511F53
comptime PHILOX_M4X32_1: UInt32 = 0xCD9E8D57


@always_inline
def _mulhilo32(a: UInt32, b: UInt32) -> Tuple[UInt32, UInt32]:
    """The 64-bit product of two 32-bit words as `(hi, lo)`."""
    var p = (a.cast[DType.uint64]() & 0xFFFFFFFF) * (
        b.cast[DType.uint64]() & 0xFFFFFFFF
    )
    return (UInt32((p >> 32) & 0xFFFFFFFF), UInt32(p & 0xFFFFFFFF))


@always_inline
def _philox4x32_round(
    c: SIMD[DType.uint32, 4], k: SIMD[DType.uint32, 2]
) -> SIMD[DType.uint32, 4]:
    """One round."""
    var r0 = _mulhilo32(PHILOX_M4X32_0, c[0])
    var r1 = _mulhilo32(PHILOX_M4X32_1, c[2])
    return SIMD[DType.uint32, 4](
        r1[0] ^ c[1] ^ k[0], r1[1], r0[0] ^ c[3] ^ k[1], r0[1]
    )


@always_inline
def philox4x32_10(
    ctr: SIMD[DType.uint32, 4], key: SIMD[DType.uint32, 2]
) -> SIMD[DType.uint32, 4]:
    """Ten rounds, with the key bumped by the two Weyl constants BETWEEN rounds: nine bumps, not ten."""
    var c = ctr
    var k = key
    for _ in range(9):
        c = _philox4x32_round(c, k)
        k[0] = k[0] + PHILOX_W32_0
        k[1] = k[1] + PHILOX_W32_1
    return _philox4x32_round(c, k)
