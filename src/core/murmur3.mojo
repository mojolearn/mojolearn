# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MurmurHash3 x86 32-bit, ONE BODY (lane w550-a17, 2026-12-20): Austin Appleby's public-domain MurmurHash3_x86_32
(smhasher src/MurmurHash3.cpp), the hash scikit-learn's `utils.murmurhash3_32`, `FeatureHasher` and
`HashingVectorizer` use (sklearn/utils/src/MurmurHash3.cpp, the same code). It ends with the finalizer `murmur3_fmix32`
(the one body, which the byte language model's initial draw, the extra-trees split rank and the epoch permutations call
too; audit w550-a17a).

  murmur3_x86_32(address, count, seed) -> UInt32  the hash of `count` bytes at `address`, seed as an unsigned 32-bit
  murmur3_int32(key, seed) -> UInt32              the hash of one int32's four little-endian bytes (scikit-learn's
                                                  `murmurhash3_int_u32`: `MurmurHash3_x86_32(&key, sizeof(int), ...)`)
  murmur3_signed(h) -> Int                        the unsigned word read as scikit-learn's signed int32 (`_s32`)

EXACT BY CONSTRUCTION. Integer work only: 32-bit multiplies, rotations, xors and adds that wrap modulo 2^32 (Mojo's
UInt32 wraps on overflow, as the C code's uint32_t). No float, no fold order, so a CPU and every GPU give the same word.
The tail bytes are read one at a time (the C code's `tail[2] << 16` cascade) and the blocks as little-endian words
assembled from four bytes, so the answer does not depend on the host's byte order or the address's alignment.

Cost: one pass over the bytes; no allocation. Every function is `@always_inline`, so a kernel and the host column call
the same statements.
"""

comptime _C1 = UInt32(0xCC9E2D51)
comptime _C2 = UInt32(0x1B873593)
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


@always_inline
def murmur3_fmix32(x: UInt32) -> UInt32:
    """Murmur3's 32-bit finalizer (16/13/16 shifts). THE ONE BODY: MurmurHash3 below, the extra-trees split rank and
    selection hash, the byte LM's draw and the MLP epoch permutation call it (inlined, so a kernel and the host column
    run the same five statements); checks/fixture_rng.mojo imports it back for the fixtures and their gate."""
    var h = x
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    return h


@always_inline
def murmur3_rotl32(x: UInt32, r: UInt32) -> UInt32:
    """`ROTL32(x, r)` of the reference (0 < r < 32)."""
    return (x << r) | (x >> (UInt32(32) - r))


@always_inline
def _mix_block(h1_in: UInt32, k1_in: UInt32) -> UInt32:
    """One 4-byte block folded into the running hash (the reference's loop body)."""
    var k1 = k1_in * _C1
    k1 = murmur3_rotl32(k1, 15)
    k1 = k1 * _C2
    var h1 = h1_in ^ k1
    h1 = murmur3_rotl32(h1, 13)
    return h1 * UInt32(5) + UInt32(0xE6546B64)


@always_inline
def murmur3_x86_32(address: Int, count: Int, seed: UInt32) -> UInt32:
    """MurmurHash3_x86_32 of the `count` bytes at `address` with `seed` (`count` 0 hashes the empty key)."""
    var data = _U8P(unsafe_from_address=address)
    var nblocks = count // 4
    var h1 = seed
    for b in range(nblocks):  # one pass over the key's 4-byte blocks (the reference's body loop)
        var at = 4 * b
        var k1 = (UInt32(data[unsafe_offset=at]) | (UInt32(data[unsafe_offset=at + 1]) << 8) | (UInt32(data[unsafe_offset=at + 2]) << 16)
                  | (UInt32(data[unsafe_offset=at + 3]) << 24))
        h1 = _mix_block(h1, k1)
    var tail = 4 * nblocks
    var rest = count & 3
    var k1 = UInt32(0)
    if rest >= 3:
        k1 = k1 ^ (UInt32(data[unsafe_offset=tail + 2]) << 16)
    if rest >= 2:
        k1 = k1 ^ (UInt32(data[unsafe_offset=tail + 1]) << 8)
    if rest >= 1:
        k1 = k1 ^ UInt32(data[unsafe_offset=tail])
        k1 = k1 * _C1
        k1 = murmur3_rotl32(k1, 15)
        k1 = k1 * _C2
        h1 = h1 ^ k1
    h1 = h1 ^ UInt32(count)
    return murmur3_fmix32(h1)


@always_inline
def murmur3_int32(key: Int32, seed: UInt32) -> UInt32:
    """MurmurHash3_x86_32 of one int32's four little-endian bytes (scikit-learn's `murmurhash3_int_u32`): one block,
    no tail, length 4."""
    var h1 = _mix_block(seed, key.cast[DType.uint32]())
    h1 = h1 ^ UInt32(4)
    return murmur3_fmix32(h1)


@always_inline
def murmur3_signed(h: UInt32) -> Int:
    """The hash word as scikit-learn's signed int32 (`murmurhash3_*_s32`): two's complement of the same bits."""
    return Int(h.cast[DType.int32]())
