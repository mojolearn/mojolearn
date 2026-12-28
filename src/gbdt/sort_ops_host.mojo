# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of core/sort_ops.mojo (lane n7-device-linalg-ops,
2026-11-08). No GPU import.

`sort_op_f32_host` is the device's sort: the same keys (`sort_key_bits`),
the same stable LSD radix of 8-bit digits over FRS_TILE-element tiles
(core/fast_radix_sort.mojo): per pass the digit counts of every tile (the
tiles in parallel), one exclusive scan of the digit-major counts, then each
tile scatters its elements in input order (the tiles in parallel; a tile
writes only the slots its counts own). A stable sort by the full key is one
permutation, so the words are the device's.
"""
from gbdt.float_sort_key import sort_key_bits
from x_decomp.host_cells import host_cells

#: core/fast_radix_sort.mojo's FRS_TILE and FRS_BINS (not imported: that
#: module is the GPU's). The tile size moves no word (one permutation).
comptime FRS_TILE = 256
comptime FRS_BINS = 256

comptime _HF = MutPointer[Float32, MutAnyOrigin]
comptime _HI = MutPointer[Int32, MutAnyOrigin]
comptime _HU = MutPointer[UInt32, MutAnyOrigin]
comptime _HC = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _hu(l: List[UInt32]) -> _HU:
    return _HU(unsafe_from_address=Int(l.unsafe_ptr()))


def sort_op_f32_host(keys: _HF, order: _HI, n: Int, descending: Bool) raises:
    """order[r] = the input index of the r-th key of keys[0, n) in the
    stable ascending (or descending) order of `sort_key_bits`."""
    if n <= 0:
        return
    var n_tiles = (n + FRS_TILE - 1) // FRS_TILE
    var m = FRS_BINS * n_tiles
    var kl = List[UInt32](length=n, fill=UInt32(0))
    var vl = List[UInt32](length=n, fill=UInt32(0))
    var tkl = List[UInt32](length=n, fill=UInt32(0))
    var tvl = List[UInt32](length=n, fill=UInt32(0))
    var cl = List[Int32](length=m, fill=Int32(0))
    var k0 = _hu(kl)
    var v0 = _hu(vl)
    var k1 = _hu(tkl)
    var v1 = _hu(tvl)
    var cp = _HC(unsafe_from_address=Int(cl.unsafe_ptr()))

    def keyed(i: Int) {imm keys, imm k0, imm v0, imm descending}:
        k0.unsafe_store(i, sort_key_bits(keys.unsafe_load(i), descending))
        v0.unsafe_store(i, UInt32(i))

    host_cells(keyed, n, 4)
    stable_radix_pairs_u32_host[4](k0, v0, k1, v1, cp, n)
    # four passes: the answer is back in (k0, v0)
    def out(r: Int) {imm v0, imm order}:
        order.unsafe_store(r, Int32(Int(v0.unsafe_load(r))))

    host_cells(out, n, 2)
    _ = kl^
    _ = vl^
    _ = tkl^
    _ = tvl^
    _ = cl^


def stable_radix_pairs_u32_host[passes: Int](k0: _HU, v0: _HU, k1: _HU, v1: _HU, cp: _HC, n: Int):
    """Sort uint32 key/payload pairs in place. The even pass count leaves the result in k0/v0.
    Both temporary arrays have n entries; cp holds FRS_BINS * ceil(n / FRS_TILE) counts."""
    var n_tiles = (n + FRS_TILE - 1) // FRS_TILE
    var m = FRS_BINS * n_tiles
    comptime assert passes == 2 or passes == 4, "the sort returns key/payload pairs to their original buffers"
    for p in range(passes):  # driver-loop: over 8-bit digit passes
        var shift = UInt32(8 * p)
        var sk = k0 if p % 2 == 0 else k1
        var sv = v0 if p % 2 == 0 else v1
        var dk = k1 if p % 2 == 0 else k0
        var dv = v1 if p % 2 == 0 else v0

        def count_tile(t: Int) {imm sk, imm cp, imm shift, imm n, imm n_tiles}:
            for d in range(FRS_BINS):
                cp.unsafe_store(d * n_tiles + t, Int32(0))
            var lo = t * FRS_TILE
            var hi = min(lo + FRS_TILE, n)
            for i in range(lo, hi):
                var d = Int((sk.unsafe_load(i) >> shift) & UInt32(255))
                cp.unsafe_store(d * n_tiles + t, cp.unsafe_load(d * n_tiles + t) + Int32(1))

        host_cells(count_tile, n_tiles, 2 * FRS_TILE)
        # the exclusive scan of the digit-major counts (a prefix sum: one
        # dependent chain of m integer adds, m = n / FRS_TILE * 256)
        var run = Int32(0)
        for j in range(m):
            var c = cp[unsafe_offset=j]
            cp[unsafe_offset=j] = run
            run += c

        def scatter_tile(t: Int) {imm sk, imm sv, imm dk, imm dv, imm cp, imm shift, imm n, imm n_tiles}:
            var lo = t * FRS_TILE
            var hi = min(lo + FRS_TILE, n)
            for i in range(lo, hi):
                var key = sk.unsafe_load(i)
                var slot = Int((key >> shift) & UInt32(255)) * n_tiles + t
                var at = Int(cp.unsafe_load(slot))
                cp.unsafe_store(slot, Int32(at + 1))
                dk.unsafe_store(at, key)
                dv.unsafe_store(at, sv.unsafe_load(i))

        host_cells(scatter_tile, n_tiles, 4 * FRS_TILE)
