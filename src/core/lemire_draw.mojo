# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT's uint32 bounded draw (Lemire's multiply-shift with the rejection loop), one body for every generator.

Integer arithmetic only and no GPU import, so the device kernels (core/philox.mojo, on every column
including the host), the random-forest host column (ensemble/host/rf_oracle.mojo) and ExtraTrees' keyed
draws (extratrees/checks/pcg_rng.mojo over ensemble/pcg_body.mojo's PCGenerator) all import it. Lane cleanup-e
(2026-12-02): those three held their own copies of the same statements; moved here unchanged, so every column draws
the same integers as before."""


trait U32Stream:
    """The `GenType` half of RAFT's `template <typename GenType, ...> custom_next` (`rng_device.cuh:174-175`)."""

    def next_u32(mut self) -> UInt32:
        ...


@always_inline
def custom_next_uniform_int_u32[
    G: U32Stream, //
](mut gen: G, start: Int32, diff: UInt32) -> Int32:
    """`raft::random::custom_next` for `UniformIntDistParams<OutType, uint32_t>`, `rng_device.cuh:175-196`.

    Lemire's multiply-shift with the rejection loop, drawing in `[start, start+diff)`. It is NOT `x % diff`, and
    the rejection threshold is `(-diff) % diff`, i.e. `(2**32 - diff) mod diff`, not `2**32 % diff`."""
    var s = diff
    var x = gen.next_u32()
    var m = (x.cast[DType.uint64]() & 0xFFFFFFFF) * (
        s.cast[DType.uint64]() & 0xFFFFFFFF
    )
    var l = UInt32(m & 0xFFFFFFFF)
    if l < s:
        var t = (~s + UInt32(1)) % s
        while l < t:
            x = gen.next_u32()
            m = (x.cast[DType.uint64]() & 0xFFFFFFFF) * (
                s.cast[DType.uint64]() & 0xFFFFFFFF
            )
            l = UInt32(m & 0xFFFFFFFF)
    var hi = UInt32((m >> 32) & 0xFFFFFFFF)
    return (hi + start.cast[DType.uint32]()).cast[DType.int32]()
