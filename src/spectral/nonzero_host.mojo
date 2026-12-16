# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host COO scan of a dense float64 matrix (spectral/spectral_preparation_host.mojo calls it). Moved unchanged out
of core/core_host_impl.mojo by lane untangle-front (2026-12-09): its one product caller is the spectral family, and
shared code never imports family code. Same statements, same order: no bit change."""

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def nonzero_f64_count(sp: _F64P, count: Int) -> Int:
    """How many of the `count` float64 values at `sp` satisfy `v != 0.0`."""
    var nz = 0
    for i in range(count):
        if sp.unsafe_load(i) != 0.0:
            nz += 1
    return nz


def nonzero_f64_fill(
    sp: _F64P, nr: Int, nc: Int, rp: _I32P, cp: _I32P, vp: _F32P, cap: Int
) raises -> Int:
    """COO triples of every `v != 0.0` of a row-major float64 `[nr, nc]`
    matrix, row-major scan order; raises past `cap` nonzeros."""
    var k = 0
    var overflow = False
    for r in range(nr):
        var base = r * nc
        for c in range(nc):
            var v = sp.unsafe_load(base + c)
            if v != 0.0:
                if k >= cap:
                    overflow = True
                    break
                rp.unsafe_store(k, Int32(r))
                cp.unsafe_store(k, Int32(c))
                vp.unsafe_store(k, v.cast[DType.float32]())
                k += 1
        if overflow:
            break
    if overflow:
        raise Error(
            "nonzero_f64_fill: more than " + String(cap)
            + " nonzero entries; count first with nonzero_f64_count"
        )
    return k
