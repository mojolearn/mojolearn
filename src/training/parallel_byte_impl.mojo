# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed element work of the parallel byte LM trainers: span arithmetic and the
value checks on admitted state."""
from core.host_finite_scan import host_all_finite_f32


def _parallel_span(dims: List[Int]) raises -> Int:
    var count = 1
    for d in dims:
        if d < 0 or (d != 0 and count > 2147483647 // d):
            raise Error("Byte-LM shape exceeds signed 32-bit indexing")
        count *= d
    return count


def parallel_require_finite_f32(addr: Int, n: Int) raises:
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), n):
        raise Error("parallel input requires finite float32 values")


def parallel_require_nonnegative_f32(addr: Int, n: Int) raises:
    var vp = Pointer[Float32, ImmUntrackedOrigin](unsafe_from_address=addr)
    for i in range(n):
        if vp[unsafe_offset=i] < 0:
            raise Error("Byte-LM requires nonnegative second moments")


def parallel_require_binary_i32(addr: Int, n: Int) raises:
    var fp = Pointer[Int32, ImmUntrackedOrigin](unsafe_from_address=addr)
    for i in range(n):
        if fp[unsafe_offset=i] < 0 or fp[unsafe_offset=i] > 1:
            raise Error("Byte-LM requires binary optimizer flags")
