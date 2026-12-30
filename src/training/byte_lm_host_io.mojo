# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed element work behind the CPU byte-LM binding (`bindings/_mojolearn_byte_lm_host.mojo`).

HOST ONLY: no DeviceContext, no kernel. The binding unpacks its arguments,
calls one of these, and returns the result."""
from core.host_finite_scan import host_all_finite_f32


def byte_host_store_f32(dst: MutPointer[Float32, MutUntrackedOrigin], values: List[Float32]):
    """Write every element of `values` to `out`, in order."""
    for i in range(len(values)):
        dst.unsafe_store(i, values[i])


def byte_host_store_i32(dst: MutPointer[Int32, MutUntrackedOrigin], values: List[Int32], count: Int):
    """Write the first `count` elements of `values` to `out`, in order."""
    for i in range(count):
        dst.unsafe_store(i, values[i])


def all_finite_f32_scan(p: MutPointer[Float32, MutUntrackedOrigin], count: Int) -> Int:
    """1 if every one of the `count` values at `p` is finite, else 0."""
    # parallel: the one host finite scan (was a serial isfinite loop)
    return 1 if host_all_finite_f32(p, count) else 0
