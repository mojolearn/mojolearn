# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DEVIATION 2486: shared host copies, without floating-point arithmetic.

Counts are nonnegative numbers of elements. Callers validate spans and keep
both allocations alive for the entire call. Copies require disjoint spans (or exactly the same
span); partial overlap is not supported. No pointer is retained.
"""
from std.memory import unsafe_memcpy


def f32_ptr(addr: Int) raises -> MutPointer[Float32, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null float32 buffer address")
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)


def f64_ptr(addr: Int) raises -> MutPointer[Float64, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null float64 buffer address")
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=addr)


def i32_ptr(addr: Int) raises -> MutPointer[Int32, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null int32 buffer address")
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)


def u32_ptr(addr: Int) raises -> MutPointer[UInt32, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null uint32 buffer address")
    return MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=addr)


@always_inline
def copy_f32[src_origin: Origin, dst_origin: MutOrigin, //](
    src_ptr: Pointer[Float32, src_origin],
    dst_ptr: MutPointer[Float32, dst_origin], n: Int,
):
    """Hostpass B2 SIMD-8 copy, including the non-multiple-of-eight tail."""
    var i = 0
    var body = n - n % 8
    while i < body:
        dst_ptr.unsafe_store[width=8](i, src_ptr.unsafe_load[width=8](i))
        i += 8
    while i < n:
        dst_ptr.unsafe_store(i, src_ptr.unsafe_load(i))
        i += 1


# `copy_f32_finite` (the copy with the finite test folded into its loads,
# lane fb12-kde-finite) moved to core/host_finite_scan.mojo as
# `host_copy_f32_finite`, where it is split over the host's cores (lane
# fx-host-scans, 2026-11-18); a small copy still runs on the calling thread.


def read_f32(addr: Int, n: Int) raises -> List[Float32]:
    """An owned copy using the existing Transformer memcpy implementation."""
    var src = f32_ptr(addr)
    if n < 0:
        raise Error("mojolearn: negative float32 copy length")
    # one memcpy into uninitialized words (cpu-gpu-cleanup c-core: the copy
    # over host threads is gone; GPU callers hand the list to one upload)
    var out = List[Float32](unsafe_uninit_length=n)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def read_i32(addr: Int, n: Int) raises -> List[Int32]:
    """Owned integer copy for metric labels; no float conversion."""
    var src = i32_ptr(addr)
    if n < 0:
        raise Error("mojolearn: negative int32 copy length")
    var out = List[Int32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def u16_ptr(addr: Int) raises -> MutPointer[UInt16, MutUntrackedOrigin]:
    """bf16 bits cross the boundary as uint16 (lane/identical-lowbit-inference)."""
    if addr == 0:
        raise Error("mojolearn: null uint16 buffer address")
    return MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=addr)


def i8_ptr(addr: Int) raises -> MutPointer[Int8, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("mojolearn: null int8 buffer address")
    return MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=addr)


def read_u16(addr: Int, n: Int) raises -> List[UInt16]:
    var src = u16_ptr(addr)
    if n < 0:
        raise Error("mojolearn: negative uint16 copy length")
    var out = List[UInt16](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def read_i8(addr: Int, n: Int) raises -> List[Int8]:
    var src = i8_ptr(addr)
    if n < 0:
        raise Error("mojolearn: negative int8 copy length")
    var out = List[Int8](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def list_f32(src: MutPointer[Float32, MutUntrackedOrigin], n: Int) -> List[Float32]:
    """One memcpy of n borrowed float32 words into an owned List (no
    per-element host loop); the List then goes to one device upload."""
    var out = List[Float32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def list_f64(src: MutPointer[Float64, MutUntrackedOrigin], n: Int) -> List[Float64]:
    """One memcpy of n borrowed float64 words into an owned List (`list_f32`'s body for the wider word)."""
    var out = List[Float64](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def list_i32(src: MutPointer[Int32, MutUntrackedOrigin], n: Int) -> List[Int32]:
    """One memcpy of n borrowed int32 words into an owned List."""
    var out = List[Int32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def list_u32(src: MutPointer[UInt32, MutUntrackedOrigin], n: Int) -> List[UInt32]:
    """One memcpy of n borrowed uint32 words into an owned List."""
    var out = List[UInt32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^
