# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DLPACK IN (lane interchange, 2026-12-10; capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE").

A `DLManagedTensor *` (DLPack 0.x, the "dltensor" capsule) or a `DLManagedTensorVersioned *` (DLPack 1.x, the
"dltensor_versioned" capsule) is DESCRIBED by the core into the descriptor every array path already reads, with no
copy and no second path:

  a HOST tensor (kDLCPU 1, kDLCUDAHost 3, kDLROCMHost 11) -> a `mojolearn_strided` (22 words, MOJOLEARN_LAYOUT_STRIDED):
      the one host admission (core/admission_array.mojo `admission_array`) then takes it by pointer when dense in an
      accepted dtype and converts it ONCE otherwise, exactly as the same values given as a strided array: the SAME
      BITS by construction (one admission, one cast table).
  a DEVICE tensor (kDLCUDA 2, kDLCUDAManaged 13, kDLROCM 10) -> a `mojolearn_device_array` (22 words,
      MOJOLEARN_LAYOUT_DEVICE | dtype): the caller-owned device array path (a Program's run reads it device to device;
      every other method refuses it in words: a device request is never served by a host copy).
  kDLMetal 8 and every other device type: refused in words (no Metal buffer is lendable to a C caller).

THE DLPACK READ (dlpack.h, 64-bit): DLTensor = data @0, device_type int32 @8, device_id int32 @12, ndim int32 @16,
dtype {code u8 @20, bits u8 @21, lanes u16 @22}, shape int64* @24, strides int64* @32 (in ELEMENTS; NULL: compact C
order), byte_offset u64 @40. DLManagedTensor = DLTensor @0, manager_ctx @48, deleter @56. DLManagedTensorVersioned =
version {major u32 @0, minor u32 @4}, manager_ctx @8, deleter @16, flags u64 @24 (bit 0 READ_ONLY, bit 1 IS_COPIED,
bit 2 SUBBYTE_PADDED), DLTensor @32. A versioned tensor of a major version other than 1 is refused before its tensor is
read (the DLPack rule: an unknown major's layout is unknown). DLPack carries no byte order: its elements are native.

OWNERSHIP (decided from the DLPack contract): the core NEVER takes ownership of a managed tensor. Describing it and
every call that reads the descriptor BORROW it for that call, as every descriptor of this API is borrowed. The caller is
the DLPack consumer: it keeps the tensor alive until the call returns and then calls its deleter EXACTLY ONCE, itself
or through `dlpack_free` (capi mojolearn_dlpack_free, for a language that cannot call a C function pointer: Go, R,
MATLAB). Python never calls it: an unconsumed capsule's own destructor calls the deleter once when the capsule goes.

CARE: once per array per public call (a handful of word reads, at most eight axes); nothing per element.
"""
from core.admission_array import ADMIT_LAYOUT_STRIDED, ADMIT_STRIDED_WORDS, admission_item_bytes
from core.device_route import VENDOR_CUDA, VENDOR_HIP, DEVICE_ARRAY_WORDS
from core.checked_size import checked_mul  # lane w461 (safe input): a tensor's count and strides cannot wrap

#: capi MOJOLEARN_LAYOUT_DEVICE (core/member_host_door.mojo MEMBER_LAYOUT_DEVICE, restated: that module imports this
#: one's neighbours)
comptime DLPACK_LAYOUT_DEVICE = 16384
#: capi MOJOLEARN_DLPACK_VERSIONED: the pointer is a DLManagedTensorVersioned
comptime DLPACK_VERSIONED = 1
#: DLManagedTensorVersioned.flags bit 0
comptime _DL_FLAG_READ_ONLY = 1
#: the DLPack major version this reader knows
comptime _DL_MAJOR = 1

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _U16P = MutPointer[UInt16, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]

#: a DLManagedTensor's deleter (and a DLManagedTensorVersioned's): void (*)(self *)
comptime DLPackDeleter = def(Int) thin abi("C") -> NoneType


def dlpack_dtype(code: Int, bits: Int, lanes: Int) -> Int:
    """The MOJOLEARN_DTYPE_* word of a DLPack element type, -1 for one the core has no word for (a vector of lanes,
    a float8 / float6 / float4 type, an opaque handle, an odd width). Once per tensor."""
    if lanes != 1:
        return -1
    if code == 0:  # kDLInt
        return 10 if bits == 8 else (17 if bits == 16 else (2 if bits == 32 else (3 if bits == 64 else -1)))
    if code == 1:  # kDLUInt
        return 4 if bits == 8 else (18 if bits == 16 else (9 if bits == 32 else (19 if bits == 64 else -1)))
    if code == 2:  # kDLFloat
        return 6 if bits == 16 else (0 if bits == 32 else (1 if bits == 64 else -1))
    if code == 4:  # kDLBfloat
        return 7 if bits == 16 else -1
    if code == 5:  # kDLComplex
        return 11 if bits == 64 else (12 if bits == 128 else -1)
    if code == 6:  # kDLBool
        return 16 if bits == 8 else -1
    return -1


def _device_words(device_type: Int) -> String:
    if device_type == 8:
        return "Metal (kDLMetal 8): an Apple GPU array is copied to the host by its owner (PyTorch: .cpu())"
    return ("DLPack device type " + String(device_type) + ": the core reads host memory (kDLCPU, kDLCUDAHost, "
            + "kDLROCMHost) and CUDA / ROCm device memory")


def dlpack_describe(managed: Int, flags: Int, dst: Int, info: Int) raises:
    """The DLPack tensor at `managed` described into the 22 words at `dst` (module note): a `mojolearn_strided` for a
    host tensor, a `mojolearn_device_array` for a CUDA / ROCm one. `info` (4 int64 words): [0] the dtype word to pass
    with the descriptor (MOJOLEARN_LAYOUT_STRIDED, or MOJOLEARN_LAYOUT_DEVICE | dtype), [1] 1 when the tensor may be
    written in place (a versioned tensor without READ_ONLY; an unversioned one: DLPack 0.x has no read-only mark),
    [2] its rank, [3] 0. Refused in words, with nothing written: a NULL tensor, an unknown major version, a rank
    outside 0 .. 8, a NULL shape, a negative extent, an element type the core has no word for, a NULL data pointer of
    a non-empty tensor, a device the core cannot read. Borrowed; nothing is copied, nothing is released."""
    if managed == 0 or dst == 0 or info == 0:
        raise Error("ValueError: mojolearn_dlpack_describe: the tensor, the descriptor and info must not be NULL")
    var tensor = managed
    var writable = 1
    if (flags & DLPACK_VERSIONED) != 0:
        var major = Int(_U32P(unsafe_from_address=managed)[])
        var minor = Int(_U32P(unsafe_from_address=managed + 4)[])
        if major != _DL_MAJOR:
            raise Error("BufferError: a DLPack tensor of version " + String(major) + "." + String(minor)
                + ": the core reads DLPack version 1 (ask the producer for max_version=(1, 0))")
        if (Int(_U64P(unsafe_from_address=managed + 24)[]) & _DL_FLAG_READ_ONLY) != 0:
            writable = 0
        tensor = managed + 32
    var data = Int(_I64P(unsafe_from_address=tensor)[])
    var device_type = Int(_I32P(unsafe_from_address=tensor + 8)[])
    var device_id = Int(_I32P(unsafe_from_address=tensor + 12)[])
    var rank = Int(_I32P(unsafe_from_address=tensor + 16)[])
    var code = Int(_U8P(unsafe_from_address=tensor + 20)[])
    var bits = Int(_U8P(unsafe_from_address=tensor + 21)[])
    var lanes = Int(_U16P(unsafe_from_address=tensor + 22)[])
    var shape = Int(_I64P(unsafe_from_address=tensor + 24)[])
    var strides = Int(_I64P(unsafe_from_address=tensor + 32)[])
    var byte_offset = Int(_U64P(unsafe_from_address=tensor + 40)[])
    if rank < 0 or rank > 8:
        raise Error("ValueError: a DLPack tensor of " + String(rank) + " dimensions: the core takes 0 .. 8")
    if rank > 0 and shape == 0:
        raise Error("ValueError: a DLPack tensor of " + String(rank) + " dimensions with a NULL shape")
    var dtype = dlpack_dtype(code, bits, lanes)
    if dtype < 0:
        raise Error("TypeError: a DLPack tensor of type code " + String(code) + ", " + String(bits) + " bits, "
            + String(lanes) + " values per element: the core reads int8 .. int64, uint8 .. uint64, float16, "
            + "bfloat16, float32, float64, complex64, complex128 and bool elements, one value each")
    var item = admission_item_bytes(dtype)
    var host = device_type == 1 or device_type == 3 or device_type == 11
    var vendor = VENDOR_CUDA if (device_type == 2 or device_type == 13) else (VENDOR_HIP if device_type == 10 else -1)
    if not host and vendor < 0:
        raise Error("TypeError: a DLPack tensor on " + _device_words(device_type))
    var words = _I64P(unsafe_from_address=dst)
    var count = 1
    var span = 1  # lane w461: the compact strides' product below (an extent 0 counted as 1)
    var sp = _I64P(unsafe_from_address=shape)
    for a in range(rank):  # small-loop(the tensor's axes: at most 8)
        var extent = Int(sp[a])
        if extent < 0:
            raise Error("ValueError: a DLPack tensor with the negative extent " + String(extent))
        # lane w461 (safe input): the element count (a wrapped one passed the NULL data test) and the compact strides
        # written below cannot wrap; once per tensor, in this same loop over the axes
        count = checked_mul(count, extent, "a DLPack tensor's extents")
        span = checked_mul(span, max(extent, 1), "a DLPack tensor's extents")
    _ = checked_mul(span, item, "a DLPack tensor's byte count")
    if data == 0 and count > 0:
        raise Error("ValueError: a DLPack tensor of " + String(count) + " elements with a NULL data pointer")
    # nothing is written before every refusal above: the words now
    for w in range(ADMIT_STRIDED_WORDS):  # small-loop(the descriptor's 22 words)
        words[w] = 0
    words[0] = Int64(data + byte_offset)
    words[1] = Int64(dtype)
    words[2] = Int64(rank)
    if not host:
        words[3] = Int64(vendor)
        words[4] = Int64(device_id)  # word 5, the stream, stays 0: the caller synchronized its own stream
    var step = item
    var a = rank - 1
    while a >= 0:  # small-loop(the tensor's axes, last first)
        var extent = Int(sp[a])
        words[6 + a] = Int64(extent)
        if strides != 0:
            words[14 + a] = Int64(Int(_I64P(unsafe_from_address=strides)[a]) * item)  # elements -> bytes
        else:
            words[14 + a] = Int64(step)  # compact C order
        step *= max(extent, 1)
        a -= 1
    var out = _I64P(unsafe_from_address=info)
    out[0] = Int64(ADMIT_LAYOUT_STRIDED if host else (DLPACK_LAYOUT_DEVICE | dtype))
    out[1] = Int64(writable)
    out[2] = Int64(rank)
    out[3] = 0
    _ = DEVICE_ARRAY_WORDS  # (the device descriptor is the same 22 words: capi MOJOLEARN_DEVICE_ARRAY_WORDS)


def dlpack_free(managed: Int, flags: Int):
    """Call the tensor's deleter once (DLManagedTensor's @56, DLManagedTensorVersioned's @16), when it has one. The
    caller calls this exactly once per tensor, after the last call that reads it (module note: OWNERSHIP). Never
    raises; a NULL tensor or deleter does nothing."""
    if managed == 0:
        return
    var at = managed + (16 if (flags & DLPACK_VERSIONED) != 0 else 56)
    var code = Int(_I64P(unsafe_from_address=at)[])
    if code == 0:
        return
    var word = code
    var deleter = UnsafePointer(to=word).bitcast[DLPackDeleter]()[]
    _ = word
    deleter(managed)
