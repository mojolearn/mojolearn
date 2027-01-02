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
from core.admission_array import ADMIT_STRIDED_READ_ONLY  # lane w701: a read-only host tensor's mark
from core.device_route import VENDOR_CUDA, VENDOR_HIP, DEVICE_ARRAY_WORDS
from core.device_array_rule import DEVICE_ARRAY_OWN  # lane w880: a Session's own lend
from core.device_array_rule import DEVICE_LEND_KEEPS  # lane w1132: whose answer stays on the device
from core.interchange_out import dlpack_export_read_only  # lane w701a: a 0.x tensor this library lent read-only
from core.checked_size import checked_mul  # lane w461 (safe input): a tensor's count and strides cannot wrap
from core.text_utf8 import text_admitted  # lane w687: an array's name in a refusal of the direct form
from core.text_values import text_values_hold  # lane w712: a described TEXT array's bytes held to its count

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
    host tensor, a `mojolearn_device_array` for a CUDA / ROCm one. `info` (4 int64 words): [0] the dtype word the
    description is read with (MOJOLEARN_LAYOUT_STRIDED, or MOJOLEARN_LAYOUT_DEVICE | dtype), [1] 1 when the tensor may
    be written in place (a versioned tensor without READ_ONLY; an unversioned one, which has no such flag, unless this
    library exported it read-only: core/interchange_out.mojo `dlpack_export_read_only`),
    [2] its rank, [3] 0. Refused in words, with nothing written: a NULL tensor, an unknown major version, a rank
    outside 0 .. 8, a NULL shape, a negative extent, an element type the core has no word for, a NULL data pointer of
    a non-empty tensor, a device the core cannot read. Borrowed; nothing is copied, nothing is released. Lane w691
    (ABI 17): called only by the direct form's lowering below (`dlpack_lower_block`, `dlpack_lower_one`); the exported
    entry mojolearn_dlpack_describe and its `device_ok` argument are gone (a function's array takes the direct form)."""
    if managed == 0 or dst == 0 or info == 0:
        raise Error("ValueError: a DLPack tensor: the tensor, its description and info must not be NULL")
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
    elif dlpack_export_read_only(managed):
        writable = 0  # lane w701a: this library's own export of read-only bytes (a language's lent value)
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
        var extent = Int(sp[unsafe_offset=a])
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
        words[unsafe_offset=w] = 0
    words[unsafe_offset=0] = Int64(data + byte_offset)
    words[unsafe_offset=1] = Int64(dtype)
    words[unsafe_offset=2] = Int64(rank)
    if not host:
        words[unsafe_offset=3] = Int64(vendor)
        words[unsafe_offset=4] = Int64(device_id)
        # word 5 (lane w701a; the unused stream word of ABI 15's record, which only the core makes since lane w691): the
        # read-only mark of a device tensor, read where a call WRITES it in place (core/function_call.mojo
        # `_device_views`: nn.init's tensor); a reader takes the tensor as before
        if writable == 0:
            words[unsafe_offset=5] = Int64(ADMIT_STRIDED_READ_ONLY)
    elif writable == 0:
        words[unsafe_offset=4] = Int64(ADMIT_STRIDED_READ_ONLY)  # lane w701: read as any array; refused where the call writes it
    var step = item
    var a = rank - 1
    while a >= 0:  # small-loop(the tensor's axes, last first)
        var extent = Int(sp[unsafe_offset=a])
        words[unsafe_offset=6 + a] = Int64(extent)
        if strides != 0:
            words[unsafe_offset=14 + a] = Int64(Int(_I64P(unsafe_from_address=strides)[unsafe_offset=a]) * item)  # elements -> bytes
        else:
            words[unsafe_offset=14 + a] = Int64(step)  # compact C order
        step *= max(extent, 1)
        a -= 1
    var out = _I64P(unsafe_from_address=info)
    out[unsafe_offset=0] = Int64(ADMIT_LAYOUT_STRIDED if host else (DLPACK_LAYOUT_DEVICE | dtype))
    out[unsafe_offset=1] = Int64(writable)
    out[unsafe_offset=2] = Int64(rank)
    out[unsafe_offset=3] = 0
    _ = DEVICE_ARRAY_WORDS  # (the device descriptor is the same 22 words: capi MOJOLEARN_DEVICE_ARRAY_WORDS)


# ---- lane w687 (ABI 17; Andrew, 2026-12-23: "the device hand-over is done through the C ABI and MANAGED INSIDE THE
# MOJO CORE, with the least possible glue per language"): THE DIRECT FORM. An array's address is the DLPack managed
# tensor ITSELF, its dtype word MOJOLEARN_LAYOUT_DLPACK (32768) or-ed with MOJOLEARN_DLPACK_VERSIONED (1) for a
# DLManagedTensorVersioned and, where the caller lets the core write it, MOJOLEARN_ARRAY_INOUT (512); its rank and shape
# words are not read (the tensor states them). The C entry that receives it LOWERS it once, before any reader sees the
# call: `dlpack_describe` into words this call owns (a host tensor the strided descriptor, a CUDA / ROCm tensor the
# core's device record), the array's pointer, dtype word, rank and shape replaced in the call's own copy of its
# block; the description is freed when the entry returns, on every path (a Mojo value: the entry names it again after
# its body). The caller's block is never written. No struct of the interface changes: a new value of the existing dtype
# word. The core NEVER calls the producer's deleter (the DLPack consumer, the caller's owner object, does, once).
# Lane w691 (ABI 17): THE ONE WAY. A function's array takes the same form (mojolearn_function_call lowers its block,
# and its sizing call mojolearn_function_call_form, which now takes the arrays' addresses, lowers the same block to read
# each tensor's rank and extents: `dlpack_lower_sizing`); the exported description (mojolearn_dlpack_describe, a
# second way for host tensors) and the function refusal (`dlpack_function_refused`) are deleted.
# CARE: one compare per array per call on the dtype word (`dlpack_lower_block`'s first pass; a block with no DLPack
# entry is passed through as given: nothing copied, nothing allocated); the copy and the description are paid only by a
# call that gives a DLPack tensor, once per such array, outside every loop over rows or elements.

#: capi MOJOLEARN_LAYOUT_DLPACK: the array's address is a DLManagedTensor (with MOJOLEARN_DLPACK_VERSIONED in the low byte:
#: a DLManagedTensorVersioned)
comptime DLPACK_LAYOUT_DLPACK = 32768
#: capi MOJOLEARN_ARRAY_INOUT ("the core writes this array")
comptime _DLPACK_ARRAY_INOUT = 512
#: the words one lowered tensor owns: its 22-word description, then describe's 4 info words, the last two of which, read by
#: then, hold what the caller gave (lane w1452: `dlpack_given`): the direct form's word and the tensor's address
comptime _LOWERED_WORDS = 26
comptime _GIVEN_WORD = 24
comptime _GIVEN_TENSOR = 25


def _given_keep(desc: Int, managed: Int, word: Int):
    var words = _I64P(unsafe_from_address=desc)
    words[unsafe_offset=_GIVEN_WORD] = Int64(word)
    words[unsafe_offset=_GIVEN_TENSOR] = Int64(managed)


def dlpack_given(mut data: Int, mut word: Int):
    """The argument `data`, `word`, a tensor this library lowered (its record at `data`), as the caller gave it: for a call
    handed whole to another library of the process, which describes the tensor itself (lane w1452; a function's forward
    reads the caller's block for it, capi/mojolearn_core_capi.mojo `_forward_function`)."""
    var words = _I64P(unsafe_from_address=data)
    data = Int(words[unsafe_offset=_GIVEN_TENSOR])
    word = Int(words[unsafe_offset=_GIVEN_WORD])


def _c_name(keys: Int, i: Int) -> String:
    """Array `i`'s name in a refusal: the caller's key when it gave names, else "array <i>". Refusals only."""
    if keys != 0:
        var at = Int(_I64P(unsafe_from_address=keys)[unsafe_offset=i])
        if at != 0:
            var bytes = List[UInt8]()
            var src = _U8P(unsafe_from_address=at)
            var k = 0
            while src[unsafe_offset=k] != 0 and k < 256:  # small-loop(the bytes of one array name, at most 256 in a refusal)
                bytes.append(src[unsafe_offset=k])
                k += 1
            return text_admitted(bytes^)
    return "array " + String(i)


def _lowered_word(word: Int, info: Int, what: String, inout_refused: Bool) raises -> Int:
    """The dtype word a described tensor is passed with: describe's info[0], with MOJOLEARN_ARRAY_INOUT kept when the
    caller gave it. A read-only tensor (DLPack 1.x READ_ONLY: info[1] 0) given INOUT is refused in words where the core
    must write it (`inout_refused`: a block's output array) and taken read-only where writing is only allowed (a copy=False
    X: the core then copies, as for any read-only array)."""
    var out = _I64P(unsafe_from_address=info)
    var lowered = Int(out[unsafe_offset=0])
    if (word & _DLPACK_ARRAY_INOUT) != 0:
        if Int(out[unsafe_offset=1]) != 0:
            lowered |= _DLPACK_ARRAY_INOUT
        elif inout_refused:
            raise Error("ValueError: " + what + ": a DLPack tensor its producer marked read-only cannot be written by "
                + "the core (MOJOLEARN_ARRAY_INOUT): give a writable tensor")
    return lowered


def _direct_word_check(word: Int, what: String) raises:
    """The direct form's word carries MOJOLEARN_LAYOUT_DLPACK, optionally MOJOLEARN_DLPACK_VERSIONED and
    MOJOLEARN_ARRAY_INOUT, and nothing else (the tensor states its dtype and layout). Once per DLPack array."""
    if (word & ~(DLPACK_LAYOUT_DLPACK | DLPACK_VERSIONED | _DLPACK_ARRAY_INOUT)) != 0:
        raise Error("ValueError: " + what + ": a DLPack tensor's dtype word is MOJOLEARN_LAYOUT_DLPACK, with "
            + "MOJOLEARN_DLPACK_VERSIONED for a DLManagedTensorVersioned and MOJOLEARN_ARRAY_INOUT where the core may "
            + "write it; got " + String(word))


#: DESCRIBED TEXTS (lane w712): the element code TEXT (core/member_labels_types.mojo MEMBER_LABELS_TEXT) under the STRIDED
#: bit: the array's address is a `mojolearn_strided` whose `data` is the NUL-ended values back to back, whose extents say
#: how many there are and whose word `count` is their byte count. Only then can the core see that a text held a NUL
#: character (it would be read as two values), so the check every adapter made in its own words is made here once, where
#: a call's arrays enter, and every reader below sees the plain TEXT array it always read.
comptime _TEXT_CODE = 5
comptime _TEXT_DESCRIBED = ADMIT_LAYOUT_STRIDED | _TEXT_CODE
comptime _TEXT_DESCRIBED_MASK = ADMIT_LAYOUT_STRIDED | 255
#: set by the lowering in the word of a FUNCTION's described TEXT array of rank 2: its extents are rows x columns of
#: texts. A plain TEXT array of rank 2 is [values, bytes] (capi header), and once lowered the two would look alike
#: (the caller's-matrix bit of a member's y, core/member_present.mojo MEMBER_Y_MATRIX)
comptime LOWERED_TEXT_MATRIX = 4096


def _text_lowered(desc: Int, what: String, check: Bool) raises -> Int:
    """The values' address of the described TEXT array at `desc`, its bytes held to its extents
    (core/text_values.mojo `text_values_hold`: one read of the bytes across the cores) when `check`: the call reads the
    texts; its sizing ask reads none, so it checks none."""
    if desc == 0:
        raise Error("ValueError: " + what + ": the array descriptor is NULL")
    var w = _I64P(unsafe_from_address=desc)
    if Int(w[unsafe_offset=1]) != _TEXT_CODE or Int(w[unsafe_offset=4]) != 0:
        raise Error("ValueError: " + what + ": a described TEXT array's dtype word is MOJOLEARN_DTYPE_TEXT and its flags "
            + "0, got " + String(Int(w[unsafe_offset=1])) + " and " + String(Int(w[unsafe_offset=4])))
    if check:
        var rank = Int(w[unsafe_offset=2])
        if rank < 1 or rank > 2:
            raise Error("ValueError: " + what + ": texts are given as a vector or a matrix, got rank " + String(rank))
        var values = Int(w[unsafe_offset=6])
        if rank == 2:
            values = checked_mul(values, Int(w[unsafe_offset=7]), "a TEXT array's extents")
        text_values_hold(what, Int(w[unsafe_offset=0]), Int(w[unsafe_offset=5]), values)
    return Int(w[unsafe_offset=0])


struct DLPackLowered(Movable):
    """A call's array block as its readers see it (`dlpack_lower_block`): the caller's own addresses when no entry is a
    DLPack tensor, else this call's copies of the pointers, ranks, shape addresses and dtype words with each DLPack
    entry replaced by its description (`words`, owned here). Alive until the entry returns: the entry names it again
    after its body (`kept`). Lane w691: `element_dtypes` the dtype words a function's outputs are SIZED by
    (`dlpack_lower_sizing`: a strided descriptor's element dtype in place of its layout word; else `dtypes`)."""
    var arrays: Int
    var ranks: Int
    var shapes: Int
    var dtypes: Int
    var element_dtypes: Int
    var ptr_copy: List[Int]
    var rank_copy: List[Int64]
    var shape_copy: List[Int]
    var dtype_copy: List[Int64]
    var element_copy: List[Int64]
    var words: List[Int64]

    def __init__(out self, arrays: Int, ranks: Int, shapes: Int, dtypes: Int):
        self.arrays = arrays
        self.ranks = ranks
        self.shapes = shapes
        self.dtypes = dtypes
        self.element_dtypes = dtypes
        self.ptr_copy = List[Int]()
        self.rank_copy = List[Int64]()
        self.shape_copy = List[Int]()
        self.dtype_copy = List[Int64]()
        self.element_copy = List[Int64]()
        self.words = List[Int64]()

    def kept(self) -> Int:
        """Names the whole block after the call that read it (Mojo frees a value at its last use: every copy and
        description stays alive to here)."""
        return (len(self.ptr_copy) + len(self.rank_copy) + len(self.shape_copy) + len(self.dtype_copy)
                + len(self.element_copy) + len(self.words))


def dlpack_lower_block(n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int, dtypes: Int,
                       check_text: Bool = True, mark_matrix: Bool = False) raises -> DLPackLowered:
    """The array block of one C call (n entries: data addresses, int64 ranks, shape addresses, int64 dtype words; `keys`
    the names or 0) with every DLPack entry lowered (module note: THE DIRECT FORM), and every described TEXT entry
    (`_text_lowered`; `check_text` False for a sizing ask; `mark_matrix`, a function's call: rank 2 sets
    LOWERED_TEXT_MATRIX). A caller's own device record
    (MOJOLEARN_LAYOUT_DEVICE without MOJOLEARN_LAYOUT_DLPACK) is refused in words: a device array is given as its DLPack
    tensor, one public way. Two compares per entry for a block with none; refusals name the array."""
    var low = DLPackLowered(arrays, ranks, shapes, dtypes)
    if n <= 0 or dtypes == 0 or arrays == 0:
        return low^
    var dw = _I64P(unsafe_from_address=dtypes)
    var count = 0
    for i in range(n):  # small-loop(the call's arrays: two compares each)
        var word = Int(dw[unsafe_offset=i])
        if word >= 0 and (word & _TEXT_DESCRIBED_MASK) == _TEXT_DESCRIBED:
            count += 1
        elif word >= 0 and (word & (DLPACK_LAYOUT_DLPACK | DLPACK_LAYOUT_DEVICE)) != 0:
            if (word & DLPACK_LAYOUT_DLPACK) == 0:
                if (word & DEVICE_ARRAY_OWN) != 0:
                    continue  # lane w880: a Session's function node lends its own tensor, the record made already
                raise Error("ValueError: " + _c_name(keys, i) + ": a device array is given as its DLPack tensor "
                    + "(MOJOLEARN_LAYOUT_DLPACK, the DLManagedTensor's address where the array goes); the device "
                    + "record is the core's own")
            count += 1
    if count == 0:
        return low^
    var ap = _I64P(unsafe_from_address=arrays)
    low.ptr_copy = List[Int](capacity=n)
    low.rank_copy = List[Int64](capacity=n)
    low.shape_copy = List[Int](capacity=n)
    low.dtype_copy = List[Int64](capacity=n)
    for i in range(n):  # small-loop(the call's arrays: the block copied once, only when it holds a DLPack tensor)
        low.ptr_copy.append(Int(ap[unsafe_offset=i]))
        low.rank_copy.append(_I64P(unsafe_from_address=ranks)[unsafe_offset=i] if ranks != 0 else Int64(0))
        low.shape_copy.append(Int(_I64P(unsafe_from_address=shapes)[unsafe_offset=i]) if shapes != 0 else 0)
        low.dtype_copy.append(dw[unsafe_offset=i])
    low.words = List[Int64](length=count * _LOWERED_WORDS, fill=Int64(0))
    var base = Int(low.words.unsafe_ptr())
    var k = 0
    for i in range(n):  # small-loop(the call's arrays)
        var word = Int(low.dtype_copy[i])
        if word >= 0 and (word & _TEXT_DESCRIBED_MASK) == _TEXT_DESCRIBED:
            var texts = low.ptr_copy[i]
            low.ptr_copy[i] = _text_lowered(texts, _c_name(keys, i), check_text)
            low.rank_copy[i] = _I64P(unsafe_from_address=texts)[unsafe_offset=2]
            low.dtype_copy[i] = Int64((word & ~ADMIT_LAYOUT_STRIDED)
                                      | (LOWERED_TEXT_MATRIX if mark_matrix and low.rank_copy[i] == 2 else 0))
            low.shape_copy[i] = texts + 6 * 8  # the caller's descriptor's extents, borrowed as its data is
            continue
        if word < 0 or (word & DLPACK_LAYOUT_DLPACK) == 0:
            continue
        if (word & ~(DLPACK_LAYOUT_DLPACK | DLPACK_VERSIONED | _DLPACK_ARRAY_INOUT)) != 0:
            _direct_word_check(word, _c_name(keys, i))  # (raises: the name built on the refusal only)
        var managed = low.ptr_copy[i]
        if managed == 0:
            # lane w687a: the direct form's word with a NULL tensor is an owner that was freed or handed on before the
            # call (an absent optional array is NULL with an ordinary dtype word): refused here, once for ten runtimes
            raise Error("ValueError: " + _c_name(keys, i) + ": a DLPack tensor given as NULL (its owner was freed or "
                + "released before the call)")
        var desc = base + k * _LOWERED_WORDS * 8
        var info = desc + 22 * 8
        try:
            dlpack_describe(managed, word & DLPACK_VERSIONED, desc, info)
        except error:
            raise Error(String(error) + " (" + _c_name(keys, i) + ")")
        low.dtype_copy[i] = Int64(_lowered_word(word, info, _c_name(keys, i), True))
        low.ptr_copy[i] = desc
        low.rank_copy[i] = _I64P(unsafe_from_address=info)[unsafe_offset=2]
        _given_keep(desc, managed, word)
        low.shape_copy[i] = desc + 6 * 8  # the description's extents, words 6 .. 13
        k += 1
    low.arrays = Int(low.ptr_copy.unsafe_ptr())
    low.ranks = Int(low.rank_copy.unsafe_ptr())
    low.shapes = Int(low.shape_copy.unsafe_ptr())
    low.dtypes = Int(low.dtype_copy.unsafe_ptr())
    return low^


def dlpack_lower_sizing(n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int, dtypes: Int) raises -> DLPackLowered:
    """A FUNCTION's sizing block (mojolearn_function_call_form, lane w691: it takes the arrays' addresses as
    mojolearn_function_call does): `dlpack_lower_block` (a DLPack tensor's rank and extents read from the tensor, as
    the call reads them), and `element_dtypes` the words the outputs are sized by: a strided descriptor's element dtype
    (its word 1; a lowered host tensor's too) in place of its layout word, so an output that follows an input's dtype
    follows the elements (was each runtime's copy of the block's dtype words, "THE SIZING CALL'S DTYPE WORDS", in Go,
    Rust, Julia, Python, R, Lean, C++ and MATLAB). CARE: ONE compare per array for a block of dense arrays (nothing
    copied, nothing allocated); the copy of the words only for a block holding a strided, DLPack or device word.
    Lane w691a: such a word with `arrays` NULL is refused in words (its element dtype, or a tensor's shape, is behind
    the address the caller did not give; was: sized from the layout word as float32, silently)."""
    if n <= 0 or dtypes == 0:
        return DLPackLowered(arrays, ranks, shapes, dtypes)
    var dw = _I64P(unsafe_from_address=dtypes)
    var marked = -1
    for i in range(n):  # small-loop(the call's arrays: one compare each)
        var word = Int(dw[unsafe_offset=i])
        if word >= 0 and (word & (DLPACK_LAYOUT_DLPACK | DLPACK_LAYOUT_DEVICE | ADMIT_LAYOUT_STRIDED)) != 0:
            marked = i
            break
    if marked < 0:
        return DLPackLowered(arrays, ranks, shapes, dtypes)
    if arrays == 0:
        raise Error("ValueError: " + _c_name(keys, marked) + ": a strided descriptor or a DLPack tensor is sized from "
            + "its own words: give the block's addresses (arrays) to mojolearn_function_call_form")
    var low = dlpack_lower_block(n, keys, arrays, ranks, shapes, dtypes, False)
    var lw = _I64P(unsafe_from_address=low.dtypes)
    var ap = _I64P(unsafe_from_address=low.arrays)
    low.element_copy = List[Int64](capacity=n)
    for i in range(n):  # small-loop(the call's arrays)
        var word = Int(lw[unsafe_offset=i])
        var at = Int(ap[unsafe_offset=i])
        if word >= 0 and (word & ADMIT_LAYOUT_STRIDED) != 0 and at != 0:
            low.element_copy.append(_I64P(unsafe_from_address=at)[unsafe_offset=1])  # the descriptor's element dtype
        else:
            low.element_copy.append(lw[unsafe_offset=i])
    low.element_dtypes = Int(low.element_copy.unsafe_ptr())
    return low^


struct DLPackOne(Movable):
    """One array argument of a C call (X, y or sample_weight) as its readers see it (`dlpack_lower_one`): the caller's
    pointer and word, or this call's description of a DLPack tensor (`words`, owned here, alive until the entry
    returns)."""
    var data: Int
    var word: Int
    var words: List[Int64]

    def __init__(out self, data: Int, word: Int):
        self.data = data
        self.word = word
        self.words = List[Int64]()


def dlpack_lower_one(data: Int, word: Int, what: StaticString, check_text: Bool = True) raises -> DLPackOne:
    """X, y or sample_weight of one C call with a DLPack tensor lowered (module note: THE DIRECT FORM; INOUT on X means
    "may be written", so a read-only tensor is taken read-only), or described texts (`_text_lowered`; `check_text`
    False for a sizing ask). Two compares for any other argument; a caller's own device record refused as
    `dlpack_lower_block` refuses it, and a Session's own lend (DEVICE_ARRAY_OWN) passed on as it passes it."""
    var one = DLPackOne(data, word)
    if word >= 0 and (word & _TEXT_DESCRIBED_MASK) == _TEXT_DESCRIBED:
        one.data = _text_lowered(data, String(what), check_text)
        one.word = word & ~ADMIT_LAYOUT_STRIDED
        return one^
    if word < 0 or (word & (DLPACK_LAYOUT_DLPACK | DLPACK_LAYOUT_DEVICE)) == 0:
        return one^
    if data == 0:
        if (word & DLPACK_LAYOUT_DLPACK) != 0:
            # lane w687a: as `dlpack_lower_block`: a NULL tensor in the direct form is an owner freed before the call
            raise Error("ValueError: " + String(what) + ": a DLPack tensor given as NULL (its owner was freed or "
                + "released before the call)")
        return one^
    if (word & DLPACK_LAYOUT_DLPACK) == 0:
        if (word & DEVICE_ARRAY_OWN) != 0:
            # lane w887's hand-off, reached since lane w927 (needs B1 of lane w913c): a Session's estimator node lends
            # its own tensor by the ONE lending form, the record core/device_lent.mojo's callers made already
            # (core/device_array_rule.mojo `device_lend_record`), as `dlpack_lower_block` admits a function node's. It is the
            # core's own record on the session's context, so it has no DLPack word to check here; where it is read
            # (capi/mojolearn_core_capi.mojo `_strided_in`) admits it as X, in float32 only. Before, this
            # line's refusal met it first and every estimator node of a session on a GPU was refused or read the host.
            # A call without a device array has returned above: it pays nothing
            return one^
        raise Error("ValueError: " + String(what) + ": a device array is given as its DLPack tensor "
            + "(MOJOLEARN_LAYOUT_DLPACK); the device record is the core's own")
    _direct_word_check(word, String(what))
    one.words = List[Int64](length=_LOWERED_WORDS, fill=Int64(0))
    var desc = Int(one.words.unsafe_ptr())
    var info = desc + 22 * 8
    try:
        dlpack_describe(data, word & DLPACK_VERSIONED, desc, info)
    except error:
        raise Error(String(error) + " (" + String(what) + ")")
    one.word = _lowered_word(word, info, String(what), False)
    _given_keep(desc, data, word)
    one.data = desc
    return one^


def own_lend_dtype(record: Int) -> Int:
    """The element type of an array the SESSION lends (lane w1132c): one load."""
    return Int(_I64P(unsafe_from_address=record)[unsafe_offset=1])


def own_lend_matrix(record: Int, rows: Int, cols: Int, f64_too: Bool = False, i32_too: Bool = False,
                    c64_too: Bool = False) raises -> Int:
    """The device address of an X the SESSION lends an estimator (`dlpack_lower_one` passed its record on), admitted where
    the hand-off reads it (capi/mojolearn_core_capi.mojo `_strided_in`): a float32 matrix of the call's rows and columns.
    Refused in words else. Its y may be lent beside it (lane w1090: `own_lend_targets`), and its sample weights (lane
    w1090c: `own_lend_weights`; before, weights on a device beside it were refused here, "takes sample_weight as a host
    array", so a session brought them home for every weighted fit); weights given as a host array stay one (lane w930a).
    WHAT MAKES IT THE SESSION'S OWN (lane w927a): the bit DEVICE_ARRAY_OWN of its dtype word, which one function writes
    (core/device_array_rule.mojo `device_lend_word`), never a comparison of addresses: a foreign tensor that stands where one
    of the session's once stood is a DLPack tensor, whose word is held to MOJOLEARN_LAYOUT_DLPACK and its two marks
    (`_direct_word_check` refuses this bit beside them), and a device record without the bit is refused above. The words
    live through the call: they are a tensor of the graph that runs it. Once per call that is lent an X; no other pays.
    `f64_too` (lane w1132c): the estimator reads its X as given, so a float64 matrix, an earlier call's answer, is one too.
    `i32_too` (lane w1143, with `f64_too`): the caller makes float32 rows of an int32 or a float64 matrix, on the device.
    `c64_too` (lane w1178): a complex64 field, for the spherical transforms, whose slot holds two words an element."""
    var words = _I64P(unsafe_from_address=record)
    var rank = Int(words[unsafe_offset=2])
    var code = Int(words[unsafe_offset=1])
    if (code != 0 and not (f64_too and code == 1) and not (i32_too and code == 2) and not (c64_too and code == 11)) or (
            rank < 1 or rank > 8):  # (MOJOLEARN_DTYPE_F32, _F64, _I32, _C64; the ranks the method takes: the caller's test, lane w1183)
        raise Error("TypeError: X lent on the device (the session's own record) must be a float32 matrix; it is dtype code "
            + String(Int(words[unsafe_offset=1])) + " of rank " + String(rank))
    if rank == 1:
        # (lane w1150) a vector, which the call says has 0 further words or 1
        if Int(words[unsafe_offset=6]) != rows or cols > 1:
            raise Error("ValueError: X lent on the device (the session's own record) is a vector of "
                + String(Int(words[unsafe_offset=6])) + ", and the call says " + String(rows) + " x " + String(cols))
        return Int(words[unsafe_offset=0])
    var wide = 1
    for axis in range(1, rank):  # small-loop(X's axes after its rows: at most 7)
        wide *= Int(words[unsafe_offset=6 + axis])
    if Int(words[unsafe_offset=6]) != rows or wide != cols:
        raise Error("ValueError: X lent on the device (the session's own record) is " + String(Int(words[unsafe_offset=6])) + " x "
            + String(wide) + ", and the call says " + String(rows) + " x " + String(cols))
    return Int(words[unsafe_offset=0])


def own_lend_steps(record: Int) -> Int:
    """The time steps of an X the SESSION lends a recurrent network (audit w1108a): the second extent of a rows x steps x
    features record, which `own_lend_matrix` admits as rows of steps x features words; 0 for a matrix. Two loads."""
    var words = _I64P(unsafe_from_address=record)
    return Int(words[unsafe_offset=7]) if Int(words[unsafe_offset=2]) == 3 else 0


def own_lend_rank(record: Int) -> Int:
    """The rank of an X the SESSION lends, which the caller holds to the ranks the method takes (lane w1183). One load."""
    return Int(_I64P(unsafe_from_address=record)[unsafe_offset=2])


def own_lend_keeps(record: Int) -> Bool:
    """Whether the SESSION that lent this X keeps the call's answer on the device (core/device_array_rule.mojo
    DEVICE_LEND_KEEPS; lane w1132). One load."""
    return (Int(_I64P(unsafe_from_address=record)[unsafe_offset=5]) & DEVICE_LEND_KEEPS) != 0


def own_lend_keyword(record: Int, name: String, mut dtype: Int, mut count: Int, mut cols: Int) raises -> Int:
    """The device address of a method's keyword array the SESSION lends (lane w1183; core/member_keyword_slot.mojo): its
    element type into `dtype`, its elements into `count`, and into `cols` the elements behind each of its first axis (0: a
    vector). Refused in words else. Once per such array; no other call pays."""
    var words = _I64P(unsafe_from_address=record)
    dtype = Int(words[unsafe_offset=1])
    var rank = Int(words[unsafe_offset=2])
    if dtype < 0 or dtype > 2 or rank < 1 or rank > 8:  # (MOJOLEARN_DTYPE_F32, _F64, _I32)
        raise Error("TypeError: " + name + " lent on the device (the session's own record) must be float32, float64 or int32 "
            + "numbers; it is dtype code " + String(dtype) + " of rank " + String(rank))
    var wide = 1
    for axis in range(1, rank):  # small-loop(one array's axes: at most 8)
        wide *= Int(words[unsafe_offset=6 + axis])
    cols = wide if rank > 1 else 0
    count = Int(words[unsafe_offset=6]) * wide
    if count < 1:
        raise Error("ValueError: " + name + " lent on the device (the session's own record) holds no element")
    return Int(words[unsafe_offset=0])


def own_lend_weights(record: Int, rows: Int) raises -> Int:
    """The device address of a fit's sample weights the SESSION lends beside its X (lane w1090c; `own_lend_matrix`, whose
    mark makes them the session's own): `rows` float32 words, a vector. Refused in words else. Once per call that is lent
    its weights; no other pays."""
    var words = _I64P(unsafe_from_address=record)
    if Int(words[unsafe_offset=1]) != 0 or Int(words[unsafe_offset=2]) != 1:  # (MOJOLEARN_DTYPE_F32, a vector)
        raise Error("TypeError: sample_weight lent on the device (the session's own record) must be a float32 vector; "
            + "it is dtype code " + String(Int(words[unsafe_offset=1])) + " of rank " + String(Int(words[unsafe_offset=2])))
    if Int(words[unsafe_offset=6]) != rows or rows < 1:
        raise Error("ValueError: sample_weight lent on the device (the session's own record) holds "
            + String(Int(words[unsafe_offset=6])) + " weights, and the call says " + String(rows))
    return Int(words[unsafe_offset=0])


def own_lend_targets(record: Int, rows: Int, cols: Int, mut dtype: Int, mut rank: Int, f64_too: Bool = False) raises -> Int:
    """The device address of a fit's y the SESSION lends beside its X (lane w1090; `own_lend_matrix`, whose mark makes it the
    session's own): float32 or int32 words of the call's `rows` x `cols`, a vector or a matrix. Its element type and its
    rank into `dtype` and `rank`. Refused in words else. Once per call that is lent a y; no other pays. `f64_too` (lane w1132c):
    float64 words too, as `own_lend_matrix`'s."""
    var words = _I64P(unsafe_from_address=record)
    dtype = Int(words[unsafe_offset=1])
    rank = Int(words[unsafe_offset=2])
    if (dtype != 0 and dtype != 2 and not (f64_too and dtype == 1)) or rank < 1 or rank > 2:  # (MOJOLEARN_DTYPE_F32, _I32)
        raise Error("TypeError: y lent on the device (the session's own record) must be float32 or int32 numbers, a vector or "
            + "a matrix; it is dtype code " + String(dtype) + " of rank " + String(rank))
    var wide = Int(words[unsafe_offset=7]) if rank == 2 else 1
    if Int(words[unsafe_offset=6]) != rows or wide != cols or rows < 1 or cols < 1:
        raise Error("ValueError: y lent on the device (the session's own record) is " + String(Int(words[unsafe_offset=6])) + " x "
            + String(wide) + ", and the call says " + String(rows) + " x " + String(cols))
    return Int(words[unsafe_offset=0])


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
    var deleter = Pointer(to=word).unsafe_bitcast[DLPackDeleter]()[]
    _ = word
    deleter(managed)
