# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The way in without Python: an image's exported C resolver (lane
typed-core-L8, wave 3; docs/plans/PYTHON_OUT_OF_CORE.md, "The way in").

Today a caller finds a family entry through a process-wide `SharedSlot` that
an image publishes inside its CPython module init (core/entry_table.mojo
`entry_table_publish`, called from a binding's `build_*`). A caller with no
Python never runs that init. The resolver is the same lookup as a plain C
symbol of the image, `mojolearn_resolve<binding>` (generated beside the
image's PyInit by tools/merged_bindings.py from its NATIVE_RESOLVERS row):

    def mojolearn_resolve<binding>(abi: Int, family: Int, mode: Int,
        vendor: Int, operations: Int) abi("C") -> Int

`abi` NATIVE_RESOLVE_ABI; `family` a NATIVE_FAMILY_* code; `mode` the tier
(1 identical, 0 fast) and `vendor` (0 CPU, 1 Metal, 2 CUDA, 3 HIP) the key
the caller wants, as core/entry_table.mojo's; `operations` the operation
count the caller was written for. The answer: the family entry's
`NativeDescriptorCall` as a pointer word (> 0), or a refusal word (<= 0), the
same refusals `entry_table_resolve` raises, once, at resolution time.
Publication and lookup are metadata, with no numerical work to split.
"""
from core.native_descriptor_abi import NativeDescriptorCall

comptime NATIVE_RESOLVE_ABI = 1
#: Refusal words (never a pointer).
comptime NATIVE_RESOLVE_UNKNOWN = 0
comptime NATIVE_RESOLVE_ABI_DIFFERS = -1
comptime NATIVE_RESOLVE_KEY_DIFFERS = -2
comptime NATIVE_RESOLVE_OPERATIONS_DIFFER = -3
#: Vendor words, as core/entry_table.mojo's.
comptime NATIVE_VENDOR_CPU = 0
comptime NATIVE_VENDOR_METAL = 1
comptime NATIVE_VENDOR_CUDA = 2
comptime NATIVE_VENDOR_HIP = 3
#: Family codes: appended, never reused or renumbered.
comptime NATIVE_FAMILY_METRICS_REGRESSION = 1
comptime NATIVE_FAMILY_METRICS_CLASSIFICATION = 2
comptime NATIVE_FAMILY_METRICS_CLUSTERING = 3
comptime NATIVE_FAMILY_METRICS_RANKING = 4
comptime NATIVE_FAMILY_METRICS_CURVES = 5


def native_resolve_word(call: NativeDescriptorCall) -> Int:
    """The thin C pointer of `call` as one machine word (a caller reads it
    back with `MutPointer[NativeDescriptorCall, ...](unsafe_from_address=
    address of the word)[0]`, providers/python/neural_descriptor_pyapi_door.mojo's
    table read)."""
    var word = Pointer(to=call).unsafe_bitcast[Int]()[unsafe_offset=0]
    _ = call
    return word


def native_resolve_check(abi: Int, mode: Int, vendor: Int, operations: Int, image_mode: Int, image_vendor: Int,
                         family_operations: Int) -> Int:
    """The refusal word of a request this image's family answers, or 1 when
    it is admitted (the caller then returns the family's pointer word)."""
    if abi != NATIVE_RESOLVE_ABI:
        return NATIVE_RESOLVE_ABI_DIFFERS
    if mode != image_mode or vendor != image_vendor:
        return NATIVE_RESOLVE_KEY_DIFFERS
    if operations != family_operations:
        return NATIVE_RESOLVE_OPERATIONS_DIFFER
    return 1
