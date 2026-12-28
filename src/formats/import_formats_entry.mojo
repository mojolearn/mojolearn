# SPDX-License-Identifier: Apache-2.0
"""The import formats' function entry (lane FORMATS, 2026-12-06): one Python-free `NativeDescriptorCall` that
answers what Mojolearn imports, for the public function `supported_formats` (docs/plans/C_LIBRARY_PASS3_SPEC.md
section FORMATS; the function form of section 4 and ~/mojolearn-evidence/briefs-20261205/p3-f0-audit-RESULT.md).

A caller in any language asks at run time and gets the manifest text: the bytes of
capi/mojolearn_import_formats.json, which core/import_formats_table.mojo holds as IMPORT_FORMATS_MANIFEST (both
generated from core/schema/imports/*.json by tools/ops/gen_import_formats.py, so the answer is the installed
library's own list). The entry is the same on every column and mode (host code; no kernel, no device state).

THE OPERATION WORD: IMPORT_FORMATS_OP_MANIFEST (0), the only operation.
THE REQUEST (all words borrowed until return):
  addresses (IMPORT_FORMATS_ADDRESSES): 0 the manifest out, UTF-8 bytes (the function's DATA output `manifest`)
  ints (IMPORT_FORMATS_INTS): 0 its capacity in bytes (the output's `capacity`)
  floats: none
THE RESULT: the result word is the manifest's byte count (the DATA output's row count, `count: "result"`). A
capacity below it is refused in words (the generator keeps the manifest under IMPORT_FORMATS_MANIFEST_CAPACITY, the
output's bound, so a call through the function table never meets it).

Cost: one copy of the manifest (about 13 KB) per call; the function is asked once per adapter load, not in a loop.
Serial by nature (one copy).
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.import_formats_table import IMPORT_FORMATS_MANIFEST

comptime IMPORT_FORMATS_ABI = "mojolearn.import.formats.v1"
comptime IMPORT_FORMATS_OP_MANIFEST = 0
comptime IMPORT_FORMATS_OPERATION_COUNT = 1
comptime IMPORT_FORMATS_ADDRESSES = 1
comptime IMPORT_FORMATS_INTS = 1
comptime IMPORT_FORMATS_FLOATS = 0

#: The operation list a later tool reads to generate adapters (code, public name, the float word's parameter).
comptime IMPORT_FORMATS_OPERATIONS_TEXT = "0 supported_formats -"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def import_formats_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != IMPORT_FORMATS_ADDRESSES or np != IMPORT_FORMATS_INTS or nf != IMPORT_FORMATS_FLOATS
                or not aa or not pp or not result):
            raise Error("RuntimeError: import formats entry: the request layout differs")
        if operation != IMPORT_FORMATS_OP_MANIFEST:
            raise Error("RuntimeError: unknown import formats operation " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var text = String(IMPORT_FORMATS_MANIFEST)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: import formats entry: the manifest has " + String(length)
                + " bytes, the buffer holds " + String(q[unsafe_offset=0]))
        # audit FORMATS: both pointers untracked from their addresses, the form core/generation_buffers_impl.mojo:78-80
        # compiles (the lane's `src=bytes.unsafe_ptr()` was an immutable Span pointer, a form the tree never passes)
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
        _ = bytes
        _ = text  # the bytes are read through `src` up to here
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
