# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FUNCTION RESULT'S DIGEST OUTPUTS (lane core11, 2026-12-09; api-fix-RESULT.md "FOR core10" 2, core10-RESULT.md
item 3's design): an output declared with "digest": [names] (core/schema/functions/*.json; FunctionOutputSpec
.digest_of) is a TEXT field the CALL writes after the entry, the digest of those outputs' values: 64 lower-case hex
digits, the same walk `mojolearn.digest` gives a value (core/fitted_digest.mojo `fitted_digest_hex` over one archive
member per field, the members in name order). The old package answered `digest_` / `training_digest_` on
OptimizeResult / QPResult / QPInfo from Python rows (216b2387dc bindings/mojolearn/_digest_rows_optimize.py); the core
now answers them as RESULT fields, so every language reads the same text and no adapter hashes anything.

Each listed field is hashed as numpy describes it (its dtype word, its shape, its C-order bytes in place: a RESULT
field is row-major); a TEXT field as numpy's unicode array of its values; a listed field the call did not answer (an
absent output: minimize's jac under Nelder-Mead) is left out. The class word of the walk is the function's name.

CARE: once per call of a function that declares a digest (three optimize functions), after the entry; the arrays are
hashed in place (fitted_digest_hex's parallel chunks), no field is copied. Nothing for every other function (one Bool,
FunctionLayout.has_digest). Bits: a digest is new text; its value depends only on the answered fields, which are the
same bits on every column, so the text is too.
"""
from core.result_store import ResultArray
from core.native_archive_write import NativeArchiveMember, archive_unicode, archive_contiguous_strides
from core.fitted_digest import fitted_digest_hex
from core.runtime_digest_value import _code_points
from core.member_dtypes import (
    MEMBER_U8, MEMBER_I8, MEMBER_U32, MEMBER_BOOL, member_dtype_bytes, member_dtype_npy,
)
from core.member_schema_types import SCHEMA_DTYPE_TEXT
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST


@always_inline
def digest_reads_device(fields: List[ResultArray], names: List[String]) -> Bool:
    """Whether one of the fields `names` stays on the device (lane w922's finding, applied by lane w927): such a field's
    host bytes are a device record and not its numbers, so no digest is made over it (hashing it read past the buffer)
    and the call's other outputs stand. A CPU library holds no device field and compiles the answer False; a GPU library
    tests one flag a field, and compares names only for a field that is on the device. Once per digest output per call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        for f in range(len(fields)):  # small-loop(the RESULT's fields)
            if fields[f].on_device():
                for i in range(len(names)):  # small-loop(the digest's names: a handful)
                    if fields[f].name == names[i]:
                        return True
        return False


def _numpy_word(dtype: Int, mut width: Int) raises -> String:
    """numpy's dtype.str of a RESULT field's dtype and its element's bytes (THE ONE dtype table, core/member_dtypes.mojo; a flag
    output is a one-byte BOOL field, "|b1")."""
    if dtype <= MEMBER_U8 or dtype == MEMBER_I8 or dtype == MEMBER_U32 or dtype == MEMBER_BOOL:
        width = member_dtype_bytes(dtype)
        return member_dtype_npy(dtype)
    raise Error("TypeError: mojolearn core: a digest field of dtype code " + String(dtype) + " has no digest word")


def _shape_of(field: ResultArray) -> List[Int]:
    """The field's numpy shape (rank 0: (1,), as a numpy scalar is described in C order)."""
    var shape = List[Int]()
    if field.rank == 0:
        shape.append(1)
    elif field.rank == 1:
        shape.append(field.rows)
    elif field.rank == 2:
        shape.append(field.rows)
        shape.append(field.cols)  # (lane core-owed-e) rank 2: cols 0 is (rows, 0) (`is_zero_width`), never (rows, 1)
    else:
        for axis in range(field.rank):  # small-loop(the field's axes: at most 8)
            shape.append(field.extent(axis))
    return shape^


def _member_of(field: ResultArray) raises -> NativeArchiveMember:
    """One archive member of a RESULT field, its bytes in place (a TEXT field's values as numpy's unicode array)."""
    if field.dtype == SCHEMA_DTYPE_TEXT:
        var strings = List[List[UInt32]]()
        var start = 0
        for b in range(len(field.data)):  # small-loop(the field's text bytes: its NULs, once per digest)
            if field.data[b] == 0:
                var raw = List[UInt8](capacity=b - start)
                for k in range(start, b):  # small-loop(one value's bytes)
                    raw.append(field.data[k])
                strings.append(_code_points(raw))
                start = b + 1
        var member = archive_unicode(field.name, strings)
        var shape = List[Int](length=1, fill=len(strings)) if field.rank != 0 else List[Int](length=1, fill=1)
        member.strides = archive_contiguous_strides(shape, member.width, False)
        member.shape = shape^
        return member^
    var width = 0
    var word = _numpy_word(field.dtype, width)
    var shape = _shape_of(field)
    var count = 1
    for a in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[a]
    var strides = archive_contiguous_strides(shape, width, False)
    return NativeArchiveMember(field.name.copy(), word, shape^, strides^,
                               Int(field.data.unsafe_ptr()) if count > 0 else 0, count * width, width, List[UInt8]())


def function_digest_text(class_name: String, fields: List[ResultArray], names: List[String]) raises -> String:
    """The digest of the fields `names` of `fields` (module note): 64 hex digits. The names are taken in sorted order
    (a handful: one insertion pass); an absent one is left out. `fields` must outlive the call (the members read its
    bytes in place)."""
    var order = names.copy()
    for i in range(1, len(order)):  # small-loop(the digest's names: a handful)
        var j = i
        while j > 0 and order[j] < order[j - 1]:  # small-loop(one insertion step)
            var t = order[j].copy()
            order[j] = order[j - 1].copy()
            order[j - 1] = t^
            j -= 1
    var members = List[NativeArchiveMember]()
    for i in range(len(order)):  # small-loop(the digest's names)
        for f in range(len(fields)):  # small-loop(the RESULT's fields)
            if fields[f].name == order[i]:
                members.append(_member_of(fields[f]))
                break
    return fitted_digest_hex(class_name, members)


def function_digest_field(var name: String, hex: String) -> ResultArray:
    """The TEXT field of one digest: rank 0 (one str in every language), its bytes NUL-ended."""
    var data = List[UInt8](capacity=hex.byte_length() + 1)
    var b = hex.as_bytes()
    for i in range(len(b)):  # small-loop(64 hex digits)
        data.append(b[i])
    data.append(UInt8(0))
    return ResultArray(name^, SCHEMA_DTYPE_TEXT, 0, 1, 0, data^)
