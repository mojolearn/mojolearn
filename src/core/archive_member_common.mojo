# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE OF A MEMBER STATE, SHARED PART (lane P3-S1 SAVE-LOAD, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
section 6): what every format's save and load body (core/archive_member_<group>.mojo) needs around the ONE reader
(core/native_archive_reader.mojo `native_archive_<format>_plan`) and the ONE writer (core/native_archive_writer.mojo
`native_archive_<format>_members`, core/native_archive_write.mojo), so that a file the Python package saved loads
through C, and a file saved through C loads in the Python package: one format, one reader, one writer.

  archive_members_of(bytes, length)       the file's decoded members (core/native_archive_read.mojo: ZIP directory,
                                          inflate, CRC, npy headers, text cells), every member decoded or refused in
                                          its own words; a member of a dtype no Mojolearn array holds is refused here,
                                          as the Python loaders refuse it without NumPy (`_host_archive_admit`)
  archive_saved_text(members, name)       a saved text member as a String (the "format", "estimator" texts)
  archive_c_refusal(text, members, tables) a reader refusal with its marks filled for a caller with no path and no
                                          Python (core/native_archive_reader.mojo `archive_mark`): `W` the head
                                          "mojolearn: the model bytes", `R:` / `T:` the saved text's repr / str, `F:` /
                                          `I:` a float's / an int's repr, `S:` / `L:` a connected name table, `U` the mark
  archive_zip_bytes(members)              the file's BYTES: the ZIP framing the Python door writes to its file
                                          (bindings/classical_archive_door.mojo `_archive_pack_members`, the same
                                          records, local headers, central directory and footer, offsets from 0), so the
                                          bytes are the file Python's save writes for the same members
  archive_block(plan, state, block)       one exported block of a fitted state as a host view (no copy)
  archive_view_member(name, view, ...)    an archive member over an exported view's words (no copy here; the writer
                                          linearizes a strided view once, core/native_archive_write.mojo `prepare`)
  ArchiveLoad / ArchiveBlock              what a format's load body hands back: the schema estimator by name, its
                                          named values (the saved hyperparameters), the blocks to IMPORT, the class
                                          labels to restore, the fitted shape (O3)
  (archive_load_state(load, device)       THE ONE TAIL of every load is core/archive_load_state.mojo since lane
                                          w55-layers: it calls the host door, which no format body needs)

Bytes, not paths (spec section 6): the file is the caller's language's. Python-free; imports nothing of bindings/.
Cost: once per save or load, never per call or per row; the ZIP members are prepared (CRC, header) across the
host's cores (core/native_archive_write.mojo `archive_prepare`) and decoded across them
(core/native_archive_read.mojo); the member walk here is serial by nature (a handful of members a file).
"""
from std.memory import bitcast, unsafe_memcpy
from std.builtin.sort import sort
from core.checked_size import checked_mul
from core.native_archive_span import ArchiveSpan
from core.native_archive_copy import archive_copy_bytes
from core.native_archive_read import NativeArchiveDecoded, native_archive_read
from core.native_archive_reader import (
    NativeArchivePlan, ArchiveClass, archive_mark, archive_text_points, archive_array_dtype, archive_dtype_shown,
    archive_join, archive_i64, archive_f64, archive_i32, ARCHIVE_MODE_FAST, ARCHIVE_MODE_IDENTICAL,
)
from core.native_archive_unicode import archive_text_string
from core.native_archive_write import (
    NativeArchiveMember, NativeZipRecord, archive_prepare, archive_local, archive_central, archive_footer,
    archive_append, archive_uint, archive_owned, archive_unicode, archive_contiguous_strides,
)
from core.member_labels_types import MEMBER_LABELS_TEXT
from core.member_labels_types import MEMBER_TEXT_OBJECTS  # lane w22-core: the label form's mark (as core/member_meta_archive.mojo)
from core.member_lent import lent_owned  # lane LENT: the save reads a lent view into owned bytes
from core.member_host_surface import member_host_shape
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_HOME_HOST,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.abi.abi_core import member_keeps_label_dtype  # the label dtype mark's check (`archive_load_class_codes`)
# lane audit-roundtrip: the class-codes mark's two hooks live here, beside the class table they mark (the file entry and
# HostForest.from_file call the same functions)
from core.abi.abi_core import MEMBER_CAN_CLASSIFIER
from core.member_dtypes import member_dtype_npy
from core.native_archive_fields import native_archive_field_index
from core.native_archive_writer import archive_add_named
# (lane w55-layers: NO import of core/member_host_door.mojo, core/member_state_table.mojo or core/member_schema.mojo
# here: the load tail that needed them is core/archive_load_state.mojo, so a format body that imports this module for
# the reader, the writer and ArchiveLoad does not compile the host door)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberSchemaRecord
from core.saved_class_words import saved_class_word, saved_class_changed  # the file's schema word (`ARCHIVE_CLASS_SCHEMA`)
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.member_schema_types import (
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_ATTR_FIT_COPIED,
)
from core.member_schema_text import schema_repr_text, schema_float_repr


#: The CPython version whose npy header grammar the C library's reader follows (core/native_archive_npy.mojo
#: `python_minor` / `python_micro`: a dtype text's Unicode digits and a header literal's parse). Every file a
#: Mojolearn writer made (Python's or this library's) parses the same under every supported version: its header is
#: the ASCII `{'descr': ..., 'fortran_order': False, 'shape': (...), }` core/native_archive_write.mojo writes.
comptime ARCHIVE_C_PYTHON_MINOR = 12
comptime ARCHIVE_C_PYTHON_MICRO = 0

#: The head of a refusal the reader marks `W` (Python's loaders say `mojolearn: {path!r}`; a C caller hands bytes).
comptime ARCHIVE_C_WHERE: StaticString = "mojolearn: the model bytes"

#: The C API's device words (capi/mojolearn_core.h MOJOLEARN_DEVICE_*): a load's `device` as mojolearn_member_new's.
comptime ARCHIVE_DEVICE_GPU = 0
comptime ARCHIVE_DEVICE_CPU = 1
comptime ARCHIVE_DEVICE_DEFAULT = 2


# ---- the file's members ----

def archive_codec_classed(text: String) -> String:
    """A codec refusal with its exception class (lane doors-meta D7; ABI 11: every refusal begins with one). The
    ZIP / npy readers (core/native_archive_zip.mojo, native_archive_read.mojo) raise bare texts ("file is not a ZIP
    archive", "bad ZIP local file header"); the deleted door classed them as `_npz_error` did (e8b04101e1^
    bindings/archive_npz_door.mojo:86-91: "ValueError: mojolearn: " before any text that did not already begin
    "mojolearn: " or "MemoryError:"). A text that already names its class (the readers' NotImplementedError /
    RuntimeError ones, "MemoryError: ...") is kept; one beginning "mojolearn: " gains the class word only. Once per
    refused load, never on a load that succeeds."""
    var colon = text.find(": ")
    if colon > 0:
        var head = String(text[byte=0:colon])
        if head.find(" ") < 0 and (head.endswith("Error") or head.endswith("Exception") or head.endswith("Warning")):
            return text.copy()
    if text.startswith("mojolearn: "):
        return "ValueError: " + text
    return "ValueError: mojolearn: " + text


def _codec_read(bytes: Int, length: Int) raises -> List[NativeArchiveDecoded]:
    """`native_archive_read` over the model bytes, its refusals classed (`archive_codec_classed`). One try around
    the one read; nothing added on a load that succeeds."""
    try:
        return native_archive_read(ArchiveSpan(bytes, length), ARCHIVE_C_PYTHON_MINOR, ARCHIVE_C_PYTHON_MICRO)
    except error:
        raise Error(archive_codec_classed(String(error)))


def archive_members_of(bytes: Int, length: Int) raises -> List[NativeArchiveDecoded]:
    """The decoded members of the model file `bytes[0 .. length)` (borrowed for the call; a stored member's payload
    is a view of these bytes, an inflated one owns its bytes), each refused in its own words. A numeric member of a
    dtype no Mojolearn array holds is refused as the Python loaders refuse it when NumPy is absent (no file a
    Mojolearn writer made holds one)."""
    if length < 0 or (length > 0 and bytes == 0):
        raise Error("ValueError: mojolearn: the model bytes are NULL with length " + String(length))
    var members = _codec_read(bytes, length)
    for i in range(len(members)):  # small-loop(members): the file's members, once per load
        if members[i].layout.kind == 0 and not archive_array_dtype(members[i].layout.dtype):
            raise Error("TypeError: mojolearn: model field '" + members[i].name + "' has dtype "
                + members[i].layout.dtype + ", which no Mojolearn array holds (NumPy is not part of the C library)")
    return members^


def archive_saved_text(members: List[NativeArchiveDecoded], name: String) raises -> String:
    """The saved text member `name` as a String (`str()` of `_archive_string`); refused in the reader's words when it
    is absent, empty or not text."""
    return archive_text_string(archive_text_points(members, name, False, 0))


def archive_saved_mode(members: List[NativeArchiveDecoded]) raises -> Int:
    """The saved numeric mode (1 identical, 0 fast; core/member_route_rule.mojo's words), refused in the reader's
    words when it is neither."""
    var text = archive_saved_text(members, "numeric_mode")
    if text == "identical":
        return 1
    if text == "fast":
        return 0
    raise Error("ValueError: mojolearn: invalid saved numeric_mode " + schema_repr_text(text))


def archive_mode_of_plan(flags: Int) -> Int:
    """A reader plan's mode bits (ARCHIVE_MODE_*) as the route's mode word (1 identical, 0 fast; -1 not read)."""
    if (flags & ARCHIVE_MODE_IDENTICAL) != 0:
        return 1
    if (flags & ARCHIVE_MODE_FAST) != 0:
        return 0
    return -1


def archive_c_ancestry(members: List[NativeArchiveDecoded]) raises -> ArchiveClass:
    """The loading class as the reader checks it, for a C load: the class the file names (a C caller asks for no
    class: the file says which estimator it holds), no layout refusal."""
    var names = List[String]()
    names.append(archive_saved_text(members, "estimator"))
    return ArchiveClass(names^, String(""))


def _sorted_repr(table: List[String]) -> String:
    """`repr(sorted(table))` of a connected name table (Python's list repr of its sorted strs)."""
    var names = table.copy()
    sort(names)
    var shown = List[String]()
    for i in range(len(names)):  # small-loop(a fixed name table)
        shown.append(schema_repr_text(names[i]))
    return "[" + archive_join(shown, ", ") + "]"


def _list_repr(table: List[String]) -> String:
    """`repr(list(table))` (in the table's own order)."""
    var shown = List[String]()
    for i in range(len(table)):  # small-loop(a fixed name table)
        shown.append(schema_repr_text(table[i]))
    return "[" + archive_join(shown, ", ") + "]"


def archive_c_refusal(text: String, members: List[NativeArchiveDecoded], tables: List[List[String]]) -> String:
    """The reader's refusal `text` with its marks filled for a C caller (the Python door's
    `host_archive_refusal_in`, bindings/host_archive_native_door.mojo, with the path's place taken by
    ARCHIVE_C_WHERE). Only the reader's own placeholders are replaced; anything else between two marks stays
    verbatim. Failure path only."""
    var mark = archive_mark()
    if text.find(mark) < 0:
        return text.copy()
    var parts = text.split(mark)
    var result = String("")
    for i in range(len(parts)):  # small-loop(parts): the marks of one refusal
        var part = String(parts[i])
        if i % 2 == 0:
            result += part
            continue
        if i == len(parts) - 1:
            result += mark + part  # an unclosed mark is text
            continue
        var pieces = part.split(":")
        var kind = String(pieces[0]) if len(pieces) == 2 else String("")
        var arg = String(pieces[1]) if len(pieces) == 2 else String("")
        try:
            if part == "W":
                result += String(ARCHIVE_C_WHERE)
            elif part == "U":
                result += mark
            elif kind == "F":
                result += schema_float_repr(bitcast[DType.float64](Int64(atol(arg))))
            elif kind == "I":
                result += String(Int(bitcast[DType.float64](Int64(atol(arg)))))
            elif kind == "T":
                result += archive_saved_text(members, arg)
            elif kind == "R":
                result += schema_repr_text(archive_saved_text(members, arg))
            elif kind == "S" and Int(atol(arg)) < len(tables):
                result += _sorted_repr(tables[Int(atol(arg))])
            elif kind == "L" and Int(atol(arg)) < len(tables):
                result += _list_repr(tables[Int(atol(arg))])
            else:
                result += mark + part + mark
        except:
            result += mark + part + mark
    return result^


# ---- the file's bytes ----

def archive_zip_bytes(mut members: List[NativeArchiveMember]) raises -> List[UInt8]:
    """The model file's bytes for `members` (already in name order, the writers' order): each member's record
    (header and CRC: core/native_archive_write.mojo `archive_prepare`, across the host's cores), then the local
    header and the member's words in order, the central directory, the footer: the bytes
    bindings/classical_archive_door.mojo `_archive_pack_members` writes into a new file (whose first offset is 0).
    The members' borrowed words (an exported block) must stay alive until this returns."""
    var records = archive_prepare(members)
    var total = 0
    for i in range(len(records)):  # small-loop(members): the file's members, sizes only
        total += 30 + len(records[i].filename) + records[i].size + 46 + len(records[i].filename) + 12
    var bytes = List[UInt8](capacity=total + 22)
    for i in range(len(records)):  # driver-loop: over the archive members, dependent offsets
        var header = archive_local(records[i], len(bytes))
        archive_append(bytes, header)
        if members[i].size > 0:
            var at = len(bytes)
            bytes.resize(at + members[i].size, 0)
            unsafe_memcpy(dest=bytes.unsafe_ptr().unsafe_offset(at),
                src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=members[i].source), count=members[i].size)
    var directory = len(bytes)
    for i in range(len(records)):  # driver-loop: over the archive members, the central directory
        archive_append(bytes, archive_central(records[i]))
    var end = len(bytes)
    archive_append(bytes, archive_footer(len(records), directory, end))
    _ = members
    _ = records
    return bytes^


# ---- a fitted state's blocks ----

def archive_block(plan: MemberPlan, state: Int, block: Int, est: String) raises -> MemberMatrix:
    """Block `block` (a name, MEMBER_BLOCK_*) of the fitted `state` as a host view (no copy; valid until the state's
    next fit, import or free). An unfitted state is refused here, in the member's words."""
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.given() and call.dst.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: " + est + " exports block " + String(block)
            + " off the host; its model file is written from host words")
    return call.dst


def archive_block_count(plan: MemberPlan, state: Int) raises -> Int:
    """The fitted state's exported block count (MEMBER_BLOCK_BY_INDEX 0's `out_cols`)."""
    var call = MemberCall(plan.route, state)
    call.block = 0
    call.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.out_cols


def archive_f64_at(view: MemberMatrix, index: Int, est: String) raises -> Float64:
    """Element `index` (row-major) of a float64 host view."""
    if view.dtype != MEMBER_F64 or not view.given() or index < 0 or index >= view.rows * view.cols:
        raise Error("RuntimeError: mojolearn core: " + est + "'s model file reads float64 word " + String(index)
            + " of a block of " + String(view.rows) + " x " + String(view.cols) + " (dtype " + String(view.dtype) + ")")
    var cols = view.cols if view.cols > 0 else 1
    var at = view.data + (view.offset * view.stride + (index // cols) * view.stride + index % cols) * 8
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[]


def archive_dtype_word(dtype: Int) raises -> String:
    """The npy dtype word of a member dtype."""
    if dtype > MEMBER_U8:
        raise Error("RuntimeError: mojolearn core: a fitted block of dtype " + String(dtype) + " has no npy word")
    return member_dtype_npy(dtype)


def archive_view_member(name: String, view: MemberMatrix, var shape: List[Int]) raises -> NativeArchiveMember:
    """An archive member named `name` over the words of a host view in place (no copy here), of shape `shape` (the
    format's: a vector (n,) of a 1 x n or n x 1 view, a matrix (rows, cols)), its dtype the view's. A strided view is
    linearized once by the writer (`NativeArchiveMember.prepare`)."""
    var width = view.element_bytes()
    var rows = view.rows if view.given() else 0
    var cols = view.cols if view.cols > 0 else 0
    var count = 1
    for k in range(len(shape)):  # small-loop(rank): the member's dimensions
        count *= shape[k]
    if count != rows * cols:
        raise Error("RuntimeError: mojolearn core: model field " + name + " of " + String(count) + " values is a "
            + String(rows) + " x " + String(cols) + " block")
    var strides = List[Int]()
    if len(shape) == 2 and rows > 0:
        strides.append(view.stride * width)
        strides.append(width)
    elif len(shape) == 1 and rows > 1 and cols == 1:
        strides.append(view.stride * width)  # a column: one word a row
    elif len(shape) == 1 and rows > 1 and view.stride != cols:
        raise Error("RuntimeError: mojolearn core: model field " + name + " is a vector of a strided "
            + String(rows) + " x " + String(cols) + " block")
    else:
        strides = List[Int](length=len(shape), fill=width)
        var step = width
        for axis in range(len(shape) - 1, -1, -1):  # small-loop(rank): C-order strides
            strides[axis] = step
            step *= shape[axis]
    var first = view.data + view.offset * view.stride * width if rows > 0 else 0
    return NativeArchiveMember(name.copy(), archive_dtype_word(view.dtype), shape^, strides^, first,
                               rows * cols * width, width, List[UInt8]())


def archive_f64_scalar(name: String, value: Float64) -> NativeArchiveMember:
    """A `<f8` member of shape (1,) holding `value` (the formats' one-value float members)."""
    var bytes = List[UInt8]()
    archive_uint(bytes, bitcast[DType.uint64](value), 8)
    return archive_owned(name, String("<f8"), List[Int](length=1, fill=1), 8, bytes^)


def archive_i64_vector(name: String, words: List[Int]) -> NativeArchiveMember:
    """A `<i8` vector member (the class tables, index vectors) of `words`."""
    var bytes = List[UInt8](capacity=8 * len(words))
    for i in range(len(words)):  # small-loop(the vector's words, once per save)
        archive_uint(bytes, bitcast[DType.uint64](Int64(words[i])), 8)
    return archive_owned(name, String("<i8"), List[Int](length=1, fill=len(words)), 8, bytes^)


# ---- the schema state's named values ----

def archive_named_value(record: MemberSchemaRecord, name: String) raises -> SchemaValue:
    """The value the state was made with for parameter `name` (its schema default when not given)."""
    for k in range(len(record.keys)):  # small-loop(the named values of one state, once per save)
        if record.keys[k] == name:
            # SAVE writes the bytes (lane LENT): a LENT view is read into an owned value here; a loaded state owns it
            return lent_owned(record.values[k])
    ref e = schema_estimator_ref(record.index)[]
    for p in range(len(e.params)):  # small-loop(the estimator's parameters, once per save)
        if e.params[p].name == name:
            return e.params[p].default_value.copy()
    raise Error("RuntimeError: mojolearn core: " + record.name + " has no parameter " + name + " to save")


def archive_param_text(record: MemberSchemaRecord, name: String, codes: List[String]) raises -> String:
    """Parameter `name`'s saved TEXT, as the save schema's `choice` step writes it (bindings/archive_schema_native_door.mojo
    `_schema_choice`): the str given, as given; an int code by the format's saved-name table `codes`."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT and Int(value.integer) >= 0 and Int(value.integer) < len(codes):
        return codes[Int(value.integer)].copy()
    raise Error("ValueError: mojolearn " + record.name + ".save: " + name + " holds a value whose saved name the "
        + "format does not give")


def archive_enum_table(record_index: Int, name: String, mut names: List[String], mut codes: List[Int]) raises:
    """The name -> code table of parameter `name` of schema estimator `record_index` (its spellings, or those of the
    first union form that has spellings): the table the Python door connects to its loader (`host_archive_table` of
    the class's dict), read from the one schema."""
    ref e = schema_estimator_ref(record_index)[]
    for p in range(len(e.params)):  # small-loop(the estimator's parameters, once per load)
        ref param = e.params[p]
        if param.name != name:
            continue
        if len(param.spellings) > 0:
            for k in range(len(param.spellings)):  # small-loop(a fixed name table)
                names.append(param.spellings[k].copy())
                codes.append(Int(param.codes[k]))
            return
        for f in range(len(param.forms)):  # small-loop(the union's forms)
            if len(param.forms[f].spellings) > 0:
                for k in range(len(param.forms[f].spellings)):  # small-loop(a fixed name table)
                    names.append(param.forms[f].spellings[k].copy())
                    codes.append(Int(param.forms[f].codes[k]))
                return
    raise Error("RuntimeError: mojolearn core: " + e.name + "'s schema gives no name table for " + name)


def archive_fitted(plan: MemberPlan, state: Int, text: String) raises:
    """The save schema's first step (`need_set` of the fitted array): an unfitted state is refused in the Python
    save's words `text` (one export, no copy)."""
    var call = MemberCall(plan.route, state)
    call.block = 0
    call.flags = MEMBER_BLOCK_BY_INDEX
    try:
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    except:
        raise Error(text)


def archive_word(record: MemberSchemaRecord, index: Int) raises -> Float64:
    """NEW word `index` the state was made with (core/member_schema_state.mojo `words`)."""
    if index < 0 or index >= len(record.words):
        raise Error("RuntimeError: mojolearn core: " + record.name + "'s model file reads NEW word " + String(index)
            + " of " + String(len(record.words)))
    return record.words[index]


def archive_word_int(record: MemberSchemaRecord, index: Int) raises -> Int:
    """NEW word `index` as Python's int() of it (toward zero)."""
    return Int(archive_word(record, index))


def archive_word_bits(record: MemberSchemaRecord, index: Int) raises -> Int:
    """NEW word `index` holding an int64's BITS (a seed packed whole, SCHEMA_PACK_WORD_BITS)."""
    return Int(bitcast[DType.int64](archive_word(record, index)))


def archive_is_fast(plan: MemberPlan) -> Bool:
    """The state runs in the fast numeric mode (its saved `numeric_mode` is then 'fast')."""
    return plan.route.mode == 0


def archive_value_int(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def archive_value_float(value: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, value, String(""))


def archive_value_bool(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def archive_value_text(text: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text.copy())


def archive_value_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def archive_value_whole(value: SchemaValue) raises:
    """A named value read from a file or a state blob holds what its kind says, in the form the C library decodes a
    caller's (capi `_c_named`): every reader then indexes it freely. An ARRAY of `cols` columns has whole rows and, when
    it carries exact integers, one for each element; a DICT of text keys has a number for each key (and a text for each,
    when it carries texts); a BYTES value has a length for each item, within the item; an ESTIMATOR_LIST names every
    estimator or none. A few compares per saved value, once per load; a pass over a BYTES value's items only. (A TREE:
    core/member_param_tree.mojo `tree_check`.)"""
    var whole = True
    if value.kind == SCHEMA_VALUE_ARRAY:
        whole = (value.cols >= 0 and (value.cols == 0 or len(value.numbers) % value.cols == 0)
                 and (len(value.exact) == 0 or len(value.exact) == len(value.numbers)))
    elif value.kind == SCHEMA_VALUE_DICT:
        whole = (len(value.keys) <= len(value.numbers) and (len(value.texts) == 0 or len(value.texts) >= len(value.keys)))
    elif value.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        whole = len(value.keys) == 0 or len(value.keys) == len(value.handles)
    elif value.kind == SCHEMA_VALUE_BYTES:
        whole = len(value.exact) == len(value.texts)
        if whole:
            for k in range(len(value.texts)):  # small-loop(the items of one saved byte-string value, once per load)
                if value.exact[k] < 0 or Int(value.exact[k]) > value.texts[k].byte_length():
                    whole = False
                    break
    if not whole:
        raise Error("ValueError: mojolearn: the model bytes are malformed: a saved value of kind " + String(value.kind)
            + " does not hold the elements it says")


def archive_shape_whole(shape: List[Int], held: Int) raises:
    """A saved fitted shape [features, outputs, classes]: sizes (-1: not said), the classes at most `held`, the bytes the
    model's arrays take (a read of classes_ of a fit on class codes lists them), and within int32, which class codes are.
    Three compares, once per load."""
    for k in range(len(shape)):  # small-loop(the three fitted-shape words)
        if shape[k] < -1 or (k == 2 and shape[k] > min(held, 2147483647)):
            raise Error("ValueError: mojolearn: the model bytes are malformed: the fitted shape holds " + String(shape[k]))


# ---- what a format's load body hands back ----

struct ArchiveBlock(Movable):
    """One block to IMPORT into the loaded state: `rows` x `cols` of member dtype `dtype`, dense row-major, at
    `data` (a decoded member's payload, which the caller keeps alive until the load returns) or in `owned`."""
    var block: Int
    var data: Int
    var rows: Int
    var cols: Int
    var dtype: Int
    var owned: List[UInt8]

    def __init__(out self, block: Int, data: Int, rows: Int, cols: Int, dtype: Int):
        self.block = block
        self.data = data
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.owned = List[UInt8]()

    def __init__(out self, block: Int, rows: Int, cols: Int, dtype: Int, var owned: List[UInt8]):
        self.block = block
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.owned = owned^
        self.data = Int(self.owned.unsafe_ptr()) if len(self.owned) > 0 else 0


def archive_member_dtype(member: NativeArchiveDecoded) raises -> Int:
    """The member dtype of a decoded numeric member."""
    var d = member.layout.dtype
    if d == "<f4":
        return MEMBER_F32
    if d == "<f8":
        return MEMBER_F64
    if d == "<i4":
        return MEMBER_I32
    if d == "<i8":
        return MEMBER_I64
    if d == "|u1" or d == "<u1" or d == "|b1":
        return MEMBER_U8
    raise Error("TypeError: mojolearn: model field '" + member.name + "' has dtype " + archive_dtype_shown(member)
        + ", which no fitted block of the C library holds")


def archive_block_of(block: Int, member: NativeArchiveDecoded, rows: Int, cols: Int) raises -> ArchiveBlock:
    """A decoded member as an import block of `rows` x `cols` (its element count): its payload borrowed in place
    when it is in C order (every file a Mojolearn writer made), else its elements copied once into C order (a
    Fortran-ordered member of rank >= 2: the old loaders reordered it the same way, `_archive_exact`)."""
    var dtype = archive_member_dtype(member)
    var count = member.layout.count
    # UNTRUSTED (lane AUDIT-P3-S1): `rows` / `cols` come from the file's meta words; two negative extents multiply to
    # a positive count, and two large ones wrap to a small one
    if checked_mul(rows, cols, "a model field's block") != count:
        raise Error("RuntimeError: mojolearn core: model field '" + member.name + "' holds " + String(count)
            + " values, its block " + String(rows) + " x " + String(cols))
    if not member.layout.fortran or len(member.layout.shape) < 2:
        return ArchiveBlock(block, member.layout.payload.address if count > 0 else 0, rows, cols, dtype)
    var width = member.layout.width
    var bytes = List[UInt8](length=member.layout.payload.size, fill=0)
    if count > 0:
        # the one gather of a strided array into C order, over the host's cores (was a serial walk with a list an element)
        archive_copy_bytes(member.layout.payload.address, member.layout.shape,
                           archive_contiguous_strides(member.layout.shape, width, True), count, width,
                           Int(bytes.unsafe_ptr()))
    return ArchiveBlock(block, rows, cols, dtype, bytes^)


def archive_block_f64(block: Int, words: List[Float64]) -> ArchiveBlock:
    """An import block of float64 words (1 x n), owned (a family's SCALARS block built from saved meta words)."""
    var bytes = List[UInt8](capacity=8 * len(words))
    for i in range(len(words)):  # small-loop(the block's words, once per load)
        archive_uint(bytes, bitcast[DType.uint64](words[i]), 8)
    return ArchiveBlock(block, 1 if len(words) > 0 else 0, len(words), MEMBER_F64, bytes^)


def archive_block_f32(block: Int, words: List[Float64], rows: Int, cols: Int) -> ArchiveBlock:
    """An import block of float32 words (each float64 rounded once to binary32), `rows` x `cols`, owned."""
    var bytes = List[UInt8](capacity=4 * len(words))
    for i in range(len(words)):  # small-loop(the block's words, once per load)
        archive_uint(bytes, UInt64(bitcast[DType.uint32](Float32(words[i]))), 4)
    return ArchiveBlock(block, rows, cols, MEMBER_F32, bytes^)


struct ArchiveLoad(Movable):
    """What a format's load body hands the one tail (`archive_load_state`): the schema estimator `estimator` (its
    Python class name, as the file says), the named values to make it with (the saved hyperparameters), the blocks
    to import in order, the class count of a classifier (with the last block), the class labels to restore
    (`labels_dtype` MEMBER_F64 / MEMBER_I64, `labels` their 8-byte words; none: a clusterer, regressor or
    transformer), the fitted shape [features, outputs, classes] (O3: kept in the record for a family whose member has
    no shape reading of its own; empty: the member reads its own) and the saved numeric mode (1 / 0)."""
    var estimator: String
    var keys: List[String]
    var values: List[SchemaValue]
    var blocks: List[ArchiveBlock]
    var classes: Int
    # lane labels-2d: a classifier of several outputs (the k-NN file's): each output's class count, handed to the
    # completing import as `call.class_counts`; `labels` then holds the outputs' labels one output after the other,
    # kept one table per output. Empty (no heap) for every other load
    var class_counts: List[Int]
    var labels_dtype: Int
    # lane w22-core: TEXT classes of a fit on object labels (the file's `ARCHIVE_TEXT_OBJECTS` mark); False otherwise
    var text_objects: Bool
    # the dtype of the fit's numeric labels (the file's `ARCHIVE_LABELS_DTYPE` mark), given to the loaded record's
    # y_dtype by `archive_load_state`; -1 for a file without the mark (an older file, an imported ONNX model, a file of
    # text labels or of no labels): the loaded state then answers in the stored dtype, int64 or float64
    var y_dtype: Int
    var labels_count: Int
    var labels: List[UInt8]
    var shape: List[Int]
    var mode: Int
    # (lane AUDIT-P3-S1) the public attributes the file does NOT hold, which the Python package's loaded model
    # therefore lacks (its load sets none of them): after the load each is refused in Python's words
    # ("AttributeError: '<Class>' object has no attribute '<name>'", core/member_schema_run.mojo through
    # MemberSchemaRecord.absent_attributes) instead of answering the placeholder word the import needed; a fit of
    # the loaded state makes them present again (`keep_fit` clears the list)
    var absent: List[String]
    # (lane AUDIT-P3-S1) blocks imported AFTER the completing import (no MEMBER_IMPORT_DONE): a word the member's
    # completion rebuilds from its machines and the file holds (the kernel SVM's binary n_iter_, which its
    # `_binary_layout` resets to the machine table's 0); empty for every other format
    var after: List[ArchiveBlock]
    # (lane lack-a2) flags or-ed into the COMPLETING import only (the last block's, with MEMBER_IMPORT_DONE): ARIMA's
    # MEMBER_SERIES_MAJOR, which marks the loaded state public-form (tsa/forecast_member.mojo THE C FORM) without
    # borrowing anything (its scalars block is copied whatever the flag); 0 for every other format
    var done_flags: Int
    # (lane lack-a2) a NESTED SPECIFICATION the estimator is made with (a GP's saved kernel): schema estimator
    # `spec_index` (-1: none) made from its NEW words `spec_words` (core/member_host_door.mojo `member_host_new_words`),
    # minted, given as the ESTIMATOR value named `spec_key`, and owned by the estimator once made (which packs the
    # specification's words into its own, as for a caller's kernel handle)
    var spec_key: String
    var spec_index: Int
    var spec_words: List[Float64]
    # (lane audit-lack, settling lane lack-a2's doubt) the saved `input_copied_` of a format that keeps it (ARIMA's
    # meta word, the Python loader's `plan.ints[11]`, bindings/host_archive_native_door.mojo:725): -1 not in the
    # file (the record's own, False after the load), else 0 / 1 set on the loaded record (SCHEMA_ATTR_FIT_COPIED)
    var copied: Int
    # the fit's y rank and its feature names with their convention (`ARCHIVE_FIT_RECORD`, `ARCHIVE_FIT_NAMES`), given to
    # the loaded record by `archive_load_state`; False, none and 0 for a file without them
    var y_matrix: Bool
    var coef_sparse: Bool  # (lane w1107) and whether `sparsify` was called on it
    var feature_names: List[String]
    var feature_names_mode: Int
    # (leftovers3, lack-a3 doubt) parameters the Python package's loaded model holds as None where the C construction
    # needed a placeholder (ExponentialSmoothing's required endog, which the file does not hold: made with an empty
    # array, so a refit is refused in the fit's words): the loaded record names them None after the construction, so
    # get_params, clone and the digest's settings read None as Python's; empty for every other format
    var none_after: List[String]

    def __init__(out self, var estimator: String):
        self.none_after = List[String]()
        self.estimator = estimator^
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.blocks = List[ArchiveBlock]()
        self.absent = List[String]()
        self.after = List[ArchiveBlock]()
        self.done_flags = 0
        self.spec_key = String("")
        self.spec_index = -1
        self.spec_words = List[Float64]()
        self.copied = -1
        self.y_matrix = False
        self.coef_sparse = False
        self.feature_names = List[String]()
        self.feature_names_mode = 0
        self.classes = 0
        self.class_counts = List[Int]()
        self.labels_dtype = -1
        self.text_objects = False
        self.y_dtype = -1
        self.labels_count = 0
        self.labels = List[UInt8]()
        self.shape = List[Int]()
        self.mode = 1

    def put(mut self, name: String, var value: SchemaValue):
        """A named value (a saved hyperparameter)."""
        self.keys.append(name.copy())
        self.values.append(value^)

    def holds(self, name: String) -> Bool:
        """The loader already named `name` (a scan of the few saved keys, once per load)."""
        for key in self.keys:  # small-loop(the saved hyperparameter names, once per load)
            if key == name:
                return True
        return False

    def block(mut self, var item: ArchiveBlock):
        self.blocks.append(item^)

    def not_held(mut self, name: String):
        """Public attribute `name` is not in the file (the Python package's loaded model has no such attribute)."""
        self.absent.append(name.copy())

    def fitted_shape(mut self, features: Int, outputs: Int, classes: Int):
        self.shape = List[Int]()
        self.shape.append(features)
        self.shape.append(outputs)
        self.shape.append(classes)

    def labels_i64(mut self, words: List[Int]):
        """Integer class labels (the saved class table)."""
        self.labels_dtype = MEMBER_I64
        self.labels_count = len(words)
        self.labels = List[UInt8](capacity=8 * len(words))
        for i in range(len(words)):  # small-loop(the classes, once per load)
            archive_uint(self.labels, bitcast[DType.uint64](Int64(words[i])), 8)

    def labels_f64(mut self, words: List[Float64]):
        """Real class labels (the saved class table)."""
        self.labels_dtype = MEMBER_F64
        self.labels_count = len(words)
        self.labels = List[UInt8](capacity=8 * len(words))
        for i in range(len(words)):  # small-loop(the classes, once per load)
            archive_uint(self.labels, bitcast[DType.uint64](words[i]), 8)

    def labels_text(mut self, values: List[String]):
        """Text class labels (a saved list of str): NUL-ended UTF-8 values, as mojolearn_member_labels_restore takes
        MOJOLEARN_DTYPE_TEXT."""
        self.labels_dtype = MEMBER_LABELS_TEXT
        self.labels_count = len(values)
        self.labels = List[UInt8]()
        for i in range(len(values)):  # small-loop(the classes, once per load)
            var bytes = values[i].as_bytes()
            for b in range(len(bytes)):  # small-loop(one class name's bytes)
                self.labels.append(bytes[b])
            self.labels.append(UInt8(0))


def archive_classes_member(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                           name: String) raises -> NativeArchiveMember:
    """The class table a save writes (the save schema's `class_table` step, `_labels.classes_member`): the fit's
    numeric labels as int64 or float64 words (as the record keeps them), its TEXT labels as a list of str (`<U`),
    or for a fit on class codes 0 .. k-1 the int64 codes (the classes_ of those integer labels)."""
    if len(record.labels) > 0:
        return _labels_member(record, name)
    var k = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[2]
    var codes = List[Int]()
    for c in range(k):  # small-loop(the fit's class codes, once per save)
        codes.append(c)
    return archive_i64_vector(name, codes)


def _labels_member(record: MemberSchemaRecord, name: String) raises -> NativeArchiveMember:
    """The class tables of a labelled fit as one vector, each output's classes in turn (one output: its table): int64 or
    float64 words, or a list of str. The outputs' labels are the columns of one y, so their tables have one dtype. Once
    per save."""
    var dtype = record.labels[0].dtype
    var total = 0
    for o in range(len(record.labels)):  # small-loop(the outputs: one, or a multi-output fit's few)
        if record.labels[o].dtype != dtype:
            raise Error("RuntimeError: mojolearn core: the outputs of a " + record.name + " keep class tables of "
                + "different dtypes")
        total += record.labels[o].count()
    if record.labels[0].is_text():
        var values = List[List[UInt32]](capacity=total)
        for o in range(len(record.labels)):  # small-loop(the outputs)
            ref labels = record.labels[o]
            for c in range(labels.count()):  # small-loop(one output's classes, once per save)
                var start = Int(labels.words[c])
                var stop = start
                while stop < len(labels.text) and labels.text[stop] != 0:
                    stop += 1
                var one = String(from_utf8=Span(labels.text)[start:stop])
                var points = List[UInt32]()
                for point in one.codepoints():  # small-loop(one class name's code points)
                    points.append(UInt32(Int(point)))
                values.append(points^)
        return archive_unicode(name, values)
    var bytes = List[UInt8](capacity=8 * total)
    for o in range(len(record.labels)):  # small-loop(the outputs)
        ref labels = record.labels[o]
        for c in range(labels.count()):  # small-loop(one output's classes, once per save)
            archive_uint(bytes, labels.words[c], 8)
    return archive_owned(name, archive_dtype_word(dtype), List[Int](length=1, fill=total), 8, bytes^)


def archive_outputs_classes(mut admitted: List[NativeArchiveMember], record: MemberSchemaRecord,
                            per_output: MemberMatrix) raises:
    """The class tables of a classifier of several outputs, the one form of the k-NN and the forest files: `class_counts`
    <i8 (outputs,), then `classes` (the counts' sum,), each output's classes in turn: its labels as the record keeps them
    (int64, float64 or str: `_labels_member`), or for a fit on class codes each output's declared codes 0 .. k-1 (int64;
    the file is then marked by `archive_mark_class_codes`). `per_output`: the member's class count per output, int64 1 x
    outputs. Read back by `archive_load_outputs_classes`. Once per save."""
    var outputs = per_output.rows * per_output.cols
    if not per_output.dense_host(MEMBER_I64):
        raise Error("RuntimeError: mojolearn core: a " + record.name + " answers no class count per output")
    if len(record.labels) > 0 and len(record.labels) != outputs:
        raise Error("RuntimeError: mojolearn core: a multi-output classifier keeps " + String(len(record.labels))
            + " class tables for " + String(outputs) + " outputs")
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=per_output.data)
    var counts = List[Int](capacity=outputs)
    for o in range(outputs):  # small-loop(the outputs, once per save)
        counts.append(Int(words[unsafe_offset=o]))
        if len(record.labels) > 0 and record.labels[o].count() != counts[o]:
            raise Error("RuntimeError: mojolearn core: output " + String(o) + " keeps "
                + String(record.labels[o].count()) + " classes for a count of " + String(counts[o]))
    admitted.append(archive_i64_vector(String("class_counts"), counts))
    if len(record.labels) > 0:
        admitted.append(_labels_member(record, String("classes")))
        return
    var codes = List[Int]()
    for o in range(outputs):  # small-loop(the outputs)
        for c in range(counts[o]):  # small-loop(one output's declared codes)
            codes.append(c)
    admitted.append(archive_i64_vector(String("classes"), codes))


def archive_load_outputs_classes(mut load: ArchiveLoad, member: NativeArchiveDecoded, var counts: List[Int]) raises:
    """`archive_outputs_classes`' members back into the load: the class table `member` and each output's count, which must
    name every class of it (`archive_load_state` splits the labels by them, one table an output; the completing import
    reads them as `call.class_counts`). Once per load."""
    archive_load_classes(load, member)
    var left = load.labels_count
    for o in range(len(counts)):  # small-loop(the saved outputs)
        if counts[o] < 1 or counts[o] > left:  # UNTRUSTED: each count against what is left, so no sum wraps
            raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " classes, and a "
                + "class count of " + String(counts[o]) + " for output " + String(o))
        left -= counts[o]
    if left != 0:
        raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " classes, "
            + String(left) + " more than the class counts name")
    load.classes = 0
    load.class_counts = counts^


def archive_load_classes(mut load: ArchiveLoad, member: NativeArchiveDecoded) raises:
    """The saved class table as the labels the loaded classifier restores: int64 / float64 words, or a list of str
    (TEXT labels), refused in words for any other form."""
    ref layout = member.layout
    var n = layout.count
    if layout.kind == 1:
        if len(member.texts) < n:  # UNTRUSTED (lane AUDIT-P3-S1): the decoded cells, never past them
            raise Error("ValueError: mojolearn: the model bytes hold " + String(len(member.texts))
                + " class names for " + String(n) + " saved classes")
        var values = List[String]()
        for c in range(n):  # small-loop(the saved classes, once per load)
            values.append(archive_text_string(member.texts[c].points))
        load.labels_text(values)
        return
    if layout.kind == 0 and layout.dtype == "<i8":
        var words = List[Int]()
        for c in range(n):  # small-loop(the saved classes, once per load)
            words.append(archive_i64(member, c))
        load.labels_i64(words)
        return
    if layout.kind == 0 and layout.dtype == "<f8":
        var reals = List[Float64]()
        for c in range(n):  # small-loop(the saved classes, once per load)
            reals.append(archive_f64(member, c))
        load.labels_f64(reals)
        return
    if layout.kind == 0 and layout.dtype == "<i4":
        var words = List[Int]()
        for c in range(n):  # small-loop(the saved classes, once per load)
            words.append(archive_i32(member, c))
        load.labels_i64(words)
        return
    raise Error("TypeError: mojolearn: the saved classes have dtype " + archive_dtype_shown(member)
        + "; a model file's classes are int64 or float64 numbers or a list of str")


#: lane roundtrip-rest (2026-12-09; moved here by lane audit-roundtrip so that every loader reaches the one check): the
#: member a model file of a classifier FITTED ON CLASS CODES holds beside its class table (`<i8` [1]). Such a state has
#: no labels (its `classes_` is the codes 0 .. k-1 read from its fitted shape: core/member_schema_run.mojo
#: SCHEMA_ATTR_LABELS, fix-round2) and predicts codes, but its class table holds the codes 0 .. k-1 as int64 (`archive_classes_member`;
#: the k-NN file's `classes`), which a load restores as numeric LABELS: the loaded state answered `classes_` and decoded
#: its predicts, so a codes fit did not round-trip (the core verify's model file check, "(differs: +classes_)"). The
#: mark tells the load to keep the state on codes. "Fitted on codes" is the STATE's own record (its labels are empty:
#: core/member_host_door.mojo `_fit_steps`, a fit given MEMBER_CLASSES_LABELS keeps a table even for labels 0, 1, 2),
#: never read from the table's values. A file without the mark (every Python-saved file, every fit on labels) loads as
#: before; a marked file whose class table is not the codes 0 .. k-1 is refused in words.
comptime ARCHIVE_CLASS_CODES = "class_codes"


#: lane w22-core: the member a model file of a classifier FITTED ON TEXT LABELS GIVEN AS OBJECTS holds beside its class
#: table (`<i8` [1]). The class table stores text classes as a list of str whatever form the fit's labels had, so a load
#: answered classes_ and predict as fixed-width text where the fitted state answered objects (the label form is the
#: record's y word, MEMBER_LABELS_TEXT | MEMBER_TEXT_OBJECTS, core/member_present.mojo `member_present_text_form`). The
#: mark is the form's one word; a file without it (every fixed-width fit, every older or Python-saved file) loads as
#: before, fixed-width. A meta's model file and a state blob already carry the form (core/member_meta_archive.mojo).
comptime ARCHIVE_TEXT_OBJECTS = "classes_objects"


#: The member a model file of a classifier FITTED ON NUMERIC LABELS holds beside its class table (`<i8` [1]): the dtype
#: of the fit's labels (the dtype part of the record's y word: MEMBER_I32 for int32 labels, MEMBER_U8 for uint8,
#: MEMBER_BOOL, MEMBER_F32 ...). The class table holds the labels as int64 or float64 words whatever dtype the fit's
#: labels had, so a load answered classes_ and predict in int64 / float64 where the fitted state answered int32 (uint8,
#: float32 ...): the same model, another answer dtype before and after a save (and after a pickle in every adapter
#: that pickles through the model file). The load gives the word back to the record (`archive_load_state`), read once
#: per load; predict and classes_ read the record's word as for a fitted state. A file without the mark (an older
#: file, an ONNX model translated by core/onnx_ml_import.mojo, a fit on text labels) loads as before, in the stored
#: dtype. A META's model file carries the same word in its own format (core/member_meta_archive.mojo, version 3).
comptime ARCHIVE_LABELS_DTYPE = "classes_dtype"


#: lane w31-bc (native check parity_b_cholesky test_round_trip, box job cpc1-0098): the member a model file of a state
#: made with numeric_mode None (not given) holds (`<i8` [1]). Every file's `numeric_mode` member is the mode the state
#: RAN in, and the load gives it back as the loaded state's numeric_mode (`archive_load_state`, so that
#: numeric_mode='identical' is kept), which turned a None into 'identical' (get_params changed by save / load). The mark
#: says the parameter was None: the load puts None, the library's mode, as the construction had it.
comptime ARCHIVE_MODE_NONE = "numeric_mode_none"


def archive_mark_mode_none(record: MemberSchemaRecord, mut members: List[NativeArchiveMember]) raises:
    """`ARCHIVE_MODE_NONE` for a state of a class with a numeric_mode parameter whose record holds no text for it (None
    or not given), put at its name's place. The one step every save takes after its format's members
    (`archive_model_save`). Once per save: one scan of the record's named values (a few tens) and of the schema's
    parameters for a state without a mode text."""
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per save)
        if record.keys[k] == "numeric_mode":
            if record.values[k].kind == SCHEMA_VALUE_TEXT:
                return
            break
    if not _schema_has_param(record.index, String("numeric_mode")):
        return
    archive_add_named(members, archive_i64_vector(String(ARCHIVE_MODE_NONE), List[Int](length=1, fill=1)))


def archive_load_mode_none(mut load: ArchiveLoad, members: List[NativeArchiveDecoded]):
    """A file marked `ARCHIVE_MODE_NONE`: numeric_mode None given to the loaded state (unless the loader named it), so
    `archive_load_state` does not put the saved run mode in its place. Once per load: one scan of the member names."""
    if native_archive_field_index(members, String(ARCHIVE_MODE_NONE)) >= 0 and not load.holds("numeric_mode"):
        load.put(String("numeric_mode"), archive_value_none())


def archive_mark_class_codes(record: MemberSchemaRecord, mut members: List[NativeArchiveMember]) raises:
    """The class table's marks, the one step every save takes after its format's members (`archive_model_save`): a
    classifier fitted on class codes (its record holds no labels) whose file holds a class table (`classes`) gets
    `ARCHIVE_CLASS_CODES`; a fit on text labels given as objects gets `ARCHIVE_TEXT_OBJECTS`; a fit on numeric labels
    gets `ARCHIVE_LABELS_DTYPE` (the dtype its labels had); each put at its name's place (`archive_add_named`, the
    members in name order). Once per save: one length test and one AND for a fit on labels, one mask test for every
    other state, a scan of the file's member names (a few tens) for a codes fit."""
    if len(record.labels) > 0:
        if record.y_dtype < 0:
            return
        if record.labels[0].is_text():
            if (record.y_dtype & MEMBER_TEXT_OBJECTS) != 0:
                archive_add_named(members, archive_i64_vector(String(ARCHIVE_TEXT_OBJECTS),
                                                              List[Int](length=1, fill=1)))
            return
        archive_add_named(members, archive_i64_vector(String(ARCHIVE_LABELS_DTYPE),
                                                      List[Int](length=1, fill=record.y_dtype & 255)))
        return
    if (record.mask & MEMBER_CAN_CLASSIFIER) == 0:
        return
    var holds_table = False
    for i in range(len(members)):  # small-loop(the file's members, once per save)
        if members[i].name == "classes":
            holds_table = True
            break
    if not holds_table:
        return
    archive_add_named(members, archive_i64_vector(String(ARCHIVE_CLASS_CODES), List[Int](length=1, fill=1)))


#: What a fit left in the state's record and no format holds (`<i8` [3], or [4] whose last word is 1 for a state whose
#: `sparsify` was called: its coef_ is answered as a sparse matrix): whether its y was a matrix (a predict of a fit
#: on an n x 1 y answers n x 1), whether its input was copied (`input_copied_`), and the convention of its feature
#: names; and the names themselves (a list of str; `feature_names_in_`, and the check of a later table's columns). A
#: "mojolearn-meta-1" file and a state blob hold the same words in their own forms. Written only when one is set, so
#: every other file is unchanged; a file without them loads with none.
comptime ARCHIVE_FIT_RECORD = "fit_record"
comptime ARCHIVE_FIT_NAMES = "fit_feature_names"


def archive_mark_fit_record(record: MemberSchemaRecord, mut members: List[NativeArchiveMember]) raises:
    """`ARCHIVE_FIT_RECORD` and `ARCHIVE_FIT_NAMES` of a fit that set one of them, each at its name's place. The copied
    word only for a class that answers it. The one step every save takes after its format's members
    (`archive_model_save`). Once per save: three tests for every other state."""
    var copied = False
    if record.copied and record.index >= 0:
        ref e = schema_estimator_ref(record.index)[]
        for k in range(len(e.attributes)):  # small-loop(the class's attributes, once per save of a copied input)
            if e.attributes[k].source == SCHEMA_ATTR_FIT_COPIED:
                copied = True
                break
    if not copied and not record.y_matrix and not record.coef_sparse and len(record.feature_names) == 0:
        return
    var words: List[Int] = [1 if record.y_matrix else 0, 1 if copied else 0, record.feature_names_mode]
    if record.coef_sparse:
        words.append(1)  # (lane w1107) a fourth word only for a state whose `sparsify` was called
    archive_add_named(members, archive_i64_vector(String(ARCHIVE_FIT_RECORD), words))
    if len(record.feature_names) == 0:
        return
    var values = List[List[UInt32]](capacity=len(record.feature_names))
    for k in range(len(record.feature_names)):  # small-loop(the fit's column names, once per save)
        var points = List[UInt32]()
        for point in record.feature_names[k].codepoints():  # small-loop(one name's code points)
            points.append(UInt32(Int(point)))
        values.append(points^)
    archive_add_named(members, archive_unicode(String(ARCHIVE_FIT_NAMES), values))


def archive_load_fit_record(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], saved: String) raises:
    """`archive_mark_fit_record`'s members back into the load (`archive_load_state` gives them to the record), refused in
    words when malformed. Once per load: one scan of the member names for a file without them."""
    var at = native_archive_field_index(members, String(ARCHIVE_FIT_RECORD))
    if at < 0:
        return
    ref mark = members[at]
    if mark.layout.kind != 0 or mark.layout.dtype != "<i8" or (mark.layout.count != 3 and mark.layout.count != 4):
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold a malformed fit record ('"
            + String(ARCHIVE_FIT_RECORD) + "'): three or four int64 words are expected")
    for k in range(mark.layout.count):  # small-loop(the three or four words)
        if archive_i64(mark, k) != 0 and archive_i64(mark, k) != 1:
            raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold a malformed fit record ('"
                + String(ARCHIVE_FIT_RECORD) + "'): word " + String(k) + " is " + String(archive_i64(mark, k)))
    load.y_matrix = archive_i64(mark, 0) != 0
    if archive_i64(mark, 1) != 0:
        load.copied = 1
    load.feature_names_mode = archive_i64(mark, 2)
    load.coef_sparse = mark.layout.count == 4 and archive_i64(mark, 3) != 0
    var names_at = native_archive_field_index(members, String(ARCHIVE_FIT_NAMES))
    if names_at < 0:
        return
    if members[names_at].layout.kind != 1 or len(members[names_at].texts) < members[names_at].layout.count:
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold feature names that are no list of "
            + "str ('" + String(ARCHIVE_FIT_NAMES) + "')")
    for k in range(members[names_at].layout.count):  # small-loop(the fit's column names, once per load)
        load.feature_names.append(archive_text_string(members[names_at].texts[k].points))


#: (lane w784) the RandomStream the estimator was given as its seed, at its position (`<i8`): the words of a
#: "mojolearn-meta-1" settings file that holds the seed parameters alone (core/member_meta_archive.mojo `_seed_streams`).
#: Written only for an estimator given one: the file's own seed is the integer of the last fit, from which every later
#: fit of the loaded estimator started again.
comptime ARCHIVE_SEED_STREAMS = "seed_streams"


def archive_seed_streams(members: List[NativeArchiveDecoded], saved: String) raises -> List[Int]:
    """The words of a file's `ARCHIVE_SEED_STREAMS` member; empty for a file without it. Once per load: one scan of the
    member names."""
    var words = List[Int]()
    var at = native_archive_field_index(members, String(ARCHIVE_SEED_STREAMS))
    if at < 0:
        return words^
    ref held = members[at]
    if held.layout.kind != 0 or held.layout.dtype != "<i8":
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold a malformed seed stream ('"
            + String(ARCHIVE_SEED_STREAMS) + "'): int64 words are expected")
    for k in range(held.layout.count):  # small-loop(one stream's few words)
        words.append(archive_i64(held, k))
    return words^


#: (audit w1113a) the schema word of the file's class (`<i8`, one word: core/saved_class_words.mojo). The file holds the
#: values its caller gave, so in a library whose class has another default the others were read from it in silence
comptime ARCHIVE_CLASS_SCHEMA = "class_schema"


def archive_mark_class_schema(record: MemberSchemaRecord, mut members: List[NativeArchiveMember]) raises:
    """`ARCHIVE_CLASS_SCHEMA` of the state's class, at its name's place: the last step of a save's members
    (`archive_model_save`). One word, once per save."""
    if record.index >= 0:
        var words: List[Int] = [saved_class_word(record.index)]
        archive_add_named(members, archive_i64_vector(String(ARCHIVE_CLASS_SCHEMA), words))


def archive_class_schema_held(members: List[NativeArchiveDecoded], saved: String) raises:
    """A file of class `saved` that this library describes otherwise is refused in words, before a state is made. A file
    without the member (one translated from an ONNX model, one of a Mojolearn that wrote none) loads as before. One scan
    of the member names and of the class names, once per load."""
    var at = native_archive_field_index(members, String(ARCHIVE_CLASS_SCHEMA))
    if at < 0:
        return
    ref held = members[at]
    if held.layout.kind != 0 or held.layout.dtype != "<i8" or held.layout.count != 1:
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold a malformed schema word ('"
            + String(ARCHIVE_CLASS_SCHEMA) + "'): one int64 word is expected")
    var changed = saved_class_changed(saved, archive_i64(held, 0))
    if changed.byte_length() > 0:
        raise Error("ValueError: this " + saved + " " + changed + ": fit it again")


def archive_load_class_codes(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], saved: String) raises:
    """A file marked `ARCHIVE_CLASS_CODES`: its class table (each output's, a k-NN file of several outputs) must be the
    int64 codes 0 .. k-1, which the load then does NOT restore as labels (the loaded state stays on codes, as the fitted
    one was); any other table is refused in words, never read as codes. Every loader that restores a saved class table
    calls it after its format's body (core/archive_member_entry.mojo `_made_of`, ensemble/host_forest_admit.mojo
    `host_forest_from_file`). Once per load: one scan of the member names, a few words for a marked file.

    Lane w22-core: a file marked `ARCHIVE_TEXT_OBJECTS` must hold text classes (refused in words otherwise); the load
    then keeps the objects form (`load.text_objects`, set on the record by `archive_load_state`).

    A file marked `ARCHIVE_LABELS_DTYPE` holds one int64 word, the dtype of the fit's numeric labels: refused in words
    unless it is a label dtype (int32, int64, float32, float64 or one `member_keeps_label_dtype` names) beside a
    numeric class table; kept in `load.y_dtype` (set on the record by `archive_load_state`). Without the mark, -1 (the
    stored dtype answers, as before). One name scan per load, a few words for a marked file."""
    var dtype_at = native_archive_field_index(members, String(ARCHIVE_LABELS_DTYPE))
    if dtype_at >= 0 and load.labels_count > 0:
        ref mark = members[dtype_at]
        if mark.layout.kind != 0 or mark.layout.dtype != "<i8" or mark.layout.count != 1:
            raise Error("ValueError: mojolearn: the model bytes of a " + saved + " hold a malformed label dtype mark "
                + "('" + String(ARCHIVE_LABELS_DTYPE) + "'): one int64 word is expected")
        var word = archive_i64(mark, 0)
        if load.labels_dtype != MEMBER_I64 and load.labels_dtype != MEMBER_F64:
            raise Error("ValueError: mojolearn: the model bytes of a " + saved + " mark their classes with a numeric "
                + "label dtype ('" + String(ARCHIVE_LABELS_DTYPE) + "'), but the saved class table is not numeric")
        if not (word == MEMBER_I32 or word == MEMBER_I64 or word == MEMBER_F32 or word == MEMBER_F64
                or member_keeps_label_dtype(word)):
            raise Error("ValueError: mojolearn: the model bytes of a " + saved + " mark their classes with label "
                + "dtype word " + String(word) + " ('" + String(ARCHIVE_LABELS_DTYPE) + "'), which is no label dtype")
        load.y_dtype = word
    if native_archive_field_index(members, String(ARCHIVE_TEXT_OBJECTS)) >= 0:
        if load.labels_dtype != MEMBER_LABELS_TEXT:
            raise Error("ValueError: mojolearn: the model bytes of a " + saved + " mark their classes as text given "
                + "as objects ('" + String(ARCHIVE_TEXT_OBJECTS) + "'), but the saved class table is not text")
        load.text_objects = True
        return
    if native_archive_field_index(members, String(ARCHIVE_CLASS_CODES)) < 0:
        return
    if load.labels_count == 0:
        return
    if load.labels_dtype != MEMBER_I64 or len(load.labels) != 8 * load.labels_count:
        raise Error("ValueError: mojolearn: the model bytes of a " + saved + " mark their classes as class codes "
            + "('" + String(ARCHIVE_CLASS_CODES) + "'), but the saved class table is not int64")
    var counts = load.class_counts.copy()
    if len(counts) == 0:
        counts.append(load.labels_count)
    var words = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(load.labels.unsafe_ptr()))
    var at = 0
    for j in range(len(counts)):  # small-loop(the saved outputs: one, or a k-NN file's few)
        if counts[j] < 0 or counts[j] > load.labels_count - at:  # once an output, so the words below are all held
            raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " labels for the "
                + String(len(counts)) + " saved outputs' classes, output " + String(j) + " counting " + String(counts[j]))
        for c in range(counts[j]):  # small-loop(one output's saved classes, once per load)
            if words[unsafe_offset=at + c] != UInt64(c):
                raise Error("ValueError: mojolearn: the model bytes of a " + saved + " mark their classes as class "
                    + "codes ('" + String(ARCHIVE_CLASS_CODES) + "'), but the saved classes are not the codes 0 .. "
                    + String(counts[j] - 1))
        at += counts[j]
    if at != load.labels_count:
        raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " labels for "
            + String(at) + " saved classes")
    _ = len(load.labels)  # read through `words` above
    load.labels_dtype = -1
    load.labels_count = 0
    load.labels = List[UInt8]()


def archive_schema_has(index: Int, name: String) -> Bool:
    """Schema estimator `index` has a parameter `name`."""
    return _schema_has_param(index, name)


def _schema_has_param(index: Int, name: String) -> Bool:
    try:
        ref e = schema_estimator_ref(index)[]
        for p in range(len(e.params)):  # small-loop(the estimator's parameters, once per load)
            if e.params[p].name == name:
                return True
    except:
        pass
    return False


# (lane w55-layers, 2026-12-13) THE ONE TAIL of every load, `archive_load_state`, and its helpers are
# core/archive_load_state.mojo: they are the only part of this module that calls the host door
# (core/member_host_door.mojo), and every format's save and load body imports this module.
