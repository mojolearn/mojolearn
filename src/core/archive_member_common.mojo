# SPDX-License-Identifier: Apache-2.0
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
  archive_load_state(load, device)        THE ONE TAIL of every load: the state made by name (core/member_host_door.mojo
                                          `member_host_new_named`: the construct-stage checks, NEW, the record), the
                                          blocks imported (the last with MEMBER_IMPORT_DONE), the labels restored
                                          (`member_host_labels_restore`), the fitted shape kept in the record

Bytes, not paths (spec section 6): the file is the caller's language's. Python-free; imports nothing of bindings/.
Cost: once per save or load, never per call or per row; the ZIP members are prepared (CRC, header) across the
host's cores (core/native_archive_write.mojo `archive_prepare`) and decoded across them
(core/native_archive_read.mojo); the member walk here is serial by nature (a handful of members a file).
"""
from std.memory import bitcast, unsafe_memcpy
from std.builtin.sort import sort
from core.native_archive_span import ArchiveSpan
from core.native_archive_read import NativeArchiveDecoded, native_archive_read
from core.native_archive_reader import (
    NativeArchivePlan, ArchiveClass, archive_mark, archive_text_points, archive_array_dtype, archive_dtype_shown,
    archive_join, archive_i64, archive_f64, archive_i32, ARCHIVE_MODE_FAST, ARCHIVE_MODE_IDENTICAL,
)
from core.native_archive_unicode import archive_text_string
from core.native_archive_write import (
    NativeArchiveMember, NativeZipRecord, archive_prepare, archive_local, archive_central, archive_footer,
    archive_append, archive_uint, archive_owned, archive_unicode,
)
from core.member_labels import MEMBER_LABELS_TEXT, MemberLabels
from core.member_present import MEMBER_TEXT_OBJECTS  # lane w22-core: the label form's mark (as core/member_meta_archive.mojo)
from core.member_lent import lent_owned  # lane LENT: the save reads a lent view into owned bytes
from core.member_host_surface import member_host_shape
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FREE,
    MEMBER_IMPORT_DONE, MEMBER_BLOCK_BY_INDEX, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8,
    MEMBER_HOME_HOST,
)
# lane audit-roundtrip: the class-codes mark's two hooks live here, beside the class table they mark (the file entry and
# HostForest.from_file call the same functions)
from core.member_abi import MEMBER_CAN_CLASSIFIER
from core.native_archive_fields import native_archive_field_index
from core.native_archive_writer import archive_add_named
from core.member_host_door import (
    MemberNamed, member_host_new_named, member_host_labels_restore, member_host_fit, member_host_new_words,
    member_host_nested,
)
from core.member_state_table import member_state_mint, member_state_find, member_state_release  # lane lack-a2
from core.member_host_surface import member_host_shape_from_fit
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR  # lane lack-a2
from core.member_schema_text import schema_repr_text, schema_float_repr
from core.member_route_rule import member_route_mode_refusal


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
    dtype no Mojolearn array holds is refused as the Python loaders refuse it when NumPy is absent (they published
    every member first, core/native_archive_reader.mojo `native_archive_untyped_members`; no file a Mojolearn
    writer made holds one)."""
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
            unsafe_memcpy(dest=bytes.unsafe_ptr() + at,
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
    if dtype == MEMBER_F32:
        return String("<f4")
    if dtype == MEMBER_F64:
        return String("<f8")
    if dtype == MEMBER_I32:
        return String("<i4")
    if dtype == MEMBER_I64:
        return String("<i8")
    if dtype == MEMBER_U8:
        return String("|u1")
    raise Error("RuntimeError: mojolearn core: a fitted block of dtype " + String(dtype) + " has no npy word")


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
    # a positive count, so each is checked on its own before the product is compared
    if rows < 0 or cols < 0 or rows * cols != count:
        raise Error("RuntimeError: mojolearn core: model field '" + member.name + "' holds " + String(count)
            + " values, its block " + String(rows) + " x " + String(cols))
    if not member.layout.fortran or len(member.layout.shape) < 2:
        return ArchiveBlock(block, member.layout.payload.address if count > 0 else 0, rows, cols, dtype)
    var width = member.layout.width
    var bytes = List[UInt8](length=count * width, fill=0)
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=member.layout.payload.address)
    var rank = len(member.layout.shape)
    for flat in range(count):  # small-loop(a Fortran-ordered member only, once per load: no Mojolearn file has one)
        var remaining = flat
        var offset = 0
        var stride = 1
        var coords = List[Int](length=rank, fill=0)
        for d in range(rank - 1, -1, -1):
            var length = member.layout.shape[d]
            coords[d] = remaining % length if length > 0 else 0
            remaining = remaining // length if length > 0 else 0
        for d in range(rank):
            offset += coords[d] * stride
            stride *= member.layout.shape[d]
        for b in range(width):
            bytes[flat * width + b] = src[offset * width + b]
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
    var labels_count: Int
    var labels: List[UInt8]
    var shape: List[Int]
    var mode: Int
    # a format that holds the training rows instead of the fitted state (mojolearn-iforest-1): the state is FIT on
    # them (the member's own fit, with the saved settings and seed), as the Python package's loaded model fits them
    # at its first score; empty: the blocks are imported
    var fit_rows: List[ArchiveBlock]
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
    # minted, given as the ESTIMATOR value named `spec_key`, and freed once the estimator is made (it packs the
    # specification's words into its own, as for a caller's kernel handle)
    var spec_key: String
    var spec_index: Int
    var spec_words: List[Float64]
    # (lane audit-lack, settling lane lack-a2's doubt) the saved `input_copied_` of a format that keeps it (ARIMA's
    # meta word, the Python loader's `plan.ints[11]`, bindings/host_archive_native_door.mojo:725): -1 not in the
    # file (the record's own, False after the load), else 0 / 1 set on the loaded record (SCHEMA_ATTR_FIT_COPIED)
    var copied: Int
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
        self.fit_rows = List[ArchiveBlock]()
        self.absent = List[String]()
        self.after = List[ArchiveBlock]()
        self.done_flags = 0
        self.spec_key = String("")
        self.spec_index = -1
        self.spec_words = List[Float64]()
        self.copied = -1
        self.classes = 0
        self.class_counts = List[Int]()
        self.labels_dtype = -1
        self.text_objects = False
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
        ref labels = record.labels[0]
        var n = labels.count()
        if labels.is_text():
            var values = List[List[UInt32]]()
            for c in range(n):  # small-loop(the fit's classes, once per save)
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
        var bytes = List[UInt8](length=8 * n, fill=0)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels.address())
        for b in range(8 * n):  # small-loop(the fit's classes, 8 bytes each, once per save)
            bytes[b] = src[b]
        return archive_owned(name, archive_dtype_word(labels.dtype), List[Int](length=1, fill=n), 8, bytes^)
    var k = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[2]
    var codes = List[Int]()
    for c in range(k):  # small-loop(the fit's class codes, once per save)
        codes.append(c)
    return archive_i64_vector(name, codes)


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
    `ARCHIVE_CLASS_CODES`; a fit on text labels given as objects gets `ARCHIVE_TEXT_OBJECTS`; each put at its name's
    place (`archive_add_named`, the members in name order). Once per save: one length test and one AND for a fit on
    labels, one mask test for every other state, a scan of the file's member names (a few tens) for a codes fit."""
    if len(record.labels) > 0:
        if record.y_dtype >= 0 and (record.y_dtype & MEMBER_TEXT_OBJECTS) != 0 and record.labels[0].is_text():
            archive_add_named(members, archive_i64_vector(String(ARCHIVE_TEXT_OBJECTS), List[Int](length=1, fill=1)))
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


def archive_load_class_codes(mut load: ArchiveLoad, members: List[NativeArchiveDecoded], saved: String) raises:
    """A file marked `ARCHIVE_CLASS_CODES`: its class table (each output's, a k-NN file of several outputs) must be the
    int64 codes 0 .. k-1, which the load then does NOT restore as labels (the loaded state stays on codes, as the fitted
    one was); any other table is refused in words, never read as codes. Every loader that restores a saved class table
    calls it after its format's body (core/archive_member_entry.mojo `_made_of`, ensemble/host_forest_admit.mojo
    `host_forest_from_file`). Once per load: one scan of the member names, a few words for a marked file.

    Lane w22-core: a file marked `ARCHIVE_TEXT_OBJECTS` must hold text classes (refused in words otherwise); the load
    then keeps the objects form (`load.text_objects`, set on the record by `archive_load_state`)."""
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
        for c in range(counts[j]):  # small-loop(one output's saved classes, once per load)
            if at + c >= load.labels_count or words[at + c] != UInt64(c):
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


def _free_made(made: MemberNamed):
    var free = MemberCall(made.plan.route, made.state)
    try:
        _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
    except:
        pass  # best effort: the first refusal is raised


def _spec_minted(index: Int, var words: List[Float64]) raises -> Int:
    """(lane lack-a2) A specification state of schema estimator `index` from its NEW words, minted (its C handle)."""
    var made = member_host_new_words(index, words^)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    try:
        return member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        _free_made(made)
        raise error^


def _spec_free(handle: Int):
    """(lane lack-a2) Free a minted specification state (its member state and its table entry). Never raises."""
    if handle <= 0:
        return
    try:
        var entry = member_state_find(handle)
        var free = MemberCall(entry[].plan.route, entry[].state)
        try:
            _ = member_call(entry[].plan.member, MEMBER_OP_FREE, free)
        except:
            pass
        member_state_release(handle)
    except:
        pass


def _named_freeing(index: Int, keys: List[String], values: List[SchemaValue], spec_handle: Int) raises -> MemberNamed:
    """`member_host_new_named`, the specification state (if any) freed after it on every path: the estimator packs
    the specification's words into its own at construction."""
    try:
        var made = member_host_new_named(index, keys, values)
        _spec_free(spec_handle)
        return made^
    except error:
        _spec_free(spec_handle)
        raise error^


def archive_load_state(var load: ArchiveLoad, device: Int) raises -> MemberNamed:
    """THE ONE TAIL of every format's load: the state of schema estimator `load.estimator` made by name from the
    saved hyperparameters (core/member_host_door.mojo `member_host_new_named`: the construct-stage checks, the NEW
    words, this library's route for `device`, NEW, the record), every block imported in order (the last with
    MEMBER_IMPORT_DONE and the class count: the member checks the state complete and marks it fitted), the class
    labels restored (`member_host_labels_restore`), the fitted shape kept in the record for a family whose member
    has no shape reading of its own (O3). `device`: MOJOLEARN_DEVICE_* as mojolearn_member_new takes it (DEFAULT: the
    library's own), given to the estimator as its `device` parameter. A file saved in a numeric mode this library
    does not run is refused in the library's words (core/member_route_rule.mojo `member_route_mode_refusal`: a fast
    file in an identical library runs its identical kernels, as a construction with numeric_mode='fast' does). On a
    refusal after NEW the state is freed. Once per load."""
    var index = schema_find(load.estimator)
    if index < 0:
        raise Error("NotImplementedError: mojolearn core C API: the model file holds a " + load.estimator
            + ", which this library does not describe")
    var refusal = member_route_mode_refusal(load.mode)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    if device != ARCHIVE_DEVICE_DEFAULT:
        if device != ARCHIVE_DEVICE_GPU and device != ARCHIVE_DEVICE_CPU:
            raise Error("ValueError: mojolearn core C API: device is MOJOLEARN_DEVICE_GPU, _CPU or _DEFAULT, got "
                + String(device))
        if not _schema_has_param(index, "device"):
            raise Error("ValueError: mojolearn core C API: " + load.estimator + " takes no device; load it with "
                + "MOJOLEARN_DEVICE_DEFAULT")
        load.put("device", archive_value_text(String("gpu") if device == ARCHIVE_DEVICE_GPU else String("cpu")))
    if load.mode >= 0 and _schema_has_param(index, "numeric_mode") and not load.holds("numeric_mode"):
        # the saved mode is the loaded state's numeric_mode, both modes (was 'fast' only: an identical file loaded
        # with numeric_mode None, so GradientBoosting(numeric_mode='identical') came back as None; box run 0090,
        # parity_a tail2 row 2). Once only: a loader that names the mode itself (HostGBDT.from_file, the file's text
        # or None) keeps it; a second value was refused at the construction ("got multiple values for keyword
        # argument 'numeric_mode'", box job cpc1-0095, verify lane identity.cover2.host-gbdt.from-file)
        load.put("numeric_mode", archive_value_text(String("fast") if load.mode == 0 else String("identical")))
    var spec_handle = 0
    if load.spec_index >= 0:
        # (lane lack-a2) the saved nested specification (a GP's kernel) as a minted state, its ESTIMATOR value
        spec_handle = _spec_minted(load.spec_index, load.spec_words.copy())
        var entry = member_state_find(spec_handle)
        var handles: List[Int64] = [Int64(spec_handle)]
        var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
        value.nested.append(member_host_nested(entry[].plan, entry[].state, entry[].record, spec_handle))
        var spec_key = load.spec_key.copy()  # one small key, once per load: put mutates load
        load.put(spec_key, value^)
    var made = _named_freeing(index, load.keys, load.values, spec_handle)
    try:
        if len(load.fit_rows) > 0:
            # the training rows' fit (the member's own FIT: its admission, the saved settings, its seed)
            ref rows = load.fit_rows[0]
            var fit = MemberCall(made.plan.route, made.state)
            fit.x = MemberMatrix(rows.data, rows.rows, rows.cols, rows.dtype)
            var kept = MemberFitKept()
            var failed = String("")
            try:
                member_host_fit(made.plan, made.record, fit, List[String](), List[SchemaValue](), kept)
            except problem:
                failed = String(problem)
            made.record.keep_fit(kept)
            _ = load.fit_rows  # the rows are read by FIT through their address: kept alive past it
            if failed.byte_length() > 0:
                raise Error(failed)
        else:
            var count = len(load.blocks)
            for i in range(count):  # driver-loop: over the format's fitted blocks (a handful), in import order
                ref item = load.blocks[i]
                var call = MemberCall(made.plan.route, made.state)
                call.block = item.block
                call.flags = (MEMBER_IMPORT_DONE | load.done_flags) if i == count - 1 else 0
                call.classes = load.classes if i == count - 1 else 0
                if i == count - 1 and len(load.class_counts) > 0:
                    call.class_counts = Int(load.class_counts.unsafe_ptr())  # several outputs (labels-2d)
                call.x = MemberMatrix(item.data, item.rows, item.cols, item.dtype)
                _ = member_call(made.plan.member, MEMBER_OP_IMPORT, call)
            _ = len(load.class_counts)  # read by the completing import through its address
            for i in range(len(load.after)):  # driver-loop: over the words imported after completion (none or one)
                ref item = load.after[i]
                var call = MemberCall(made.plan.route, made.state)
                call.block = item.block
                call.x = MemberMatrix(item.data, item.rows, item.cols, item.dtype)
                _ = member_call(made.plan.member, MEMBER_OP_IMPORT, call)
            _ = load.blocks  # the owned words are read by IMPORT through their addresses: kept alive past it
            _ = load.after
            made.record.forget_fit()
            # the loaded state holds a fit (its last block carried MEMBER_IMPORT_DONE): a later partial_fit step is
            # no first step (audit-p3-m-xcl X1, lane W1C-CORE)
            made.record.fitted = True
            if load.copied >= 0:
                made.record.copied = load.copied != 0  # the file's input_copied_ (ARIMA), as the Python loader sets it
            if len(load.shape) == 3 and member_host_shape_from_fit(made.plan.family):
                made.record.fitted_shape = load.shape.copy()
        if len(load.class_counts) > 0 and load.labels_dtype == MEMBER_I64:
            # lane labels-2d: several outputs' labels, one table per output split by the counts (the format's reader
            # checked them sorted and equal to the targets' distinct labels); the fit's y was a matrix
            var tables = List[MemberLabels](capacity=len(load.class_counts))
            var words = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(load.labels.unsafe_ptr()))
            var at = 0
            for j in range(len(load.class_counts)):  # small-loop(the saved outputs)
                var one = List[UInt64](capacity=load.class_counts[j])
                for c in range(load.class_counts[j]):  # small-loop(one output's classes, once per load)
                    one.append(words[at + c])
                at += load.class_counts[j]
                tables.append(MemberLabels(MEMBER_I64, one^))
            if at != load.labels_count:
                raise Error("ValueError: mojolearn: the model bytes hold " + String(load.labels_count) + " labels for "
                    + String(at) + " saved classes")
            made.record.keep_labels_outputs(tables^)
        elif load.labels_dtype >= 0 and load.labels_count > 0:
            var restored = member_host_labels_restore(made.plan, made.record, made.state, load.labels_dtype,
                                                      Int(load.labels.unsafe_ptr()), load.labels_count)
            made.record.keep_labels(restored^)
            if load.text_objects and load.labels_dtype == MEMBER_LABELS_TEXT:
                # lane w22-core: the fit's y word as a fit on object labels keeps it (as core/member_meta_archive.mojo's
                # load does), so classes_ and predict answer objects after a model-file load, its pickle and its clone
                made.record.y_dtype = MEMBER_LABELS_TEXT | MEMBER_TEXT_OBJECTS
        _ = load.labels
        # the attributes the file does not hold (lane AUDIT-P3-S1): refused in Python's words, never a placeholder
        # word (core/member_schema_state.mojo `absent_attributes`, read by core/member_schema_run.mojo
        # `schema_attribute_read`: SHARED NEEDS 1 and 2 of audit-p3-s1-RESULT.md); set last, after every record
        # change of this load (keep_fit and forget_fit clear it: a later fit or import makes them the state's own)
        made.record.absent_attributes = load.absent.copy()
        for k in range(len(load.none_after)):  # small-loop(leftovers3: none or one name)
            var found = False
            for j in range(len(made.record.keys)):  # small-loop(the record's named values)
                if made.record.keys[j] == load.none_after[k]:
                    made.record.values[j] = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
                    found = True
            if not found:
                made.record.keys.append(load.none_after[k].copy())
                made.record.values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    except error:
        _free_made(made)
        raise error^
    return made^
