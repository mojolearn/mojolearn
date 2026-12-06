# SPDX-License-Identifier: Apache-2.0
"""ONE DIGEST FOR C AND PYTHON (lane CAPI-STATE, 2026-12-06): `member_digest_hex`, the fitted digest of a member
state through the C library (`mojolearn_member_digest`) and the Mojo API (`Member.digest`), built from the SAME
members Python's `model.digest_` hashes, so the two give the same 64 hex digits for the same fit on the same column.

Python's `digest_` (bindings/fitted_digest_door.mojo) hashes, under the public class name, either the class's save
schema's answer members (bindings/mojolearn/_digest_fields.py `answer_steps`: the format tag, the estimator name,
the numeric mode, parameter texts, the fitted arrays and packed vectors) or its public fitted attributes, in NAME
order, with `fitted_digest_hex` (core/fitted_digest.mojo). Which members, and where the C state holds each with
the same dtype, shape and bytes, is DATA: the estimator's "digest" in core/schema/<family>.json (spec C45), written
by tools/ops/gen_member_schema.py into the table (`SchemaEstimator.digest`, in name order). This file only reads
it: a member is a constant text, the class name, the mode word, a parameter's text, a fitted attribute
(core/member_schema_run.mojo `schema_attribute_read`), a whole export block, a packed vector of NEW words / block
elements / block dimensions / fitted-shape entries, or the class table.

REFUSED IN WORDS, never another digest under the same name: a fast state (digest_'s own words); a state not made
by name (it has no schema estimator); an estimator whose schema has no "digest" members (its "refused" words, or
the generic ones), and a fitted form a guard excludes. An unfitted state is refused by its export, in the
member's words, as before.

Replaces core/member_host_door.mojo `member_host_digest` (lane CAPI-DEVICES, ABI 7), which hashed the member's
exported blocks under `blockNNNNNN` names: the same function and format as digest_, other fields, so the two never
agreed (lane AUDIT-CAPIDEV C1). Python's digest_, its doors and everything `python -m mojolearn verify` records are
unchanged: nothing under bindings/ imports this file.

Once per digest read; never on a fit or a call. The member walk is serial by nature (a handful of members); the
hash is split over the host's cores inside `fitted_digest_hex`.
"""
from std.memory import bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_F32,
    MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_HOME_HOST,
)
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_string, archive_uint
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SchemaDigestMember, SchemaDigestItem, SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT,
    SCHEMA_DIGEST_TEXT, SCHEMA_DIGEST_CLASS, SCHEMA_DIGEST_MODE, SCHEMA_DIGEST_PARAM_TEXT, SCHEMA_DIGEST_ATTRIBUTE,
    SCHEMA_DIGEST_BLOCK, SCHEMA_DIGEST_PACK, SCHEMA_DIGEST_CLASSES, SCHEMA_DIGEST_FORM_SCALAR,
    SCHEMA_DIGEST_FORM_VECTOR, SCHEMA_DIGEST_FORM_MATRIX, SCHEMA_DIGEST_FORM_SQUEEZE, SCHEMA_DIGEST_ITEM_WORD,
    SCHEMA_DIGEST_ITEM_WORD_BITS, SCHEMA_DIGEST_ITEM_WORD_F32, SCHEMA_DIGEST_ITEM_BLOCK_AT, SCHEMA_DIGEST_ITEM_BLOCK_DIM,
    SCHEMA_DIGEST_ITEM_SHAPE, SCHEMA_DIGEST_ITEM_CONST, SCHEMA_AS_BOOL,
)
from core.member_schema_table import schema_estimator
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_read, SchemaAttributeRead
from core.member_host_surface import member_host_shape

#: The words every C digest refusal of an estimator carries after its name (a test reads them; spec C45).
comptime MEMBER_DIGEST_REFUSED: StaticString = " has no digest_ through the C library yet"


def _dtype_word(dtype: Int) raises -> String:
    """The archive's dtype word of a member dtype (core/native_archive_write.mojo writes "<f8", "<i8")."""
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
    raise Error("RuntimeError: mojolearn core: a fitted value of dtype " + String(dtype) + " has no digest word")


def _width(dtype: Int) -> Int:
    return MemberMatrix(0, 1, 1, dtype).element_bytes()


def _refused(est: String, why: String) -> Error:
    return Error("AttributeError: " + est + String(MEMBER_DIGEST_REFUSED) + ": " + why)


struct _Number(Copyable, Movable):
    """One packed element: a float64, or an exact int64 (`exact`), as the item gave it."""
    var number: Float64
    var integer: Int64
    var exact: Bool

    def __init__(out self, number: Float64):
        self.number = number
        self.integer = Int64(0)
        self.exact = False

    def __init__(out self, integer: Int64, exact: Bool):
        self.number = Float64(Int(integer))
        self.integer = integer
        self.exact = exact


def _export(plan: MemberPlan, state: Int, block: Int, est: String) raises -> MemberMatrix:
    """Export block `block` of `state` as a host view (no copy; valid until the state's next fit, import or free)."""
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.given() and call.dst.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: " + est + " exports block " + String(block)
            + " off the host; its digest reads host words")
    return call.dst


def _element(view: MemberMatrix, index: Int, est: String) raises -> _Number:
    """Element `index` (row-major) of a host view, as the item's number (an int dtype exactly)."""
    var cols = view.cols if view.cols > 0 else 1
    if not view.given() or index < 0 or index >= view.rows * view.cols:
        raise Error("RuntimeError: mojolearn core: " + est + "'s digest reads element " + String(index)
            + " of a block of " + String(view.rows) + " x " + String(view.cols))
    var width = view.element_bytes()
    var at = view.data + (view.offset * view.stride + (index // cols) * view.stride + index % cols) * width
    if view.dtype == MEMBER_F64:
        return _Number(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
    if view.dtype == MEMBER_F32:
        return _Number(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[]))
    if view.dtype == MEMBER_I32:
        return _Number(Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[]), True)
    if view.dtype == MEMBER_I64:
        return _Number(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[], True)
    raise Error("RuntimeError: mojolearn core: " + est + "'s digest reads a block of dtype " + String(view.dtype))


def _word(record: MemberSchemaRecord, index: Int, est: String) raises -> Float64:
    if index < 0 or index >= len(record.words):
        raise Error("RuntimeError: mojolearn core: " + est + "'s digest reads NEW word " + String(index) + " of "
            + String(len(record.words)))
    return record.words[index]


def _item(plan: MemberPlan, record: MemberSchemaRecord, state: Int, item: SchemaDigestItem,
          est: String) raises -> _Number:
    """One packed element (SCHEMA_DIGEST_ITEM_*)."""
    if item.source == SCHEMA_DIGEST_ITEM_WORD:
        return _Number(_word(record, item.index, est))
    if item.source == SCHEMA_DIGEST_ITEM_WORD_BITS:
        # a seed packed whole (SCHEMA_PACK_WORD_BITS): the float64 word holds the int64's bits
        return _Number(bitcast[DType.int64](_word(record, item.index, est)), True)
    if item.source == SCHEMA_DIGEST_ITEM_WORD_F32:
        return _Number(Float64(Float32(_word(record, item.index, est))))
    if item.source == SCHEMA_DIGEST_ITEM_BLOCK_AT:
        return _element(_export(plan, state, item.block, est), item.index, est)
    if item.source == SCHEMA_DIGEST_ITEM_BLOCK_DIM:
        var view = _export(plan, state, item.block, est)
        var rows = view.rows if view.given() else 0
        var cols = view.cols if view.cols > 0 else 0
        var dim = rows if item.index == 0 else (cols if item.index == 1 else rows * cols)
        return _Number(Int64(dim), True)
    if item.source == SCHEMA_DIGEST_ITEM_SHAPE:
        var shape = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)
        return _Number(Int64(shape[item.index]), True)
    if item.source == SCHEMA_DIGEST_ITEM_CONST:
        return _Number(item.constant)
    raise Error("RuntimeError: mojolearn core: digest item source " + String(item.source))


def _pack(name: String, dtype: Int, numbers: List[_Number]) raises -> NativeArchiveMember:
    """A packed vector as `_schema_vector` makes it (an "<i8" / "<f8" Array of shape (n,)) or a run of Python bools
    ("|b1"): int64 words by Python's int() (toward zero), float64 words, or one 0 / 1 byte each."""
    var bytes = List[UInt8]()
    var n = len(numbers)
    for k in range(n):  # small-loop(the elements of one packed member, once per digest)
        ref v = numbers[k]
        if dtype == MEMBER_I64:
            var whole = v.integer if v.exact else Int64(Int(v.number))
            archive_uint(bytes, bitcast[DType.uint64](whole), 8)
        elif dtype == MEMBER_F64:
            archive_uint(bytes, bitcast[DType.uint64](v.number), 8)
        else:
            var truth = Bool(v.integer != 0) if v.exact else Bool(v.number != 0.0)
            bytes.append(UInt8(1) if truth else UInt8(0))
    if dtype == MEMBER_I64:
        return archive_owned(name, String("<i8"), List[Int](length=1, fill=n), 8, bytes^)
    if dtype == MEMBER_F64:
        return archive_owned(name, String("<f8"), List[Int](length=1, fill=n), 8, bytes^)
    if dtype != SCHEMA_AS_BOOL:
        raise Error("RuntimeError: mojolearn core: a packed digest member of dtype " + String(dtype))
    return archive_owned(name, String("|b1"), List[Int](length=1, fill=n), 1, bytes^)


def _shape_of(form: Int, rows: Int, cols: Int, stride: Int, width: Int, name: String,
              est: String) raises -> List[List[Int]]:
    """[shape, byte strides] of a rows x cols view (row stride `stride` elements) in the member's form."""
    var shape = List[Int]()
    var strides = List[Int]()
    var squeeze = form == SCHEMA_DIGEST_FORM_SQUEEZE and rows == 1
    if form == SCHEMA_DIGEST_FORM_MATRIX or (form == SCHEMA_DIGEST_FORM_SQUEEZE and not squeeze):
        shape.append(rows)
        shape.append(cols)
        strides.append(stride * width)
        strides.append(width)
    elif form == SCHEMA_DIGEST_FORM_VECTOR or squeeze:
        if rows == 1 or rows == 0:
            shape.append(cols if rows == 1 else 0)
            strides.append(width)
        elif cols == 1:
            shape.append(rows)
            strides.append(stride * width)
        elif stride == cols:
            shape.append(rows * cols)
            strides.append(width)
        else:
            raise Error("RuntimeError: mojolearn core: " + est + "'s digest member " + name + " is a vector of a "
                + String(rows) + " x " + String(cols) + " strided view")
    else:
        if rows * cols != 1:
            raise Error("RuntimeError: mojolearn core: " + est + "'s digest member " + name + " is one value, got "
                + String(rows) + " x " + String(cols))
        shape.append(1)
        strides.append(width)
    var out = List[List[Int]]()
    out.append(shape^)
    out.append(strides^)
    return out^


def _from_view(name: String, view: MemberMatrix, dtype: Int, form: Int, est: String) raises -> NativeArchiveMember:
    """A member over a host view's words in place (no copy; `fitted_digest_hex` reads a strided one in C order)."""
    if view.dtype != dtype:
        raise Error("RuntimeError: mojolearn core: " + est + "'s digest member " + name + " is stored with dtype "
            + String(view.dtype) + ", the schema says " + String(dtype))
    var width = _width(dtype)
    var rows = view.rows if view.given() else 0
    var cols = view.cols if view.cols > 0 else 0
    var layout = _shape_of(form, rows, cols, view.stride, width, name, est)
    var first = view.data + view.offset * view.stride * width if rows > 0 else 0
    return NativeArchiveMember(name.copy(), _dtype_word(dtype), layout[0].copy(), layout[1].copy(), first,
                               rows * cols * width, width, List[UInt8]())


def _from_attribute(name: String, attr: SchemaAttributeRead, form: Int, est: String) raises -> NativeArchiveMember:
    """A member of a fitted attribute read (core/member_schema_run.mojo): a view of the state's words in place, or
    the words the read holds (an int64 value, a converted or label vector), copied into the member."""
    var width = attr.element_bytes()
    var n = attr.rows * attr.cols
    if attr.held:
        var bytes = List[UInt8]()
        archive_uint(bytes, bitcast[DType.uint64](attr.value), 8)
        var layout = _shape_of(form, 1, 1, 1, 8, name, est)
        return NativeArchiveMember(name.copy(), String("<i8"), layout[0].copy(), layout[1].copy(), 0, 8, 8, bytes^)
    if len(attr.owned) > 0 or attr.data == 0:
        # dense row-major words the read owns (`owned`; a U8 attribute's bytes lead its words)
        var bytes = List[UInt8](length=n * width, fill=0)
        if n > 0:
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(attr.owned.unsafe_ptr()))
            for b in range(n * width):  # small-loop(the bytes of one small converted attribute, once per digest)
                bytes[b] = src[b]
        var layout = _shape_of(form, attr.rows, attr.cols, attr.cols, width, name, est)
        return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), layout[0].copy(), layout[1].copy(), 0,
                                   n * width, width, bytes^)
    var layout = _shape_of(form, attr.rows, attr.cols, attr.stride, width, name, est)
    return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), layout[0].copy(), layout[1].copy(), attr.data,
                               n * width, width, List[UInt8]())


def _param_text(e: SchemaEstimator, record: MemberSchemaRecord, m: SchemaDigestMember) raises -> String:
    """Parameter `m.param`'s text as the state was made with it (its default when not given): a text as it is (the
    save schema's `str` step); an int code by `m.codes` (an int the door saved under its name)."""
    ref p = e.params[m.param]
    var value = p.default_value.copy()
    for k in range(len(record.keys)):  # small-loop(the named values of one state, once per digest)
        if record.keys[k] == p.name:
            value = record.values[k].copy()
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT and Int(value.integer) >= 0 and Int(value.integer) < len(m.codes):
        return m.codes[Int(value.integer)].copy()
    raise _refused(e.name, "its " + p.name + " holds a value whose saved text the schema does not give")


def _classes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, name: String) raises -> NativeArchiveMember:
    """The class table as the save schema's `classes` / `class_table` step writes it: the fit's numeric labels
    (int64 or float64, as `_labels.classes_member` keeps integer and real labels), or for a fit on class codes
    0 .. k-1 as int64 (the classes_ of those integer labels; k the fitted state's class count)."""
    if len(record.labels) > 0:
        ref labels = record.labels[0]
        if labels.is_text():
            # TEXT labels (lane P3-W1B): Python's digest_ of a fit on str labels is not its save schema's class table
            # (the save refuses str labels, bindings/archive_schema_native_door.mojo:2138) but rule 2, every public
            # fitted attribute (bindings/fitted_digest_door.mojo:24-28), which this schema walk does not describe:
            # refused in words rather than a different digest under the same name
            raise _refused(record.name, "it was fitted on text labels, whose digest_ Python takes over every public "
                + "fitted attribute (not the save schema's class table this library hashes)")
        var n = labels.count()
        var bytes = List[UInt8](length=8 * n, fill=0)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels.address())
        for b in range(8 * n):  # small-loop(the fit's classes, 8 bytes each, once per digest)
            bytes[b] = src[b]
        return archive_owned(name, _dtype_word(labels.dtype), List[Int](length=1, fill=n), 8, bytes^)
    var k = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[2]
    var bytes = List[UInt8]()
    for c in range(k):  # small-loop(the fit's class codes, once per digest)
        archive_uint(bytes, UInt64(c), 8)
    return archive_owned(name, String("<i8"), List[Int](length=1, fill=k), 8, bytes^)


def _present(m: SchemaDigestMember, record: MemberSchemaRecord) -> Bool:
    """The member's `when` (no words: always): some / none of its NEW words nonzero."""
    if len(m.when_words) == 0:
        return True
    var some = False
    for k in range(len(m.when_words)):  # small-loop(the words of one condition)
        var at = m.when_words[k]
        if at < len(record.words) and Bool(record.words[at] != 0.0):
            some = True
    return some if m.when_nonzero else not some


def member_digest_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """THE FITTED DIGEST of a member state (`mojolearn_member_digest`, the Mojo API's `Member.digest`): 64 lowercase
    hex digits, `model.digest_`'s for the same fit (module note), or refused in words."""
    if plan.route.mode == 0:
        # digest_'s own words for a fast model (bindings/fitted_digest_door.mojo; lane AUDIT-CAPIDEV)
        raise Error("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, "
            + "so a fast model has no digest")
    if not record.named():
        raise _refused(record.name, "a state made by mojolearn_member_new has no schema estimator, whose fields "
            + "digest_ hashes; make it with mojolearn_estimator_new_named")
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE: was built per digest)
    if len(e.digest) == 0:
        if e.digest_refused.byte_length() > 0:
            raise Error(e.digest_refused)
        raise _refused(e.name, "the core schema does not describe the fields its digest_ hashes (core/schema "
            + "\"digest\", spec C45), so the C library gives no digest rather than another one")
    # lane AUDIT-STATE: a param whose text value makes Python's digest_ fall back to the public fitted attributes
    # (its save schema's int() refuses a str field: KMeans random_state='5', which the fit reads with int())
    for r in range(len(e.digest_refuse_text)):  # small-loop(the estimator's refuse_text params, once per digest)
        ref p = e.params[e.digest_refuse_text[r]]
        for k in range(len(record.keys)):  # small-loop(the named values of one state)
            if record.keys[k] == p.name and record.values[k].kind == SCHEMA_VALUE_TEXT:
                raise _refused(e.name, "its " + p.name + " was given as text, which digest_'s saved-model fields "
                    + "do not read (Python's digest_ then hashes the public fitted attributes, not described here)")
    # an unfitted state: refused by its export, in the member's words (as before)
    var probe = MemberCall(plan.route, state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)
    for g in range(len(e.digest_guards)):  # small-loop(the estimator's digest guards)
        ref guard = e.digest_guards[g]
        var held = Float64(0.0)
        if guard.dim >= 0:
            held = _item(plan, record, state, SchemaDigestItem(SCHEMA_DIGEST_ITEM_BLOCK_DIM, guard.block, guard.dim,
                                                                0.0), e.name).number
        else:
            held = _element(_export(plan, state, guard.block, e.name), guard.at, e.name).number
        if Bool(held != guard.equals):
            raise Error(guard.text)
    var members = List[NativeArchiveMember]()
    for k in range(len(e.digest)):  # driver-loop: over the digest's members (a handful), in name order
        ref m = e.digest[k]
        if not _present(m, record):
            continue
        if m.source == SCHEMA_DIGEST_TEXT:
            members.append(archive_string(m.name, m.text))
        elif m.source == SCHEMA_DIGEST_CLASS:
            members.append(archive_string(m.name, e.name))
        elif m.source == SCHEMA_DIGEST_MODE:
            members.append(archive_string(m.name, String("identical")))  # a fast state was refused above
        elif m.source == SCHEMA_DIGEST_PARAM_TEXT:
            members.append(archive_string(m.name, _param_text(e, record, m)))
        elif m.source == SCHEMA_DIGEST_ATTRIBUTE:
            var attr = schema_attribute_read(plan, record, state, e, m.attribute)
            members.append(_from_attribute(m.name, attr, m.form, e.name))
        elif m.source == SCHEMA_DIGEST_BLOCK:
            members.append(_from_view(m.name, _export(plan, state, m.block, e.name), m.dtype, m.form, e.name))
        elif m.source == SCHEMA_DIGEST_PACK:
            var numbers = List[_Number]()
            for i in range(len(m.items)):  # small-loop(the elements of one packed member)
                numbers.append(_item(plan, record, state, m.items[i], e.name))
            members.append(_pack(m.name, m.dtype, numbers))
        elif m.source == SCHEMA_DIGEST_CLASSES:
            members.append(_classes(plan, record, state, m.name))
        else:
            raise Error("RuntimeError: mojolearn core: digest member source " + String(m.source))
    # the views read the state's own words, which no call changes before the hash (one call, the caller's state)
    var digest = fitted_digest_hex(e.name, members)
    return digest^
