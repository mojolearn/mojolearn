# SPDX-License-Identifier: Apache-2.0
"""A CONTAINER ATTRIBUTE AS A NESTED RESULT (lane adapters-thin, 2026-12-09; adapters-dedup-INVENTORY rows 3, 4, 5;
capi/mojolearn_core.h MOJOLEARN_PRESENT_RESULT). An attribute whose schema states a "container" (tuple / list / csr)
was presented by EVERY adapter by hand from the plain read: Python `_contain` / `_Contained`, C++ items_attribute /
rows_attribute / tuple_attribute / csr_attribute, Rust item_of / tuple_rows / attribute_csr, Go runtime_forms.go, Julia
`_contain`, R `.ml_contain`, MATLAB contain / typed_item, Lean contain / csrRecord, Mojo attribute_csr; and they
disagreed (rows of a flat read: pairs in four languages, one flat list in two, one row in Lean; a CSR's columns: the
named attribute in five, square in two). The core now writes the one form, in the RESULT's nesting grammar
(core/result_store.mojo THE NESTING OF A DOTTED RESULT), read by every adapter's one nested reader:

  tuple / list    fields "0" .. "n-1", each a rank-0 field in its item type (item_types cycled: int in the read's own
                  integer dtype, int32 / uint8 / int64, and int64 for a float read (lane thin2-core: the dtype word is
                  the class R and MATLAB make, `container_int_dtype`), float
                  MEMBER_F64, bool BOOL, str TEXT; none stated: the read's dtype), the root "" a TUPLE / LIST of n
  container_rows  one container per ROW: fields "<i>.<j>", the root a LIST of m rows, each row "<i>" a TUPLE / LIST of
                  w items (item_types cycled over j). w: "width" when stated, else the read's columns for a rank-2 read,
                  else 2 (a rank-1 read of pairs: split_descriptor's (n_train, n_test)), Python's rule (`_contain`:
                  a vector read as reshape(-1, 2), a matrix by its rows)
  csr             "@form" RESULT_FORM_CSR with "data", "indices", "indptr" (each rank 1, as stored: the list read's
                  items 2, 1, 0) and "shape" (int64 [2]: the attributes "csr_shape" names, "rows" the row count
                  indptr gives)

Python's None (an absent read) answers one field named as the attribute of MEMBER_NONE (rows 0): the VALUE form, the
language's none. The plain read (mojolearn_estimator_attribute) stays served for a container attribute.

Cost: once per read of such an attribute (one attribute read, one copy of its elements into the fields); nothing on
any other read (one compare of `container`). Serial by nature: a handful of values (a container is a setting-sized
read: a fold's sizes, a run's (iterations, evaluations, ...)), so one pass.
"""
from std.memory import bitcast
from core.member_abi import MemberPlan, MEMBER_F64, MEMBER_I64, MEMBER_I32, MEMBER_F32, MEMBER_U8, MEMBER_NONE
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SCHEMA_CONTAINER_TUPLE, SCHEMA_CONTAINER_LIST, SCHEMA_CONTAINER_CSR, SCHEMA_ITEM_INT,
    SCHEMA_ITEM_FLOAT, SCHEMA_ITEM_BOOL, SCHEMA_ITEM_STR, SCHEMA_DTYPE_TEXT,
)
from core.member_schema_run import (
    schema_attribute_read, schema_attribute_copy, schema_attribute_item, schema_attribute_items, schema_attribute_rank,
    SchemaAttributeRead,
)
from core.result_store import ResultArray, ResultNesting
from core.member_result import RESULT_FORM_CSR

#: MOJOLEARN_DTYPE_BOOL (one byte, 0 false): a "bool" item
comptime _DTYPE_BOOL = 16


def _scalar(var name: String, dtype: Int, word: UInt64) -> ResultArray:
    """A rank-0 field of one element (`word`'s low bytes in `dtype`)."""
    var size = 1 if dtype == _DTYPE_BOOL else 8
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = word
    if size == 1:
        bytes.resize(1, UInt8(0))
    return ResultArray(name^, dtype, 0, 1, 0, bytes^)


def _text_scalar(var name: String, text: String) -> ResultArray:
    """A rank-0 TEXT field of one value (its UTF-8 bytes and a NUL)."""
    var bytes = List[UInt8](capacity=text.byte_length() + 1)
    var src = text.as_bytes()
    for b in range(len(src)):  # small-loop(the bytes of one text item)
        bytes.append(src[b])
    bytes.append(UInt8(0))
    return ResultArray(name^, SCHEMA_DTYPE_TEXT, 0, 1, 0, bytes^)


@always_inline
def container_int_dtype(read_dtype: Int) -> Int:
    """THE INTEGER CLASS OF AN "int" ITEM (lane thin2-core, item 5; was R's ints flag, mojolearn_glue.c
    `ml_result_fields_as`, and MATLAB's `ml_items_as_read`, each re-typing the items): an int item of an integer read
    is written in the READ'S OWN integer dtype (int32, uint8, int64), so the field's dtype word names the class the
    language makes; an int item of a float read is int64 (Python's int). No runtime guesses: it reads the dtype."""
    if read_dtype == MEMBER_I32 or read_dtype == MEMBER_U8:
        return read_dtype
    return MEMBER_I64


def _int_scalar(var name: String, dtype: Int, v: Int64) -> ResultArray:
    """A rank-0 integer field of `v` in `dtype` (int64, int32 or uint8: its low bytes, little-endian)."""
    var field = _scalar(name^, MEMBER_I64, UInt64(v))
    if dtype == MEMBER_I32:
        field.data.resize(4, UInt8(0))
        field.dtype = MEMBER_I32
    elif dtype == MEMBER_U8:
        field.data.resize(1, UInt8(0))
        field.dtype = MEMBER_U8
    return field^


def _item(var name: String, x: Float64, exact: Int64, integral: Bool, item_type: Int,
          int_dtype: Int = MEMBER_I64) -> ResultArray:
    """One item in its stated type (`item_type` -1: as read: an int for an integer read, else a float64); an "int"
    item in `int_dtype` (`container_int_dtype` of the read)."""
    var t = item_type
    if t < 0:
        t = SCHEMA_ITEM_INT if integral else SCHEMA_ITEM_FLOAT
    if t == SCHEMA_ITEM_INT:
        var v = exact if integral else Int64(Int(x))
        return _int_scalar(name^, int_dtype, v)
    if t == SCHEMA_ITEM_BOOL:
        var on = (exact != 0) if integral else (x != 0.0)
        return _scalar(name^, _DTYPE_BOOL, UInt64(1) if on else UInt64(0))
    if t == SCHEMA_ITEM_STR:
        return _text_scalar(name^, String(Int(exact)) if integral else String(x))
    return _scalar(name^, MEMBER_F64, bitcast[DType.uint64](Float64(Int(exact)) if integral else x))


def _texts_of(attr: SchemaAttributeRead) raises -> List[String]:
    """A TEXT read's values (NUL-ended UTF-8 back to back)."""
    var n = attr.rows * max(attr.cols, 1)
    var bytes = List[UInt8](length=max(n, 1), fill=UInt8(0))
    if n > 0:
        schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), n)
    var out = List[String]()
    var start = 0
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for b in range(n):  # small-loop(the bytes of one text attribute)
        if bytes[b] == 0:
            out.append(String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src + start, length=b - start))))
            start = b + 1
    _ = len(bytes)  # read through `src` above
    return out^


@always_inline
def container_row_width(declared: Int, rank: Int, cols: Int) -> Int:
    """THE ROWS' WIDTH of a "container_rows" read (module note): the stated "width", else a rank-2 read's columns, else
    2 (a rank-1 read of pairs). Python's `_contain` rule, the one every adapter now reads."""
    if declared > 0:
        return declared
    if rank == 2 and cols > 0:
        return cols
    return 2


def container_item(var name: String, x: Float64, exact: Int64, integral: Bool, item_type: Int,
                   int_dtype: Int = MEMBER_I64) -> ResultArray:
    """One item in its stated type (module note; the native check reads it)."""
    return _item(name^, x, exact, integral, item_type, int_dtype)


def member_container_result(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                            which: Int) raises -> List[ResultArray]:
    """The RESULT fields of container attribute `which` of the fitted `state` (module note). Once per read."""
    ref a = e.attributes[which]
    var out = List[ResultArray]()
    if a.container == SCHEMA_CONTAINER_CSR:
        return _csr(plan, record, state, e, which)
    var attr = schema_attribute_read(plan, record, state, e, which)
    if attr.none or attr.dtype == MEMBER_NONE:
        out.append(ResultArray(a.name.copy(), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
        return out^
    var types = a.item_types.copy()
    var tuple_form = a.container == SCHEMA_CONTAINER_TUPLE
    var nesting = ResultNesting()
    if attr.text:
        var texts = _texts_of(attr)
        for i in range(len(texts)):  # small-loop(the text items of one container)
            out.append(_text_scalar(String(i), texts[i]))
        if tuple_form:
            nesting.as_tuple(String(""), len(texts))
        else:
            nesting.as_list(String(""), len(texts))
        var declared_t = nesting.fields()
        for d in range(len(declared_t)):  # small-loop(the three nesting fields)
            out.append(declared_t[d].copy())
        return out^
    var n = attr.rows * max(attr.cols, 1)
    # (thin-core audit: a BOOL read with no item type stated is Python's bool items, as `_contain`'s v.item() gave)
    var as_read = SCHEMA_ITEM_BOOL if attr.dtype == _DTYPE_BOOL else -1
    var integral = (attr.dtype == MEMBER_I64 or attr.dtype == MEMBER_I32 or attr.dtype == MEMBER_U8
                    or attr.dtype == _DTYPE_BOOL)
    var words = List[UInt64](length=max(n, 1), fill=UInt64(0))
    if n > 0:
        schema_attribute_copy(attr, Int(words.unsafe_ptr()), n * 8, MEMBER_I64 if integral else MEMBER_F64)
    var int_dtype = container_int_dtype(attr.dtype)  # lane thin2-core (item 5): an int item in the read's class
    if not a.container_rows:
        for i in range(n):  # small-loop(the items of one container)
            var t = types[i % len(types)] if len(types) > 0 else as_read
            out.append(_item(String(i), bitcast[DType.float64](words[i]), bitcast[DType.int64](words[i]), integral, t,
                             int_dtype))
        if tuple_form:
            nesting.as_tuple(String(""), n)
        else:
            nesting.as_list(String(""), n)
    else:
        var width = container_row_width(a.container_width, schema_attribute_rank(record, a), attr.cols)
        if n % width != 0:
            raise Error("ValueError: mojolearn core: " + e.name + "." + a.name + " holds " + String(n)
                + " values, not rows of " + String(width))
        var m = n // width
        nesting.as_list(String(""), m)
        for r in range(m):  # small-loop(the rows of one container)
            for j in range(width):  # small-loop(one row's items)
                var t = types[j % len(types)] if len(types) > 0 else as_read
                var w = words[r * width + j]
                out.append(_item(String(r) + "." + String(j), bitcast[DType.float64](w), bitcast[DType.int64](w),
                                 integral, t, int_dtype))
            if tuple_form:
                nesting.as_tuple(String(r), width)
            else:
                nesting.as_list(String(r), width)
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        out.append(declared[d].copy())
    # lane thin3-core (audit of thin2-core item 5): THE READ'S CLASS, stated. An "int" item's field is in
    # `container_int_dtype` of the read (int32 / uint8 / int64; int64 for a float read: Python's int), and the read's
    # own dtype is stated here as "@read_dtype" (int64 rank 0, a MEMBER_* code: F64 / F32 / I64 / I32 / U8 / BOOL), so
    # each language keeps what it made before from the item's field dtype AND the read's class: MATLAB's double items
    # of a double read (its `ml_items_as_read`), R's integer items of an integer read. A '@' field: never a public
    # field (FunctionResult.public), read by name only. Once per container read.
    out.append(_scalar(String(CONTAINER_READ_DTYPE_FIELD), MEMBER_I64, UInt64(attr.dtype)))
    return out^


#: lane thin3-core: the field naming a container read's own dtype (`member_container_result`)
comptime CONTAINER_READ_DTYPE_FIELD = "@read_dtype"


def _list_item_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                     item: Int, var name: String) raises -> ResultArray:
    """Item `item` of a list attribute as a rank-1 field of its stored dtype (one copy)."""
    var attr = schema_attribute_item(plan, record, state, e, which, item)
    var count = attr.rows * max(attr.cols, 1)
    var bytes = List[UInt8](length=max(attr.bytes(), 8), fill=UInt8(0))
    if count > 0:
        schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), len(bytes))
    return ResultArray(name^, attr.dtype, 1, count, 0, bytes^)


def _shape_word(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, at: Int,
                indptr_rows: Int) raises -> Int64:
    """One extent of a CSR record: attribute `at`'s one value (n_groups_), or (-1) the rows indptr gives."""
    if at < 0:
        return Int64(indptr_rows)
    var attr = schema_attribute_read(plan, record, state, e, at)
    var word = List[Int64](length=1, fill=Int64(0))
    if attr.rows * max(attr.cols, 1) >= 1:
        schema_attribute_copy(attr, Int(word.unsafe_ptr()), 8, MEMBER_I64)
    return word[0]


def _csr(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
         which: Int) raises -> List[ResultArray]:
    """A "csr" container: the list read's (indptr, indices, data) as the four CSR fields and "@form" (module note)."""
    ref a = e.attributes[which]
    var count = schema_attribute_items(plan, record, state, e, which)
    if count != 3:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is a CSR record of " + String(count)
            + " arrays (indptr, indices, data: 3)")
    var out = List[ResultArray]()
    var indptr = _list_item_bytes(plan, record, state, e, which, 0, String("indptr"))
    var rows = max(indptr.rows - 1, 0)
    out.append(_list_item_bytes(plan, record, state, e, which, 2, String("data")))
    out.append(_list_item_bytes(plan, record, state, e, which, 1, String("indices")))
    var shape_bytes = List[UInt8](length=16, fill=UInt8(0))
    var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(shape_bytes.unsafe_ptr()))
    shape[0] = _shape_word(plan, record, state, e, a.csr_rows_at, rows)
    shape[1] = _shape_word(plan, record, state, e, a.csr_cols_at, rows)
    out.append(indptr^)
    out.append(ResultArray(String("shape"), MEMBER_I64, 1, 2, 0, shape_bytes^))
    var form_bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(form_bytes.unsafe_ptr()))[] = Int64(RESULT_FORM_CSR)
    out.append(ResultArray(String("@form"), MEMBER_I64, 0, 1, 0, form_bytes^))
    return out^
