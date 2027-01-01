# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                  indptr gives). Without a "list" (sparse_coef_; and coef_ of a state whose `sparsify` was called): the
                  nonzero entries of the dense read, a vector as one row

Python's None (an absent read) answers one field named as the attribute of MEMBER_NONE (rows 0): the VALUE form, the
language's none. The plain read (mojolearn_estimator_attribute) stays served for a container attribute.

Cost: once per read of such an attribute (one attribute read, one copy of its elements into the fields); nothing on
any other read (one compare of `container`). Serial by nature: a handful of values (a container is a setting-sized
read: a fold's sizes, a run's (iterations, evaluations, ...)), so one pass.
"""
from std.memory import bitcast
from core.abi.abi_core import MemberPlan
from core.member_dtypes import MEMBER_F64, MEMBER_I64, MEMBER_I32, MEMBER_F32, MEMBER_U8, MEMBER_NONE
from core.member_dtypes import member_dtype_bytes  # lane thin4-core (D1 e): a rows_tuple read's element bytes
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SCHEMA_CONTAINER_TUPLE, SCHEMA_CONTAINER_LIST, SCHEMA_CONTAINER_CSR, SCHEMA_ITEM_INT,
    SCHEMA_CONTAINER_NAMED, SCHEMA_CONTAINER_ROWS_TUPLE,  # lane thin4-core (D1 e)
    SCHEMA_ITEM_FLOAT, SCHEMA_ITEM_BOOL, SCHEMA_ITEM_STR, SCHEMA_DTYPE_TEXT,
)
from core.member_schema_types import SCHEMA_CONTAINER_MAPPING, SCHEMA_VALUE_INT  # lane thin7-core (item 1)
from core.member_schema_types import SCHEMA_CONTAINER_LABELS_DICT  # lane core-asks (item 3)
from core.result_keys import answer_text_key, answer_int_key, answer_float_key  # lane core-asks (item 3)
from core.member_schema_run import (
    schema_attribute_read, schema_attribute_copy, schema_attribute_item, schema_attribute_items, schema_attribute_rank,
    SchemaAttributeRead, schema_attribute_item_rank, schema_attribute_item_shape,
)
from core.member_schema_run import schema_attribute_given_text  # lane core10 (mechanism 9)
from core.member_schema_run import schema_attribute_shape  # lane w708: a labels_dict whose state answers one array
from core.result_store import ResultArray, ResultNesting, RESULT_SHARED_TABLE
from core.result_array import result_shaped, RESULT_ANSWER_FIELDS  # lane w520-s1a: per-label tables
from core.member_result import RESULT_FORM_CSR
from core.member_schema_types import SchemaAttribute
from core.sparse_result import dense_csr_result  # lane w1107: a dense attribute's nonzero entries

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
            out.append(String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(start), length=b - start))))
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
    if a.container == 0:
        return _dense_csr(plan, record, state, e, which)  # (lane w1107: `attribute_sparse_now` answered for it)
    if a.container == SCHEMA_CONTAINER_NAMED:
        # lane thin4-core (D1 e): a LIST read's items as one mapping, read item by item (no whole read)
        # lane w734: a key holding "{}" ("split{}_test_score") names every item the other keys do not, numbered from 0
        # (GraphicalLassoCV.cv_results_, whose split count the fit decides). Only a list the state counts may hold one
        # (tools/ops/gen_member_schema.py `check_attribute`): no key of a fixed list is searched, and only such a list's
        # items are counted
        var counted = a.list_count == 0
        var j = 0
        for k in range(len(a.item_keys)):  # small-loop(the mapping's keys: a handful)
            if counted and "{}" in a.item_keys[k]:
                var named = schema_attribute_items(plan, record, state, e, which) - (len(a.item_keys) - 1)
                for r in range(named):  # small-loop(the fit's splits)
                    out.append(_list_item_bytes(plan, record, state, e, which, j,
                                                a.item_keys[k].replace("{}", String(r)), True))
                    j += 1
                continue
            out.append(_list_item_bytes(plan, record, state, e, which, j, a.item_keys[k].copy(), True))
            j += 1
        return out^
    var given = schema_attribute_given_text(record, e, which)
    if given.byte_length() > 0:
        # lane core10 (mechanism 9): a container attribute the state holds only for some forms of its parameter answers
        # the parameter as given (Conv padding='same'): one rank-0 text field named as the attribute, as None is
        out.append(_text_scalar(a.name.copy(), given))
        return out^
    var attr = schema_attribute_read(plan, record, state, e, which)
    if attr.none or attr.dtype == MEMBER_NONE:
        out.append(ResultArray(a.name.copy(), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
        return out^
    if a.container == SCHEMA_CONTAINER_MAPPING:
        return _mapping(record, e, which, attr)  # lane thin7-core (item 1); one compare otherwise
    if a.container == SCHEMA_CONTAINER_LABELS_DICT:
        return _labels_dict(plan, record, state, e, which, attr)  # lane core-asks (item 3); one compare otherwise
    if a.container >= SCHEMA_CONTAINER_NAMED:  # (4, the retired records form, is never stored: audit w540-p4a)
        return _python_forms(plan, record, state, e, which, attr)  # lane thin4-core (D1 e); one compare otherwise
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


def container_param_is_int(record: MemberSchemaRecord, e: SchemaEstimator, param: String) -> Bool:
    """Whether construction parameter `param` holds an INT for this state: its given value (the record's), else its
    default (the schema's). Lane thin7-core (item 1): the type rule of a "mapping" item ("item_types_of"; was python_capi
    `_DictAttribute`'s isinstance(given, int)). A scan of a handful of names, once per read."""
    for i in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[i] == param:
            return record.values[i].kind == SCHEMA_VALUE_INT
    for i in range(len(e.params)):  # small-loop(the estimator's params)
        if e.params[i].name == param:
            return e.params[i].default_value.kind == SCHEMA_VALUE_INT
    return False


def _mapping(record: MemberSchemaRecord, e: SchemaEstimator, which: Int,
             attr: SchemaAttributeRead) raises -> List[ResultArray]:
    """A "mapping" container (lane thin7-core, item 1; was every adapter's "dict_keys" map: python_capi `_DictAttribute`,
    Julia `_dict_attribute`, MATLAB dict_names, R attribute()): element k of the vector read as field "<key k>", a
    rank-0 item typed by `item_types_of` (the named parameter's int-ness), else `item_types` (cycled), else float; the
    root is the undeclared MAPPING of the RESULT's nesting grammar (core/result_store.mojo); a read of no values is an
    empty mapping (no field). More values than keys: THE PACKED MAPPING (`_packed_mapping`), else refused in words, never
    cut. Once per read; a handful of values."""
    ref a = e.attributes[which]
    var out = List[ResultArray]()
    if attr.text:
        raise Error("TypeError: mojolearn core: " + e.name + "." + a.name + " is a text read, not a mapping of numbers")
    var integral = (attr.dtype == MEMBER_I64 or attr.dtype == MEMBER_I32 or attr.dtype == MEMBER_U8
                    or attr.dtype == _DTYPE_BOOL)
    var n = attr.rows * max(attr.cols, 1)
    var words = _read_words(attr, integral)
    var int_dtype = container_int_dtype(attr.dtype)
    if n > len(a.item_keys):
        if not _packed_mapping(a.item_keys, words, n, integral, out):
            raise Error("ValueError: mojolearn core: " + e.name + "." + a.name + " holds " + String(n) + " values for "
                + String(len(a.item_keys)) + " keys")
        out.append(_scalar(String(CONTAINER_READ_DTYPE_FIELD), MEMBER_I64, UInt64(attr.dtype)))
        return out^
    for k in range(n):  # small-loop(the mapping's keys: a handful)
        var t = a.item_types[k % len(a.item_types)] if len(a.item_types) > 0 else SCHEMA_ITEM_FLOAT
        if k < len(a.item_types_of) and a.item_types_of[k].byte_length() > 0:
            t = SCHEMA_ITEM_INT if container_param_is_int(record, e, a.item_types_of[k]) else SCHEMA_ITEM_FLOAT
        out.append(_item(a.item_keys[k].copy(), bitcast[DType.float64](words[k]), bitcast[DType.int64](words[k]),
                         integral, t, int_dtype))
    out.append(_scalar(String(CONTAINER_READ_DTYPE_FIELD), MEMBER_I64, UInt64(attr.dtype)))
    return out^


def _packed_mapping(keys: List[String], words: List[UInt64], n: Int, integral: Bool, mut out: List[ResultArray]) -> Bool:
    """THE PACKED MAPPING (lane w709): a "mapping" whose entries are arrays too, in one float64 read longer than its
    keys (the neighbours estimators' effective_metric_params_ with metric_params: neighbors/metric_params_schema.mojo
    `metric_params_packed`). Entry after entry: its key's place in `item_keys`, its rank (0, 1, 2), its rows and columns
    (0 columns for a vector), then rows x columns values; each entry one float64 field under its key. False (nothing
    added) for a read that is not laid out so, which the caller refuses. Once per read; a handful of entries."""
    if integral:
        return False
    var made = List[ResultArray]()
    var at = 0
    while at < n:  # small-loop(the mapping's entries: a handful)
        if at + 4 >= n:
            return False  # a head and at least one value
        var head = List[Int](capacity=4)
        for k in range(4):  # small-loop(the four head words)
            var x = bitcast[DType.float64](words[at + k])
            if not (x >= 0.0 and x < 2147483648.0) or Float64(Int(x)) != x:
                return False
            head.append(Int(x))
        var count = head[2] * max(head[3], 1)
        if head[0] >= len(keys) or head[1] > 2 or count < 1 or at + 4 + count > n or (
                head[1] == 0 and count != 1) or (head[1] == 2) != (head[3] > 0):
            return False
        at += 4
        var bytes = List[UInt8](length=8 * count, fill=UInt8(0))
        var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
        for k in range(count):  # small-loop(one entry's values: a parameter's)
            dst[unsafe_offset=k] = words[at + k]
        at += count
        made.append(ResultArray(keys[head[0]].copy(), MEMBER_F64, head[1], head[2], head[3], bytes^))
    for k in range(len(made)):  # small-loop(the entries)
        out.append(made[k].copy())
    return True


def _labels_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                 attr: SchemaAttributeRead) raises -> List[ResultArray]:
    """A "labels_dict" container (lane core-asks, item 3; was python_capi `_contain_more` / `_Contained`, the last
    container only Python presented: LogisticRegressionCV.scores_ / coefs_paths_ as {class label: the read}): ONE
    MAPPING whose keys are the label VALUES the attribute `keys_from_at` holds (classes_, as the core presents it: a
    text label its THE KEY SEGMENTS text key, an integer label its int key, a bool label "%T" / "%F", a real label its
    float key, so a reader gives back Python's int / float / str / bool key), each key's field the WHOLE read as stored
    (its rank, extents and dtype). The RESULT_SHARED_TABLE form owns one table for all keys; the first public field
    holds its bytes. Binary fits expose only the second label, still as a mapping. Once per read."""
    ref a = e.attributes[which]
    var tables = List[Int]()
    if a.shape_block >= 0:
        # lane w708 (LogisticRegressionCV use_legacy_attributes=False): an attribute whose STATE says its layout by its
        # shape block. More than two extents: the read is one array of them, answered whole under the attribute's own
        # name (a RESULT of one field is that value); two, the read's rows and columns: the {label: table} below
        var shape = schema_attribute_shape(plan, record, state, e, which)
        if shape[0] > 2 and len(shape) == shape[0] + 2:
            tables = shape.copy()  # lane w999: the labels' tables, of any rank
        elif shape[0] > 2:
            var size = attr.rows * max(attr.cols, 1) * member_dtype_bytes(attr.dtype)
            var whole = List[UInt8](length=max(size, 8), fill=UInt8(0))
            if size > 0:
                schema_attribute_copy(attr, Int(whole.unsafe_ptr()), size, publish=False)  # a field: its mint publishes
            var extents = List[Int](capacity=shape[0])
            for k in range(shape[0]):  # small-loop(the extents: at most eight)
                extents.append(shape[1 + k])
            var one = List[ResultArray]()
            one.append(result_shaped(a.name.copy(), attr.dtype, extents, whole^))
            return one^
    if a.keys_from_at < 0:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " has no labels attribute")
    var labels = schema_attribute_read(plan, record, state, e, a.keys_from_at)
    var keys = List[String]()
    if labels.text:
        var texts = _texts_of(labels)
        for k in range(len(texts)):  # small-loop(the labels)
            keys.append(answer_text_key(texts[k]))
    elif not labels.none:
        var integral = (labels.dtype == MEMBER_I64 or labels.dtype == MEMBER_I32 or labels.dtype == MEMBER_U8
                        or labels.dtype == _DTYPE_BOOL)
        var words = _read_words(labels, integral)
        var n_labels = labels.rows * max(labels.cols, 1)
        for k in range(n_labels):  # small-loop(the labels)
            if labels.dtype == _DTYPE_BOOL:
                keys.append(String("%T") if bitcast[DType.int64](words[k]) != 0 else String("%F"))
            elif integral:
                keys.append(answer_int_key(bitcast[DType.int64](words[k])))
            else:
                keys.append(answer_float_key(bitcast[DType.float64](words[k])))
    var first = 1 if len(keys) == 2 else 0
    var rank = schema_attribute_rank(record, a)
    var n = attr.rows * max(attr.cols, 1)
    var width = member_dtype_bytes(attr.dtype)
    if len(tables) > 0:
        return _labels_shaped(attr, keys, first, width, tables, a.label_table_at >= 0, e.name + "." + a.name)
    if a.label_table_at >= 0:
        return _labels_tables(plan, record, state, e, which, attr, keys, first, width)
    var out = List[ResultArray](capacity=len(keys) - first + 1)
    for k in range(first, len(keys)):  # small-loop(the kept labels: one field each)
        if k != first:
            # Name only. result_field and the directory use the first field's storage for every public key.
            out.append(ResultArray(keys[k].copy(), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
            continue
        var data = List[UInt8](length=max(n * width, 8), fill=UInt8(0))
        if n > 0:
            schema_attribute_copy(attr, Int(data.unsafe_ptr()), n * width, publish=False)  # a field: its mint publishes
        out.append(ResultArray(keys[k].copy(), attr.dtype, rank, attr.rows if rank >= 2 else n,
                               max(attr.cols, 1) if rank >= 2 else 0, data^))
    out.append(_scalar(String("@form"), MEMBER_I64, UInt64(RESULT_SHARED_TABLE)))
    return out^


def _labels_shaped(attr: SchemaAttributeRead, keys: List[String], first: Int, width: Int, shape: List[Int], own: Bool,
                   what: String) raises -> List[ResultArray]:
    """A "labels_dict" whose state says its tables (lane w999; `shape` [rank, tables, extents of one table .., 1],
    core/member_schema_run.mojo `_shape_of_block`): `own`, one table a kept label, else the one table every label
    shares, in the forms `_labels_tables` and `_labels_dict` answer. Refused in words when the tables are not the
    labels'. Once per read."""
    var extents = List[Int](capacity=shape[0])
    var count = 1
    for k in range(1, shape[0]):  # small-loop(the extents: at most seven)
        extents.append(shape[1 + k])
        count *= shape[1 + k]
    var kept = len(keys) - first
    if shape[1] != (kept if own else 1) or kept < 1:
        raise Error("ValueError: mojolearn core: " + what + " holds " + String(shape[1]) + " tables for "
            + String(kept) + " labels")
    var per = count * width
    var whole = List[UInt8](length=max(shape[1] * per, 8), fill=UInt8(0))
    if per > 0:
        schema_attribute_copy(attr, Int(whole.unsafe_ptr()), shape[1] * per, publish=False)  # a field: its mint publishes
    var out = List[ResultArray](capacity=kept + 1)
    for t in range(kept):  # small-loop(the kept labels)
        if not own and t > 0:
            out.append(ResultArray(keys[first + t].copy(), MEMBER_NONE, 0, 0, 0, List[UInt8]()))  # its name only
            continue
        var data = List[UInt8](length=max(per, 8), fill=UInt8(0))
        for i in range(per):  # small-loop(one table's bytes)
            data[i] = whole[t * per + i]
        out.append(result_shaped(keys[first + t].copy(), attr.dtype, extents, data^))
    out.append(_scalar(String("@form"), MEMBER_I64, UInt64(RESULT_ANSWER_FIELDS if own else RESULT_SHARED_TABLE)))
    return out^


def _labels_tables(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                   attr: SchemaAttributeRead, keys: List[String], first: Int, width: Int) raises -> List[ResultArray]:
    """A "labels_dict" whose kept labels each hold their OWN table (lane w520-s1a, SchemaAttribute.label_table_at:
    LogisticRegressionCV.coefs_paths_, scikit-learn's {class: (n_folds, n_cs, n_dof)}, only the second label for two
    labels): the read's rows are the kept labels' tables in label order, each `a x b` rows of the read's columns, `a`
    and `b` the rows and columns of the attribute `label_table_at` (scores_: folds x Cs); field <label> the rank-3
    table (a, b, cols), the answer a FIELDS mapping of them (never VALUE, even for one label). Refused in words when the
    read is not that many tables. Once per read."""
    ref a = e.attributes[which]
    var like = schema_attribute_read(plan, record, state, e, a.label_table_at)
    var ta = like.rows
    var tb = max(like.cols, 1)
    var cols = max(attr.cols, 1)
    var tables = len(keys) - first
    if tables < 1 or attr.rows != tables * ta * tb:
        raise Error("ValueError: mojolearn core: " + e.name + "." + a.name + " holds " + String(attr.rows)
            + " rows, not " + String(tables) + " tables of " + String(ta) + " x " + String(tb))
    var n = attr.rows * cols
    var whole = List[UInt8](length=max(n * width, 8), fill=UInt8(0))
    if n > 0:
        schema_attribute_copy(attr, Int(whole.unsafe_ptr()), n * width, publish=False)  # a field: its mint publishes
    var per = ta * tb * cols * width
    var out = List[ResultArray](capacity=tables + 1)
    for t in range(tables):  # small-loop(the kept labels: one table each)
        var data = List[UInt8](length=max(per, 8), fill=UInt8(0))
        for i in range(per):  # small-loop(one table's bytes)
            data[i] = whole[t * per + i]
        var shape: List[Int] = [ta, tb, cols]
        out.append(result_shaped(keys[first + t].copy(), attr.dtype, shape, data^))
    out.append(_scalar(String("@form"), MEMBER_I64, UInt64(RESULT_ANSWER_FIELDS)))
    return out^


def _read_words(attr: SchemaAttributeRead, integral: Bool) raises -> List[UInt64]:
    """Every element of a numeric read as one 64-bit word (int64 for an integer read, else float64's bits)."""
    var n = attr.rows * max(attr.cols, 1)
    var words = List[UInt64](length=max(n, 1), fill=UInt64(0))
    if n > 0:
        schema_attribute_copy(attr, Int(words.unsafe_ptr()), n * 8, MEMBER_I64 if integral else MEMBER_F64)
    return words^


def _python_forms(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                  attr: SchemaAttributeRead) raises -> List[ResultArray]:
    """THE CONTAINERS THAT WERE PYTHON'S ONLY (lane thin4-core, D1 e; was python_capi `_contain_more` / `_Contained`),
    written in the RESULT's nesting grammar like every other container (module note):
      (records, one MAPPING per row over `item_keys` (the retired parallel query holder.last_shards_), is RETIRED: audit w540-p4a, its one
      attribute went with the class; SCHEMA_CONTAINER_RECORDS 4 is not reused)
      named       a list read's items as ONE MAPPING over `item_keys`: field "<key>" item j's array, as stored
                  (MCMC.last_state)
      ragged      a TUPLE of tuples: the read cut by the ends the attribute `keys_from_at` holds, fields "<i>.<j>" rank-0
                  items (parameter_shapes)
      rows_tuple  a rank-2 read as the TUPLE of its rows (fields "<i>", rank 1, the read's dtype); any other rank the
                  read itself, one field named as the attribute (BayesianGaussianMixture.weight_concentration_)
    Once per read of such an attribute; a handful of values."""
    ref a = e.attributes[which]
    var out = List[ResultArray]()
    var nesting = ResultNesting()
    var integral = (attr.dtype == MEMBER_I64 or attr.dtype == MEMBER_I32 or attr.dtype == MEMBER_U8
                    or attr.dtype == _DTYPE_BOOL)
    var types = a.item_types.copy()
    var int_dtype = container_int_dtype(attr.dtype)
    if attr.text:
        # lane thin5-core (D2 d): these forms are over numbers; a TEXT read is refused in words, never misread as words
        raise Error("TypeError: mojolearn core: " + e.name + "." + a.name + " is a text read, not a container of numbers")
    if a.container == SCHEMA_CONTAINER_ROWS_TUPLE:
        var rank = schema_attribute_rank(record, a)
        var item = member_dtype_bytes(attr.dtype)
        var n = attr.rows * max(attr.cols, 1)
        var bytes = List[UInt8](length=max(n * item, 8), fill=UInt8(0))
        if n > 0:
            schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), n * item, publish=False)  # minted later
        if rank != 2:
            # (rank 0 one value, rank 1 its n values: the read as it is)
            out.append(ResultArray(a.name.copy(), attr.dtype, 1 if rank >= 1 else 0, n if rank >= 1 else 1, 0,
                                   bytes^))
            return out^
        var cols = max(attr.cols, 1)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
        for r in range(attr.rows):  # small-loop(the rows of one setting-sized read)
            var row = List[UInt8](length=max(cols * item, 8), fill=UInt8(0))
            for b in range(cols * item):  # small-loop(one row's bytes)
                row[b] = src[unsafe_offset=r * cols * item + b]
            out.append(ResultArray(String(r), attr.dtype, 1, cols, 0, row^))
        _ = len(bytes)  # read through `src` above
        nesting.as_tuple(String(""), attr.rows)
    else:  # SCHEMA_CONTAINER_RAGGED
        var words = _read_words(attr, integral)
        if a.keys_from_at < 0:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " has no ends attribute")
        var ends_read = schema_attribute_read(plan, record, state, e, a.keys_from_at)
        var ends_n = ends_read.rows * max(ends_read.cols, 1)
        var ends = List[Int64](length=max(ends_n, 1), fill=Int64(0))
        if ends_n > 0:
            schema_attribute_copy(ends_read, Int(ends.unsafe_ptr()), ends_n * 8, MEMBER_I64)
        var n = attr.rows * max(attr.cols, 1)
        var at = 0
        for i in range(ends_n):  # small-loop(the tuples: one per end)
            var end = Int(ends[i])
            if end < at or end > n:
                raise Error("ValueError: mojolearn core: " + e.name + "." + a.name + " is cut at " + String(end)
                    + ", outside its " + String(n) + " values")
            for j in range(at, end):  # small-loop(one tuple's items)
                var t = types[(j - at) % len(types)] if len(types) > 0 else SCHEMA_ITEM_INT
                out.append(_item(String(i) + "." + String(j - at), bitcast[DType.float64](words[j]),
                                 bitcast[DType.int64](words[j]), integral, t, int_dtype))
            nesting.as_tuple(String(i), end - at)
            at = end
        nesting.as_tuple(String(""), ends_n)
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        out.append(declared[d].copy())
    # lane thin5-core (D2 d): the read's class stated as every other container states it (`member_container_result`
    # "@read_dtype"), now that every language reads these forms: R's integer / logical items, MATLAB's double items
    out.append(_scalar(String(CONTAINER_READ_DTYPE_FIELD), MEMBER_I64, UInt64(attr.dtype)))
    return out^


def _field_word(src: Int, dtype: Int, i: Int) -> UInt64:
    """Element `i` of a numeric field's row-major bytes at `src` as one 64-bit word: int64 for an integer (or BOOL)
    dtype, else float64's bits (the words `_item` takes). The caller checked the dtype is one of these six."""
    if dtype == MEMBER_I64:
        return bitcast[DType.uint64](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
    if dtype == MEMBER_I32:
        return bitcast[DType.uint64](Int64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i]))
    if dtype == MEMBER_U8 or dtype == _DTYPE_BOOL:
        return UInt64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
    if dtype == MEMBER_F32:
        return bitcast[DType.uint64](Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i]))
    return bitcast[DType.uint64](MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])


def member_result_container(mut result: List[ResultArray], name: String, form: Int, types: List[Int],
                            rows: Bool) raises:
    """A METHOD OUTPUT'S CONTAINER (lane thin5-core, D3; was python_capi `_contain` and its `.one`, the Python template's
    wrap of a method answer: Session.shape a tuple of ints, Session.learning_rates a list of floats). RESULT field
    `name` is replaced by its items in the module note's grammar under the output's own path: fields "<name>.<i>"
    (rank-0, each in its item type: `types` cycled, empty as read, an int in the read's class), "<name>" a TUPLE / LIST
    (`form` SCHEMA_CONTAINER_TUPLE / _LIST) of n; with `rows` one container per row, "<name>.<r>.<j>", "<name>" a LIST of
    the rows (width: a rank-2 field's columns, else pairs, `container_row_width`). The root stays the mapping of the
    method's outputs, so every adapter's one nested reader answers {name: (items)} (a one-output method its value).
    The field's own dtype is stated as "@read_dtype" (R's integer / logical, MATLAB's double items). An absent field
    or Python's None (MEMBER_NONE) is left as it is; a TEXT or other non-numeric field is refused in words. No ref into
    `result` is held across its change: the field's words are read into locals and its bytes swapped out before it is
    popped. Once per call of such a method; a handful of values (a shape, a learning rate per group): one pass."""
    var at = -1
    for f in range(len(result)):  # small-loop(the fields of one result)
        if result[f].name == name:
            at = f
    if at < 0:
        return
    var dtype = result[at].dtype
    if dtype == MEMBER_NONE:
        return
    if (dtype != MEMBER_I64 and dtype != MEMBER_I32 and dtype != MEMBER_U8 and dtype != _DTYPE_BOOL
            and dtype != MEMBER_F32 and dtype != MEMBER_F64):
        raise Error("TypeError: mojolearn core: output " + name + " (dtype " + String(dtype)
            + ") is answered as a container of numbers only")
    var n = result[at].count()
    var rank = result[at].rank
    var cols = result[at].cols
    var bytes = List[UInt8]()
    swap(bytes, result[at].data)
    _ = result.pop(at)
    var integral = dtype == MEMBER_I64 or dtype == MEMBER_I32 or dtype == MEMBER_U8 or dtype == _DTYPE_BOOL
    var as_read = SCHEMA_ITEM_BOOL if dtype == _DTYPE_BOOL else -1
    var int_dtype = container_int_dtype(dtype)
    var tuple_form = form == SCHEMA_CONTAINER_TUPLE
    var src = Int(bytes.unsafe_ptr())
    var nesting = ResultNesting()
    if not rows:
        for i in range(n):  # small-loop(the items of one method output's container)
            var t = types[i % len(types)] if len(types) > 0 else as_read
            var w = _field_word(src, dtype, i)
            result.append(_item(name + "." + String(i), bitcast[DType.float64](w), bitcast[DType.int64](w), integral,
                                t, int_dtype))
        if tuple_form:
            nesting.as_tuple(name, n)
        else:
            nesting.as_list(name, n)
    else:
        var width = container_row_width(0, rank, cols)
        if n % width != 0:
            raise Error("ValueError: mojolearn core: output " + name + " holds " + String(n) + " values, not rows of "
                + String(width))
        var m = n // width
        nesting.as_list(name, m)
        for r in range(m):  # small-loop(the rows of one method output's container)
            var row = name + "." + String(r)
            for j in range(width):  # small-loop(one row's items)
                var t = types[j % len(types)] if len(types) > 0 else as_read
                var w = _field_word(src, dtype, r * width + j)
                result.append(_item(row + "." + String(j), bitcast[DType.float64](w), bitcast[DType.int64](w),
                                    integral, t, int_dtype))
            if tuple_form:
                nesting.as_tuple(row, width)
            else:
                nesting.as_list(row, width)
    _ = len(bytes)  # read through `src` above
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the three nesting fields)
        result.append(declared[d].copy())
    result.append(_scalar(String(CONTAINER_READ_DTYPE_FIELD), MEMBER_I64, UInt64(dtype)))


def _list_item_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                     item: Int, var name: String, keep_rows: Bool = False) raises -> ResultArray:
    """Item `item` of a list attribute as a rank-1 field of its stored dtype (one copy). `keep_rows` (a NAMED
    container's item, lane w22-core): an item of more than one row keeps its rows x cols (the list item rule,
    core/member_schema_run.mojo `schema_attribute_item_rank`): MCMC.last_state['z'] is (num_chains, n_params) as
    numpy's, was flattened to (6,); a one-row item (step_size, 1 x chains) stays a vector. The CSR parts stay vectors."""
    var attr = schema_attribute_item(plan, record, state, e, which, item)
    var count = attr.rows * max(attr.cols, 1)
    var bytes = List[UInt8](length=max(attr.bytes(), 8), fill=UInt8(0))
    if count > 0:
        schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), len(bytes), publish=False)  # a field: its mint publishes
    if keep_rows and e.attributes[which].item_shapes_at >= 0 and not attr.text and not attr.none:
        # an item whose shape another attribute states (MCMC's last_state_shapes_): (num_chains, n, n) of a dense run
        var stated = schema_attribute_item_shape(plan, record, state, e, which, item, attr)  # [rank, extents]
        if stated[0] > 2:
            var extents = List[Int]()
            for k in range(stated[0]):  # small-loop(one item's axes)
                extents.append(stated[k + 1])
            return result_shaped(name^, attr.dtype, extents, bytes^)
    if keep_rows and schema_attribute_item_rank(attr) == 2 and not attr.text:
        return ResultArray(name^, attr.dtype, 2, attr.rows, attr.cols, bytes^)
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


@always_inline
def attribute_sparse_now(record: MemberSchemaRecord, a: SchemaAttribute) -> Bool:
    """Whether the presented form of this dense attribute is a CSR matrix because `sparsify` was called on the state
    (lane w1107; scikit-learn's SparseCoefMixin): its coef_. One Bool test for every other state."""
    return record.coef_sparse and a.container == 0 and a.name == "coef_"


def _csr_form() -> ResultArray:
    """The "@form" field that names a CSR record."""
    return _scalar(String("@form"), MEMBER_I64, UInt64(RESULT_FORM_CSR))


def _dense_csr(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
               which: Int) raises -> List[ResultArray]:
    """The nonzero entries of a dense float32 attribute as a CSR record (lane w1107: sparse_coef_, and coef_ after
    `sparsify`), a vector as one row, as scikit-learn's `csr_array(np.atleast_2d(coef_))`: one copy of the words, then
    the one pass every dense answer made sparse takes (core/sparse_result.mojo `dense_csr_result`). Once per read."""
    var attr = schema_attribute_read(plan, record, state, e, which)
    var out = List[ResultArray]()
    if attr.none or attr.dtype == MEMBER_NONE:
        out.append(ResultArray(e.attributes[which].name.copy(), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
        return out^
    if attr.dtype != MEMBER_F32:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + e.attributes[which].name
            + " is answered as a CSR matrix of float32 values")
    var rows = attr.rows
    var cols = max(attr.cols, 1)
    if schema_attribute_rank(record, e.attributes[which]) == 1:
        cols = rows * cols
        rows = 1
    var words = List[Float32](length=max(rows * cols, 1), fill=Float32(0.0))
    if rows * cols > 0:
        schema_attribute_copy(attr, Int(words.unsafe_ptr()), rows * cols * 4)
    dense_csr_result(out, words, rows, cols)
    out.append(_csr_form())
    return out^


def _csr(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
         which: Int) raises -> List[ResultArray]:
    """A "csr" container: the list read's (indptr, indices, data) as the four CSR fields and "@form" (module note), or
    (lane w1107) a dense read's nonzero entries (`_dense_csr`)."""
    ref a = e.attributes[which]
    var count = schema_attribute_items(plan, record, state, e, which)
    if count < 0:
        return _dense_csr(plan, record, state, e, which)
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
    shape[unsafe_offset=0] = _shape_word(plan, record, state, e, a.csr_rows_at, rows)
    shape[unsafe_offset=1] = _shape_word(plan, record, state, e, a.csr_cols_at, rows)
    out.append(indptr^)
    out.append(ResultArray(String("shape"), MEMBER_I64, 1, 2, 0, shape_bytes^))
    out.append(_csr_form())
    return out^
